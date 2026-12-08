# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Christopher J. H. Christensen (CJ Workspace, chris@cjworkspace.com)
# Dual-licensed: AGPL-3.0 or Commercial License (contact chris@cjworkspace.com).
"""Core BitLift mechanisms:
  1. Calibration-free directional E0-decontamination (row-wise one-sided projection).
  2. Sensitivity-ranked mixed-precision bit allocation (T0..T6 Coherence Gate ladder).
  3. Clean lifting of trained LoRA / full-weight deltas onto untouched 4b/8b/16b weights.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import torch

from invram.packed_layers import pack_weight_tensor, unpack_weight_tensor


# Sensitivity-ordered bit-allocation ladder: (label, frac_8bit, frac_4bit) -> remainder is 2-bit.
DEFAULT_TIER_LADDER: List[Tuple[str, float, float]] = [
    ("T0: 5%8b + 20%4b + 75%2b", 0.05, 0.20),
    ("T1: 5%8b + 35%4b + 60%2b", 0.05, 0.35),
    ("T2: 10%8b + 40%4b + 50%2b", 0.10, 0.40),
    ("T3: 10%8b + 60%4b + 30%2b", 0.10, 0.60),
    ("T4: 15%8b + 70%4b + 15%2b", 0.15, 0.70),
    ("T5: 20%8b + 80%4b + 0%2b", 0.20, 0.80),
    ("T6: 40%8b + 60%4b + 0%2b", 0.40, 0.60),
]


@torch.no_grad()
def bitlift_e0_decontaminate(
    delta: torch.Tensor,
    e0: torch.Tensor,
    beta: float = 1.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """BitLift calibration-free directional E0-decontamination.

    Removes ONLY the positive row-wise component of the trained weight update `delta`
    aligned with the step-0 quantization residual `e0 = W_target - W_low`:

        delta_r <- delta_r - beta * max(0, <delta_r, e0_r> / (||e0_r||^2 + eps)) * e0_r

    Orthogonal task updates (<delta_r, e0_r> == 0) and anti-aligned updates (< 0)
    pass through 100% untouched.
    """
    d = delta.float()
    e = e0.to(device=d.device, dtype=torch.float32)
    dot = (d * e).sum(dim=-1, keepdim=True)
    denom = (e * e).sum(dim=-1, keepdim=True) + eps
    coeff = torch.clamp(dot / denom, min=0.0)
    return d - (beta * coeff) * e


@torch.no_grad()
def apply_bitlift_delta(
    w_target: torch.Tensor,
    delta: torch.Tensor,
    train_bits: int,
    mode: str = "e0_only",
    beta: float = 1.0,
    scalar_lambda: float = 1.0,
    group_size: int = 64,
) -> torch.Tensor:
    """Lift a learned update `delta` onto untouched target weights `w_target`.

    Args:
        w_target: Untouched high-precision target weight tensor (2D).
        delta: Learned update (e.g., scaling * (B @ A) or full-rank Delta W).
        train_bits: Bit-width used for this layer during low-bit training (2, 4, or 8).
        mode: One of:
            - "e0_only": BitLift directional E0-decontamination (recommended).
            - "direct": Raw delta merge (W_target + delta).
            - "scalar": Blind isotropic shrinkage (W_target + scalar_lambda * delta).
        beta: E0 projection strength (default 1.0).
        scalar_lambda: Multiplier when mode == "scalar".
        group_size: Quantization group size used during packing (default 64).
    """
    wt = w_target.detach().float()
    d = delta.detach().to(device=wt.device, dtype=torch.float32)

    if mode == "direct":
        d_clean = d
    elif mode == "scalar":
        d_clean = scalar_lambda * d
    elif mode == "e0_only":
        if train_bits < 8:
            qp, sc, lo, sh, pad = pack_weight_tensor(wt, bits=train_bits, group_size=group_size)
            w_low = unpack_weight_tensor(qp, sc, lo, sh, pad, bits=train_bits, out_dtype=torch.float32).to(wt.device)
            d_clean = bitlift_e0_decontaminate(d, wt - w_low, beta=beta)
        else:
            d_clean = d
    else:
        raise ValueError(f"Unknown BitLift mode: {mode}")

    return (wt + d_clean).to(dtype=w_target.dtype)


def build_sensitivity_tier_bits(
    ranked_names: List[str],
    w_shapes: Dict[str, int],
    frac_8b: float,
    frac_4b: float,
    tiny_threshold: int = 1_000_000,
    include_group_metadata: bool = False,
    group_size: int = 64,
) -> Tuple[Dict[str, int], float]:
    """Assign 8-bit / 4-bit / 2-bit per linear layer ordered from highest to lowest sensitivity.

    Returns ``(tier_bits_dict, bits_per_param)`` across the packed linear layers.

    Bit-accounting note:
      - With ``include_group_metadata=False`` (default, matching the ``eff_bp`` field
        recorded in ``results/``), returns **nominal payload bits per quantized linear
        weight** (e.g., ``2.03 b/p`` on Qwen3.8-27B ``T0``).
      - With ``include_group_metadata=True``, adds per-group FP16 ``scale + lo``
        metadata (``32 / group_size`` bits, i.e., ``+0.50 b/p`` at ``group_size=64``,
        giving ``~2.53 b/p`` across packed linear layers; full resident GPU memory
        including unquantized embeddings, LM head, and norms is ``9.13 GB`` for
        ``26.9B`` parameters, or ``~2.72 b/p`` end-to-end).
    """
    n = len(ranked_names)
    n8 = max(1, int(round(n * frac_8b)))
    n4 = max(0, int(round(n * frac_4b)))
    meta_bp = (32.0 / group_size) if include_group_metadata else 0.0
    tier_bits: Dict[str, int] = {}
    tot_params = 0
    tot_bits = 0.0
    for idx, name in enumerate(ranked_names):
        p = w_shapes[name]
        if p < tiny_threshold or idx < n8:
            b = 8
        elif idx < n8 + n4:
            b = 4
        else:
            b = 2
        tier_bits[name] = b
        tot_params += p
        tot_bits += p * (b + meta_bp)
    eff_bp = tot_bits / max(1, tot_params)
    return tier_bits, round(eff_bp, 2)

