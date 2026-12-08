# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Christopher J. H. Christensen (CJ Workspace, chris@cjworkspace.com)
# Dual-licensed: AGPL-3.0 or Commercial License (contact chris@cjworkspace.com).
"""Self-contained model packing & 27B-capable shard-by-shard safetensors streaming packer."""
from __future__ import annotations

import gc
import json
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from invram.bitlift import apply_bitlift_delta
from invram.packed_layers import PackedLowBitLinear


EXCLUDE_DEFAULT = ("lm_head", "embed", "visual", "vision_tower", "audio_tower")


def get_module_by_name(model: nn.Module, name: str) -> nn.Module:
    mod = model
    for part in name.split("."):
        mod = getattr(mod, part)
    return mod


def set_module_by_name(model: nn.Module, name: str, new_module: nn.Module) -> None:
    parts = name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def get_target_linear_names(
    model: nn.Module,
    exclude_substrings: Tuple[str, ...] = EXCLUDE_DEFAULT,
    min_params: int = 4096,
) -> List[str]:
    names: List[str] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            if any(ex in name.lower() for ex in exclude_substrings):
                continue
            if mod.weight.numel() >= min_params:
                names.append(name)
    return names


@torch.no_grad()
def compute_weight_sensitivity(w: torch.Tensor) -> float:
    """Zero-data structural sensitivity proxy: kurtosis-weighted outlier energy."""
    wf = w.detach().float()
    std = wf.std().clamp(min=1e-8)
    z = (wf - wf.mean()) / std
    kurt = (z.pow(4).mean()).item()
    row_max = wf.abs().amax(dim=-1).mean().item() / std.item()
    return float(kurt * 0.1 + row_max)


def pack_model_in_memory(
    model_cpu: nn.Module,
    tier_bits: Dict[str, int],
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    group_size: int = 64,
    device: str = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """Replace target nn.Linear layers in-place with real uint8 PackedLowBitLinear + optional LoRA."""
    for p in model_cpu.parameters():
        p.requires_grad_(False)

    for name, bits in tier_bits.items():
        lin = get_module_by_name(model_cpu, name)
        packed = PackedLowBitLinear(
            lin.weight.detach(),
            lin.bias.detach() if lin.bias is not None else None,
            bits=bits,
            group_size=group_size,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            device=device,
            compute_dtype=compute_dtype,
        )
        set_module_by_name(model_cpu, name, packed)

    # Move remaining small modules (embeddings, norms, lm_head) to target device
    for name, mod in model_cpu.named_modules():
        if isinstance(mod, PackedLowBitLinear):
            continue
        for p in mod.parameters(recurse=False):
            p.data = p.data.to(device=device, dtype=compute_dtype)
        for b_name, buf in list(mod._buffers.items()):
            if buf is not None:
                mod._buffers[b_name] = buf.to(device=device)

    model_cpu.to(device)
    if lora_rank > 0:
        for mod in model_cpu.modules():
            if isinstance(mod, PackedLowBitLinear) and mod.lora_A is not None:
                mod.lora_A.requires_grad_(True)
                mod.lora_B.requires_grad_(True)
    return model_cpu


@torch.no_grad()
def extract_lora_factors(model: nn.Module) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, float]]:
    """Extract trained LoRA (A, B, scaling) factors onto CPU from all PackedLowBitLinear layers."""
    factors: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, PackedLowBitLinear) and mod.lora_A is not None and mod.lora_B is not None:
            factors[name] = (
                mod.lora_A.detach().cpu().clone(),
                mod.lora_B.detach().cpu().clone(),
                float(mod.scaling),
            )
    return factors


@torch.no_grad()
def merge_lora_with_bitlift(
    target_model: nn.Module,
    lora_factors: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    tier_bits: Dict[str, int],
    mode: str = "e0_only",
    beta: float = 1.0,
    scalar_lambda: float = 1.0,
    group_size: int = 64,
    work_device: str = "cuda",
) -> nn.Module:
    """BitLift trained LoRA deltas onto an untouched 16-bit (or higher-precision) model in-place."""
    for name, (a, b, scaling) in lora_factors.items():
        lin = get_module_by_name(target_model, name)
        wt_dev = lin.weight.detach().to(device=work_device, dtype=torch.float32)
        delta = scaling * (b.to(work_device).float() @ a.to(work_device).float())
        lifted = apply_bitlift_delta(
            wt_dev,
            delta,
            train_bits=tier_bits.get(name, 8),
            mode=mode,
            beta=beta,
            scalar_lambda=scalar_lambda,
            group_size=group_size,
        )
        lin.weight.data.copy_(lifted.to(device=lin.weight.device, dtype=lin.weight.dtype))
    return target_model


# ==============================================================================
# Zero-RAM-Spike Shard-by-Shard Packer (Enables 27B models in <6 GB CPU RAM!)
# ==============================================================================

def resolve_hf_snapshot(model_id: str, cache_dir: Optional[str] = None) -> str:
    if os.path.isdir(model_id):
        return model_id
    from huggingface_hub import snapshot_download
    return snapshot_download(
        repo_id=model_id,
        cache_dir=cache_dir,
        allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja", "tokenizer*"],
    )


def _build_shard_map(snapshot_dir: str) -> Dict[str, str]:
    idx_path = os.path.join(snapshot_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]
        return {k: os.path.join(snapshot_dir, v) for k, v in wm.items()}
    single = os.path.join(snapshot_dir, "model.safetensors")
    if os.path.exists(single):
        from safetensors import safe_open
        with safe_open(single, framework="pt", device="cpu") as sf:
            return {k: single for k in sf.keys()}
    raise FileNotFoundError(f"No safetensors checkpoint found in {snapshot_dir}")


def _normalize_key(raw_key: str) -> Optional[str]:
    if any(p in raw_key.lower() for p in ("visual.", "vision_tower.", "audio_tower.")):
        return None
    if raw_key.startswith("model.language_model."):
        return "model." + raw_key[len("model.language_model."):]
    return raw_key


def scan_sensitivity_sharded(
    model_id: str,
    cache_dir: Optional[str] = None,
) -> Tuple[str, List[str], Dict[str, int], Dict[str, float]]:
    """Scan a sharded safetensors model one shard at a time (<6 GB CPU RAM even for 27B)."""
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    snap = resolve_hf_snapshot(model_id, cache_dir=cache_dir)
    cfg = AutoConfig.from_pretrained(snap, trust_remote_code=True)
    if hasattr(cfg, "text_config"):
        cfg = cfg.text_config
    with init_empty_weights():
        empty_m = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    target_names = get_target_linear_names(empty_m)
    target_set = set(target_names)
    del empty_m

    shard_map = _build_shard_map(snap)
    by_shard: Dict[str, List[Tuple[str, str]]] = {}
    for raw_k, sp in shard_map.items():
        nk = _normalize_key(raw_k)
        if nk is not None and nk.endswith(".weight"):
            mod_name = nk[:-len(".weight")]
            if mod_name in target_set:
                by_shard.setdefault(sp, []).append((raw_k, mod_name))

    w_shapes: Dict[str, int] = {}
    sens: Dict[str, float] = {}
    for sp, items in sorted(by_shard.items()):
        with safe_open(sp, framework="pt", device="cpu") as sf:
            for raw_k, mod_name in items:
                w = sf.get_tensor(raw_k)
                w_shapes[mod_name] = int(w.numel())
                sens[mod_name] = compute_weight_sensitivity(w)
                del w
        gc.collect()

    ranked = sorted(sens.keys(), key=lambda k: sens[k], reverse=True)
    return snap, ranked, w_shapes, sens


def load_packed_model_sharded(
    snapshot_dir: str,
    tier_bits: Dict[str, int],
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    group_size: int = 64,
    device: str = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
    lora_factors_to_merge: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor, float]]] = None,
    source_train_bits: Optional[Dict[str, int]] = None,
    bitlift_mode: str = "e0_only",
    bitlift_beta: float = 1.0,
    scalar_lambda: float = 1.0,
) -> nn.Module:
    """Stream safetensors one shard at a time directly into packed uint8 GPU modules (<6 GB RAM)."""
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(snapshot_dir, trust_remote_code=True)
    if hasattr(cfg, "text_config"):
        cfg = cfg.text_config
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)

    shard_map = _build_shard_map(snapshot_dir)
    by_shard: Dict[str, List[Tuple[str, str]]] = {}
    for raw_k, sp in shard_map.items():
        nk = _normalize_key(raw_k)
        if nk is not None:
            by_shard.setdefault(sp, []).append((raw_k, nk))

    # Materialize weights shard by shard
    for sp, items in sorted(by_shard.items()):
        with safe_open(sp, framework="pt", device="cpu") as sf:
            # Group weight + optional bias per module in this shard
            mod_weights: Dict[str, torch.Tensor] = {}
            mod_biases: Dict[str, torch.Tensor] = {}
            other_tensors: List[Tuple[str, torch.Tensor]] = []

            for raw_k, nk in items:
                t = sf.get_tensor(raw_k)
                if nk.endswith(".weight") and nk[:-7] in tier_bits:
                    mod_weights[nk[:-7]] = t
                elif nk.endswith(".bias") and nk[:-5] in tier_bits:
                    mod_biases[nk[:-5]] = t
                else:
                    other_tensors.append((nk, t))

            for mod_name, w in mod_weights.items():
                bias = mod_biases.get(mod_name, None)
                if lora_factors_to_merge is not None and mod_name in lora_factors_to_merge:
                    a, b, sc = lora_factors_to_merge[mod_name]
                    wt_gpu = w.to(device=device, dtype=torch.float32)
                    delta = sc * (b.to(device).float() @ a.to(device).float())
                    tb = (source_train_bits or tier_bits).get(mod_name, 8)
                    w = apply_bitlift_delta(
                        wt_gpu, delta, train_bits=tb,
                        mode=bitlift_mode, beta=bitlift_beta, scalar_lambda=scalar_lambda,
                        group_size=group_size,
                    )
                packed = PackedLowBitLinear(
                    w,
                    bias,
                    bits=tier_bits[mod_name],
                    group_size=group_size,
                    lora_rank=lora_rank,
                    lora_alpha=lora_alpha,
                    device=device,
                    compute_dtype=compute_dtype,
                )
                set_module_by_name(model, mod_name, packed)
                del w

            for nk, t in other_tensors:
                parts = nk.split(".")
                try:
                    parent = get_module_by_name(model, ".".join(parts[:-1])) if len(parts) > 1 else model
                except AttributeError:
                    continue
                leaf = parts[-1]
                if leaf in parent._parameters:
                    parent._parameters[leaf] = nn.Parameter(
                        t.to(device=device, dtype=compute_dtype), requires_grad=False
                    )
                elif leaf in parent._buffers:
                    parent._buffers[leaf] = t.to(device=device)
                del t
        gc.collect()

    # Move any remaining initialized CPU buffers (e.g., rotary inv_freq) to device
    for mod in model.modules():
        if isinstance(mod, PackedLowBitLinear):
            continue
        for b_name, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type != device.split(":")[0]:
                mod._buffers[b_name] = buf.to(device=device)
        if lora_rank > 0 and isinstance(mod, PackedLowBitLinear) and mod.lora_A is not None:
            mod.lora_A.requires_grad_(True)
            mod.lora_B.requires_grad_(True)

    # Handle tied lm_head if weight remained on meta
    if hasattr(model, "lm_head") and hasattr(model.lm_head, "weight") and model.lm_head.weight.is_meta:
        model.tie_weights()

    for p in model.parameters():
        p.requires_grad_(False)
    if lora_rank > 0:
        for mod in model.modules():
            if isinstance(mod, PackedLowBitLinear) and mod.lora_A is not None:
                mod.lora_A.requires_grad_(True)
                mod.lora_B.requires_grad_(True)

    return model
