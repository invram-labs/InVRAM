# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Christopher J. H. Christensen (CJ Workspace, chris@cjworkspace.com)
"""10-second verification script demonstrating BitLift E0-decontamination & uint8 packing."""
from __future__ import annotations

import torch
from invram import (
    PackedLowBitLinear,
    bitlift_e0_decontaminate,
    pack_weight_tensor,
    unpack_weight_tensor,
)


def main():
    print("=== 1. Exact 2D Geometric Verification of BitLift E0-Decontamination ===")
    w_target = torch.tensor([[10.0, 0.0]])
    w_low = torch.tensor([[6.0, 0.0]])
    e0 = w_target - w_low  # [4, 0]
    delta_contaminated = torch.tensor([[3.0, 5.0]])  # [3, 0] error repair + [0, 5] task skill
    delta_clean = bitlift_e0_decontaminate(delta_contaminated, e0, beta=1.0)
    print(f"  W_target          : {w_target.tolist()[0]}")
    print(f"  W_low             : {w_low.tolist()[0]}")
    print(f"  E0 (residual)     : {e0.tolist()[0]}")
    print(f"  Raw Delta         : {delta_contaminated.tolist()[0]}")
    print(f"  BitLift Clean     : {[round(x, 4) for x in delta_clean.tolist()[0]]}  (expected [0.0, 5.0])")
    assert torch.allclose(delta_clean, torch.tensor([[0.0, 5.0]]), atol=1e-5)

    # Verify one-sided clamp preserves negative (anti-E0) updates completely untouched
    delta_anti = torch.tensor([[-2.0, 5.0]])
    delta_anti_clean = bitlift_e0_decontaminate(delta_anti, e0, beta=1.0)
    assert torch.allclose(delta_anti_clean, delta_anti, atol=1e-5)
    print(f"  Anti-E0 preserved : {[round(x, 4) for x in delta_anti_clean.tolist()[0]]}  (untouched!)")

    print("\n=== 2. Real uint8 2-Bit Packing + LoRA Forward/Backward Verification ===")
    torch.manual_seed(0)
    lin = torch.nn.Linear(256, 128, bias=False)
    packed = PackedLowBitLinear.from_linear(lin, bits=2, group_size=64, lora_rank=8, lora_alpha=16.0)
    x = torch.randn(2, 16, 256)
    y = packed(x)
    y.pow(2).mean().backward()
    assert packed.lora_A.grad is not None and packed.lora_B.grad is not None
    raw_bytes = lin.weight.numel() * 2  # FP16
    packed_bytes = packed.q_packed.numel() + packed.scale.numel() * 2 + packed.lo.numel() * 2
    print(f"  FP16 weight bytes : {raw_bytes:,} B")
    print(f"  Packed 2b bytes   : {packed_bytes:,} B ({raw_bytes / packed_bytes:.2f}x smaller!)")
    print(f"  LoRA grad norm    : A={packed.lora_A.grad.norm():.4f}, B={packed.lora_B.grad.norm():.4f}")
    print("\n[ALL INVRAM + BITLIFT CHECKS PASSED!]")


if __name__ == "__main__":
    main()
