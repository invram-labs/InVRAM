# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Christopher J. H. Christensen (CJ Workspace, chris@cjworkspace.com)
# Dual-licensed: AGPL-3.0 or Commercial License (contact chris@cjworkspace.com).
"""InVRAM + BitLift: Single-GPU SFT & Verifiable RL Inside the Inference VRAM Footprint."""

from invram.bitlift import (
    DEFAULT_TIER_LADDER,
    apply_bitlift_delta,
    bitlift_e0_decontaminate,
    build_sensitivity_tier_bits,
)
from invram.packed_layers import (
    PackedLowBitLinear,
    pack_weight_tensor,
    unpack_weight_tensor,
)
from invram.packing import (
    compute_weight_sensitivity,
    extract_lora_factors,
    get_target_linear_names,
    load_packed_model_sharded,
    merge_lora_with_bitlift,
    pack_model_in_memory,
    scan_sensitivity_sharded,
)

__version__ = "0.1.0"
__all__ = [
    "DEFAULT_TIER_LADDER",
    "PackedLowBitLinear",
    "apply_bitlift_delta",
    "bitlift_e0_decontaminate",
    "build_sensitivity_tier_bits",
    "compute_weight_sensitivity",
    "extract_lora_factors",
    "get_target_linear_names",
    "load_packed_model_sharded",
    "merge_lora_with_bitlift",
    "pack_model_in_memory",
    "pack_weight_tensor",
    "scan_sensitivity_sharded",
    "unpack_weight_tensor",
]
