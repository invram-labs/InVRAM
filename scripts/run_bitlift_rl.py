# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Christopher J. H. Christensen (CJ Workspace, chris@cjworkspace.com)
# Dual-licensed: AGPL-3.0 or Commercial License (contact chris@cjworkspace.com).
"""Manual Single-GPU Reverse-Asymmetric Verifiable RL via InVRAM + BitLift (1B -> 27B).

How Reverse-Asymmetric RL works:
  1. Generate candidate answers from SHARP serving weights (4-bit or 8-bit).
  2. Grade answers using your deterministic Python verifier (`verify_response`).
  3. Train LoRA on verified winners using ULTRA-LOW-BIT packed weights (2.0-3.4 b/p).
  4. BitLift (E0-decontaminate) the update cleanly back onto the sharp serving model.

Customize `verify_response()` below to grade your own tasks (Python unit tests, SQL, JSON schema, regex, etc.)!

Examples:
  # Run 3-round verifiable RL on Qwen2.5-1.5B on an 8 GB GPU:
  python scripts/run_bitlift_rl.py --model Qwen/Qwen2.5-1.5B --train-tier T3 --rounds 3 --outer-loop

  # Run on your own JSONL ({"prompt": "...", "answer": "..."}) and save the RL-improved model:
  python scripts/run_bitlift_rl.py --model Qwen/Qwen2.5-7B --train-tier T2 --jsonl my_rl.jsonl --rounds 3 --save-lifted ./rl_out

  # Run 27B Reverse-Asymmetric RL inside ~14 GB VRAM (using 4-bit rollouts + 2.03 b/p backward):
  python scripts/run_bitlift_rl.py --model Qwen/Qwen3.8-27B --sharded --rollout-bits 4 --train-tier T0 --rounds 2
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from invram import (
    DEFAULT_TIER_LADDER,
    build_sensitivity_tier_bits,
    compute_weight_sensitivity,
    extract_lora_factors,
    get_target_linear_names,
    load_packed_model_sharded,
    merge_lora_with_bitlift,
    pack_model_in_memory,
    scan_sensitivity_sharded,
)


TIER_MAP = {t[0].split(":")[0]: (t[1], t[2], t[0]) for t in DEFAULT_TIER_LADDER}


# ==============================================================================
# CUSTOMIZE THIS FUNCTION FOR YOUR OWN VERIFIABLE RL TASK!
# ==============================================================================
def verify_response(prompt: str, response: str, gold_answer: str) -> bool:
    """Return True if `response` passes verification against `gold_answer`.

    Default implementation checks numeric final-answer match (GSM8K / math style).
    Swap in your own subprocess pytest runner, JSON schema check, or exact-match rule!
    """
    m = re.search(r"####\s*(-?[\d,\.]+)", response)
    pred = m.group(1).replace(",", "").strip() if m else None
    if pred is None:
        nums = re.findall(r"-?\d+(?:\.\d+)?", response.replace(",", ""))
        pred = nums[-1].strip() if nums else None
    if pred is not None and pred == gold_answer.strip():
        return True
    return gold_answer.strip() != "" and gold_answer.strip().lower() in response.strip().lower()


def detect_compute_dtype() -> Tuple[torch.dtype, bool]:
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def load_rl_prompts(jsonl_path: Optional[str], n_prompts: int) -> List[Dict[str, str]]:
    if jsonl_path:
        rows = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                rows.append({"prompt": str(obj["prompt"]), "answer": str(obj["answer"])})
        return rows[:n_prompts]

    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="train")
    rows = []
    for x in ds.select(range(min(n_prompts, len(ds)))):
        m = re.search(r"####\s*(-?[\d,\.]+)", x["answer"])
        ans = m.group(1).replace(",", "").strip() if m else ""
        rows.append({"prompt": f"Question: {x['question']}\nAnswer:", "answer": ans})
    return rows


@torch.no_grad()
def collect_verified_winners(
    model,
    tok,
    pool: List[Dict[str, str]],
    group_size: int = 4,
    max_new_tokens: int = 160,
    temperature: float = 0.7,
    batch_size: int = 8,
) -> Tuple[List[str], float, int]:
    """Generate `group_size` sampled rollouts per prompt and keep verifier-passing trajectories."""
    model.eval()
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    winners: List[str] = []
    solved_prompts = 0
    total_gens = 0
    total_wins = 0

    for i in range(0, len(pool), batch_size):
        sub = pool[i : i + batch_size]
        enc = tok([r["prompt"] for r in sub], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
        in_len = enc["input_ids"].shape[1]
        per_prompt_hits = [0] * len(sub)

        for _ in range(group_size):
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                pad_token_id=pad_id,
                eos_token_id=tok.eos_token_id,
            )
            for j, r in enumerate(sub):
                total_gens += 1
                resp = tok.decode(gen[j, in_len:], skip_special_tokens=True)
                if verify_response(r["prompt"], resp, r["answer"]):
                    total_wins += 1
                    per_prompt_hits[j] += 1
                    winners.append(f"{r['prompt']} {resp.strip()}")

        solved_prompts += sum(1 for h in per_prompt_hits if h > 0)

    solve_rate = 100.0 * total_wins / max(1, total_gens)
    return winners, solve_rate, solved_prompts


def train_on_winners(
    model,
    tok,
    winners: List[str],
    steps: int,
    grad_accum: int,
    lr: float,
    compute_dtype: torch.dtype,
    use_scaler: bool,
) -> float:
    model.train()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    batches = []
    for txt in winners:
        enc = tok(txt, truncation=True, max_length=320, return_tensors="pt")
        batches.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": enc["input_ids"].clone()})

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", init_scale=256.0, enabled=use_scaler)
    torch.cuda.reset_peak_memory_stats()

    b_idx = 0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            b = batches[b_idx % len(batches)]
            b_idx += 1
            with torch.amp.autocast("cuda", dtype=compute_dtype):
                loss = model(
                    input_ids=b["input_ids"].cuda(),
                    attention_mask=b["attention_mask"].cuda(),
                    labels=b["labels"].cuda(),
                ).loss / grad_accum
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()

    return torch.cuda.max_memory_allocated() / 1e9


def main():
    p = argparse.ArgumentParser(description="Manual Single-GPU Reverse-Asymmetric Verifiable RL (InVRAM + BitLift)")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--train-tier", type=str, default="T3", choices=list(TIER_MAP.keys()))
    p.add_argument("--rollout-bits", type=int, default=8, choices=[4, 8], help="Precision for sharp rollout generation (4 or 8)")
    p.add_argument("--sharded", action="store_true", help="Zero-RAM shard-by-shard packing (enables 27B on 16-32 GB GPUs)")
    p.add_argument("--jsonl", type=str, default=None, help="Custom RL JSONL ({'prompt': ..., 'answer': ...}); default GSM8K")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--prompts-per-round", type=int, default=48)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--steps-per-round", type=int, default=30)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--outer-loop", action="store_true", help="Re-pack fresh low-bit surrogate after each BitLift round (recommended for LoRA RL!)")
    p.add_argument("--save-lifted", type=str, default=None, help="Optional output folder for final clean 16-bit BitLifted model (non-sharded)")
    args = p.parse_args()

    compute_dtype, use_scaler = detect_compute_dtype()
    print(f"=== InVRAM Reverse-Asymmetric RL | Model={args.model} | Rollout={args.rollout_bits}b | Train={args.train_tier} | OuterLoop={args.outer_loop} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    all_prompts = load_rl_prompts(args.jsonl, args.rounds * args.prompts_per_round)
    f8, f4, tier_label = TIER_MAP[args.train_tier]

    if args.sharded:
        snap, ranked, w_shapes, _ = scan_sensitivity_sharded(args.model)
        master_cpu = None
    else:
        snap = None
        master_cpu = AutoModelForCausalLM.from_pretrained(args.model, dtype=compute_dtype, trust_remote_code=True)
        names = get_target_linear_names(master_cpu)
        mods = dict(master_cpu.named_modules())
        w_shapes = {n: int(mods[n].weight.numel()) for n in names}
        sens = {n: compute_weight_sensitivity(mods[n].weight) for n in names}
        ranked = sorted(sens.keys(), key=lambda k: sens[k], reverse=True)

    tier_bits, eff_bp = build_sensitivity_tier_bits(ranked, w_shapes, f8, f4)
    rollout_tier = {n: args.rollout_bits for n in tier_bits}
    print(f"[Tier] {tier_label} ({eff_bp:.2f} b/p) across {len(tier_bits)} target linears", flush=True)

    # Track cumulative merged deltas across rounds (for sharded mode)
    accum_factors: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor, float]]] = None

    for r in range(args.rounds):
        pool = all_prompts[r * args.prompts_per_round : (r + 1) * args.prompts_per_round]
        if not pool:
            break
        t_rd = time.time()

        # Step 1: Load SHARP rollout model (4-bit or 8-bit) and sample verified winners
        if args.sharded:
            m_roll = load_packed_model_sharded(
                snap, rollout_tier, lora_rank=0, compute_dtype=compute_dtype,
                lora_factors_to_merge=accum_factors, source_train_bits=tier_bits, bitlift_mode="e0_only",
            )
        else:
            m_copy = AutoModelForCausalLM.from_config(master_cpu.config, trust_remote_code=True).to(dtype=compute_dtype)
            m_copy.load_state_dict(master_cpu.state_dict())
            m_roll = pack_model_in_memory(m_copy, rollout_tier, lora_rank=0, compute_dtype=compute_dtype)

        winners, solve_rate, solved = collect_verified_winners(m_roll, tok, pool, group_size=args.group_size)
        del m_roll
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [Round {r+1}/{args.rounds} Rollouts ({args.rollout_bits}b)] solve_rate={solve_rate:.1f}% | solved={solved}/{len(pool)} | winners={len(winners)}", flush=True)
        if len(winners) < 4:
            print("    Skipping update (fewer than 4 verified winners this round).", flush=True)
            continue

        # Step 2: Pack ULTRA-LOW-BIT training surrogate and train LoRA on winners
        if args.sharded:
            m_tr = load_packed_model_sharded(
                snap, tier_bits, lora_rank=args.lora_rank, lora_alpha=args.lora_rank * 2.0, compute_dtype=compute_dtype,
                lora_factors_to_merge=(accum_factors if args.outer_loop else None),
                source_train_bits=tier_bits, bitlift_mode="e0_only",
            )
        else:
            m_copy = AutoModelForCausalLM.from_config(master_cpu.config, trust_remote_code=True).to(dtype=compute_dtype)
            m_copy.load_state_dict(master_cpu.state_dict())
            m_tr = pack_model_in_memory(m_copy, tier_bits, lora_rank=args.lora_rank, lora_alpha=args.lora_rank * 2.0, compute_dtype=compute_dtype)

        peak_gb = train_on_winners(m_tr, tok, winners, args.steps_per_round, grad_accum=4, lr=args.lr, compute_dtype=compute_dtype, use_scaler=use_scaler)
        round_factors = extract_lora_factors(m_tr)
        del m_tr
        gc.collect()
        torch.cuda.empty_cache()

        # Step 3: BitLift E0-decontaminate and merge cleanly back into sharp target weights
        if args.sharded:
            accum_factors = round_factors  # In sharded mode, latest round factors lift cleanly on reload
        else:
            merge_lora_with_bitlift(master_cpu, round_factors, tier_bits, mode="e0_only", beta=1.0)
        print(f"  [Round {r+1}/{args.rounds} BitLift Complete] peak_train_VRAM={peak_gb:.2f} GB | elapsed={time.time()-t_rd:.1f}s", flush=True)

    if args.save_lifted and master_cpu is not None:
        os.makedirs(args.save_lifted, exist_ok=True)
        master_cpu.save_pretrained(args.save_lifted)
        tok.save_pretrained(args.save_lifted)
        print(f"\n[Saved final BitLifted RL 16-bit checkpoint -> {args.save_lifted}]", flush=True)

    print("\n=== Reverse-Asymmetric BitLift RL Complete! ===", flush=True)


if __name__ == "__main__":
    main()
