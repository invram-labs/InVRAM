# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Christopher J. H. Christensen (CJ Workspace, chris@cjworkspace.com)
# Dual-licensed: AGPL-3.0 or Commercial License (contact chris@cjworkspace.com).
"""Standalone InVRAM + BitLift SFT & Comparison Script (Supports 1B -> 27B & Custom JSONL).

Examples:
  # 1. Quick 1.5B BitLift SFT + E0 vs Scalar Shrinkage + 16-bit Control on an 8 GB GPU:
  python scripts/reproduce_bitlift_sft.py --model Qwen/Qwen2.5-1.5B --tier T3 --compare-16bit --compare-shrinkage

  # 2. Train Qwen3.8-27B in ~12 GB VRAM (sharded, <6 GB CPU RAM) and BitLift onto untouched 4-bit:
  python scripts/reproduce_bitlift_sft.py --model Qwen/Qwen3.8-27B --sharded --tier T0 --eval-bits 4 --steps 60

  # 3. Train on your own JSONL data ({"prompt": "...", "response": "..."} or {"text": "..."}):
  python scripts/reproduce_bitlift_sft.py --model Qwen/Qwen2.5-7B --tier T2 --jsonl my_data.jsonl --save-lifted ./out_model
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from invram import (
    DEFAULT_TIER_LADDER,
    PackedLowBitLinear,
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


def detect_compute_dtype() -> Tuple[torch.dtype, bool]:
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def extract_gsm8k_num(text: str) -> Optional[str]:
    m = re.search(r"####\s*(-?[\d,\.]+)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1].strip() if nums else None


def load_training_data(jsonl_path: Optional[str], n_train: int, n_eval: int) -> Tuple[List[Dict], List[Dict], bool]:
    """Load either custom JSONL or built-in GSM8K splits."""
    if jsonl_path:
        rows = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "text" in obj:
                    rows.append({"text": obj["text"], "prompt": obj.get("prompt", ""), "answer": obj.get("answer", "")})
                else:
                    p = obj["prompt"]
                    r = obj.get("response", obj.get("completion", obj.get("answer", "")))
                    rows.append({"text": f"{p}\n{r}", "prompt": p, "answer": str(obj.get("answer", ""))})
        split = max(1, min(len(rows) - 1, len(rows) - n_eval)) if len(rows) > 4 else len(rows)
        return rows[: min(n_train, split)], rows[split : split + n_eval], False

    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main")
    train_rows = [
        {"text": f"Question: {x['question']}\nAnswer: {x['answer']}", "prompt": f"Question: {x['question']}\nAnswer:", "answer": extract_gsm8k_num(x["answer"]) or ""}
        for x in ds["train"].select(range(min(n_train, len(ds["train"]))))
    ]
    eval_rows = [
        {"text": f"Question: {x['question']}\nAnswer: {x['answer']}", "prompt": f"Question: {x['question']}\nAnswer:", "answer": extract_gsm8k_num(x["answer"]) or ""}
        for x in ds["test"].select(range(min(n_eval, len(ds["test"]))))
    ]
    return train_rows, eval_rows, True


def encode_batches(tok, rows: List[Dict], batch_size: int = 1, max_len: int = 256):
    batches = []
    for i in range(0, len(rows), batch_size):
        texts = [r["text"] for r in rows[i : i + batch_size]]
        enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        batches.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels})
    return batches


@torch.no_grad()
def eval_model(model, tok, eval_batches, eval_rows, is_gsm8k: bool, max_new_tokens: int = 160, eval_bs: int = 8) -> Dict:
    model.eval()
    losses = []
    for b in eval_batches[:32]:
        out = model(
            input_ids=b["input_ids"].cuda(),
            attention_mask=b["attention_mask"].cuda(),
            labels=b["labels"].cuda(),
        )
        losses.append(float(out.loss.item()))
    val_loss = sum(losses) / max(1, len(losses))
    res = {"val_loss": round(val_loss, 4)}

    if is_gsm8k and eval_rows:
        tok.padding_side = "left"
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        correct = 0
        for i in range(0, len(eval_rows), eval_bs):
            sub = eval_rows[i : i + eval_bs]
            enc = tok([r["prompt"] for r in sub], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id, eos_token_id=tok.eos_token_id)
            in_len = enc["input_ids"].shape[1]
            for j, r in enumerate(sub):
                pred = extract_gsm8k_num(tok.decode(gen[j, in_len:], skip_special_tokens=True))
                if pred is not None and pred == r["answer"]:
                    correct += 1
        res["gsm8k_acc"] = round(100.0 * correct / len(eval_rows), 1)
    return res


def train_lora(model, train_batches, steps: int, grad_accum: int, lr: float, compute_dtype: torch.dtype, use_scaler: bool) -> Tuple[float, float]:
    model.train()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", init_scale=256.0, enabled=use_scaler)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    b_idx = 0
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            b = train_batches[b_idx % len(train_batches)]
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
        if step % max(1, steps // 4) == 0 or step == steps:
            pk = torch.cuda.max_memory_allocated() / 1e9
            print(f"    [step {step:4d}/{steps} | loss={loss.item()*grad_accum:.4f} | peak_VRAM={pk:.2f} GB | t={time.time()-t0:.1f}s]", flush=True)
    return torch.cuda.max_memory_allocated() / 1e9, time.time() - t0


def main():
    p = argparse.ArgumentParser(description="InVRAM + BitLift Standalone SFT & Comparison Script")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--tier", type=str, default="T3", choices=list(TIER_MAP.keys()))
    p.add_argument("--sharded", action="store_true", help="Use zero-RAM shard-by-shard packer (recommended for >=14B / 27B)")
    p.add_argument("--jsonl", type=str, default=None, help="Optional custom JSONL dataset (default: GSM8K)")
    p.add_argument("--n-train", type=int, default=320)
    p.add_argument("--n-eval", type=int, default=64)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--eval-bits", type=int, default=16, choices=[4, 8, 16], help="Target precision to BitLift onto (4, 8, or 16)")
    p.add_argument("--compare-16bit", action="store_true", help="Also run matched native 16-bit LoRA control")
    p.add_argument("--compare-shrinkage", action="store_true", help="Compare BitLift E0_only vs Direct vs Scalar shrinkage (0.85, 0.70)")
    p.add_argument("--save-lifted", type=str, default=None, help="Optional directory to save the BitLifted 16-bit HF checkpoint")
    p.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    args = p.parse_args()

    compute_dtype, use_scaler = detect_compute_dtype()
    print(f"=== InVRAM + BitLift SFT | Model={args.model} | Tier={args.tier} | Sharded={args.sharded} | dtype={compute_dtype} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_rows, eval_rows, is_gsm8k = load_training_data(args.jsonl, args.n_train, args.n_eval)
    train_batches = encode_batches(tok, train_rows, batch_size=1, max_len=256)
    eval_batches = encode_batches(tok, eval_rows, batch_size=2, max_len=256)
    f8, f4, tier_label = TIER_MAP[args.tier]

    # 1. Sensitivity scan & tier allocation
    if args.sharded:
        snap, ranked, w_shapes, _ = scan_sensitivity_sharded(args.model)
    else:
        snap = None
        m_cpu = AutoModelForCausalLM.from_pretrained(args.model, dtype=compute_dtype, trust_remote_code=True)
        names = get_target_linear_names(m_cpu)
        w_shapes, sens = {}, {}
        for n in names:
            w = dict(m_cpu.named_modules())[n].weight.detach()
            w_shapes[n] = int(w.numel())
            sens[n] = compute_weight_sensitivity(w)
        ranked = sorted(sens.keys(), key=lambda k: sens[k], reverse=True)
        del m_cpu
        gc.collect()

    tier_bits, eff_bp = build_sensitivity_tier_bits(ranked, w_shapes, f8, f4)
    print(f"[Tier] {tier_label} -> {eff_bp:.2f} b/p across {len(tier_bits)} target linears", flush=True)

    # 2. Pack ultra-low-bit model & train LoRA
    if args.sharded:
        m_low = load_packed_model_sharded(snap, tier_bits, lora_rank=args.lora_rank, lora_alpha=args.lora_rank * 2.0, compute_dtype=compute_dtype)
    else:
        m_cpu = AutoModelForCausalLM.from_pretrained(args.model, dtype=compute_dtype, trust_remote_code=True)
        m_low = pack_model_in_memory(m_cpu, tier_bits, lora_rank=args.lora_rank, lora_alpha=args.lora_rank * 2.0, compute_dtype=compute_dtype)

    peak_gb, tr_s = train_lora(m_low, train_batches, args.steps, args.grad_accum, args.lr, compute_dtype, use_scaler)
    factors = extract_lora_factors(m_low)
    del m_low
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Packed Train Complete] peak_VRAM={peak_gb:.2f} GB | time={tr_s:.1f}s", flush=True)

    # 3. BitLift onto untouched target weights (4-bit, 8-bit, or 16-bit)
    modes = [("e0_only", 1.0), ("direct", 1.0)]
    if args.compare_shrinkage:
        modes += [("scalar", 0.85), ("scalar", 0.70)]

    results: Dict = {"model": args.model, "tier": tier_label, "eff_bp": eff_bp, "peak_train_gb": round(peak_gb, 2), "lifts": {}}
    for mode, lam in modes:
        tag = f"{mode}_{lam:.2f}" if mode == "scalar" else mode
        if args.eval_bits in (4, 8):
            eval_tier = {n: args.eval_bits for n in tier_bits}
            if args.sharded:
                m_ev = load_packed_model_sharded(
                    snap, eval_tier, lora_rank=0, compute_dtype=compute_dtype,
                    lora_factors_to_merge=factors, source_train_bits=tier_bits,
                    bitlift_mode=mode, scalar_lambda=lam,
                )
            else:
                m_base = AutoModelForCausalLM.from_pretrained(args.model, dtype=compute_dtype, trust_remote_code=True)
                merge_lora_with_bitlift(m_base, factors, tier_bits, mode=mode, scalar_lambda=lam)
                m_ev = pack_model_in_memory(m_base, eval_tier, lora_rank=0, compute_dtype=compute_dtype)
        else:
            m_ev = AutoModelForCausalLM.from_pretrained(args.model, dtype=compute_dtype, trust_remote_code=True).cuda()
            merge_lora_with_bitlift(m_ev, factors, tier_bits, mode=mode, scalar_lambda=lam)
            if args.save_lifted and mode == "e0_only":
                os.makedirs(args.save_lifted, exist_ok=True)
                m_ev.save_pretrained(args.save_lifted)
                tok.save_pretrained(args.save_lifted)
                print(f"[Saved clean BitLifted 16-bit model -> {args.save_lifted}]", flush=True)

        ev = eval_model(m_ev, tok, eval_batches, eval_rows, is_gsm8k)
        results["lifts"][f"{args.eval_bits}bit_{tag}"] = ev
        print(f"  [Lift -> {args.eval_bits:2d}b {tag:12s}] {ev}", flush=True)
        del m_ev
        gc.collect()
        torch.cuda.empty_cache()

    # 4. Optional matched 16-bit LoRA control
    if args.compare_16bit:
        print("\n=== Running Matched Native 16-bit LoRA Control ===", flush=True)
        m_16 = AutoModelForCausalLM.from_pretrained(args.model, dtype=compute_dtype, trust_remote_code=True).cuda()
        for param in m_16.parameters():
            param.requires_grad_(False)
        # Attach standard rank-r LoRA wrappers directly on 16-bit linears
        mods = dict(m_16.named_modules())
        lora_pairs = {}
        for n in tier_bits:
            lin = mods[n]
            a = torch.nn.Parameter(torch.empty((args.lora_rank, lin.in_features), device="cuda", dtype=compute_dtype))
            b = torch.nn.Parameter(torch.zeros((lin.out_features, args.lora_rank), device="cuda", dtype=compute_dtype))
            torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            lin.register_parameter("_ctrl_lora_A", a)
            lin.register_parameter("_ctrl_lora_B", b)
            orig_fwd = lin.forward
            sc = 2.0
            def _make_fwd(fn, pa, pb, s):
                return lambda x: fn(x) + s * torch.nn.functional.linear(torch.nn.functional.linear(x, pa), pb)
            lin.forward = _make_fwd(orig_fwd, a, b, sc)
            lora_pairs[n] = (a, b, sc)

        pk16, t16 = train_lora(m_16, train_batches, args.steps, args.grad_accum, args.lr, compute_dtype, use_scaler)
        ev16 = eval_model(m_16, tok, eval_batches, eval_rows, is_gsm8k)
        results["control_16bit"] = {"peak_train_gb": round(pk16, 2), "eval": ev16}
        print(f"  [16-bit Control] peak_VRAM={pk16:.2f} GB ({pk16/peak_gb:.2f}x larger) | {ev16}", flush=True)
        del m_16
        gc.collect()
        torch.cuda.empty_cache()

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved results -> {args.out}")


if __name__ == "__main__":
    main()
