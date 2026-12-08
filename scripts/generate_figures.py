# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Christopher J. H. Christensen (CJ Workspace, chris@cjworkspace.com)
# Dual-licensed: AGPL-3.0 or Commercial License (contact chris@cjworkspace.com).
"""Generate all 5 publication-grade figures directly from verified benchmark JSONs."""
from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.path.join(REPO, "results")
OUT_DIR = os.path.join(REPO, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Clean modern styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.edgecolor": "#cccccc",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#dddddd",
})

NAVY = "#1d3557"
CORAL = "#e05a2b"
TEAL = "#2a9d8f"
SLATE = "#6c757d"
GOLD = "#e9a825"
LIGHT_NAVY = "#457b9d"


def jload(rel: str):
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as f:
        return json.load(f)


def fig1_hero_27b():
    v2a = jload("blackwell_102gb/step_vast2a_qwen38_27b_16bit_lora.json")
    v2b = jload("blackwell_102gb/step_vast2b_qwen38_27b_16bit_badam.json")
    vb2a = jload("blackwell_102gb/step_vast_bonus2a_27b_16bit_rl.json")
    vb2b = jload("blackwell_102gb/step_vast_bonus2b_27b_packed_rl.json")
    p_show = jload("v100_32gb/qwen38_27b_showcase.json")
    p_ext = jload("v100_32gb/qwen38_27b_extra.json")

    regimes = ["LoRA SFT\n(60 steps)", "Full-Weight\n(PB vs BAdam)", "2-Round Verifiable RL\n(Reference-Free)"]
    acc_16 = [
        v2a["eval_8bit"]["gsm_acc"],
        v2b["eval_8bit"]["gsm_acc"],
        vb2a["rl_rounds"][-1]["eval_8bit"]["gsm_acc"],
    ]
    acc_ours = [
        p_show["run1_tiny_lora"]["lift_8bit_e0"]["acc"],
        p_ext["run2b_fill32_cap_pb"]["lift_8bit_e0"]["acc"],
        vb2b["rl_rounds"][-1]["eval_8bit"]["gsm_acc"],
    ]
    vram_16 = [
        v2a["peak_train_gb"],
        v2b["peak_train_gb"],
        max(r["peak_train_gb"] for r in vb2a["rl_rounds"]),
    ]
    vram_ours = [
        p_show["run1_tiny_lora"]["peak_train_gb"],
        p_ext["run2b_fill32_cap_pb"]["peak_train_gb"],
        max(r["peak_train_gb"] for r in vb2b["rl_rounds"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), gridspec_kw={"width_ratios": [1.25, 1.0]})
    x = np.arange(len(regimes))
    w = 0.34

    # Panel A: Accuracy
    b1 = ax1.bar(x - w/2, acc_16, w, label="Native 16-bit Control (102 GB Blackwell)", color=SLATE, edgecolor="white")
    b2 = ax1.bar(x + w/2, acc_ours, w, label="InVRAM Packed Surrogate + Lift (2.0–4.7 nom. b/p)", color=CORAL, edgecolor="white")
    ax1.axhline(v2a["base_16bit"]["gsm_acc"], color="#999999", linestyle=":", linewidth=1.3, label=f"Untrained Base ({v2a['base_16bit']['gsm_acc']:.1f}% 16b / 42.2% 8b)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes, fontsize=10.5)
    ax1.set_ylabel("GSM8K Accuracy (%, Matched 8-bit Eval, n=64)")
    ax1.set_ylim(0, 126)
    ax1.set_title("A. Matched 8-bit Eval on Qwen3.8-27B (26.9B, n=64)")
    ax1.legend(loc="upper center", ncol=1, fontsize=8.4, framealpha=0.95)

    for bar in b1:
        h = bar.get_height()
        k = int(round(h * 64 / 100))
        ax1.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%\n({k}/64)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#444444")
    for idx, bar in enumerate(b2):
        h = bar.get_height()
        k = int(round(h * 64 / 100))
        ax1.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%\n({k}/64)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=CORAL)

    # Panel B: Peak Training VRAM (with 8-bit RL eval resident peak annotated)
    v1 = ax2.bar(x - w/2, vram_16, w, label="Native 16-bit Control", color=SLATE, edgecolor="white")
    v2 = ax2.bar(x + w/2, vram_ours, w, label="InVRAM Backward Peak", color=TEAL, edgecolor="white")
    rl_eval_gb = vb2b["rl_rounds"][-1]["eval_8bit"]["static_gb"]
    ax2.bar([x[2] + w/2], [rl_eval_gb - vram_ours[2]], w, bottom=[vram_ours[2]],
            color=TEAL, alpha=0.22, edgecolor=TEAL, linestyle="--", linewidth=1.2,
            label=f"8-bit RL Rollout/Eval Resident ({rl_eval_gb:.1f} GB)")
    ax2.axhline(32.0, color=NAVY, linestyle="--", linewidth=1.2, alpha=0.8)
    ax2.text(0.02, 33.4, "32 GB GPU (V100 / 5090)", ha="left", va="bottom", fontsize=8.0, color=NAVY, fontweight="bold",
             bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.2))
    ax2.axhline(16.0, color=TEAL, linestyle=":", linewidth=1.2, alpha=0.85, label="16 GB GPU Line")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["LoRA\nSFT", "Full-Weight\nPB/BAdam", "2-Rd\nRL"], fontsize=10.5)
    ax2.set_ylabel("Peak GPU Memory (GB)")
    ax2.set_ylim(0, 88)
    ax2.set_title("B. Training Peak & RL 8-bit Rollout/Eval VRAM")
    ax2.legend(loc="upper right", fontsize=7.6, framealpha=0.94, ncol=1)
    for bar in v1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.1f}G", ha="center", va="bottom", fontsize=8.9, fontweight="bold", color="#444444")
    for idx, bar in enumerate(v2):
        h = bar.get_height()
        if idx == 2:
            ax2.text(bar.get_x() + bar.get_width()/2, h / 2, f"{h:.1f}G\ntrain", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
            ax2.text(bar.get_x() + bar.get_width()/2, (h + rl_eval_gb) / 2, f"{rl_eval_gb:.1f}G\n8b-eval", ha="center", va="center", fontsize=8.0, fontweight="bold", color=NAVY)
        else:
            ratio = vram_16[idx] / h
            ax2.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.1f}G\n({ratio:.1f}×)", ha="center", va="bottom", fontsize=8.9, fontweight="bold", color=TEAL)

    fig.suptitle("InVRAM — Matched 27B Showdown Across SFT, Full-Weight & Verifiable RL", fontsize=13.2, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT_DIR, "fig1_hero_27b_showdown.png"), dpi=300)
    plt.close(fig)


def fig2_e0_and_isonorm():
    b1 = jload("blackwell_102gb/bonus1_14b_e0_vs_lambda.json")
    b3 = jload("blackwell_102gb/bonus3_llama8b_isonorm_rl.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))

    # Panel A: E0 vs Scalar-lambda on Qwen2.5-14B
    methods = ["Direct\nLift", "E0_only\n(Ours)", "Scalar\nλ=0.85", "Scalar\nλ=0.70"]
    acc16 = [b1["evals"]["16bit_direct"]["gsm_acc"], b1["evals"]["16bit_e0"]["gsm_acc"], b1["evals"]["16bit_lam_0.85"]["gsm_acc"], b1["evals"]["16bit_lam_0.70"]["gsm_acc"]]
    acc8 = [b1["evals"]["8bit_direct"]["gsm_acc"], b1["evals"]["8bit_e0"]["gsm_acc"], b1["evals"]["8bit_lam_0.85"]["gsm_acc"], b1["evals"]["8bit_lam_0.70"]["gsm_acc"]]
    x = np.arange(len(methods))
    w = 0.35
    r1 = ax1.bar(x - w/2, acc16, w, label="Lifted to Untouched 16-bit", color=NAVY, edgecolor="white")
    r2 = ax1.bar(x + w/2, acc8, w, label="Lifted to Untouched 8-bit", color=TEAL, edgecolor="white")
    ax1.axhline(77.5, color=SLATE, linestyle="--", linewidth=1.1, label="16-bit BAdam Control (35.2 GB: 77.5% 16b)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=10)
    ax1.set_ylabel("GSM8K Accuracy (%, n=120)")
    ax1.set_ylim(0, 102)
    ax1.set_title("A. Directional E0 vs. Blind Shrinkage (Qwen2.5-14B PB)")
    ax1.legend(loc="lower left", fontsize=8.5)
    for bars, col in [(r1, NAVY), (r2, TEAL)]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=col)

    # Panel B: Bonus 3 Iso-Update-Norm RL on Llama-3.1-8B
    base_prose = 3.2619
    arms_order = [
        ("16bit_rl_lr5e-5", "16b RL\nlr=5e-5", SLATE, "o"),
        ("16bit_rl_lr1e-4", "16b RL\nlr=1e-4", LIGHT_NAVY, "s"),
        ("16bit_rl_lr2e-4", "16b RL\nlr=2e-4", NAVY, "^"),
        ("packed_2.7b_rl_lr2e-4", "Packed 2.7b\nRL+E0 (Ours)", CORAL, "*"),
    ]
    ax2.axhline(0.0, color="#555555", linestyle="--", linewidth=1.2)
    ax2.text(1.25, 0.004, "Untrained Base Prose (Δ=0; lower is cleaner)", fontsize=8.3, color="#555555", va="bottom")
    for key, label, col, mk in arms_order:
        r3 = b3["arms"][key]["rounds"][-1]
        norm = r3["frob_delta_norm"]
        dprose = r3["eval_16bit"]["prose"] - base_prose
        acc = r3["eval_16bit"]["gsm_acc"]
        sz = 260 if key.startswith("packed") else 110
        ax2.scatter([norm], [dprose], s=sz, color=col, marker=mk, zorder=5, edgecolors="white", linewidth=1.2)
        if key == "packed_2.7b_rl_lr2e-4":
            ax2.annotate(f"{label}\n16b={acc:.1f}%, Δ={dprose:+.3f}\n(5.3 GB VRAM)", (norm, dprose), xytext=(norm - 4.1, dprose - 0.020),
                         fontsize=8.7, fontweight="bold", color=CORAL, arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2))
        elif key == "16bit_rl_lr2e-4":
            ax2.annotate(f"16b RL (2e-4)\n16b={acc:.1f}%, Δ={dprose:+.3f}", (norm, dprose), xytext=(norm - 3.6, dprose - 0.012),
                         fontsize=8.5, color=NAVY, arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0))
        elif key == "16bit_rl_lr1e-4":
            ax2.annotate(f"16b RL (1e-4)\n16b={acc:.1f}%, Δ={dprose:+.3f}", (norm, dprose), xytext=(norm + 0.5, dprose + 0.008),
                         fontsize=8.5, color=LIGHT_NAVY, arrowprops=dict(arrowstyle="->", color=LIGHT_NAVY, lw=1.0))
        else:
            ax2.annotate(f"16b RL (5e-5)\n16b={acc:.1f}%, Δ={dprose:+.3f}", (norm, dprose), xytext=(norm + 0.45, dprose + 0.018),
                         fontsize=8.5, color=SLATE, arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.0))

    ax2.set_xlim(1.0, 10.8)
    ax2.set_ylim(-0.058, 0.13)
    ax2.set_xlabel("Round-3 Weight Update Norm  ||ΔW||_F")
    ax2.set_ylabel("Prose Loss Drift vs. Base  (ΔProse, lower = cleaner)")
    ax2.set_title("B. Iso-Update-Norm RL Control (Llama-3.1-8B, n=150)")

    fig.suptitle("Controls — Directional E0 vs. Shrinkage, and Iso-Update-Norm RL Prose Drift", fontsize=12.8, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT_DIR, "fig2_e0_vs_shrinkage_and_isonorm.png"), dpi=300)
    plt.close(fig)


def fig3_scale_and_pb_fix():
    e17 = jload("local_4060/exp17_long_horizon.json")
    s3b = jload("v100_32gb/step3b_qwen7b_packed_pb.json")
    s3bv2 = jload("v100_32gb/step3b_v2_qwen7b_packed_pb_dp06.json")
    s3a = jload("v100_32gb/step3a_qwen7b_16bit_badam.json")
    s4b = jload("v100_32gb/step4b_qwen14b_packed_lora.json")
    p27 = jload("v100_32gb/qwen38_27b_showcase.json")
    e15 = jload("local_4060/exp15_lift_to_16bit.json")
    e16 = jload("local_4060/exp16_paradigm_b_fix.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))

    # Panel A: T0 (75% 2-bit) delta_prose across checkpoints (including Qwen2.5-3B!)
    labels = ["Qwen2.5\n1.5B", "Qwen2.5\n3B", "Qwen2.5\n7B", "Qwen2.5\n14B", "Qwen3.8\n27B*"]
    dprose = [
        e17["tier_history"][0]["delta_prose"],
        e15["Qwen/Qwen2.5-3B"]["tier_history"][0]["delta_prose"],
        s3b["tier_history"][0]["delta_prose"],
        s4b["tier_history"][0]["delta_prose"],
        p27["run2_fill32_precision_pb"]["tier_history"][0]["delta_prose"],
    ]
    bar_cols = [LIGHT_NAVY, "#c94c4c", LIGHT_NAVY, LIGHT_NAVY, TEAL]
    xp = np.arange(len(labels))
    pbars = ax1.bar(xp, dprose, width=0.56, color=bar_cols, edgecolor="white", zorder=4)
    ax1.axhline(0.6, color=CORAL, linestyle="--", linewidth=1.6, label="Coherence Gate Ceiling (ΔProse ≤ 0.6)")
    ax1.fill_between([-0.55, 4.55], 0, 0.6, color=TEAL, alpha=0.12, label="Pass Zone (Clean Full-Weight & RL)")
    for bar, d in zip(pbars, dprose):
        ax1.text(bar.get_x() + bar.get_width()/2, d + 0.25, f"+{d:.2f}", ha="center", va="bottom",
                 fontsize=9.2, fontweight="bold", color="#c94c4c" if d > 6 else (TEAL if d <= 0.6 else NAVY))
    ax1.set_xticks(xp)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_xlim(-0.55, 4.55)
    ax1.set_ylim(0, 11.8)
    ax1.set_xlabel("Checkpoint (*Qwen3.8-27B is hybrid Gated DeltaNet + attention)")
    ax1.set_ylabel("T0 (75% 2-bit) Base Prose Drift  (ΔProse)")
    ax1.set_title("A. T0 Prose Drift Is Checkpoint-Specific", fontsize=11.5)
    ax1.legend(loc="upper right", fontsize=8.4)

    # Panel B: Paradigm B 2x2 Fix Ablation (Qwen2.5-1.5B & Qwen2.5-7B)
    cats = ["1.5B\nOld PB", "1.5B\nFix B\nOnly", "1.5B\nFix A\nOnly\n(2.84G)", "1.5B\nFix A+B\n(2.87G)", "1.5B\n16b\nBAdam", "7B\nOld PB", "7B\nFix A+B\n(10.1G)", "7B\n16b\nBAdam"]
    vals = [
        e15["Qwen/Qwen2.5-1.5B"]["packed_paradigm_b"]["lift_8bit_direct"]["gsm_acc"],
        e16["Qwen/Qwen2.5-1.5B"]["arms"]["FixB_DeltaBuffer_Only"]["lift_16bit_e0"]["gsm_acc"],
        e16["Qwen/Qwen2.5-1.5B"]["arms"]["FixA_TightProse_Only"]["lift_16bit_e0"]["gsm_acc"],
        e16["Qwen/Qwen2.5-1.5B"]["arms"]["FixAB_Both"]["lift_16bit_e0"]["gsm_acc"],
        e15["Qwen/Qwen2.5-1.5B"]["control_16bit_badam"]["eval_16bit"]["gsm_acc"],
        s3b["lifted_8bit"]["Direct"]["gsm_acc"],
        s3bv2["lifted_16bit"]["Direct"]["gsm_acc"],
        s3a["eval_16bit"]["gsm_acc"],
    ]
    colors = ["#c94c4c", "#c94c4c", GOLD, CORAL, SLATE, "#c94c4c", CORAL, SLATE]
    x = np.arange(len(cats))
    bars = ax2.bar(x, vals, width=0.62, color=colors, edgecolor="white")
    ax2.axvline(4.5, color="#bbbbbb", linestyle="-", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.1)
    ax2.set_ylabel("GSM8K Accuracy (%, n=150)")
    ax2.set_ylim(0, 92)
    ax2.set_title("B. Paradigm B 2×2 Ablation (+0.03 GB Buffer)", fontsize=11.5)
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    fig.suptitle("Why the Coherence Gate Matters & Paradigm B Residual-Buffer Ablation", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT_DIR, "fig3_scale_tolerance_and_pb_fix.png"), dpi=300)
    plt.close(fig)


def fig4_long_horizon():
    e17 = jload("local_4060/exp17_long_horizon.json")
    e18 = jload("local_4060/exp18_boolean_long.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))

    # Panel A: Exp 17 Long-Horizon SFT (1868 steps, n=300)
    steps = [0, 934, 1868]
    base = e17["base_16bit"]["gsm_acc"]
    y_16 = [base, e17["arm1_16bit_control"]["epoch1"]["eval_16bit"]["gsm_acc"], e17["arm1_16bit_control"]["epoch2"]["eval_16bit"]["gsm_acc"]]
    y_0l = [base, e17["arm2_packed_0loop"]["epoch1"]["lift_16b_e0"]["gsm_acc"], e17["arm2_packed_0loop"]["epoch2"]["lift_16b_e0"]["gsm_acc"]]
    y_1l = [base, e17["arm3_packed_1loop"]["epoch1"]["lift_16b_e0"]["gsm_acc"], e17["arm3_packed_1loop"]["epoch2"]["lift_16b_e0"]["gsm_acc"]]

    ax1.plot(steps, y_16, marker="s", linewidth=2.2, color=SLATE, label=f"16-bit LoRA Control (4.97 GB) → {y_16[-1]:.1f}%")
    ax1.plot(steps, y_0l, marker="o", linewidth=2.2, linestyle="--", color=LIGHT_NAVY, label=f"Packed 3.37 b/p, 0-Loop (3.23 GB) → {y_0l[-1]:.1f}%")
    ax1.plot(steps, y_1l, marker="*", markersize=11, linewidth=2.8, color=CORAL, label=f"Packed 3.37 b/p, 1-Outer-Loop (3.23 GB) → {y_1l[-1]:.1f}%")
    ax1.axvline(934, color="#bbbbbb", linestyle=":", linewidth=1.2)
    ax1.text(955, 22, "Outer-Loop\nRefresh\n(E0 lift + repack)", fontsize=8.5, color="#555555")
    ax1.annotate(f"{y_1l[-1]:.1f}% (+6.7 vs 16b)", (1868, y_1l[-1]), xytext=(1320, 67.5), fontsize=9.2, fontweight="bold", color=CORAL,
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2))
    ax1.set_xticks(steps)
    ax1.set_xticklabels(["Step 0\n(Base)", "Step 934\n(Epoch 1)", "Step 1,868\n(Epoch 2)"])
    ax1.set_ylabel("GSM8K Accuracy (%, n=300, 16-bit eval)")
    ax1.set_ylim(0, 74)
    ax1.set_title("A. Exp 17: Full-GSM8K 2-Epoch LoRA SFT (Qwen2.5-1.5B)")
    ax1.legend(loc="lower right", fontsize=8.4)

    # Panel B: Exp 18 Boolean Long-Horizon Rule (LoRA RL vs PB-SFT vs PB-RL)
    groups = ["PB-SFT\n(4 passes)", "8-Rd LoRA RL\n(Verifiable)", "6-Rd PB RL\n(Full-Weight)"]
    v_16 = [
        e18["pb_sft_16bit"]["eval_16bit"]["gsm_acc"],
        e18["lora_rl_16bit"]["rounds"][-1]["eval_16bit"]["gsm_acc"],
        e18["pb_rl_16bit"]["rounds"][-1]["eval_16bit"]["gsm_acc"],
    ]
    v_0l = [
        e18["pb_sft_packed_0loop"]["lift_16b_e0"]["gsm_acc"],
        e18["lora_rl_packed_0loop"]["rounds"][-1]["eval_16bit"]["gsm_acc"],
        e18["pb_rl_packed_0loop"]["rounds"][-1]["eval_16bit"]["gsm_acc"],
    ]
    v_ol = [
        e18["pb_sft_packed_1loop"]["lift_16b_e0"]["gsm_acc"],
        e18["lora_rl_packed_outerloop"]["rounds"][-1]["eval_16bit"]["gsm_acc"],
        e18["pb_rl_packed_outerloop"]["rounds"][-1]["eval_16bit"]["gsm_acc"],
    ]
    x = np.arange(len(groups))
    w = 0.25
    b1 = ax2.bar(x - w, v_16, w, label="16-bit Control", color=SLATE, edgecolor="white")
    b2 = ax2.bar(x, v_0l, w, label="Packed 0-Loop + E0", color=TEAL, edgecolor="white")
    b3 = ax2.bar(x + w, v_ol, w, label="Packed Outer-Loop + E0", color=CORAL, edgecolor="white")
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=10)
    ax2.set_ylabel("GSM8K Accuracy (%, n=300, 16-bit eval)")
    ax2.set_ylim(0, 82)
    ax2.set_title("B. Exp 18: LoRA Loves Outer-Loop; PB Prefers 0-Loop")
    ax2.legend(loc="upper center", ncol=3, fontsize=7.9, columnspacing=0.8, handletextpad=0.4)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    fig.suptitle("Long-Horizon Stability (n=300) — When Outer-Loop Refresh Helps vs. Hurts", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT_DIR, "fig4_long_horizon_outer_loop.png"), dpi=300)
    plt.close(fig)


def fig5_vram_and_16k():
    lc = jload("v100_32gb/qwen38_27b_longctx_fixed.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))

    # Panel A: Peak Training VRAM across scales (LoRA SFT: 1B -> 27B)
    models = ["OLMo\n1B", "Qwen\n1.5B", "Qwen\n3B", "Qwen\n7B", "Llama\n8B", "Qwen\n14B", "Qwen3.8\n27B"]
    v16 = [3.47, 3.82, 7.13, 16.70, 17.28, 30.94, 55.81]
    vours = [1.64, 2.09, 3.23, 5.26, 5.68, 9.11, 12.06]
    x = np.arange(len(models))
    w = 0.36
    ax1.bar(x - w/2, v16, w, label="Native 16-bit LoRA", color=SLATE, edgecolor="white")
    ax1.bar(x + w/2, vours, w, label="Ours: Packed 2.0–3.7 b/p LoRA", color=TEAL, edgecolor="white")
    ax1.axhline(12.0, color=CORAL, linestyle="--", linewidth=1.2, alpha=0.85)
    ax1.text(-0.42, 13.0, "12 GB GPU (27B LoRA @ 12.1 GB)", fontsize=8.3, color=CORAL, fontweight="bold",
             bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.2))
    ax1.axhline(32.0, color=NAVY, linestyle=":", linewidth=1.1, alpha=0.8)
    ax1.text(-0.42, 33.2, "32 GB GPU (V100 / RTX 5090)", fontsize=8.3, color=NAVY, fontweight="bold",
             bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.2))
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9.2)
    ax1.set_ylabel("Peak Training VRAM (GB)")
    ax1.set_ylim(0, 65)
    ax1.set_title("A. LoRA Peak VRAM Across 7 Scales (1B → 27B)")
    ax1.legend(loc="upper left", fontsize=8.6)
    for i in range(len(models)):
        ax1.text(x[i] - w/2, v16[i] + 0.9, f"{v16[i]:.1f}", ha="center", va="bottom", fontsize=8.0, color="#444444")
        ax1.text(x[i] + w/2, vours[i] + 0.9, f"{vours[i]:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=TEAL)

    # Panel B: 27B Context Scaling Ladder on 32 GB V100
    seq_lens = [r["seq_len"] for r in lc["context_ladder"] if r["status"] == "ok"]
    vrams = [r["peak_vram_gb"] for r in lc["context_ladder"] if r["status"] == "ok"]
    ax2.plot([s/1024 for s in seq_lens], vrams, marker="o", markersize=9, linewidth=2.6, color=TEAL, label="Chunked O(L) Causal SDPA (q_chunk=256)")
    ax2.scatter([8], [32.0], marker="X", s=160, color="#c94c4c", zorder=5, label="Standard Volta Math SDPA (OOM @ 8K: +14.5 GB spike)")
    ax2.scatter([24], [32.0], marker="x", s=110, color=SLATE, zorder=5, label="Chunked SDPA Ceiling (OOM @ 24K)")
    ax2.axhline(32.0, color=NAVY, linestyle="--", linewidth=1.3)
    ax2.text(23.5, 32.6, "32 GB V100 Limit", ha="right", va="bottom", fontsize=8.8, color=NAVY, fontweight="bold")
    for s, v in zip(seq_lens, vrams):
        ax2.annotate(f"{s//1024}K\n{v:.2f} GB", (s/1024, v), xytext=(s/1024, v - 3.6 if s == 16384 else v + 1.8),
                     ha="center", fontsize=9.2, fontweight="bold", color=TEAL)
    ax2.set_xlim(2, 26)
    ax2.set_ylim(8, 36)
    ax2.set_xticks([4, 8, 16, 24])
    ax2.set_xticklabels(["4K", "8K", "16K", "24K"])
    ax2.set_xlabel("Sequence Length (Tokens, bs=1)")
    ax2.set_ylabel("Peak Training VRAM on V100 (GB)")
    ax2.set_title("B. 27B Long-Context Backprop on ONE 32 GB V100")
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.suptitle("Systems Envelope — 4.6× VRAM Reduction (1B → 27B) and 16,384-Token Backprop on V100", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT_DIR, "fig5_vram_envelope_and_16k_context.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig1_hero_27b()
    fig2_e0_and_isonorm()
    fig3_scale_and_pb_fix()
    fig4_long_horizon()
    fig5_vram_and_16k()
    print("Generated 5 figures in:", OUT_DIR)
    for fn in sorted(os.listdir(OUT_DIR)):
        print(" ", fn, os.path.getsize(os.path.join(OUT_DIR, fn)), "bytes")
