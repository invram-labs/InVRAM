# InVRAM — Train Ultra-Low, Lift Clean (`BitLift`)

**Single-GPU SFT, Full-Weight Training, and Verifiable RL Inside the Inference VRAM Footprint.**

*By **Christopher J. H. Christensen** (CJ Workspace · `chris@cjworkspace.com`)*
*Read the full Empirical Systems Technical Report: **[REPORT.md](REPORT.md)** · arXiv LaTeX: **[paper/invram_bitlift.tex](paper/invram_bitlift.tex)***

---

![InVRAM + BitLift 27B Showdown](figures/fig1_hero_27b_showdown.png)

## Why InVRAM?

If you serve a **4-bit (`~15 GB`) or 8-bit (`~23 GB`) 27B model** on a single 16 GB–32 GB GPU, standard 16-bit LoRA (`55.8 GB`), 16-bit full-weight BAdam (`61.5 GB`), or 16-bit RL (`55.8–110 GB`) immediately OOMs.

**InVRAM** packs the model on-the-fly into real `uint8` sensitivity-ranked `2.0–4.7 b/p` weights (with zero calibration data), trains strictly inside your inference VRAM budget, and uses **BitLift ($E_0$-decontamination)** to lift the learned update cleanly back onto **untouched 4-bit, 8-bit, or 16-bit weights**—with **zero offline pretraining**.

### Core 1-Line Mechanism: BitLift $E_0$-Decontamination

Quantizing sharp target weights $W_{\text{target}}$ down to $W_{\text{low}}$ introduces a known step-0 residual $E_0 = W_{\text{target}} - W_{\text{low}}$. Training on $W_{\text{low}}$ mixes real task adaptation with error-repair components aligned with $+E_0$. Before lifting onto $W_{\text{target}}$, **BitLift** strips *only* the positive row-wise projection onto $E_0$:

$$\Delta_r \leftarrow \Delta_r - \beta\,\max\!\left(0,\;\frac{\langle \Delta_r, E_{0,r} \rangle}{\|E_{0,r}\|_2^2 + \varepsilon}\right) E_{0,r}$$

- Orthogonal task updates ($\langle \Delta_r, E_{0,r} \rangle = 0$) pass through **100% untouched** (unlike scalar shrinkage $\lambda\Delta$, which drops 14B accuracy from `84.2%` to `36.7%`).
- Negative projections ($\langle \Delta_r, E_{0,r} \rangle < 0$) are clamped to zero so task updates moving against $E_0$ are never attenuated.

---

## Verified Headline Results (`Qwen3.8-27B`, 26.9B Params, GSM8K `n=64`)

Every number in this repository is backed by raw JSON logs in [`results/`](results/).

| Regime | Native 16-bit Control (102 GB Blackwell) | **InVRAM + BitLift (Single GPU)** | VRAM Savings |
|---|---|---|---:|
| **LoRA SFT** *(60 steps)* | `55.81 GB` → `89.1%` (16b) / `90.6%` (8b) | **`12.06 GB` (V100, `2.03 b/p`) → `90.6%` (4b E0) / `89.1%` (8b E0)** | **`4.6×` less** |
| **Full-Weight** *(1 pass × 3 spl)* | `61.52 GB` → `89.1%` (`loss 0.483`) | **`25.06 GB` (V100, `4.67 b/p`) → `85.9%` (`loss 0.463`)** | **`2.5×` less** |
| **2-Rd Verifiable RL** *(ref-free)* | `55.81 GB` → `59.4%` (`loss 0.796`) | **`13.68 GB` (`2.03 b/p`) → `76.6%` (`+17.2` pts!, `loss 0.681`, prose `2.424`)** | **`4.1×` less** |
| **Long-Context Backprop** | Standard Volta SDPA OOM @ `8K` | **`4K` (`14.05 GB`) → `8K` (`18.60 GB`) → `16,384` tok (`26.09 GB`) on V100!** | **$O(L)$ SDPA** |

### Additional Verified Highlights Across 7 Scales (`1B → 27.3B`, Math + Python Coding)
- **Mechanism Proof (`Bonus 1`, `Qwen2.5-14B`):** `BitLift E0_only` keeps **`84.2%`** lifted to 16-bit (`15.53 GB` vs. 16-bit BAdam's `77.5%` at `35.22 GB`), while blind scalar shrinkage drops to `68.3%` (`λ=0.85`) and `36.7%` (`λ=0.70`).
- **Iso-Update-Norm RL (`Bonus 3`, `Llama-3.1-8B`):** 16-bit RL degrades prose at *every* LR (`2e-4`, `1e-4`, `5e-5`, even at $\|\Delta W\|_F = 2.25$), while BitLift `2.72 b/p` RL (`5.33 GB`) takes the *largest* update (`9.63`) and *improves* prose (`3.239` vs. base `3.262`).
- **Real Unit-Test Python Coding (`Qwen2.5-7B`, MBPP `n=100`):** BitLift `2.18 b/p` (`5.26 GB` vs. `16.70 GB`) beats 16-bit LoRA (`64.0%` vs. `58.0%`) and 16-bit Coding RL (`62.0%` vs. `60.0%`).
- **Long-Horizon Outer-Loop Rule (`Exp 17 & 18`, `1,868` steps, `n=300`):** On LoRA (SFT & 8-Rd RL), Outer-Loop Refresh beats 16-bit by `+3.6` to `+6.7` pts (`63.0%` / `63.3%`) and beats 0-Loop by `+8.0` to `+11.3` pts; on full-weight Paradigm B, `0-Loop` wins because the continuous GPU `DeltaBuf` preserves full-rank state.

---

## Quickstart

```bash
pip install -e .
```

### 1. Use BitLift $E_0$-Decontamination in 5 Lines of PyTorch

```python
import torch
from invram import bitlift_e0_decontaminate, pack_weight_tensor, unpack_weight_tensor

# Untouched sharp weight (e.g., 16-bit or 8-bit) and low-bit surrogate
w_target = layer.weight.detach().float()
q, sc, lo, shape, pad = pack_weight_tensor(w_target, bits=2, group_size=64)
w_low = unpack_weight_tensor(q, sc, lo, shape, pad, bits=2, out_dtype=torch.float32)

# Clean a trained delta (LoRA B@A*scale or full-weight ΔW) before merging onto w_target
delta_clean = bitlift_e0_decontaminate(delta, w_target - w_low, beta=1.0)
w_lifted = w_target + delta_clean
```

### 2. Step-by-Step Guide & Standalone Scripts (1B → 27B + Your Own Data!)

See **[GUIDE.md](GUIDE.md)** for full step-by-step instructions on custom JSONL datasets, custom Python RL verifiers, and GPU VRAM sizing (`8 GB → 32 GB`).

```bash
# 10-second verification demo (exact 2D BitLift math + real uint8 6.4x packing)
python scripts/demo_bitlift.py

# Reproduce BitLift SFT + 16-bit Control + E0 vs Scalar Shrinkage on your GPU
python scripts/reproduce_bitlift_sft.py --model Qwen/Qwen2.5-1.5B --tier T3 --compare-16bit --compare-shrinkage

# Train Qwen3.8-27B inside ~12 GB VRAM (<6 GB CPU RAM) & BitLift onto untouched 4-bit
python scripts/reproduce_bitlift_sft.py --model Qwen/Qwen3.8-27B --sharded --tier T0 --eval-bits 4 --steps 60

# Run Reverse-Asymmetric Verifiable RL on your own JSONL prompts + custom Python verifier
python scripts/run_bitlift_rl.py --model Qwen/Qwen2.5-7B --train-tier T2 --jsonl my_rl.jsonl --rounds 3 --outer-loop

# Reproduce all 5 figures directly from our 34 verified JSON logs in results/
python scripts/generate_figures.py
```

---

## What's Open (`v0.1` AGPL-3.0) vs. InVRAM Pro (Wave 2)

- **Open in this `AGPL-3.0` Repository:** Core `BitLift` $E_0$-decontamination & Coherence Gate ladder, real `uint8` `2b/4b/8b` `PackedLowBitLinear`, **27B-capable shard-by-shard packer**, standalone **SFT + comparison** and **Reverse-Asymmetric Verifiable RL** scripts (with custom JSONL & verifier hooks), step-by-step **[GUIDE.md](GUIDE.md)**, and **all 34 verified raw JSON benchmark logs**.
- **InVRAM Pro / Commercial Engine (CJ Workspace):** Fused Triton/CUDA `2b/4b/8b` unpack-GEMM kernels (`3×–5×` speedup), exact $O(L)$ chunked causal SDPA (`16K+` long-context backprop), full-weight rotating Paradigm B + continuous residual buffer engine, and turnkey **nightly on-prem self-improving RL for vLLM/Ollama fleets**. Contact **`chris@cjworkspace.com`** for commercial licensing or early access.

---

## Honest Limitations (v0.1 Reference Release)

1. **Always respect the Coherence Gate ($\Delta_{\text{prose}} \le 0.6$):** Violating it on `Qwen2.5-14B` (`2.47 b/p`, $\Delta_{\text{prose}} = +1.08$) stalled RL at `26.7%` vs. 16-bit's `84.2%`.
2. **Eager-PyTorch Unpacking Speed:** This v0.1 release unpacks `uint8` tensors in pure PyTorch for 100% transparency (`~1.8×–2.5×` slower per step than native BF16). **Fused Triton/CUDA unpack-GEMM kernels** are our Wave 2 priority (`2×–4×` speedup).
3. **Reference-Free RL Control:** Our `+17.2` pt 27B RL win is against matched-budget, reference-free 16-bit RL (`55.8 GB`), not an explicit-KL `~110 GB` two-model setup.
4. **Fused 3D MoE Expert Tensors:** Native 3D MoE packing (`OLMoE`, Mixtral-style fused experts) is planned for Phase 2.

---

## Roadmap

- [x] **v0.1 (Now):** Clean pure-PyTorch reference implementation of InVRAM + BitLift, Coherence Gate, SVD-buffered Paradigm B, Reverse-Asymmetric RL, Shard-by-Shard Packer, and Exact $O(L)$ Chunked SDPA + full 35-JSON audit trail.
- [ ] **v0.2 (Wave 2):** Fused Triton/CUDA `2b/4b/8b` unpack-GEMM kernels (`2×–4×` speedup, lower scratch VRAM).
- [ ] **v0.3:** Native vLLM / HuggingFace integration for **nightly on-prem self-improving RL inside your serving GPU**.
- [ ] **v0.4:** Fused 3D MoE router-guided hot-expert bit allocation & 70B+ streaming.

---

## License & Commercial Licensing

**InVRAM** is released under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — free for personal use, academic research, and AGPL-compatible open-source projects. See [`LICENSE`](LICENSE) for full terms.

**Commercial / Proprietary Licensing:** If you want to embed InVRAM / BitLift into a closed-source product, hosted service, or enterprise workflow without AGPL obligations—or want early access to our upcoming fused Triton/CUDA kernels and on-prem nightly RL engine—please contact:

- **Christopher J. H. Christensen** (CJ Workspace) — **`chris@cjworkspace.com`**

## Citation

```bibtex
@misc{christensen2026invram,
  title  = {InVRAM: Single-GPU SFT, Full-Weight Training, and Verifiable RL Inside the Inference VRAM Footprint via BitLift},
  author = {Christopher J. H. Christensen},
  year   = {2026},
  note   = {CJ Workspace Technical Report, v1.0}
}
```
