# InVRAM — Train Low, Lift Clean (`BitLift`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24983170.svg)](https://doi.org/10.5281/zenodo.24983170)

**Single-GPU SFT, Full-Weight Training, and Verifiable RL on Sub-4-Bit Surrogates.**

*By **Christopher J. H. Christensen** (InVRAM Labs™ · https://invram.ai · `enterprise@invram.ai`)*
*Read the full Empirical Systems Technical Report: **[REPORT.md](REPORT.md)** · Zenodo Preprint DOI: **[10.5281/zenodo.24983170](https://doi.org/10.5281/zenodo.24983170)** · arXiv LaTeX: **[paper/invram_bitlift.tex](paper/invram_bitlift.tex)***

---

![InVRAM 27B Showdown](figures/fig1_hero_27b_showdown.png)

## Why InVRAM?

Serving a 4-bit (`~15 GB`) or 8-bit (`~23–29 GB`) 27B model on a single 16 GB–32 GB GPU is routine today, yet standard 16-bit LoRA (`55.8 GB`), 16-bit full-weight BAdam (`61.5 GB`), or 16-bit RL (`55.8–110 GB`) immediately OOMs—and even 4-bit NF4 QLoRA (`~17–19 GB`) exceeds 12–16 GB cards and does not cover full-weight rotating updates.

**InVRAM** streams a model shard-by-shard (`<6 GB` CPU RAM) into real `uint8` sensitivity-ranked `2.0–4.7` nominal payload `b/p` weights gated by a fast prose-loss **Coherence Gate** ($\Delta_{\text{prose}} \le 0.6$), trains LoRA SFT, full-weight rotating Paradigm B, or Reverse-Asymmetric Verifiable RL with **zero offline pretraining and zero calibration data**, and transfers the learned deltas directly onto **untouched 4-bit, 8-bit, or 16-bit serving weights** (with optional directional **BitLift $E_0$-decontamination**).

### Headline V100 & RTX 4060 Systems Results

Every number below is backed by raw JSON logs in [`results/`](results/). Note our exact bit accounting: `2.03 b/p` is **nominal payload bits per quantized linear weight** (`~2.53 b/p` with `group_size=64` FP16 scale+lo metadata; **`9.13 GB` resident GPU memory** = `~2.72 b/p` end-to-end across all `26.9B` parameters including embeddings/norms).

| Regime (`Qwen3.8-27B`, `26.9B`, GSM8K `n=64`) | Native 16-bit Control (102 GB Blackwell) | **InVRAM Single-GPU Result** | Peak Memory Notes |
|---|---|---|---|
| **LoRA SFT** *(60 steps, raw 160-tok format)* | `55.81 GB` → `58/64` (`90.6%` 8b) / `57/64` (`89.1%` 16b) | **`12.06 GB` (V100, `15.5 min`) → `57/64` (`89.1%` 8b) / `58/64` (`90.6%` 4b)** | `4.6×` less than 16b LoRA (`~1.4–1.6×` est. vs. 4b QLoRA) |
| **Full-Weight** *(1 pass × 3 spl)* | `61.52 GB` → `57/64` (`89.1%`, loss `0.484`) | **`25.06 GB` (V100, `4.67` nom. `b/p`) → `55/64` (`85.9%`, loss `0.463`)** | `2.5×` less than 16b BAdam; all 64/64 layers |
| **2-Rd Verifiable RL** *(ref-free)* | `55.81 GB` → `38/64` (`59.4%`, loss `0.798`) | **`13.68 GB` backward / `29.21 GB` 8b rollout+eval → `49/64` (`76.6%`, loss `0.681`)** | Fits on one 32 GB GPU (`~24 GB` w/ 4b rollouts) |
| **Long-Context Backprop** | Standard Volta SDPA OOM @ `8K` | **`4K` (`14.05 GB`) → `8K` (`18.60 GB`) → `16,384` tok (`26.09 GB`) on V100** | Exact $O(L)$ chunked causal SDPA |

### Additional Verified Highlights (`1B → 14B`, Math + Python Coding)
- **Paradigm B Residual Buffer (`Exp 16`, RTX 4060, `Qwen2.5-1.5B`, `n=150`):** Holding the packing tier fixed inside the Coherence Gate, adding a lightweight `~30 MB` low-rank GPU residual forward proxy lifts Paradigm B from **`58.7% → 66.0%`** (`62.7%` Direct / `66.0%` `E0_only`) for just **`+0.03 GB` peak VRAM** (`2.84 → 2.87 GB`).
- **Why Per-Checkpoint Coherence Gating Matters:** Under identical `T0` (`75% 2-bit`) packing, `Qwen2.5-3B` spikes to **`+10.25`** prose drift (worse than `1.5B`'s `+4.50`), showing compression tolerance is non-monotonic and must be measured per checkpoint rather than guessed from size.
- **Direct Transfer vs. Optional `E0_only` Safeguard:** Once inside the Coherence Gate, **direct transfer already carries most of the accuracy** (`Qwen2.5-14B` PB: `84.2%` Direct vs. `84.2%` `E0_only`, val loss `0.4908` vs. `0.4907`, while blind scalar shrinkage drops to `68.3%` at `λ=0.85` and `36.7%` at `λ=0.70`). Optional directional `E0_only` is zero-cost and non-destructive, adding `+3.3` pts on buffered 1.5B PB (`62.7% → 66.0%`) and `+1` question on 27B PB (`54/64 → 55/64`).
- **Real Unit-Test Python Coding (`Qwen2.5-7B`, MBPP `n=100`):** Packed `2.18` nom. `b/p` (`5.26 GB` vs. `16.70 GB`) reaches `64.0%` pass@1 (vs. `58.0%` 16b LoRA) and `62.0%` in 2-Rd Coding RL (vs. `60.0%` 16b).
- **Long-Horizon Outer-Loop Rule (`Exp 17 & 18`, `1,868` steps, `n=300`):** On 1.5B LoRA (SFT & 8-Rd RL), Outer-Loop Refresh improves over 0-Loop (`55.0% → 63.0%` SFT; `52.0% → 63.3%` RL); on full-weight Paradigm B, `0-Loop` wins (`58.7%` vs. `57.0%`) because re-packing resets the continuous GPU forward proxy.

---

## Quickstart

```bash
pip install -e .
```

### 1. Pack & Optional BitLift $E_0$-Decontamination in 5 Lines of PyTorch

```python
import torch
from invram import bitlift_e0_decontaminate, pack_weight_tensor, unpack_weight_tensor

# Untouched sharp weight (e.g., 16-bit or 8-bit) and low-bit surrogate
w_target = layer.weight.detach().float()
q, sc, lo, shape, pad = pack_weight_tensor(w_target, bits=2, group_size=64)
w_low = unpack_weight_tensor(q, sc, lo, shape, pad, bits=2, out_dtype=torch.float32)

# Direct transfer (w_target + delta) already works well inside the Coherence Gate;
# optional directional E0-decontamination removes only positive alignment with E0:
delta_clean = bitlift_e0_decontaminate(delta, w_target - w_low, beta=1.0)
w_lifted = w_target + delta_clean
```

### 2. Step-by-Step Guide & Standalone Scripts (1B → 27B + Your Own Data)

See **[GUIDE.md](GUIDE.md)** for step-by-step instructions on custom JSONL datasets, custom Python RL verifiers, and GPU VRAM sizing (`8 GB → 32 GB`).

```bash
# 10-second verification demo (2D BitLift math + real uint8 packing)
python scripts/demo_bitlift.py

# Reproduce SFT + 16-bit Control + Direct vs E0 vs Scalar Shrinkage on your GPU
python scripts/reproduce_bitlift_sft.py --model Qwen/Qwen2.5-1.5B --tier T3 --compare-16bit --compare-shrinkage

# Train Qwen3.8-27B inside ~12 GB VRAM (<6 GB CPU RAM) & lift onto untouched 4-bit
python scripts/reproduce_bitlift_sft.py --model Qwen/Qwen3.8-27B --sharded --tier T0 --eval-bits 4 --steps 60

# Run Reverse-Asymmetric Verifiable RL on your own JSONL prompts + custom Python verifier
python scripts/run_bitlift_rl.py --model Qwen/Qwen2.5-7B --train-tier T2 --jsonl my_rl.jsonl --rounds 3 --outer-loop

# Reproduce all 5 figures directly from our 34 verified JSON logs in results/
python scripts/generate_figures.py
```

---

## What's Open (`v0.1` AGPL-3.0) vs. InVRAM Pro (Wave 2)

- **Open in this `AGPL-3.0` Repository:** Core `BitLift` optional $E_0$-decontamination & Coherence Gate ladder, real `uint8` `2b/4b/8b` `PackedLowBitLinear`, **27B-capable shard-by-shard packer**, standalone **SFT + comparison** and **Reverse-Asymmetric Verifiable RL** scripts (with custom JSONL & verifier hooks), step-by-step **[GUIDE.md](GUIDE.md)**, and **all 34 verified raw JSON benchmark logs**.
- **InVRAM Pro / Commercial Engine (InVRAM Labs™):** Fused Triton/CUDA `2b/4b/8b` unpack-GEMM kernels (`2×–4×` speedup), exact $O(L)$ chunked causal SDPA (`16K+` long-context backprop), full-weight rotating Paradigm B + continuous residual buffer engine, and turnkey **nightly on-prem self-improving RL for vLLM/Ollama fleets**. Contact **`enterprise@invram.ai` · [https://invram.ai](https://invram.ai)** for commercial licensing or early access.

---

## Honest Limitations (v0.1 Reference Release)

1. **Sample Size & Direct 4-Bit QLoRA Control:** 27B runs use `n=64` (binomial 95% CI `~±7` pts) single-seed greedy eval under 160-token raw prompts (primarily testing constrained format adaptation). Full 1,319-question multi-seed `4-bit QLoRA` vs. `InVRAM Direct` vs. `InVRAM E0_only` head-to-head benchmarking is queued for v1.1.
2. **Always Respect the Coherence Gate ($\Delta_{\text{prose}} \le 0.6$):** Violating it on `Qwen2.5-14B` (`2.47` nom. `b/p`, $\Delta_{\text{prose}} = +1.08$) stalled RL at `26.7%` vs. 16-bit's `84.2%`.
3. **Eager-PyTorch Unpacking Speed:** This v0.1 release unpacks `uint8` tensors in pure PyTorch for transparency (`~1.8×–2.5×` slower per step than native BF16). Fused Triton/CUDA unpack-GEMM kernels are our Wave 2 priority.
4. **Reference-Free RL Control & End-to-End RL Peak:** Our 27B RL result (`49/64` vs. `38/64`) is against matched-budget, reference-free 16-bit RL (`55.8 GB`), and the full 8-bit rollout+eval RL workflow used `29.21 GB` resident (with `13.68 GB` during backward).
5. **Fused 3D MoE Expert Tensors:** Native 3D MoE packing (`OLMoE`, Mixtral-style fused experts) is planned for Phase 2.

---

## Roadmap

- [x] **v0.1 (Now):** Clean pure-PyTorch reference implementation of InVRAM + BitLift, Coherence Gate ladder, 27B shard-by-shard packer, standalone SFT & Reverse-Asymmetric RL scripts, and full 34-JSON benchmark audit trail.
- [ ] **v0.2 (Wave 2):** Fused Triton/CUDA `2b/4b/8b` unpack-GEMM kernels (`2×–4×` speedup) + multi-seed full-GSM8K `4-bit QLoRA` vs. `InVRAM Direct` vs. `E0_only` benchmark suite.
- [ ] **v0.3:** Native vLLM / HuggingFace integration for nightly on-prem verifiable RL inside your serving GPU.
- [ ] **v0.4:** Fused 3D MoE router-guided hot-expert bit allocation & 70B+ streaming.

---

## License & Commercial Licensing

**InVRAM** is released under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — free for personal use, academic research, and AGPL-compatible open-source projects. See [`LICENSE`](LICENSE) for full terms.

**Commercial / Proprietary Licensing:** If you want to embed InVRAM / BitLift into a closed-source product, hosted service, or enterprise workflow without AGPL obligations—or want early access to our upcoming fused Triton/CUDA kernels and on-prem nightly RL engine—please contact:

- **Christopher J. H. Christensen** (InVRAM Labs™) — **`enterprise@invram.ai` · [https://invram.ai](https://invram.ai)**

## Citation

```bibtex
@misc{christensen2026invram,
  title     = {InVRAM: Single-GPU SFT, Full-Weight Training, and Verifiable RL on Sub-4-Bit Surrogates with BitLift},
  author    = {Christopher J. H. Christensen},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24983170},
  url       = {https://doi.org/10.5281/zenodo.24983170}
}
```
