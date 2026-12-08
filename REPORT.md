# InVRAM: Single-GPU SFT, Full-Weight Training, and Verifiable RL on Sub-4-Bit Surrogates with BitLift

**Christopher J. H. Christensen**
CJ Workspace · `chris@cjworkspace.com`
*Empirical Systems Technical Report — v1.0 (Reference PyTorch Release, GNU AGPL-3.0 Dual-Licensed)*

---

## Abstract

Fine-tuning and reinforcement learning (RL) on modern large language models typically demand far more GPU memory than serving the same model at 4-bit or 8-bit inference precision. As a result, practitioners who serve a 14B–27B model on a single 16 GB–32 GB GPU cannot easily adapt or run verifiable RL on that model locally.

We present **InVRAM** and **BitLift** (*"Train Low, Lift Clean"*): an empirical single-GPU systems pipeline that packs a pretrained checkpoint on the fly into sensitivity-ranked `2.0–4.7` nominal payload bits-per-parameter (`uint8` `2b/4b/8b`, gated by a fast prose-loss **Coherence Gate**), trains **LoRA SFT**, **rotating full-weight Paradigm B**, or **Reverse-Asymmetric Verifiable RL** with zero offline pretraining and zero calibration datasets, and transfers the learned updates directly onto **untouched 4-bit, 8-bit, or 16-bit serving weights**.

Across **7 checkpoints (`1B → 27B`)**, **3 model families (`OLMo-2`, `Qwen2.5 / Qwen3.8`, `Llama-3.1`)**, **3 GPU tiers (`RTX 4060 8 GB`, `Tesla V100 32 GB`, `RTX PRO 6000 Blackwell 102 GB`)**, and **2 verifiable domains (GSM8K math and MBPP Python unit-test coding)** with matched 16-bit controls:

- **27B LoRA SFT on a 2017 32 GB V100 in `12.06 GB` (`15.5 min`):** On `Qwen3.8-27B` (`26.9B` params), InVRAM packs linear layers to `2.03` nominal payload `b/p` (`~2.53 b/p` with `group_size=64` FP16 metadata; `9.13 GB` resident VRAM = `~2.72 b/p` end-to-end across all `26.9B` params), trains 60 LoRA steps at **`12.06 GB` peak VRAM** (`4.6×` less than 16-bit LoRA's `55.81 GB`), and reaches **`57/64` (`89.1%`)** on matched 8-bit eval and **`58/64` (`90.6%`)** on untouched 4-bit—within 1 question of native 16-bit LoRA (`58/64`, `90.6%` 8b / `57/64`, `89.1%` 16b; lower val loss `0.472` vs. `0.486`).
- **Low-Cost Residual Buffer for Full-Weight Rotating Training (`Exp 16`, RTX 4060):** Holding the packing tier fixed inside the Coherence Gate ($\Delta_{\text{prose}} \le 0.6$) on `Qwen2.5-1.5B` (`n=150`), adding a lightweight `~30 MB` low-rank GPU residual forward proxy (`Fix B`) while accumulating full-rank deltas on host/disk raises Paradigm B accuracy from **`58.7% → 66.0%`** (`62.7%` Direct, `66.0%` with optional `E0_only`) for only **`+0.03 GB` peak VRAM** (`2.84 → 2.87 GB`). At 27B on V100, cap-filling `4.67` nominal `b/p` Paradigm B trains all 64/64 layers in **`25.06 GB`** (`55/64`, `85.9%`, val loss `0.463`) vs. `61.52 GB` for 16-bit BAdam (`57/64`, `89.1%`, val loss `0.484`).
- **27B Reverse-Asymmetric Verifiable RL (`13.68 GB` backward / `29.21 GB` 8-bit rollout+eval):** On matched 2-round GSM8K RL (same Blackwell GPU, script, seed, and prompt pool), generating rollouts from untouched 8-bit serving weights (`29.21 GB` resident) and running backward updates on the packed `2.03` nominal `b/p` surrogate (`13.68 GB` peak) reaches **`49/64` (`76.6%`)** vs. **`38/64` (`59.4%`)** for reference-free 16-bit RL (`55.81 GB`), with lower val loss (`0.681` vs. `0.798`) and cleaner prose (`2.424` vs. base `2.445`).
- **Narrow, Honest Role of Optional `E0_only` Decontamination:** Once a surrogate passes the Coherence Gate, **direct weight transfer already performs most of the work** (`Qwen2.5-14B` PB: `84.2%` Direct vs. `84.2%` `E0_only`, val loss `0.4908` vs. `0.4907`; `3B/7B/Llama PB` Direct ties or slightly edges `E0_only`). Optional one-sided row-wise $E_0$-decontamination is a zero-cost, non-destructive directional safeguard—unlike blind scalar shrinkage (`λ=0.85 → 68.3%`, `λ=0.70 → 36.7%`)—that yielded modest gains on noisier buffered/full-weight lifts (`1.5B` buffered PB `62.7% → 66.0%`, `27B` PB `54/64 → 55/64`). Characterizing *when* `E0_only` improves over Direct transfer remains an open empirical question.
- **16,384-Token Backprop on 27B on a Single 32 GB V100:** Combining a `<6 GB`-CPU-RAM shard-by-shard packer with exact $O(L)$ query-chunked causal SDPA (`q_chunk=256`, `<1e-6` error) eliminates Volta SM70's 8K OOM (`14.55 GB` spike) and scales 27B backprop through `4K` (`14.05 GB`) → `8K` (`18.60 GB`) → **`16,384` tokens (`26.09 GB`)**.

We report **all negative results, statistical limits, and failure boundaries explicitly**—including `Qwen2.5-3B` collapsing at `T0` (`+10.25` prose drift, motivating per-checkpoint Coherence Gating), `Qwen2.5-14B` RL stalling at `26.7%` when the gate is violated, single-seed small-$n$ confidence intervals (`±7` pts at `n=64`), raw-prompt format-adaptation scope on 27B, missing 4-bit QLoRA head-to-head controls, and eager-PyTorch unpack overhead—and release the reference library, 27B sharded packer, standalone SFT/RL scripts, and all 34 raw JSON logs under **GNU AGPL-3.0 (dual-licensed for commercial use)**.

![Hero 27B Showdown](figures/fig1_hero_27b_showdown.png)

---

## 1. Motivation: Closing the Serving–Training Memory Gap

A developer, research lab, or on-prem enterprise serving a 4-bit (`~15 GB`) or 8-bit (`~23–29 GB`) 27B model on a single 16 GB–32 GB GPU hits an immediate memory wall when trying to adapt that model locally:

- Standard **16-bit LoRA** on `Qwen3.8-27B` (`26.9B` params) peaks at **`55.81 GB` VRAM**.
- **16-bit block-coordinate full-weight training (BAdam)** peaks at **`61.52 GB` VRAM**.
- **16-bit verifiable RL** peaks at **`55.81 GB`** (reference-free) to **`~110 GB`** (with a frozen reference copy for explicit KL regularization).
- Standard **4-bit NF4 QLoRA** reduces 27B LoRA substantially (typically `~17–19 GB` including activations and optimizer states), which still exceeds 12 GB–16 GB cards and does not cover full-weight rotating updates or sub-4-bit surrogates.

Existing work addresses parts of this pipeline:
- **QLoRA / LQ-LoRA / LowRA** train LoRA adapters on 2–4 bit frozen backbones, typically serving on the quantized backbone.
- **Post-LoRA Restoration (PLR)** (`Kanda & Hatano, 2025`, ICLR SLLM Workshop) demonstrated that 3-bit and 4-bit QLoRA adapters transfer directly onto restored higher-precision base models without retraining.
- **LoRAM / QLoRAM** (`Zhang et al., 2025`, arXiv:2502.13533) trains LoRA on a pruned surrogate and recovers onto the full model, using **13M–105M tokens of offline continual pretraining** for surrogate alignment.
- **BAdam** (`Luo et al., 2024`), **Q-GaLore** (`Zhang et al., 2024`), **LCSB** (`arXiv:2602.13073`), and **PocketRL** (`2026`) reduce optimizer/gradient or layer-wise memory, but either retain 8-bit/16-bit base weights (`35–62 GB` at 14B–27B) or do not address lifting updates from sub-4-bit surrogates onto untouched higher-precision weights across SFT, full-weight training, and RL.

**Why This Matters — The Hyper-Specialized Local Model Path:**
One compelling future trajectory for applied AI is moving away from monolithic cloud models toward **series of hyper-specialized compact models (`1B–27B`)** that outperform much larger general-purpose models on focused domain tasks (private codebases, contract analysis, clinical workflows, local tool use, and domain reasoning). That trajectory stalls if every specialist model still requires shipping sensitive data to a multi-GPU cluster or chasing larger and larger internal VRAM footprints just to fine-tune or run verifiable RL. By fitting LoRA SFT, full-weight training, and verifiable RL inside the serving GPU envelope, **InVRAM** enables teams and individuals to adapt a suite of specialized models **directly on the hardware they already run day to day**.

This project tests a concrete systems question:
> *Can we pack a 1B–27B model on the fly into sub-4-bit `uint8` surrogates with zero calibration data, train LoRA SFT, rotating full-weight updates, or verifiable RL on a single consumer or legacy GPU, and transfer the resulting deltas cleanly onto untouched 4-bit, 8-bit, or 16-bit serving weights?*

---

## 2. Method: InVRAM Architecture & BitLift

InVRAM combines **four composable systems mechanisms**, each designed around concrete memory or optimization bottlenecks encountered across `1B → 27B`.

### 2.1 Sensitivity-Ranked Packing, Exact Bit Accounting, and the Coherence Gate

Rather than forcing every linear layer to 2-bit uniformly, we score each target linear matrix $W_i$ on CPU using a fast zero-data structural sensitivity proxy (weight kurtosis / outlier energy × parameter structure) and allocate `2-bit`, `4-bit`, or `8-bit` asymmetric group-wise quantization (`group_size=64`, packed into real `uint8` tensors with per-group FP16 `scale` and `lo`) along a sensitivity-ordered tier ladder `T0 → T6`:

| Tier | 8-bit / 4-bit / 2-bit Linear Split | Nominal Linear Payload `b/p` | Linear w/ `g=64` Metadata (`+0.50`) | Typical Role |
|---|---|---:|---:|---|
| `T0` | `5% / 20% / 75%` | `2.03 – 2.48` | `2.53 – 2.98` | Sub-4-bit LoRA & 27B RL backward (`9.13 GB` static / `12.06 GB` LoRA peak on 27B) |
| `T2` | `10% / 40% / 50%` | `2.72 – 3.17` | `3.22 – 3.67` | `Llama-3.1-8B` LoRA & RL (`5.68 GB` peak) |
| `T4` | `15% / 70% / 15%` | `3.84 – 4.01` | `4.34 – 4.51` | `Qwen2.5-7B/14B` Coherence-Gated full-weight PB |
| `T5–T6` | `20–40% / 80–60% / 0%` | `4.22 – 4.67` | `4.72 – 5.17` | Zero-2-bit cap-filling PB (`25.06 GB` peak on 27B V100) |

**Exact Bit & Byte Accounting:** Throughout our logs (`results/`), `eff_bp` reports **nominal payload bits per quantized linear weight** ($\sum_i b_i n_i / \sum_i n_i$). Adding two FP16 values (`scale`, `lo`) per 64-weight group adds strictly **`+0.50 b/p`** across packed linear layers (`~2.53 b/p` on `Qwen3.8-27B` `T0`). Including all unquantized parameters kept in FP16 (`embed_tokens`, `lm_head`, norms, and non-linear weights), the measured static GPU footprint of `Qwen3.8-27B` `T0` in `qwen38_27b_showcase.json` is **`9.13 GB`** across `26.9B` total parameters (**`2.72` decimal / `2.92` GiB end-to-end `b/p`**). Both nominal and metadata-inclusive calculations are exposed in `invram/bitlift.py`.

**The Coherence Gate ($\Delta_{\text{prose}} \le \tau$):** Before training starts, we evaluate cross-entropy loss on a fixed general-English prose batch on the packed surrogate and compare it to the uncompressed target model:
$$\Delta_{\text{prose}} = \mathcal{L}_{\text{prose}}(W_{\text{low}}) - \mathcal{L}_{\text{prose}}(W_{\text{target}}).$$
We step up the tier ladder until $\Delta_{\text{prose}} \le \tau$ ($\tau = 0.6$ for full-weight Paradigm B and small-batch RL; LoRA SFT tolerates looser surrogates up to $\tau \approx 1.8$).

**Why Per-Checkpoint Gating Is Essential (Figure 3A):** Under the identical `T0` (`75% 2-bit`) split, base prose drift is **checkpoint-specific and non-monotonic with parameter count**:
- `Qwen2.5-1.5B`: $\Delta_{\text{prose}} = +4.50$
- `Qwen2.5-3B`: **$\Delta_{\text{prose}} = +10.25$** *(catastrophic collapse at `T0`, worse than `1.5B`; caught immediately by the gate and promoted to `T3`)*
- `Qwen2.5-7B`: $\Delta_{\text{prose}} = +1.33$
- `Qwen2.5-14B`: $\Delta_{\text{prose}} = +1.09$
- `Qwen3.8-27B` *(hybrid Gated DeltaNet + attention)*: $\Delta_{\text{prose}} = +0.49$ *(passes `≤ 0.6` on `T0` directly)*

Because parameter count alone cannot predict whether a checkpoint collapses under `75%` 2-bit packing—and architectures vary (`Qwen2.5` dense attention vs. `Qwen3.8` hybrid Gated DeltaNet)—measuring $\Delta_{\text{prose}}$ on each checkpoint is essential.

### 2.2 Weight Transfer & Optional BitLift $E_0$-Decontamination

Quantizing untouched target weights $W_{\text{target}}$ (4-bit, 8-bit, or 16-bit) to $W_{\text{low}}$ introduces a known step-0 residual $E_0 = W_{\text{target}} - W_{\text{low}}$. Training on $W_{\text{low}}$ produces an update $\Delta$ that can be transferred onto untouched $W_{\text{target}}$ in two ways:

1. **Direct Transfer:** $W_{\text{lifted}} = W_{\text{target}} + \Delta$ (consistent with Post-LoRA Restoration, Kanda & Hatano, 2025, extended here to sub-4-bit Coherence-Gated surrogates, full-weight PB, and RL).
2. **Optional BitLift `E0_only` Safeguard:** To guard against double-applying error-compensation components aligned with $+E_0$, BitLift removes only the positive row-wise projection of $\Delta_r$ onto $E_{0,r}$:
$$\Delta_r^{\text{clean}} = \Delta_r - \beta\,\max\!\left(0,\;\frac{\langle \Delta_r, E_{0,r} \rangle}{\|E_{0,r}\|_2^2 + \varepsilon}\right) E_{0,r}, \qquad \beta = 1.0.$$

Two geometric properties distinguish `E0_only` from blind global shrinkage ($\lambda \Delta$):
- **Directional:** Orthogonal task directions ($\langle \Delta_r, E_{0,r} \rangle = 0$) pass through untouched.
- **One-sided ($\max(0, \cdot)$):** Updates moving against $E_{0,r}$ are never attenuated.

**Empirical finding on Direct vs. `E0_only`:** Across our benchmark suite, **Direct transfer already accounts for the majority of transferred accuracy whenever the surrogate clears the Coherence Gate** (e.g., tied at `84.2%` / `83.3%` on `Qwen2.5-14B` PB, and slightly ahead of `E0_only` on `3B`, `7B`, and `Llama` PB). `E0_only` acts as a zero-cost, non-destructive optional safeguard that improved noisier buffered/full-weight lifts (`Qwen2.5-1.5B` buffered PB: `62.7% → 66.0%`; `Qwen3.8-27B` PB 4-bit: `54/64 → 55/64`) without the collapse seen under scalar shrinkage.

### 2.3 Full-Weight Rotating Training (Paradigm B) + Continuous Residual Proxy

To update **all linear weights** without keeping 16-bit background weights or global Adam states in VRAM, Paradigm B rotates one transformer block at a time into active FP32/BF16 AdamW training (analogous to BAdam) while inactive blocks stay packed in real `uint8` storage.

**Failure Mode & 2-Part Fix (`Exp 16`):** Early runs on `Qwen2.5-1.5B` (`8.7%`) and `Qwen2.5-7B` (`7.3%`) failed because (1) over-compressed backgrounds ($\Delta_{\text{prose}} > 1.0$) injected severe forward noise into active layers, and (2) re-packing an updated block back down to 2b/4b erased small updates (*repacking erasure*).
- **Fix A (Coherence Gate $\Delta_{\text{prose}} \le 0.6$):** Keeps inactive blocks coherent (`1.5B`: `8.7% → 58.7%`).
- **Fix B (Lightweight Low-Rank GPU Residual Proxy, `~30 MB`):** Full-rank deltas for each visited block accumulate in full precision on host/disk, while a tiny low-rank continuous residual buffer stays attached to each inactive packed block on GPU so downstream blocks see smooth updates from earlier blocks during the pass without unpacking them. Holding the tier fixed on `Qwen2.5-1.5B`, adding this buffer lifted 16-bit accuracy from **`58.7% → 66.0%`** (`62.7%` Direct / `66.0%` `E0_only`) for just **`+0.03 GB` peak VRAM** (`2.84 → 2.87 GB`).

### 2.4 Reverse-Asymmetric Verifiable RL & Outer-Loop Refresh

- **Reverse-Asymmetric RL:** Generate candidate rollouts on untouched **4-bit or 8-bit serving weights** (so trajectories stay sharp), grade them with a deterministic verifier (exact GSM8K math or isolated MBPP Python unit-test execution), run the memory-heavy **backward pass on the packed `2.0–2.7` nominal `b/p` surrogate**, and transfer the winning update back onto the serving weights. *(Important accounting note: total end-to-end VRAM for this workflow is the maximum of the serving/rollout phase and the backward phase—on 27B with 8-bit rollouts, `13.68 GB` backward and `29.21 GB` 8-bit rollout/eval resident.)*
- **Outer-Loop Refresh (Long-Horizon LoRA):** Across multi-epoch SFT (`1,868` steps) or multi-round LoRA RL (`8` rounds), periodically merging the adapter into $W_t$, re-packing a fresh surrogate, and resetting the LoRA adapter re-centers the surrogate and stacks effective adapter rank (similar to ReLoRA).

### 2.5 Systems Plumbing for Consumer & Legacy GPUs

- **Zero-RAM-Spike Shard-by-Shard Packer (`invram/packing.py`):** Streams Hugging Face `.safetensors` shards one file at a time directly into packed `uint8` GPU tensors, packing `55.6 GB` `Qwen3.8-27B` in **`<6 GB` CPU RAM**.
- **Exact $O(L)$ Chunked Causal SDPA:** On Volta SM70 (V100, lacking FlashAttention-2), PyTorch SDPA falls back to quadratic `math` attention and OOMs at `8,192` tokens (`14.55 GB` spike on `Qwen3.8-27B`, `head_dim=256`). Checkpointed query-chunked causal attention (`q_chunk=256`, `<1e-6` numerical error vs. PyTorch SDPA) unlocks **`16,384`-token backprop on 27B at `26.09 GB` VRAM on a single 32 GB V100**.

---

## 3. Experimental Setup & Evaluation Protocol

All numbers are compiled directly from saved JSON logs in `results/` across three GPUs:
1. **RTX 4060 (8 GB, SM89, BF16):** `OLMo-2-0425-1B`, `Qwen2.5-1.5B`, `Qwen2.5-3B` (`Exp 15–18`).
2. **Tesla V100-PCIE (32 GB, SM70, FP16 + GradScaler `init_scale=256`):** `Llama-3.1-8B`, `Qwen2.5-7B`, `Qwen2.5-14B`, `Qwen3.8-27B` (`v100_32gb/`).
3. **RTX PRO 6000 Blackwell (102 GB, SM120, BF16):** Native 16-bit controls for `Qwen2.5-14B` and `Qwen3.8-27B`, plus `Bonus 1–3` (`blackwell_102gb/`).

**Protocol & Statistical Disclosures:**
- **Single-seed, small-$n$ scope:** All experiments are single-seed runs with matched training splits, batch size, step count, shared default learning rate (no per-arm LR tuning except the explicit sweep in Section 5.2), prompt template, and greedy decoding (`do_sample=False`). At `n=64` (27B), 1 question equals `1.56%` and a 95% binomial confidence interval near `90%` is approximately `±7` percentage points; at `n=150`, `±1–3` pt deltas sit inside sampling noise. We therefore report exact `k/n` counts on 27B and treat small deltas as parity within noise rather than statistically significant gains.
- **`Qwen3.8-27B` Raw-Prompt Format Scope:** All 6 arms on `Qwen3.8-27B` use identical raw non-chat prompts capped at `160` output tokens (`base 37.5%–42.2%`; native long-thinking chat-template GSM8K accuracy is `~95%`). Consequently, the 60-step 27B SFT jump from `~42% → ~90%` primarily measures **rapid adaptation to a constrained response format**, whereas `1B–8B` GSM8K and `7B` MBPP Python unit-test execution (`n=100`, isolated subprocess `pass@1`) evaluate task/reasoning gains from low baselines.
- **Cross-GPU Precision Check:** Re-running `Qwen2.5-14B` Paradigm B on Blackwell BF16 (`Bonus 1`: `83.3%` 8b) matched V100 FP16 (`step4c`: `83.3%` 8b) identically.

---

## 4. Main Results

### 4.1 Headline 27B Showdown (`Qwen3.8-27B`, `26.9B` Params, GSM8K `n=64`)

Every row shares the **exact matched `8-bit` deployed evaluation column**, with `4-bit` and `16-bit` reported wherever hardware capacity permitted (`—` denotes precisions not evaluated on that GPU). For RL, we report **both** the packed backward peak (`13.68 GB`) and the untouched 8-bit rollout/eval resident footprint (`29.21 GB`).

| Training Regime | Method | Training Peak (Rollout/Eval Peak) | **4-bit Eval** | **8-bit Eval *(Matched)*** | **16-bit Eval** | Val Loss (8b) | Prose (8b) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Untrained Base** | Base (`V100` / `Blackwell`) | — (`22.97 / 29.19 GB` 8b) | `37.5%` `(24/64)` | `42.2%` `(27/64)` *(V100 `43.8%`)* | `40.6%` `(26/64)` | `0.671` | `2.445` |
| **LoRA SFT** *(60 steps)* | Native 16-bit LoRA (`Blackwell`) | `55.81 GB` | — | `90.6%` `(58/64)` | `89.1%` `(57/64)` | `0.486` | `2.416` |
| | **InVRAM `2.03` nom. `b/p` (`V100`, `15.5 min`)** | **`12.06 GB` (`4.6×` vs 16b)** | **`90.6%`** `(58/64)` | **`89.1%`** `(57/64)` | — *(>32G)* | **`0.472`** | `2.424` |
| **Full-Weight** *(1 pass × 3 spl)* | Native 16-bit BAdam (`Blackwell`) | `61.52 GB` | — | `89.1%` `(57/64)` | `89.1%` `(57/64)` | `0.484` | `2.444` |
| | **InVRAM `4.67` nom. `b/p` PB (`V100`)** | **`25.06 GB` (`2.5×` vs 16b)** | **`85.9%`** `(55/64)` *(Dir `54/64`)* | **`85.9%`** `(55/64)` | — *(>32G)* | **`0.463`** | `2.443` |
| **2-Rd Verifiable RL** *(ref-free)* | Native 16-bit RL (`Blackwell`) | `55.81 GB` | — | `59.4%` `(38/64)` *(R1 `60.9%`)* | `59.4%` `(38/64)` | `0.798` | `2.440` |
| | **InVRAM `2.03` nom. `b/p` RL (`Blackwell`)** | **`13.68 GB` train (`29.21 GB` 8b-eval)** | — | **`76.6%` `(49/64)`** | — | **`0.681`** | **`2.424`** |

**Key Observations:**
1. **Practical V100 Systems Result (LoRA SFT):** A single 2017 32 GB V100 trained `Qwen3.8-27B` for 60 steps in `926.8 s` (`15.5 min`) at **`12.06 GB` peak VRAM** (`9.13 GB` static packed surrogate) and transferred cleanly onto untouched 4-bit (`58/64`, `90.6%` for both Direct and `E0_only`) and 8-bit (`57/64`, `89.1%`), matching native 16-bit LoRA (`58/64`, `90.6%` 8b / `57/64`, `89.1%` 16b at `55.81 GB`) within 1 question and achieving lower validation loss (`0.472` vs. `0.486`). *(Because 16-bit 27B weights alone occupy `53.8 GB`, V100 runs are evaluated at untouched 4-bit `15.1 GB` and 8-bit `22.8 GB`; across all `1B–14B` scales where 16-bit fits, lifting to untouched 16-bit matches or exceeds 8-bit lift.)*
2. **Full-Weight Paradigm B:** Filling the 32 GB V100 budget (`25.06 GB`, `4.67` nominal `b/p`, zero 2-bit) trains all 64/64 layers, landing at `55/64` (`85.9%`, val loss `0.463`) vs. `57/64` (`89.1%`, val loss `0.484`) for `61.52 GB` 16-bit BAdam (`E0_only` adds `+1` question over Direct `54/64` on 4-bit). Squeezing 27B PB down to `T0` (`2.03` nom. `b/p`, `17.19 GB`) reached only `51.6%`, confirming that full-weight training benefits strongly from using the available VRAM budget.
3. **2-Round Verifiable RL (Same Blackwell GPU, Script, Seed):** Reverse-Asymmetric RL reached `49/64` (`76.6%`, val loss `0.681`, prose `2.424`) vs. `38/64` (`59.4%`, val loss `0.798`, prose `2.440`) for reference-free 16-bit RL (`55.81 GB`). Total workflow VRAM was **`29.21 GB`** (governed by the 8-bit rollout/eval resident phase, vs. `13.68 GB` during backward), still fitting comfortably inside a single 32 GB card; using untouched 4-bit serving weights (`15.08 GB` static) for rollouts would lower the full RL workflow below `24 GB`.

### 4.2 Cross-Scale & Cross-Domain Summary (`1B → 14B`, Math + Python Coding)

All controls use matched splits and shared default hyperparameters (single seed; small deltas `±1–3` pts at `n=150` are within sampling noise).

| Model & Task | Regime | 16-bit Control (VRAM → Acc) | InVRAM Packed (nom. `b/p`, VRAM → Lifted Acc) | Delta vs. 16-bit |
|---|---|---|---|---:|
| `OLMo-2-1B` GSM8K (`n=150`) | LoRA SFT | `3.47 GB` → `31.3%` 16b / `32.0%` 8b | `3.36 b/p`, `1.64 GB` → `31.3%` 8b / `28.7%` 16b E0 | `0.0` to `-2.6` |
| `OLMo-2-1B` GSM8K (`n=150`) | **Full-Weight PB** | `4.48 GB` → `27.3%` 16b / `29.3%` 8b | `4.27 b/p`, `2.79 GB` → `38.0%` (8b & 16b E0) | `+10.7` (16b) |
| `Qwen2.5-1.5B` GSM8K (`n=150`) | LoRA SFT | `3.82 GB` → `60.7%` 16b / `56.7%` 8b | `3.37 b/p`, `2.09 GB` → `56.7%` 16b E0 (`+4.0` vs Dir) | `-4.0` (16b) / `0.0` (8b) |
| `Qwen2.5-1.5B` GSM8K (`n=150`) | **Full-Weight PB** | `4.43 GB` → `58.0%` 16b / `56.0%` 8b | `4.22 b/p`, `2.87 GB` → `66.0%` 16b E0 (`62.7%` Dir) | `+8.0` (16b) |
| `Qwen2.5-3B` GSM8K (`n=150`) | LoRA SFT | `7.13 GB` → `64.7%` 16b / `61.3%` 8b | `3.66 b/p`, `3.23 GB` → `64.7%` Dir / `64.0%` E0 (16b) | `0.0` (16b) |
| `Qwen2.5-7B` GSM8K (`n=150`) | **Full-Weight PB** | `19.99 GB` → `74.7%` 16b / `75.3%` 8b | `3.93 b/p`, `10.06 GB` → `77.3%` Dir / `76.0%` E0 (16b) | `+2.6` (16b) |
| `Qwen2.5-7B` **MBPP Code** (`n=100`) | **LoRA SFT** | `16.70 GB` → `58.0%` pass@1 | `2.18 b/p`, `5.26 GB` → `64.0%` pass@1 (`prose 2.866`) | `+6.0` |
| `Qwen2.5-7B` **MBPP Code** (`n=100`) | **2-Rd Coding RL** | `16.67 GB` → `61.0%` 16b / `60.0%` 8b | `2.18 b/p`, `5.26 GB` → `62.0%` pass@1 (`prose 2.879`) | `+2.0` (8b) |
| `Llama-3.1-8B` GSM8K (`n=150`) | LoRA SFT | `17.28 GB` → `54.7%` 16b / `51.3%` 8b | `2.72 b/p`, `5.68 GB` → `52.0%` 8b E0 (`prose 3.229`) | `+0.7` (8b) |
| `Llama-3.1-8B` GSM8K (`n=150`) | **Full-Weight PB** | `20.44 GB` → `31.3%` 16b / `32.7%` 8b* | `2.72 b/p`, `8.83 GB` → `42.7%` Dir / `40.7%` E0 (8b) | `+10.0` (8b)* |
| `Llama-3.1-8B` GSM8K (`n=150`) | **3-Rd RL (V100 FP16)** | `17.28 GB` → `32.0%` 16b / `34.0%` 8b (`p=3.419`) | `2.72 b/p`, `5.69 GB` → `36.0%` 8b E0 (`p=3.260`) | `+2.0` (8b) |
| `Qwen2.5-14B` GSM8K (`n=120`) | LoRA SFT | `30.94 GB` → `81.7%` 16b / `80.8%` 8b | `2.47 b/p`, `9.11 GB` → `73.3%` Dir / `72.5%` E0 (8b) | `-7.5` *(sub-gate)* |
| `Qwen2.5-14B` GSM8K (`n=120`) | **Full-Weight PB** | `35.22 GB` (V100 OOM) → `77.5%` 16b / `82.5%` 8b | `4.01 b/p`, `15.53 GB` → `84.2%` 16b / `83.3%` 8b (Dir & E0) | `+6.7` (16b) |

*\*Note on untuned controls:* `Llama-3.1-8B` 16-bit BAdam scored `31.3%` under the shared default learning rate (well below 16-bit LoRA's `54.7%`), indicating that BAdam on Llama-8B is likely LR-sensitive; that `+10.0` pt gap should not be over-interpreted without per-arm LR tuning. Similarly, `Llama-3.1-8B` V100 FP16 RL (`32.0%` 16b) uses a separate V100 FP16 script/schedule from the Blackwell BF16 multi-LR sweep in Section 5.2 (`48.0%` at `lr=2e-4`).

---

## 5. Controlled Ablations & Long-Horizon Analysis

![Controls and Ablations](figures/fig2_e0_vs_shrinkage_and_isonorm.png)

### 5.1 Ablation 1: Direct Lift vs. `E0_only` vs. Scalar Shrinkage (`Bonus 1`, `Qwen2.5-14B`, `n=120`)

Testing `Qwen2.5-14B` `T4` (`4.01` nom. `b/p`, `15.53 GB` peak) Paradigm B lifted onto untouched 8-bit and 16-bit weights isolates what `E0_only` does—and does not—contribute:

| Lift Method | 8-bit GSM8K | 16-bit GSM8K | Eval Loss (16b) | Prose (16b) |
|---|---:|---:|---:|---:|
| Direct ($\Delta$) | `83.3%` | `84.2%` | `0.4908` | `2.771` |
| BitLift `E0_only` (directional) | `83.3%` | `84.2%` | `0.4907` | `2.774` |
| Blind Scalar Shrinkage `λ = 0.85` | `62.5%` (`-20.8`) | `68.3%` (`-15.9`) | `0.5328` | `2.773` |
| Blind Scalar Shrinkage `λ = 0.70` | `35.8%` (`-47.5`) | `36.7%` (`-47.5`) | `0.6391` | `2.775` |

**Two honest takeaways:**
1. **`Direct` and `E0_only` are identical at 14B (`84.2%` / `83.3%`, loss `0.4908` vs. `0.4907`):** Once the surrogate passes the Coherence Gate, direct weight transfer already works cleanly; `E0_only` is *not* what makes the 14B lift succeed.
2. **`E0_only` is non-destructive unlike global shrinkage:** Scaling a 48-layer full-weight delta uniformly by `0.85×` or `0.70×` severely degrades accuracy (`-16` to `-48` pts) due to compounding depth-wise mismatch, whereas directional `E0_only` leaves orthogonal task directions untouched. Combined with the `Exp 16` 1.5B result where `E0_only` did improve buffered PB (`62.7% → 66.0%`), this frames a clean open question for v1.1: *under what bit-width, rank, or training-horizon regimes does directional $E_0$-decontamination measurably outperform direct transfer?*

### 5.2 Ablation 2: Is Packed RL's Prose Stability Just Smaller Step Size? (`Bonus 3`, `Llama-3.1-8B`, `n=150`, Blackwell BF16)

To test whether packed RL avoids prose drift simply by taking smaller effective weight steps, we swept three learning rates for 16-bit RL (`2e-4`, `1e-4`, `5e-5`) on Blackwell BF16 and logged Round-3 Frobenius update norm $\|\Delta W\|_F$ (Base prose = `3.262`, deterministic prose batch):

| Arm (`Llama-3.1-8B`, 3-Rd RL, Blackwell BF16) | Peak Train VRAM | R3 Norm $\|\Delta W\|_F$ | R3 GSM8K (16b / 8b) | R3 Prose (16b) |
|---|---:|---:|---:|---:|
| 16-bit RL (`lr=2e-4`) | `16.94 GB` | `9.14` | `48.0%` / `52.7%` | `3.366` (`+0.104`) |
| 16-bit RL (`lr=1e-4`) | `16.94 GB` | `4.67` | **`52.0%`** / `52.7%` | `3.323` (`+0.061`) |
| 16-bit RL (`lr=5e-5`) | `16.94 GB` | `2.25` | `40.0%` / `45.3%` | `3.296` (`+0.034`) |
| BitLift `2.72` nom. `b/p` RL (`lr=2e-4`) | **`5.33 GB`** | **`9.63`** | `46.7%` / `46.0%` *(R2 `48.0%`)* | **`3.239` (`-0.023`)** |

**Interpretation:** On GSM8K accuracy, tuned 16-bit RL (`lr=1e-4`, `52.0%`) outperformed packed RL (`46.7%`), underscoring the importance of LR tuning for 16-bit RL controls. On **general-prose drift**, however, even reducing the 16-bit update norm by `4.3×` (`2.25`) still degraded prose (`+0.034`), whereas packed RL took a larger norm (`9.63`) while keeping prose below base (`3.239`). Multi-seed runs are needed in v1.1 to attach variance bars to these `0.02–0.10` prose-loss deltas.

### 5.3 Ablation 3: Paradigm B 2×2 Buffer Ablation (`Exp 16`, RTX 4060, `n=150`)

![Coherence Gate and PB Ablation](figures/fig3_scale_tolerance_and_pb_fix.png)

Holding the packing tier fixed on `Qwen2.5-1.5B` (16-bit BAdam = `58.0%` at `4.43 GB`), `Exp 16` isolates the exact cost and benefit of both Paradigm B fixes:
- Baseline PB (`Δprose ≤ 1.8`, no buffer): `8.7%`
- Fix B only (buffer without Coherence Gate, `2.73 GB`): `4.0%` (`3.3%` Direct / `4.0%` E0)
- Fix A only (Coherence Gate `Δprose ≤ 0.6`, no buffer, **`2.84 GB`**): **`58.7%`** (`58.7%` Direct & E0)
- **Fix A + Fix B Both (`2.87 GB`, `+0.03 GB` over Fix A):** **`66.0%`** (`62.7%` Direct / `66.0%` E0, prose `2.930` vs. base `2.954`).

For **`+0.03 GB`** of extra GPU memory, the low-rank residual forward proxy yields **`+4.0` pts (Direct) to `+7.3` pts (`E0_only`)** over the Coherence Gate alone.

### 5.4 Ablation 4: Long-Horizon Stress Test & Outer-Loop Refresh (`Exp 17`, `Exp 18`, `Bonus 4`, `n=300`)

![Long-Horizon Outer-Loop Rule](figures/fig4_long_horizon_outer_loop.png)

Across **full 2-epoch GSM8K (`7,473 × 2 = 1,868` optimizer steps)** and **6–8 round RL** (`n=300`):
- **`Exp 17` (`Qwen2.5-1.5B` LoRA SFT, `1,868` steps):** 16-bit Control (`4.97 GB`) reached `57.3%` at E1 and `56.3%` at E2 (`val loss 0.525 → 0.562`). Packed `3.37` nom. `b/p` (`3.23 GB`) with `0-Loop` held `55.0%`. Adding **1 Outer-Loop Refresh** at Epoch 1 reached **`63.0%`** (`val loss 0.535`). *(Note: part of this gain over fixed-rank 16-bit LoRA comes from ReLoRA-style effective rank doubling `r=16 → 32` and Adam momentum reset.)*
- **`Exp 18` (`Qwen2.5-1.5B` Boolean Matrix, `n=300`):**
  - **8-Round LoRA RL:** 16-bit RL `59.7%` (`prose 3.144`) vs. Packed `0-Loop` `52.0%` vs. Packed Outer-Loop **`63.3%`** (`prose 3.002`, `2.24 GB` vs. `3.97 GB`).
  - **Full-Weight PB-SFT (4 passes) & 6-Round PB-RL:** `0-Loop` outperforms Outer-Loop in both (`58.7%` vs. `57.0%` SFT; `56.3%` vs. `50.3%` PB-RL), because Paradigm B accumulates full-rank deltas on host/disk while using its low-rank GPU residual proxy across blocks, and re-packing mid-run resets that proxy.
- **`Bonus 4` (`Llama-3.1-8B`, `1,868` steps, `n=300`, V100):** At `2.72` nom. `b/p` (`6.73 GB` vs. 16-bit `18.34 GB`, `Δprose = +0.55` inside the Coherence Gate), `0-Loop` reached **`65.7%` 16b E0 / `65.0%` 8b E0** (`prose 3.278`) vs. 16-bit's `64.7%` 16b / `63.3%` 8b (`prose 3.476`). `1-Outer-Loop` lowered Epoch-2 validation loss (`0.5753` vs. `0.5847`, `prose 3.275`) at `61.3%` 16b E0 because resetting the adapter mid-schedule left it only the decaying cosine LR tail. Thus, when a surrogate already sits cleanly inside `Δprose ≤ 0.6`, `0-Loop` holds cleanly across 2 epochs, whereas noisier surrogates (`1.5B`) or multi-round LoRA RL benefit from Outer-Loop Refresh.

---

## 6. Systems Envelope & 16K-Token Context Scaling on V100

![VRAM Envelope and 16K Context](figures/fig5_vram_envelope_and_16k_context.png)

- **LoRA Training VRAM (`1B → 27B`):** Peak training VRAM drops `2.1×–4.6×` vs. native 16-bit LoRA (`55.81 GB → 12.06 GB` at 27B).
- **27B Long-Context Ladder on ONE 32 GB V100 (`chunked_sdpa`, `q_chunk=256`, `T0 2.03` nom. `b/p`):**
  - `L = 4,096`: **PASS** — `14.05 GB` (`45.3 s/step`)
  - `L = 8,192`: **PASS** — `18.60 GB` (`120.2 s/step`) *(standard Volta math SDPA OOM'd here with a `14.55 GB` spike)*
  - **`L = 16,384`: PASS — `26.09 GB` (`392.8 s/step`)**
  - `L = 24,576`: OOM (`>34.1 GB`, verified ceiling)

---

## 7. Honest Limitations, Failure Boundaries & v1.1 Priorities

1. **Missing Direct 4-Bit QLoRA Head-to-Head:** Our primary baselines are native 16-bit LoRA (`55.8 GB` at 27B) and 16-bit BAdam (`61.5 GB`). A practical practitioner's closest alternative for LoRA SFT is 4-bit NF4 QLoRA (estimated `~17–19 GB` at 27B, making InVRAM's `12.06 GB` a `~1.4–1.6×` savings over 4-bit QLoRA—critical for 12–16 GB cards, though narrower than the `4.6×` gap vs. 16-bit). Head-to-head benchmarking of `4-bit QLoRA` vs. `InVRAM Direct` vs. `InVRAM + E0_only` with end-to-end peak VRAM logging is our top v1.1 benchmark priority.
2. **Sample Sizes, Single Seed, and Raw-Prompt Format Scope:** At `n=64` (27B), binomial 95% CIs are `~±7` pts, and `Qwen3.8-27B`'s 60-step jump (`~42% → ~90%`) under 160-token raw prompts largely reflects rapid constrained-format adaptation. v1.1 will evaluate across 3–5 seeds on the full `1,319`-question GSM8K test set and harder non-saturated chat-template reasoning tasks.
3. **Coherence Gate Violation in Small-Batch RL (`Qwen2.5-14B` `2.47` nom. `b/p` RL):** Running 14B RL above the gate (`Δprose = +1.084 > 0.6`) stalled at **`26.7%`** vs. `84.2%` for 16-bit RL (`step_vast1d`). **Rule:** Never run RL or full-weight PB above $\Delta_{\text{prose}} = 0.6$.
4. **Reference-Free vs. Tuned / Reference-KL 16-bit RL:** Our 27B RL result (`49/64` vs. `38/64`) compares against matched-budget, *reference-free* 16-bit RL (`55.8 GB`) under a shared default LR. Lowering LR, early stopping, or adding a frozen 55 GB reference model (`~110 GB` VRAM) for explicit KL would likely narrow or reverse that accuracy gap.
5. **Eager-PyTorch Unpack Throughput:** This v1 reference implementation unpacks `uint8` packets in pure PyTorch for portability (`~1.8×–2.5×` slower per step than native BF16 matmuls). Fused Triton/CUDA unpack-GEMM kernels are our Wave 2 engineering milestone.
6. **Under-Trained 16K Legal Accuracy:** While `16,384`-token backprop on 27B succeeded at `22.58–26.09 GB` VRAM on V100 (prose `2.455 → 2.446`), 12 steps on synthetic multi-clause legal cases scored `0.0%` exact match on both base and trained models; we claim only verified `4K–16K` memory scaling, not 16K downstream accuracy.
7. **Fused 3D MoE Expert Tensors:** Standard `nn.Linear` discovery does not yet pack MoE models storing experts as fused 3D `nn.Parameter` tensors (verified on `OLMoE-1B-7B`). Native 3D expert packing is planned for Phase 2.

---

## 8. Related Work Positioning

- **Quantized Backbone LoRA (`QLoRA`, Dettmers et al. 2023; `LQ-LoRA`, Guo et al. 2024; `LowRA`, ICML 2025):** Mixed-precision sensitivity-ranked 2–4 bit backbones for LoRA are established prior art; we do not claim sensitivity-ranked packing as novel.
- **Direct Low-to-High Precision Adapter Transfer (`Post-LoRA Restoration`, Kanda & Hatano, ICLR 2025 SLLM Workshop; `LoRAM / QLoRAM`, Zhang et al. 2025, arXiv:2502.13533):** Kanda & Hatano (2025) established that 3-bit and 4-bit QLoRA adapters transfer directly onto restored higher-precision models without retraining, while LoRAM/QLoRAM recovers pruned surrogates via 13M–105M tokens of continual pretraining. InVRAM extends zero-pretraining direct transfer down to Coherence-Gated sub-4-bit surrogates (`2.03` nominal `b/p` / `9.13 GB` static at 27B), adds optional directional $E_0$-decontamination, and extends the paradigm beyond SFT LoRA to rotating full-weight Paradigm B and Reverse-Asymmetric Verifiable RL.
- **Memory-Efficient Full-Weight & RL (`BAdam`, Luo et al. 2024; `Landscape Expansion`, Luo et al. 2025; `LCSB`, arXiv:2602.13073; `Q-GaLore`, Zhang et al. 2024; `PocketRL`, 2026):** `BAdam` keeps inactive blocks in 16-bit (`35–62 GB` at 14B–27B), `Q-GaLore` retains INT8 weights plus INT4 gradient projections, `LCSB` combines layer-cyclic updates with 4-bit quantization (without Coherence-Gated mixed tiers or continuous residual buffering against repacking erasure), and `PocketRL` keeps 16-bit base weights. InVRAM pairs Coherence-Gated `uint8` packing with a `+0.03 GB` low-rank forward proxy and shard-by-shard `<6 GB`-RAM streaming to fit 27B SFT, full-weight PB, and 16K context backprop on a single 32 GB GPU.

---

## 9. Roadmap & Commercial Licensing

- **Wave 2 (Next):** Fused Triton/CUDA `2b/4b/8b` unpack-GEMM kernels (`2×–4×` speedup), full 1,319-question multi-seed `4-bit QLoRA` vs. `InVRAM Direct` vs. `InVRAM E0_only` benchmark suite, native vLLM/HF drop-in for nightly on-prem verifiable RL, fused 3D MoE packing, and 70B+ streaming.
- **License:** This reference repository is released under **GNU AGPL-3.0**. For proprietary, closed-source, or commercial licensing—or custom fused-kernel / on-prem deployment engagements—contact **Christopher J. H. Christensen** at **`chris@cjworkspace.com`**.
