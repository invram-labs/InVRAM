# InVRAM: Single-GPU SFT, Full-Weight Training, and Verifiable RL Inside the Inference VRAM Footprint via BitLift

**Christopher J. H. Christensen**
CJ Workspace · `chris@cjworkspace.com`
*Empirical Systems Technical Report — v1.0 (Reference PyTorch Release, GNU AGPL-3.0 Dual-Licensed)*

---

## Abstract

Fine-tuning and reinforcement learning (RL) on modern large language models typically demand **3×–6× more GPU memory** than serving the same model at 4-bit or 8-bit inference precision. As a result, practitioners who serve a 14B–27B model on a single 16 GB–32 GB GPU cannot adapt or run verifiable RL on that model locally.

We present **InVRAM** and its core lifting mechanism, **BitLift** (*"Train Low, Lift Clean"*): an empirical systems pipeline that executes **LoRA SFT**, **full-weight rotating active-layer training (Paradigm B)**, and **Reverse-Asymmetric Verifiable RL** inside—or below—the inference VRAM envelope using sensitivity-packed `2.0–4.7` bits-per-parameter (`b/p`) weights, then lifts learned updates directly onto **untouched 4-bit, 8-bit, or 16-bit target weights** with **zero offline pretraining and zero calibration passes**.

Our central lifting mechanism, **BitLift $E_0$-decontamination**, removes only the positive component of each row's learned update $\Delta$ that aligns with the step-0 quantization residual $E_0 = W_{\text{target}} - W_{\text{low}}$:
$$\Delta \leftarrow \Delta - \beta\,\max\!\left(0,\;\frac{\langle \Delta, E_0 \rangle}{\|E_0\|_2^2}\right) E_0.$$

Across **7 model scales (`1B → 27.3B`)**, **3 model families (`OLMo-2`, `Qwen2.5 / Qwen3.8`, `Llama-3.1`)**, **3 GPU tiers (`RTX 4060 8 GB`, `Tesla V100 32 GB`, `RTX PRO 6000 Blackwell 102 GB`)**, and **2 verifiable domains (GSM8K math + MBPP Python unit-test coding)** with matched 16-bit controls:

- **27.3B LoRA SFT inside 12 GB VRAM:** On `Qwen3.8-27B` (`26.9B` params), BitLift trains at `2.03 b/p` in **`12.06 GB` peak VRAM (`4.6×` less than 16-bit LoRA's `55.81 GB`)** and matches native 16-bit LoRA (**`89.1%`** on matched 8-bit eval and **`90.6%`** lifted to untouched 4-bit vs. `90.6%` 8-bit / `89.1%` 16-bit for native 16-bit LoRA, with lower val loss `0.472` vs. `0.486`).
- **27.3B Verifiable RL inside 13.7 GB VRAM (`+17.2` pts over reference-free 16-bit RL):** On matched 2-round GSM8K RL, Reverse-Asymmetric BitLift (`8-bit` rollouts → `2.03 b/p` backward → $E_0$-lift) reaches **`76.6%`** in **`13.68 GB` VRAM** vs. **`59.4%`** for native 16-bit RL in **`55.81 GB`** (`4.1×` less VRAM), with cleaner prose than base (`2.424` vs. `2.445`).
- **Full-Weight Training (Paradigm B) Without 16-Bit Master Weights:** Pairing a **Coherence Gate** ($\Delta_{\text{prose}} \le 0.6$) with a lightweight `~30 MB` GPU **low-rank continuous delta buffer** resolves 2b/4b repacking erasure—lifting `Qwen2.5-1.5B` from `8.7% → 66.0%` (`+8.0` pts over 16-bit BAdam), `Qwen2.5-7B` from `7.3% → 77.3%` (`+2.6` pts over 16-bit BAdam in half the VRAM), `Qwen2.5-14B` to **`84.2%`** lifted to 16-bit (`15.53 GB` vs. 16-bit BAdam's `77.5%` at `35.22 GB`), and `Qwen3.8-27B` to **`85.9%`** in **`25.06 GB`** on a single 32 GB V100 (vs. `89.1%` at `61.52 GB`, with lower val loss `0.463` vs. `0.483`).
- **Directional Proof Against Scalar Shrinkage & Step-Size Confounds:** On `Qwen2.5-14B`, `BitLift E0_only` preserves **`84.2%`** (16b) / **`83.3%`** (8b), while blind scalar shrinkage craters to **`68.3%`** (`λ=0.85`) and **`36.7%`** (`λ=0.70`). On `Llama-3.1-8B` Iso-Update-Norm RL, 16-bit RL degrades prose at *every* learning rate (`2e-4`, `1e-4`, `5e-5`, even at tiny update norm `2.25`), whereas `2.72 b/p` BitLift RL takes the *largest* update norm (`9.63`) and *improves* prose (`3.239` vs. base `3.262`).
- **Long-Horizon Stability & Outer-Loop Rule (`1,868` steps, `n=300`):** Across full 2-epoch GSM8K (`7,473 × 2`) and 8-round RL, **LoRA benefits strongly from Outer-Loop Refresh** (`+8.0` to `+11.3` pts over 0-Loop, beating 16-bit by `+3.6` to `+6.7` pts), whereas **full-weight Paradigm B prefers 0-Loop** because its continuous delta buffer already maintains full-rank state.
- **16,384-Token Backprop on 27B on ONE 2017 V100:** Combining shard-by-shard packing (`<6 GB` CPU RAM for 55.6 GB weights) with exact $O(L)$ query-chunked causal SDPA (`q_chunk=256`, `<1e-6` error) eliminates Volta SM70's 8K OOM (`14.5 GB` spike) and scales `Qwen3.8-27B` backprop cleanly through `4K` (`14.05 GB`) → `8K` (`18.60 GB`) → **`16,384` tokens (`26.09 GB`)**.

We report **all negative results and failure boundaries explicitly** (including `Qwen2.5-14B` `2.47 b/p` RL stalling at `26.7%` when the Coherence Gate is violated, and eager-PyTorch unpack throughput overhead), and release the core BitLift library, 27B shard-by-shard packer, standalone SFT & Reverse-Asymmetric RL scripts, and all 34 verified JSON logs under **GNU AGPL-3.0 (dual-licensed for commercial use)**.

![Hero 27B Showdown](figures/fig1_hero_27b_showdown.png)

---

## 1. Motivation: Closing the Serving–Training Memory Gap

A developer, research lab, or on-prem enterprise running a 4-bit (`~15 GB`) or 8-bit (`~23 GB`) 27B model on a single 24 GB–32 GB GPU faces a stark cliff the moment they want that model to learn from new data or verifiable feedback:

- Standard **16-bit LoRA** on `Qwen3.8-27B` peaks at **`55.81 GB` VRAM**.
- **16-bit block-coordinate full-weight training (BAdam)** peaks at **`61.52 GB` VRAM**.
- **16-bit verifiable RL** peaks at **`55.81 GB`** (reference-free) to **`~110 GB`** (with a frozen reference copy for explicit KL regularization).

Existing work attacks parts of this problem:
- **QLoRA / LQ-LoRA / LowRA** train LoRA adapters on 2–4 bit frozen backbones, **but** merge or serve on the quantized backbone (or lack a calibration-free mechanism to lift 2-bit updates cleanly onto untouched 16-bit/8-bit weights without transferring quantization-compensation artifacts).
- **LoRAM / QLoRAM** (`Zhang et al., 2025`, arXiv:2502.13533) explicitly frames *"train on a compressed surrogate, recover onto the full model,"* **but** relies on structural pruning plus **13M–105M tokens of offline continual pretraining** to align the surrogate before SFT LoRA works.
- **BAdam** (`Luo et al., 2024`) and **PocketRL** (`2026`) reduce optimizer/gradient memory, **but** still maintain 16-bit base weights (`35–62 GB` at 14B–27B).

**Why This Matters — The Hyper-Specialized Local Model Path:**
One compelling future trajectory for applied AI is moving away from monolithic cloud models toward **series of hyper-specialized compact models (`1B–27B`)** that outperform much larger general-purpose models on focused domain tasks (private codebases, contract analysis, clinical workflows, local tool use, and domain reasoning). That trajectory stalls if every specialist model still requires shipping sensitive data to a multi-GPU cluster or chasing larger and larger internal VRAM footprints just to fine-tune or run verifiable RL. By fitting LoRA SFT, full-weight training, and verifiable RL strictly inside the serving memory budget, **InVRAM + BitLift** enables teams and individuals to train, fine-tune, and continually sharpen a suite of specialized models **directly on the exact same GPU they run on day to day**.

This project started with a simple question: **if my GPU can run a model, why can't I train it there too?** That led directly to the engineering question we test with **InVRAM + BitLift**:
> *Can we pack a model to `2.0–4.7 b/p` on the fly with zero calibration, train LoRA, full weights, or verifiable RL strictly inside the serving GPU's VRAM envelope, and lift the resulting delta cleanly onto untouched 4-bit, 8-bit, or 16-bit serving weights?*

---

## 2. Method: InVRAM Architecture & BitLift

InVRAM combines **four simple, composable mechanisms**—each motivated by a specific empirical wall we hit during scaling from `1B` to `27.3B`.

### 2.1 Sensitivity-Ranked Mixed-Precision Packing & the Coherence Gate

Rather than forcing every linear layer to 2-bit uniformly, we score each target linear matrix $W_i$ on CPU using a fast zero-data structural sensitivity proxy (weight kurtosis / outlier energy × parameter structure) and allocate bits across a sensitivity-ordered tier ladder `T0 → T6` (`2-bit`, `4-bit`, `8-bit` asymmetric group-wise `group_size=64` packed into real `uint8` tensors):

| Tier | 8-bit / 4-bit / 2-bit Split | Typical `b/p` | Role |
|---|---|---:|---|
| `T0` | `5% / 20% / 75%` | `2.03 – 2.47` | Ultra-low LoRA & 27B RL (`12.1–13.7 GB` on 27B) |
| `T2` | `10% / 40% / 50%` | `2.72 – 2.96` | `Llama-3.1-8B` sweet spot (`5.7 GB` LoRA / RL) |
| `T4` | `15% / 70% / 15%` | `3.84 – 4.01` | `Qwen-7B/14B` Coherence-Gated full-weight PB |
| `T5–T6` | `20–40% / 80–60% / 0%` | `4.22 – 4.67` | Zero-2-bit cap-filling PB (`25.1 GB` on 27B V100) |

**The Coherence Gate ($\Delta_{\text{prose}} \le \tau$):** Before training begins, we evaluate cross-entropy loss on a small fixed general-English prose batch (`prose_loss`) on the packed surrogate and compare it to the uncompressed target model:
$$\Delta_{\text{prose}} = \mathcal{L}_{\text{prose}}(W_{\text{low}}) - \mathcal{L}_{\text{prose}}(W_{\text{target}}).$$
We step up the tier ladder until $\Delta_{\text{prose}} \le \tau$ (we find **$\tau = 0.6$** is critical for full-weight Paradigm B and small-batch RL, while LoRA SFT tolerates looser surrogates up to $\tau \approx 1.8$).

**Empirical Scale-Tolerance Law (Figure 3A):** Under the exact same `T0` (`75% 2-bit`) split, base prose degradation drops monotonically with parameter count across the Qwen family:
- `Qwen2.5-1.5B`: $\Delta_{\text{prose}} = +4.50$
- `Qwen2.5-7B`: $\Delta_{\text{prose}} = +1.33$
- `Qwen2.5-14B`: $\Delta_{\text{prose}} = +1.09$
- **`Qwen3.8-27B`: $\Delta_{\text{prose}} = +0.49$** *(passes the `0.6` Coherence Gate on `T0` on the very first try!)*

### 2.2 BitLift: Calibration-Free Directional $E_0$-Decontamination

When a model is quantized from untouched target weights $W_{\text{target}}$ (4-bit, 8-bit, or 16-bit) down to $W_{\text{low}}$, quantization introduces a known step-0 residual:
$$E_0 = W_{\text{target}} - W_{\text{low}}.$$

During training on $W_{\text{low}}$, gradient descent simultaneously learns **true task adaptation** ($\Delta_{\text{task}}$) and **error-compensation patches** aligned with $+E_0$ that try to undo quantization blur. Merging raw $\Delta$ directly onto already-sharp $W_{\text{target}}$ double-applies the error repair:
$$W_{\text{target}} + \Delta = W_{\text{low}} + E_0 + (\Delta_{\text{task}} + c\,E_0) = W_{\text{target}} + \Delta_{\text{task}} + c\,E_0.$$

**BitLift (`E0_only`)** removes *only* the positive component of each output row $\Delta_r$ aligned with the corresponding row $E_{0,r}$:
$$\Delta_r^{\text{clean}} = \Delta_r - \beta\,\max\!\left(0,\;\frac{\langle \Delta_r, E_{0,r} \rangle}{\|E_{0,r}\|_2^2 + \varepsilon}\right) E_{0,r}, \qquad \beta = 1.0.$$

Two geometric properties make this work without calibration data:
1. **Directional, not isotropic:** Orthogonal task directions ($\langle \Delta_r, E_{0,r} \rangle = 0$) pass through **100% untouched**—unlike scalar shrinkage ($\lambda \Delta$), which attenuates task signal uniformly.
2. **One-sided clamp ($\max(0, \cdot)$):** Updates moving *against* $E_{0,r}$ ($\langle \Delta_r, E_{0,r} \rangle < 0$) cannot be quantization repair; they are preserved completely untouched.

*Implementation cost:* One streaming row-wise dot product per lifted matrix during merge—takes seconds on CPU/GPU, requires zero calibration data and zero extra pretraining tokens.

### 2.3 Full-Weight Rotating Training (Paradigm B) + Continuous Delta Buffer

To train **full-rank weights** without storing 16-bit background weights or global Adam states, Paradigm B rotates one transformer block at a time into FP32/BF16 active training (analogous to BAdam) while all inactive blocks stay packed in real `uint8` 2b/4b/8b storage.

**Failure Mode & Fix (`Exp 16`):** Early runs on `Qwen2.5-1.5B` (`8.7%`) and `Qwen2.5-7B` (`7.3%`) stalled because:
1. Over-compressed backgrounds ($\Delta_{\text{prose}} > 1.0$) injected excessive gradient noise into active layers, **and**
2. Re-packing a trained layer back down to 2b/4b at the end of its turn quantized away small weight updates (*repacking erasure*).

**Our 2-Part Fix:**
- **Fix A (Coherence Gate $\Delta_{\text{prose}} \le 0.6$):** Ensures inactive background layers preserve clean forward activations.
- **Fix B (Lightweight Continuous GPU Delta Buffer, `~30 MB`):** After an active layer finishes its steps, we store its full-precision delta on host/disk *and* attach a lightweight low-rank continuous residual buffer onto the inactive packed layer on GPU so subsequent layers see smooth, non-erased updates from every already-visited block without unpacking them.

### 2.4 Reverse-Asymmetric Verifiable RL & Outer-Loop Refresh

Standard verifiable RL (RLVR / RFT) generates candidate rollouts, grades them with a deterministic verifier (exact math answer or Python unit-test execution), and updates weights on verified winners.

- **Reverse-Asymmetric RL:** Instead of quantizing rollouts and training in 16-bit, we **flip the asymmetry**: generate rollouts on sharp **4-bit or 8-bit serving weights** (so the model discovers valid reasoning trajectories), run the memory-heavy **backward pass on `2.0–2.7 b/p` packed weights**, and **BitLift** the winning update directly back onto the sharp serving weights.
- **Outer-Loop Refresh (Long-Horizon LoRA):** For multi-epoch SFT (`1,868` steps) or multi-round LoRA RL (`8` rounds), periodically BitLifting the accumulated LoRA into $W_t$, re-packing a fresh low-bit surrogate from $W_t$, and resetting a fresh LoRA adapter both re-centers the surrogate and stacks effective adapter rank (analogous to ReLoRA).

### 2.5 Systems Plumbing for Consumer & Legacy GPUs

- **Zero-RAM-Spike Shard-by-Shard Packer (`shard_packer.py`):** Streams Hugging Face `.safetensors` shards one file at a time directly into packed `uint8` GPU tensors, packing `55.6 GB` `Qwen3.8-27B` in **`<6 GB` CPU RAM** (preventing OOM on 64 GB hosts).
- **Exact $O(L)$ Chunked Causal SDPA:** On Volta SM70 (V100, which lacks FlashAttention-2), PyTorch SDPA falls back to quadratic `math` attention, causing a `14.55 GB` spike and OOM at `8,192` tokens on `Qwen3.8-27B` (`head_dim=256`). We implemented checkpointed query-chunked causal attention (`q_chunk=256`, verified `<1e-6` forward+backward error vs. PyTorch SDPA), unlocking **`16,384`-token backprop on 27B at `26.09 GB` VRAM on a single 32 GB V100**.

---

## 3. Experimental Setup & Apples-to-Apples Protocol

All numbers in this report are compiled directly from saved JSON logs in `results/` across three hardware tiers:
1. **RTX 4060 (8 GB, SM89, BF16):** `OLMo-2-0425-1B`, `Qwen2.5-1.5B`, `Qwen2.5-3B` (`Exp 15–18`).
2. **Tesla V100-PCIE (32 GB, SM70, FP16 + GradScaler `init_scale=256`):** `Llama-3.1-8B`, `Qwen2.5-7B`, `Qwen2.5-14B`, `Qwen3.8-27B` (`v100_results/`).
3. **RTX PRO 6000 Blackwell (102 GB, SM120, BF16):** Native 16-bit controls for `Qwen2.5-14B` and `Qwen3.8-27B`, plus `Bonus 1–3` (`vast_results/`).

**Transparency & Evaluation Footnotes:**
- **GSM8K:** Greedy decoding (`do_sample=False`), exact numeric final-answer match, `max_new_tokens=160` (`256` on `Exp 17/18` & `Bonus 4` with `n=300`). Every compared pair uses identical training splits, batch size, step count, learning rate, prompt template, and eval subset (`n=64` on 27B, `n=120` on 14B, `n=150` on 1B–8B, `n=300` on long-horizon).
- **`Qwen3.8-27B` Base Score:** Evaluated under strict non-chat raw prompts capped at `160` tokens across all 6 arms (base `37.5%–42.2%`; native long-thinking chat template accuracy is ~95%). This cleanly isolates rapid format/reasoning adaptation under matched budgets.
- **Cross-GPU Precision Check:** Re-running `Qwen2.5-14B` Paradigm B on Blackwell BF16 (`Bonus 1`: `83.3%` 8b) matched V100 FP16 (`step4c`: `83.3%` 8b) identically, confirming FP16 vs. BF16 did not inflate results.
- **MBPP Python Coding (`n=100`):** Evaluated via real isolated subprocess execution against held-out unit tests (`pass@1`).

---

## 4. Main Results

### 4.1 Headline 27.3B Showdown (`Qwen3.8-27B`, `n=64`)

Every row is compared directly on the **exact matched `8-bit` deployed evaluation column**, with `4-bit` and `16-bit` reported cleanly wherever hardware capacity permitted (`—` denotes precisions not evaluated on that hardware).

| Training Regime | Method | Peak VRAM | **4-bit Eval** | **8-bit Eval *(Matched)*** | **16-bit Eval** | Val Loss (8b) | Prose (8b) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Untrained Base** | Base (`V100` / `Blackwell`) | — | `37.5%` | `42.2%` *(V100 `43.8%`)* | `40.6%` | `0.671` | `2.445` |
| **LoRA SFT** *(60 steps)* | Native 16-bit LoRA (`Blackwell`) | `55.81 GB` | — | `90.6%` | `89.1%` | `0.486` | `2.416` |
| | **InVRAM BitLift `2.03 b/p` (`V100`)** | **`12.06 GB` (`4.6×`)** | **`90.6%`** | **`89.1%`** | — *(>32G)* | **`0.472`** | `2.424` |
| **Full-Weight** *(1 pass × 3 spl)* | Native 16-bit BAdam (`Blackwell`) | `61.52 GB` | — | `89.1%` | `89.1%` | `0.484` | `2.444` |
| | **InVRAM BitLift `4.67 b/p` PB (`V100`)** | **`25.06 GB` (`2.5×`)** | **`85.9%`** *(Dir `84.4%`)* | **`85.9%`** | — *(>32G)* | **`0.463`** | `2.443` |
| **2-Rd Verifiable RL** *(ref-free)* | Native 16-bit RL (`Blackwell`) | `55.81 GB` | — | `59.4%` *(R1 `60.9%`)* | `59.4%` | `0.798` | `2.440` |
| | **InVRAM BitLift `2.03 b/p` RL (`Blackwell`)** | **`13.68 GB` (`4.1×`)** | — | **`76.6%` (`+17.2`!)** | — | **`0.681`** | **`2.424`** |

**Key Takeaways:**
1. **Why 27B lifts are evaluated at untouched 4-bit (`15.1 GB`) and 8-bit (`22.8 GB`):** A 16-bit `Qwen3.8-27B` checkpoint requires **`53.8 GB`**, which does not fit on the single 32 GB V100 where `Run 1` and `Run 2B` ran; we therefore evaluate on the highest untouched serving precisions that fit on a single 32 GB card (`4-bit` and `8-bit`). Across **every scale where untouched 16-bit fits (`1B → 14B`)**, lifting BitLift updates onto untouched 16-bit consistently matches or outperforms 8-bit lift by `+0.9` to `+6.7` pts (Table 4.2 & Section 5.1: e.g., `14B` `83.3% → 84.2%`, `7B` `74.7% → 77.3%`, `3B` `62.7% → 64.7%`, `1.5B` `59.3% → 66.0%`).
2. **LoRA SFT** ties `55.8 GB` 16-bit LoRA (`90.6%` / `89.1%`) inside **`12.06 GB` VRAM**—fitting a 27B training run onto a 12 GB consumer GPU.
3. **Full-Weight Paradigm B** fills our 32 GB V100 cap (`25.06 GB`, `4.67 b/p`, zero 2-bit) to train all 64/64 layers, gaining `+1.5` pts from `E0_only` (`84.4% → 85.9%`) and achieving **lower validation loss (`0.463`) than 61.5 GB 16-bit BAdam (`0.483`)**. *(By contrast, squeezing 27B PB down to `2.03 b/p` at `17.19 GB` reached only `51.6%`, showing that using the full serving VRAM cap pays off hugely for full-weight updates.)*
4. **2-Round Verifiable RL** (100% same GPU, same script, same seed, same prompt pool) beats reference-free 16-bit RL by **`+17.2` percentage points** (`76.6%` vs. `59.4%`) in **`4.1×` less VRAM** (`13.68 GB`). While 16-bit RL overfits the ~60–75 winning rollouts per round (`val loss 0.670 → 0.796`), Reverse-Asymmetric BitLift acts as an implicit trust-region regularizer (`val loss 0.681`, prose cleaner than base at `2.424`).

### 4.2 Cross-Scale & Cross-Domain Summary (`1B → 14B`, Math + Python Coding)

| Model & Task | Regime | 16-bit Control (VRAM → Acc) | InVRAM BitLift (b/p, VRAM → Best Lifted Acc) | Delta vs. 16-bit |
|---|---|---|---|---:|
| `OLMo-2-1B` GSM8K (`n=150`) | LoRA SFT | `3.47 GB` → `31.3%` 16b / `32.0%` 8b | `3.36 b/p`, `1.64 GB` → `31.3%` 8b / `28.7%` 16b E0 | `0.0` to `-2.6` |
| `OLMo-2-1B` GSM8K (`n=150`) | **Full-Weight PB** | `4.48 GB` → `27.3%` 16b / `29.3%` 8b | `4.27 b/p`, `2.79 GB` → **`38.0%`** (8b & 16b E0) | **`+10.7` (16b)** |
| `Qwen2.5-1.5B` GSM8K (`n=150`) | LoRA SFT | `3.82 GB` → `60.7%` 16b / `56.7%` 8b | `3.37 b/p`, `2.09 GB` → `56.7%` 16b E0 (`+4.0` lift) | `-4.0` (16b) / `0.0` (8b) |
| `Qwen2.5-1.5B` GSM8K (`n=150`) | **Full-Weight PB** | `4.43 GB` → `58.0%` 16b / `56.0%` 8b | `4.22 b/p`, `2.87 GB` → **`66.0%`** 16b E0 / `59.3%` 8b E0 | **`+8.0` (16b)** |
| `Qwen2.5-3B` GSM8K (`n=150`) | LoRA SFT | `7.13 GB` → `64.7%` 16b / `61.3%` 8b | `3.66 b/p`, `3.23 GB` → **`64.7%` Dir / `64.0%` E0** (16b) | **`0.0` (16b)** |
| `Qwen2.5-7B` GSM8K (`n=150`) | **Full-Weight PB** | `19.99 GB` → `74.7%` 16b / `75.3%` 8b | `3.93 b/p`, `10.06 GB` → **`77.3%` Dir / `76.0%` E0** (16b) | **`+2.6` (16b)** |
| `Qwen2.5-7B` **MBPP Code** (`n=100`) | **LoRA SFT** | `16.70 GB` → `58.0%` pass@1 | `2.18 b/p`, `5.26 GB` → **`64.0%` pass@1** (`prose 2.866`) | **`+6.0`** |
| `Qwen2.5-7B` **MBPP Code** (`n=100`) | **2-Rd Coding RL** | `16.67 GB` → `61.0%` 16b / `60.0%` 8b | `2.18 b/p`, `5.26 GB` → **`62.0%` pass@1** (`prose 2.879`) | **`+2.0` (8b)** |
| `Llama-3.1-8B` GSM8K (`n=150`) | LoRA SFT | `17.28 GB` → `54.7%` 16b / `51.3%` 8b | `2.72 b/p`, `5.68 GB` → **`52.0%`** 8b E0 (`prose 3.229`) | **`+0.7` (8b)** |
| `Llama-3.1-8B` GSM8K (`n=150`) | **Full-Weight PB** | `20.44 GB` → `31.3%` 16b / `32.7%` 8b | `2.72 b/p`, `8.83 GB` → **`42.7%` Dir / `40.7%` E0** (8b) | **`+10.0` (8b)** |
| `Llama-3.1-8B` GSM8K (`n=150`) | **3-Rd RL** | `17.28 GB` → `32.0%` 16b / `34.0%` 8b (`p=3.419`) | `2.72 b/p`, `5.69 GB` → **`36.0%`** 8b E0 (**`p=3.260`**) | **`+2.0` (8b)** |
| `Qwen2.5-14B` GSM8K (`n=120`) | LoRA SFT | `30.94 GB` → `81.7%` 16b / `80.8%` 8b | `2.47 b/p`, `9.11 GB` → `73.3%` Dir / `72.5%` E0 (8b) | `-7.5` *(sub-gate)* |
| `Qwen2.5-14B` GSM8K (`n=120`) | **Full-Weight PB** | `35.22 GB` (V100 OOM) → `77.5%` 16b / `82.5%` 8b | `4.01 b/p`, **`15.53 GB`** → **`84.2%` 16b E0 / `83.3%` 8b E0** | **`+6.7` (16b)** |

---

## 5. Mechanism Ablations & Reviewer-Proofing Controls

![Mechanism Proof](figures/fig2_e0_vs_shrinkage_and_isonorm.png)

### 5.1 Ablation 1: Is `E0_only` Just Scalar Shrinkage? (`Bonus 1`, `Qwen2.5-14B`, `n=120`)

A natural critique is that subtracting a projection might simply act like global update shrinkage ($\lambda \Delta$). Testing `Qwen2.5-14B` `T4 (4.01 b/p)` Paradigm B (`15.53 GB` peak) lifted onto both untouched 8-bit and 16-bit weights refutes this cleanly:

| Lift Method | 8-bit GSM8K | 16-bit GSM8K | Eval Loss (16b) | Prose (16b) |
|---|---:|---:|---:|---:|
| Direct ($\Delta$) | `83.3%` | `84.2%` | `0.4908` | `2.771` |
| **BitLift `E0_only` (directional)** | **`83.3%`** | **`84.2%`** | **`0.4907`** | `2.774` |
| Blind Scalar Shrinkage `λ = 0.85` | `62.5%` (`-20.8`) | `68.3%` (`-15.9`) | `0.5328` | `2.773` |
| Blind Scalar Shrinkage `λ = 0.70` | `35.8%` (`-47.5`) | `36.7%` (`-47.5`) | `0.6391` | `2.775` |

Global shrinkage destroys accuracy (`-16` to `-48` pts) because it attenuates task-aligned signal; directional `E0_only` preserves 100% of task performance (`84.2%`, beating 16-bit BAdam `77.5%` by `+6.7` pts).

### 5.2 Ablation 2: Is Packed RL's Prose Stability Just Smaller Step Size? (`Bonus 3`, `Llama-3.1-8B`, `n=150`)

To test whether packed RL preserves general prose simply by taking smaller effective steps, we ran a multi-LR 16-bit RL sweep (`lr = 2e-4, 1e-4, 5e-5`) logging exact Round-3 Frobenius update norm $\|\Delta W\|_F$ (Base prose = `3.262`):

| Arm (`Llama-3.1-8B`, 3-Rd RL) | Peak VRAM | R3 Norm $\|\Delta W\|_F$ | R3 GSM8K (16b / 8b) | R3 Prose (16b) |
|---|---:|---:|---:|---:|
| 16-bit RL (`lr=2e-4`) | `16.94 GB` | `9.14` | `48.0%` / `52.7%` | `3.366` (`+0.104`) |
| 16-bit RL (`lr=1e-4`) | `16.94 GB` | `4.67` | `52.0%` / `52.7%` | `3.323` (`+0.061`) |
| 16-bit RL (`lr=5e-5`) | `16.94 GB` | `2.25` | `40.0%` / `45.3%` | `3.296` (`+0.034`) |
| **BitLift `2.72 b/p` RL (`lr=2e-4`)** | **`5.33 GB`** | **`9.63` *(largest!)*** | `46.7%` / `46.0%` *(R2 `48.0%`)* | **`3.239` (`-0.023`)** |

Even a `4×` lower 16-bit learning rate (shrinking $\|\Delta W\|_F$ by `4.3×` to `2.25`) *still* degraded prose (`+0.034`) and dropped accuracy to `40.0%`. BitLift took the **largest** weight update (`9.63`) while *improving* prose (`3.239`), proving the stability is **geometric/structural**, not step-size damping.

### 5.3 Ablation 3: Paradigm B 2×2 Synergy (`Exp 16`, `n=150`)

![Scaling Law and PB Fix](figures/fig3_scale_tolerance_and_pb_fix.png)

On `Qwen2.5-1.5B` (16-bit BAdam = `58.0%` at `4.43 GB`), neither fix alone reaches full potential—both are required:
- Baseline PB (`Δprose ≤ 1.8`, no buffer): `8.7%`
- Fix B only (`DeltaBuf r=16`, noisy `Δprose ≤ 1.8`): `4.0%`
- Fix A only (`Δprose ≤ 0.6`, no buffer): `58.7%`
- **Fix A + Fix B Both (`2.87 GB`):** **`66.0%`** lifted to 16-bit E0 (`+8.0` pts above 16-bit BAdam, `prose 2.930` cleaner than base `2.954`!).

### 5.4 Ablation 4: Long-Horizon Stress Test & The Outer-Loop Rule (`Exp 17` & `Exp 18`, `n=300`)

![Long-Horizon Outer-Loop Rule](figures/fig4_long_horizon_outer_loop.png)

Across **full 2-epoch GSM8K (`7,473 × 2 = 1,868` optimizer steps)** and **6–8 round RL** on `Qwen2.5-1.5B` (`n=300`):
- **`Exp 17` (LoRA SFT, `1,868` steps):** 16-bit Control (`4.97 GB`) peaked at E1 `57.3%` and overfit at E2 **`56.3%`** (`val loss 0.525 → 0.562`). Packed `3.37 b/p` (`3.23 GB`) with `0-Loop` held **`55.0%`** (within ~1 pt of 16-bit). Adding **1 Outer-Loop Refresh** at Epoch 1 jumped to **`63.0%` (`+6.7` pts over 16-bit, `+8.0` pts over 0-Loop)** and eliminated overfitting (`val loss 0.535`). *(We note honestly that part of this gain over fixed-rank 16-bit LoRA comes from ReLoRA-style effective rank doubling `r=16 → 32` and Adam momentum reset.)*
- **`Exp 18` (Complete Boolean Matrix, `n=300`):**
  - **8-Round LoRA RL:** 16-bit RL `59.7%` (`prose 3.144`) vs. Packed `0-Loop` `52.0%` vs. **Packed Outer-Loop `63.3%` (`+3.6` pts over 16-bit, `+11.3` pts over 0-Loop, `prose 3.002`, `2.24 GB` vs. `3.97 GB`)!**
  - **Full-Weight PB-SFT (4 passes) & 6-Round PB-RL:** `0-Loop` beats Outer-Loop in both (`58.7%` vs. `57.0%` in SFT; `56.3%` vs. `50.3%` in PB-RL), because Paradigm B already maintains full-rank state via its continuous GPU `DeltaBuf` and re-packing resets it.
- **`Bonus 4` (`Llama-3.1-8B`, `1,868` steps, `n=300`, V100):** At `2.72 b/p` (`6.73 GB` vs. 16-bit `18.34 GB`, `Δprose = +0.55` inside the Coherence Gate), **`0-Loop` BitLift beat native 16-bit LoRA** at both Epoch 1 (`60.3%` vs. `55.0%`, `+5.3` pts) and Epoch 2 (**`65.7%` 16b E0 / `65.0%` 8b E0** vs. 16-bit's `64.7%` 16b / `63.3%` 8b) while keeping prose essentially untouched (`3.278` vs. base `3.262`; 16-bit degraded to `3.476`). Adding `1-Outer-Loop` lowered Epoch-2 validation loss further (`0.5753` vs. `0.5847`, `prose 3.275`) but reached `61.3%` 16b E0 (`60.3%` 8b E0) because resetting LoRA mid-schedule left the fresh adapter only the decaying cosine LR tail—showing that **when a larger surrogate already sits cleanly inside the `≤ 0.6` Coherence Gate, `0-Loop` requires no mid-run reset across 2 epochs, whereas noisier surrogates (`Qwen-1.5B`) or multi-round RL benefit strongly from Outer-Loop Refresh**.

---

## 6. Systems Envelope & 16K-Token Context Scaling on V100

![VRAM Envelope and 16K Context](figures/fig5_vram_envelope_and_16k_context.png)

- **VRAM Scaling (`1B → 27.3B`):** LoRA peak training VRAM drops `2.1×–4.6×` across all 7 scales (`55.81 GB → 12.06 GB` at 27B).
- **27B Long-Context Ladder on ONE 32 GB V100 (`chunked_sdpa`, `q_chunk=256`, `T0 2.03 b/p`):**
  - `L = 4,096`: **PASS** — `14.05 GB` (`45.3 s/step`)
  - `L = 8,192`: **PASS** — `18.60 GB` (`120.2 s/step`) *(standard Volta math SDPA OOM'd here with a `14.55 GB` spike)*
  - **`L = 16,384`: PASS — `26.09 GB` (`392.8 s/step`)**
  - `L = 24,576`: OOM (`>34.1 GB`, clean verified ceiling)

---

## 7. Honest Limitations & Failure Boundaries

We report every failure boundary we observed so practitioners know exactly where v1 works and where it breaks:

1. **Coherence Gate Violation in Small-Batch RL (`Qwen2.5-14B` `2.47 b/p` RL):** Running `Qwen2.5-14B` RL on `T0 (2.47 b/p, Δprose = +1.084 > 0.6)` stalled at **`26.7%`** vs. `84.2%` for 16-bit RL (`step_vast1d`), whereas keeping 14B inside the `≤ 0.6` gate (`4.01 b/p`) achieved `84.2%` in PB, and `Qwen3.8-27B` passed `≤ 0.6` at `2.03 b/p` (`+0.484`) and reached `76.6%` in RL. **Rule:** Never run RL or full-weight PB above $\Delta_{\text{prose}} = 0.6$.
2. **Reference-Free vs. Reference-KL 16-bit RL:** Our 27B RL win (`76.6%` vs. `59.4%`) compares against *matched-budget, reference-free* 16-bit RL (`55.8 GB`). A frontier setup with a second frozen `55 GB` reference model (`~110 GB` VRAM) and tuned explicit KL regularization would likely close or reverse that accuracy gap—at `~8×` our `13.7 GB` memory budget.
3. **Eager-PyTorch Unpack Throughput:** This v1 reference implementation unpacks `uint8` packets in pure PyTorch for 100% transparency and portability, making per-step wall time `~1.8×–2.5×` slower than native BF16 matmuls. Fused Triton/CUDA unpack-GEMM kernels eliminate this overhead and are our immediate Wave 2 milestone.
4. **Under-Trained 16K Legal Accuracy:** While `16,384`-token backprop on 27B succeeded cleanly at `22.58–26.09 GB` VRAM on V100 (and improved prose `2.455 → 2.446`), 12 steps on synthetic multi-clause legal cases yielded `0.0%` exact match on both base and trained models; we therefore claim only verified `4K–16K` memory scaling, not 16K downstream accuracy.
5. **Fused 3D MoE Expert Tensors:** Standard `nn.Linear` discovery does not yet pack models whose MoE experts are stored as fused 3D `nn.Parameter` tensors (verified on `OLMoE-1B-7B`). Native 3D expert packing + router-guided hot-expert bit allocation is planned for Phase 2.

---

## 8. Related Work Positioning

- **Quantized Backbone LoRA (`QLoRA`, Dettmers et al. 2023; `LQ-LoRA`, Guo et al. 2024; `LowRA`, ICML 2025):** Mixed-precision sensitivity-ranked 2–4 bit backbones for LoRA are established prior art; we do **not** claim sensitivity-ranked packing as novel. Our contribution is calibration-free directional $E_0$-decontamination lifting onto untouched higher-precision weights, plus extending low-bit training to full-weight Paradigm B and Reverse-Asymmetric RL.
- **Train Compressed → Recover Full (`LoRAM / QLoRAM`, Zhang et al. 2025, arXiv:2502.13533):** Closest conceptual paradigm, but requires structural pruning + **13M–105M tokens of continual pretraining** for surrogate alignment (SFT LoRA only). BitLift requires **zero pretraining tokens** and covers SFT, full-weight PB, and verifiable RL.
- **Memory-Efficient Full-Weight & RL (`BAdam`, Luo et al. 2024; `Landscape Expansion`, Luo et al. 2025; `LCSB`, arXiv:2602.13073; `Q-GaLore`, Zhang et al. 2024; `QeRL`; `PocketRL`, 2026; `FlashRL`):** `BAdam` keeps inactive weights in BF16 (`35–62 GB` at 14B–27B), `Q-GaLore` retains INT8 weights plus INT4 gradient projections, and `LCSB` combines layer-cyclic updates with 4-bit quantization (without mixed `2b/4b/8b` Coherence-Gated tiers, continuous residual buffering against repacking erasure, or directional $E_0$-decontamination lifting onto untouched higher-precision weights). `PocketRL` projects gradients onto activation bases while keeping 16-bit weights + error bytes (requiring multi-GPU at 27B). InVRAM benchmarks directly against the uncompressed 16-bit `BAdam` upper bound and trains 27B LoRA (`12.1 GB`), RL (`13.7 GB`), and full-weight PB (`25.1 GB`) on a single GPU.

---

## 9. Roadmap & Commercial Licensing

- **Wave 2 (Next):** Fused Triton/CUDA `2b/4b/8b` unpack-GEMM kernels (`2×–4×` speedup), native vLLM/HF drop-in for **nightly on-prem self-improving RL inside your serving GPU**, fused 3D MoE hot-expert packing, and 70B+ streaming.
- **License:** This reference repository is released under **GNU AGPL-3.0**. For proprietary, closed-source, or commercial licensing—or custom fused-kernel / on-prem deployment engagements—contact **Christopher J. H. Christensen** at **`chris@cjworkspace.com`**.
