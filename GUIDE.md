# Step-by-Step Guide: Run InVRAM + BitLift SFT & Verifiable RL on Your Own GPU

This guide walks you through running **BitLift SFT**, **16-bit & Scalar-Shrinkage Comparisons**, and **Custom Reverse-Asymmetric Verifiable RL** on your own data and GPU—from an **8 GB RTX 4060** up to **27B models on 12–32 GB GPUs**.

---

## 1. Install (60 Seconds)

```bash
git clone https://github.com/invram-labs/invram.git
cd invram
pip install -e .

# Run the 10-second verification demo (verifies exact E0-decontamination & 6.4x uint8 packing):
python scripts/demo_bitlift.py
```

---

## 2. Recommended GPU Sizing & Tier Guide

Remember the **Coherence Gate rule** from `REPORT.md`: larger models tolerate more 2-bit layers cleanly.

| Your GPU VRAM | Example Model | Recommended Tier | Command Flag |
|---:|---|---|---|
| **8 GB** (RTX 4060 / 3070) | `Qwen/Qwen2.5-1.5B` or `3B` | `T3` (`3.37–3.66 b/p`) | `--tier T3 --eval-bits 8` |
| **12 GB** (RTX 3060 / 4070) | `Llama-3.1-8B` / `Qwen2.5-7B` or **`Qwen3.8-27B` SFT** | `T2` (`8B`) / `T0` (`27B`) | `--sharded --tier T0 --eval-bits 4` |
| **16 GB** (RTX 4080 / 5070 Ti) | **`Qwen3.8-27B` SFT & RL** | `T0` (`2.03 b/p`) | `--sharded --rollout-bits 4 --train-tier T0` |
| **24–32 GB** (RTX 3090 / 4090 / 5090 / V100) | **`Qwen3.8-27B` SFT & RL** | `T0` (`2.03 b/p`) | `--sharded --rollout-bits 4 --train-tier T0` |

---

## 3. Run SFT + Compare Against Native 16-Bit & Scalar Shrinkage

### A. Quick Verification on GSM8K (Reproduces Our Mechanism Proof!)
```bash
python scripts/reproduce_bitlift_sft.py \
  --model Qwen/Qwen2.5-1.5B \
  --tier T3 \
  --eval-bits 16 \
  --compare-16bit \
  --compare-shrinkage
```
This prints side-by-side peak VRAM and held-out accuracy for:
- `16b e0_only` (**BitLift** directional decontamination),
- `16b direct` (raw merge),
- `16b scalar_0.85` & `16b scalar_0.70` (blind shrinkage — shows why directional $E_0$ matters!), and
- `16-bit Control` (matched native 16-bit LoRA).

### B. Train a **27B Model** Inside ~12 GB VRAM & `<6 GB` CPU RAM
```bash
python scripts/reproduce_bitlift_sft.py \
  --model Qwen/Qwen3.8-27B \
  --sharded \
  --tier T0 \
  --eval-bits 4 \
  --steps 60
```

### C. Bring Your Own SFT Dataset (`my_sft.jsonl`)
Create a `.jsonl` file where each line is either `{"prompt": "...", "response": "..."}` or `{"text": "..."}`:
```json
{"prompt": "Summarize clause 4.2 in plain English:", "response": "Either party may terminate with 30 days written notice."}
{"prompt": "Write a pytest unit test for clamp(x, lo, hi):", "response": "def test_clamp():\n    assert clamp(5, 0, 3) == 3"}
```
Then train and export a clean BitLifted 16-bit HuggingFace checkpoint ready for vLLM, llama.cpp, or Ollama:
```bash
python scripts/reproduce_bitlift_sft.py \
  --model Qwen/Qwen2.5-7B \
  --tier T2 \
  --jsonl my_sft.jsonl \
  --eval-bits 16 \
  --save-lifted ./my_bitlifted_7b
```

---

## 4. Run Reverse-Asymmetric Verifiable RL on Your Own Data & Verifier

### Step 1: Prepare `my_rl.jsonl`
Each line needs a `prompt` and the `answer` (or test harness spec) your verifier checks:
```json
{"prompt": "Compute 17 * 24 + 19. End with #### <number>.", "answer": "427"}
{"prompt": "If a server processes 45 req/s for 3 minutes, how many requests? End with #### <number>.", "answer": "8100"}
```

### Step 2: Customize `verify_response()` in `scripts/run_bitlift_rl.py`
Open `scripts/run_bitlift_rl.py` and edit the 10-line `verify_response(prompt, response, gold_answer) -> bool` hook. For example, to grade Python code with `pytest` or `exec`:
```python
def verify_response(prompt: str, response: str, gold_answer: str) -> bool:
    # Example: run unit-test assertion in an isolated subprocess
    import subprocess, sys
    code = f"{response}\n{gold_answer}\n"
    try:
        r = subprocess.run([sys.executable, "-c", code], timeout=3, capture_output=True)
        return r.returncode == 0
    except Exception:
        return False
```

### Step 3: Launch Single-GPU Reverse-Asymmetric RL
```bash
# 1.5B–8B on 8–16 GB GPU (with Outer-Loop Refresh + clean 16-bit export):
python scripts/run_bitlift_rl.py \
  --model Qwen/Qwen2.5-7B \
  --rollout-bits 8 \
  --train-tier T2 \
  --jsonl my_rl.jsonl \
  --rounds 3 \
  --outer-loop \
  --save-lifted ./my_rl_7b

# 27B Reverse-Asymmetric RL on a single 16–32 GB GPU (~14 GB train VRAM!):
python scripts/run_bitlift_rl.py \
  --model Qwen/Qwen3.8-27B \
  --sharded \
  --rollout-bits 4 \
  --train-tier T0 \
  --rounds 2 \
  --outer-loop
```

---

## 5. Reproduce Every Figure From Our 34 Verified JSON Logs

```bash
pip install -e ".[figures]"
python scripts/generate_figures.py
```

---

## Want Faster Kernels, 16K Long-Context, Full-Weight PB, or Nightly On-Prem RL?

This open **AGPL-3.0** reference repo runs pure-PyTorch `uint8` unpacking for 100% transparency and personal/research use. For the upcoming **InVRAM Pro** runtime—featuring **fused Triton/CUDA `2b/4b/8b` kernels (`3×–5×` speedup)**, **exact $O(L)$ chunked SDPA (`16K+` context)**, **full-weight rotating Paradigm B**, and **turnkey nightly on-prem vLLM self-improving RL**—contact **Christopher J. H. Christensen** at **`chris@cjworkspace.com`**.
