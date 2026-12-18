---
base_model: Qwen/Qwen3.5-4B
library_name: peft
tags:
  - sionna
  - 6g
  - pytorch
  - wireless-communications
  - code-generation
  - lora
  - adaption-autoscientist
---

# Sionna 2.2.1 (PyTorch) Code Adapter for Qwen3.5-4B

LoRA adapter fine-tuned from `Qwen/Qwen3.5-4B` using **Adaption Labs AutoScientist** (`adaption_qwen3_5_4b_sionna_phy_tutorials_doc_389573c2`) on `sionna_phy_tutorials_docs` (1,187 instruction rows) to generate PyTorch-native **NVIDIA Sionna 2.2.1** (`sionna.phy`) code while eliminating legacy TensorFlow / Sionna 1.x leakage.

## Training Configuration

| Setting | Value |
| :--- | :--- |
| Base Model | `Qwen/Qwen3.5-4B` (`AutoModelForImageTextToText`) |
| Method | LoRA (`Instruction Tuning`, `Tiny AutoScientist` <10B) |
| Dataset | `sionna_phy_tutorials_docs` (1,187 rows; `Enhanced prompt` → `Enhanced completion`) |
| Extra Domain / Diversity Data | `0` / `0` rows |
| LoRA Config | `r = 15`, `alpha = 32` *(from Adaption recipe config)* |
| Target Layers | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Schedule | `4` epochs, `cosine` LR (peak `5e-5`), warmup ratio `0.06`, grad clip `1.0` |
| Compute | `1x NVIDIA H100 80GB` (Adaption AutoScientist) |

## Evaluation Results

### 1. Adaption Held-Out Win Rate & Training Diagnostics
* **AutoScientist Win Rate:** `36%` (base) → **`64%`** (adapted), **+28 percentage points**
* **Loss Convergence:** Train loss `~0.76 → ~0.60` over `~95` global steps; validation loss `~0.69 → ~0.65` with no late-epoch overfitting
* **Gradient Norm:** Stabilized from `~0.40` down to `~0.16–0.26` with zero spikes

### 2. `SionnaPyBench` (80-Prompt Execution Benchmark)
Evaluated on a Google Colab T4 GPU (`sionna==2.2.1`, PyTorch backend, `torch.float16`, greedy decoding `do_sample=False`, `max_new_tokens=1400`, 35s subprocess execution timeout per script).

| Metric | Baseline (`Qwen/Qwen3.5-4B`) | Run 1 (Adapted) |
| :--- | :---: | :---: |
| **Overall Exec Pass@1** | `0/80 (0.0%)` | **`3/80 (3.8%)`** |
| **Zero Legacy/TF Leakage** | `100.0%` | **`100.0%`** |
| **Valid Numeric Output** | `0.0%` | `0.0%` *(passing scripts exited `0` without stdout `print()`)* |

| Category (16 prompts each) | Baseline | Run 1 |
| :--- | :---: | :---: |
| `modulation_awgn` | `0/16 (0.0%)` | **`3/16 (18.8%)`** |
| `ofdm_estimation` | `0/16 (0.0%)` | `0/16 (0.0%)` |
| `fec_coding` | `0/16 (0.0%)` | `0/16 (0.0%)` |
| `channels_mimo` | `0/16 (0.0%)` | `0/16 (0.0%)` |
| `tf_to_pytorch_migration` | `0/16 (0.0%)` | `0/16 (0.0%)` |

*Passing tasks:* `mod_05`, `mod_10`, `mod_13` (all exited cleanly with code `0` and empty stdout).

## How to Load Properly (Important)

`Qwen/Qwen3.5-4B` stores decoder weights under `model.language_model.layers.*`. Load the base model with **`AutoModelForImageTextToText`** (not `AutoModelForCausalLM`) so PEFT merges every adapter weight cleanly:

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

BASE_MODEL = "Qwen/Qwen3.5-4B"
ADAPTER = "agam1092005/adaption_sionna_phy_tutorials_docs"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
base_model = AutoModelForImageTextToText.from_pretrained(
    BASE_MODEL, dtype=torch.float16, device_map={"": "cuda:0"}
)

w_before = base_model.model.language_model.layers[0].mlp.gate_proj.weight.detach().clone()
model = PeftModel.from_pretrained(base_model, ADAPTER).merge_and_unload()
w_after = model.model.language_model.layers[0].mlp.gate_proj.weight.detach()
assert (w_after - w_before).abs().max().item() > 0, "LoRA weights did not merge"
model.eval()
```

*(Verified layer 0 `gate_proj` max weight delta after merge: `0.000390`.)*

## Failure Analysis & Limitations (77 Failing Scripts)

Across the 77 non-passing scripts on `SionnaPyBench`:
* **Exception breakdown:** `31x ModuleNotFoundError`, `14x RuntimeError`, `10x AttributeError`, `10x TypeError`, `7x ImportError`, `3x ValueError`, and `2x IndexError`.
* **Dominant root causes:**
  1. **Module path hallucinations (`38/77`):** Training docs emphasized class snippets over full import headers, leading to invented imports like `sionna.phy.channels` (`8x`), `sionna.phy.ldpc5g` (`8x`), `sionna.phy.modulation` (`8x`), and `sionna.phy.resource_grid` (`5x`) instead of `sionna.phy.channel`, `sionna.phy.fec.ldpc`, `sionna.phy.mapping`, and `sionna.phy.ofdm`.
  2. **Device placement mismatches (`8x`):** `RuntimeError` mixing `cuda:0` Sionna layers with default `cpu` PyTorch tensors (`torch.randint`).
  3. **API & constructor signature errors:** `QAMMapper` instead of `Mapper` (`5x`), `OFDMChannel` missing `resource_grid` (`5x`), and `AWGN.call()` missing `no` (`4x`).

## Future Work
A targeted follow-up dataset consisting of execution-verified end-to-end scripts (filtering via `subprocess` against `sionna==2.2.1` to enforce exact imports, explicit `sionna.phy.config.device` placement, valid constructor/call signatures, and stdout reporting) would directly target the failure modes observed in Run 1.

## Artifacts
* Evaluation benchmark: `data/sionnapybench.jsonl`
* Baseline results: `results/baseline_qwen35_4b.json`
* Run 1 results & tracebacks: `results/run1_qwen35_4b.json`
