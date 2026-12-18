# Sionna 2.2.1 (PyTorch) Code Adapter & `SionnaPyBench`

Fine-tuning `Qwen/Qwen3.5-4B` with **Adaption Labs AutoScientist** to generate runnable PyTorch-native **NVIDIA Sionna 2.2.1** (`sionna.phy`) 6G link-level simulations without legacy TensorFlow / Sionna 1.x leakage.

- **Hugging Face Adapter:** [`agam1092005/adaption_sionna_phy_tutorials_docs`](https://huggingface.co/agam1092005/adaption_sionna_phy_tutorials_docs)
- **Adaption AutoScientist Model ID:** `adaption_qwen3_5_4b_sionna_phy_tutorials_doc_389573c2`

---

## Key Results

### 1. Adaption AutoScientist (Measure Tab)
- **Held-Out Win Rate:** `36%` (base) $\to$ **`64%`** (adapted), **+28 percentage points**
- **Training Loss:** `~0.76` $\to$ `~0.60` over `~95` global steps
- **Validation Loss:** `~0.69` $\to$ `~0.65` (no late-epoch divergence)
- **Gradient Norm:** `~0.40` $\to$ `~0.16–0.26` with zero spikes

### 2. `SionnaPyBench` (80-Prompt Execution Benchmark)
Evaluated on Google Colab T4 GPU (`15.53 GB` free VRAM, Python 3.13, `sionna==2.2.1` PyTorch backend, `torch.float16`, greedy decoding `do_sample=False`, `max_new_tokens=1400`, `35s` subprocess timeout per script).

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

*Passing tasks in Run 1:* `mod_05`, `mod_10`, `mod_13`.

---

## Training Configuration & Diagnostics

| Setting | Value |
| :--- | :--- |
| Base Model | `Qwen/Qwen3.5-4B` (`AutoModelForImageTextToText`) |
| Method | LoRA (`Instruction Tuning`, `Tiny AutoScientist` `<10B`) |
| Dataset | `sionna_phy_tutorials_docs` (1,187 instruction rows; `Enhanced prompt` $\to$ `Enhanced completion`, hosted on Adaption, not bundled in this repo) |
| Extra Domain / Diversity Data | `0` / `0` rows |
| LoRA Config | `r = 15`, `alpha = 32` *(from Adaption recipe config)* |
| Target Layers | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Schedule | `4` epochs, `cosine` LR (peak `5e-5`), warmup ratio `0.06`, grad clip `1.0` |
| Compute | `1x NVIDIA H100 80GB` (`AdaptYourWorld` voucher) |

![AutoScientist Win Rate](assets/win_rates.png)

| Training & Eval Loss | Gradient Norm | Learning Rate |
| :---: | :---: | :---: |
| ![Train/Eval Loss](assets/train_eval_loss.png) | ![Gradient Norm](assets/train_eval_gradient_norm.png) | ![Learning Rate](assets/train_eval_learning_rate.png) |

<details>
<summary>Dataset &amp; Feature Distribution Charts (Adaption Visualize)</summary>

| Sionna Features Referenced | Technical Subjects Covered |
| :---: | :---: |
| ![Sionna Features Referenced](assets/sionna_features_referenced.png) | ![Technical Subjects Covered](assets/technical_subjects_covered.png) |

| Engineering Outcomes Evaluated | Technical Topics (Before vs. After) |
| :---: | :---: |
| ![Engineering Outcomes Evaluated](assets/engineering_outcomes_evaluated.png) | ![Technical Topics Before and After](assets/technical_topics_before_after.png) |

| Rewritten Requests by Setting | Technical Resources Requested |
| :---: | :---: |
| ![Rewritten Requests by Setting](assets/rewritten_requests_by_setting.png) | ![Technical Resources Requested](assets/technical_resources_requested.png) |

</details>

---

## Critical Loading Note (`AutoModelForImageTextToText`)

`Qwen/Qwen3.5-4B` stores decoder weights under `model.language_model.layers.*`. Loading it with `AutoModelForCausalLM` strips the `language_model` wrapper and causes PEFT to **silently skip every LoRA adapter key** (`model.layers.*` vs `model.language_model.layers.*`). Always load with **`AutoModelForImageTextToText`** and verify a non-zero weight delta after merging:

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

---

## Failure Analysis & Root Causes (Run 1)

From [`scripts/analyze_failures.py`](scripts/analyze_failures.py) across the 77 failing scripts:

- **Exception breakdown:** `31x ModuleNotFoundError`, `14x RuntimeError`, `10x AttributeError`, `10x TypeError`, `7x ImportError`, `3x ValueError`, `2x IndexError`.
- **Top exact errors:**
  - `8x`: `ModuleNotFoundError: No module named 'sionna.phy.channels'`
  - `8x`: `ModuleNotFoundError: No module named 'sionna.phy.ldpc5g'`
  - `8x`: `ModuleNotFoundError: No module named 'sionna.phy.modulation'`
  - `8x`: `RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!`
  - `5x`: `AttributeError: module 'sionna.phy.mapping' has no attribute 'QAMMapper'. Did you mean: 'Mapper'?`
  - `5x`: `TypeError: OFDMChannel.__init__() missing 1 required positional argument: 'resource_grid'`
  - `5x`: `ModuleNotFoundError: No module named 'sionna.phy.resource_grid'`
  - `4x`: `TypeError: AWGN.call() missing 1 required positional argument: 'no'`
  - `4x`: `ImportError: cannot import name 'ResourceGrid' from 'sionna.phy'`
  - `3x`: `AttributeError: module 'sionna.phy' has no attribute 'QAMMapper'`

**Root causes:**
1. **Module path hallucinations (`38/77`):** Documentation chunks emphasized class snippets rather than full import headers, causing invented submodules (`sionna.phy.channels`, `sionna.phy.ldpc5g`, `sionna.phy.modulation`, `sionna.phy.resource_grid`) instead of `sionna.phy.channel`, `sionna.phy.fec.ldpc`, `sionna.phy.mapping`, and `sionna.phy.ofdm`.
2. **GPU/CPU device mismatches (`8x`):** Mixing `cuda:0` Sionna layers with default `cpu` PyTorch tensors (`torch.randint`).
3. **Constructor & call signature errors:** `QAMMapper` instead of `Mapper`, `OFDMChannel` missing `resource_grid`, and `AWGN.call()` missing `no`.

---

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── assets/                           # Adaption Measure & Visualize diagnostic charts (10 PNGs)
├── data/
│   └── sionnapybench.jsonl           # 80-prompt held-out Sionna 2.2.1 benchmark
├── docs/
│   └── HF_MODEL_CARD.md              # Ready-to-paste Hugging Face model card
├── notebooks/
│   └── sionna_221_run1_eval.ipynb    # Executed Colab Baseline + Run 1 evaluation notebook
├── results/
│   ├── baseline_qwen35_4b.json       # Baseline evaluation outputs (80 tasks)
│   ├── run1_qwen35_4b.json           # Run 1 evaluation outputs (80 tasks)
│   └── metrics_summary.json          # Aggregated metrics & failure counts
└── scripts/
    ├── analyze_failures.py           # CPU-only metrics & failure breakdown generator
    ├── eval_sionnapybench.py         # Standalone GPU evaluation harness with checkpointing
    ├── extract_sionna_corpus.py      # Sionna 2.2.1 Markdown corpus extractor
    ├── load_adapter_demo.py          # Minimal AutoModelForImageTextToText + LoRA merge demo
    └── prepare_benchmark_and_zip.py  # Corpus zipper + SionnaPyBench generator
```

---

## Reproduction Commands

### CPU Failure Analysis
```bash
python3 scripts/analyze_failures.py
```

### GPU Evaluation (Colab T4 / CUDA)
```bash
pip install -r requirements.txt

# Verify LoRA adapter loading & weight merge
python3 scripts/load_adapter_demo.py

# Run Run 1 evaluation (supports automatic per-prompt resume)
python3 scripts/eval_sionnapybench.py \
  --bench data/sionnapybench.jsonl \
  --out results/run1_qwen35_4b.json \
  --base-model Qwen/Qwen3.5-4B \
  --adapter agam1092005/adaption_sionna_phy_tutorials_docs
```

---

## Future Work
- **Execution-verified training corpus:** Generate and filter candidate scripts via `subprocess` against `sionna==2.2.1` to enforce exact `sionna.phy.*` imports, explicit `sionna.phy.config.device` placement, valid `ebnodb2no` utility usage, valid constructor/call signatures, and explicit `print()` stdout reporting.
- **Disjoint prompt evaluation:** Keep training prompt templates strictly disjoint from `data/sionnapybench.jsonl` to prevent train/test overlap.
