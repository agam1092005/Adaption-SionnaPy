"""Standalone SionnaPyBench execution evaluator for Qwen3.5-4B (base or LoRA-adapted)."""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

SYSTEM_PROMPT = (
    "You are an expert 6G wireless communications engineer specializing in NVIDIA Sionna 2.2.1 (PyTorch). "
    "Write complete, self-contained, executable Python code using `import torch` and `import sionna.phy`. "
    "Never use TensorFlow or deprecated Sionna 1.x APIs. Return only Python code inside a ```python block."
)


def extract_code(text: str) -> str:
    """Strip optional reasoning tags and extract the Python code block."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"```python\s*(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    text = re.sub(r"^```(?:python)?\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


def grade_script(code: str, timeout: int = 35) -> dict:
    """Execute generated code in an isolated subprocess and compute benchmark metrics."""
    no_tf = ("tensorflow" not in code) and ("tf." not in code)
    uses_phy = ("sionna.phy" in code) and ("torch" in code)

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
        tmp.write(code)
        tmp_path = tmp.name

    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        passed = proc.returncode == 0
        out = (proc.stdout + "\n" + proc.stderr).strip()
        has_valid_num = (
            passed
            and bool(re.search(r"-?\d+\.\d+|\(\d+", proc.stdout))
            and ("nan" not in proc.stdout.lower())
        )
    except subprocess.TimeoutExpired:
        passed, has_valid_num, out = False, False, "TIMEOUT"
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return {
        "exec_pass": passed,
        "no_legacy_tf": no_tf and uses_phy,
        "physics_sanity": has_valid_num,
        "output_tail": out[-400:],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Qwen3.5-4B / LoRA adapter on SionnaPyBench.")
    parser.add_argument("--bench", type=Path, default=Path("data/sionnapybench.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("results/run1_qwen35_4b.json"))
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument(
        "--adapter",
        type=str,
        default="agam1092005/adaption_sionna_phy_tutorials_docs",
        help="HF adapter repo or local path; pass empty string for base-only eval.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=1400)
    parser.add_argument("--timeout", type=int, default=35)
    args = parser.parse_args()

    tasks = [
        json.loads(line)
        for line in args.bench.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Resume from existing checkpoint file if present
    results: list[dict] = []
    done_ids: set[str] = set()
    if args.out.exists():
        results = json.loads(args.out.read_text(encoding="utf-8"))
        done_ids = {r["id"] for r in results}
        print(f"Resuming from {args.out}: {len(done_ids)}/{len(tasks)} tasks already completed.")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base_model, dtype=torch.float16, device_map={"": "cuda:0"}
    )

    if args.adapter:
        w_before = model.model.language_model.layers[0].mlp.gate_proj.weight.detach().clone()
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
        w_after = model.model.language_model.layers[0].mlp.gate_proj.weight.detach()
        delta = (w_after - w_before).abs().max().item()
        assert delta > 0, "LoRA weights did not merge! Check model class (use AutoModelForImageTextToText)."
        print(f"Merged LoRA adapter '{args.adapter}' (layer 0 gate_proj max delta: {delta:.6f}).")

    model.eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(tasks, 1):
        if item["id"] in done_ids:
            continue

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item["prompt"]},
        ]
        try:
            prompt_str = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

        inputs = tokenizer(prompt_str, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)

        reply = tokenizer.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        code = extract_code(reply)
        metrics = grade_script(code, timeout=args.timeout)
        results.append({**item, **metrics, "generated_code": code})

        # Checkpoint after every prompt
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")

        if idx % 10 == 0 or idx == len(tasks):
            pass_so_far = sum(r["exec_pass"] for r in results)
            print(f"[{len(results)}/{len(tasks)}] Exec Pass@1: {pass_so_far}/{len(results)} ({pass_so_far / len(results):.1%})")

    n = len(results)
    print(f"\n=== SUMMARY ({args.out.name}) ===")
    print(f"Overall Exec Pass@1:    {sum(r['exec_pass'] for r in results)/n:.1%} ({sum(r['exec_pass'] for r in results)}/{n})")
    print(f"Zero Legacy/TF Leakage: {sum(r['no_legacy_tf'] for r in results)/n:.1%}")
    print(f"Valid Numeric Output:   {sum(r['physics_sanity'] for r in results)/n:.1%}")

    by_cat = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r["exec_pass"])
    for cat, vals in by_cat.items():
        print(f"  {cat:25s}: {sum(vals)}/{len(vals)} ({sum(vals)/len(vals):.1%})")


if __name__ == "__main__":
    main()
