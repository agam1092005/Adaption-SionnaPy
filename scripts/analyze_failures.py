"""CPU-only failure and metrics analyzer for SionnaPyBench evaluation outputs."""

import json
from collections import Counter, defaultdict
from pathlib import Path

RESULTS_DIR = Path("results")
BASELINE_PATH = RESULTS_DIR / "baseline_qwen35_4b.json"
RUN1_PATH = RESULTS_DIR / "run1_qwen35_4b.json"
SUMMARY_PATH = RESULTS_DIR / "metrics_summary.json"


def summarize_run(records: list[dict]) -> dict:
    """Compute overall, per-category, passing task IDs, and failure statistics."""
    n = len(records)
    exec_passes = [r for r in records if r.get("exec_pass")]
    no_tf = [r for r in records if r.get("no_legacy_tf")]
    physics = [r for r in records if r.get("physics_sanity")]

    by_cat: dict[str, dict] = {}
    cat_groups = defaultdict(list)
    for r in records:
        cat_groups[r["category"]].append(r)

    for cat, items in cat_groups.items():
        passed = sum(1 for x in items if x.get("exec_pass"))
        total = len(items)
        by_cat[cat] = {
            "passed": passed,
            "total": total,
            "pass_rate": round(passed / total, 4) if total else 0.0,
        }

    exc_types: Counter[str] = Counter()
    exact_errors: Counter[str] = Counter()
    for r in records:
        if r.get("exec_pass"):
            continue
        tail = (r.get("output_tail") or "").strip()
        lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
        last_line = lines[-1] if lines else "EMPTY_OUTPUT"
        exc_type = last_line.split(":")[0].strip() if ":" in last_line else last_line[:60]
        exc_types[exc_type] += 1
        exact_errors[last_line] += 1

    return {
        "total_tasks": n,
        "exec_pass_count": len(exec_passes),
        "exec_pass_rate": round(len(exec_passes) / n, 4) if n else 0.0,
        "zero_legacy_tf_count": len(no_tf),
        "zero_legacy_tf_rate": round(len(no_tf) / n, 4) if n else 0.0,
        "valid_numeric_output_count": len(physics),
        "valid_numeric_output_rate": round(len(physics) / n, 4) if n else 0.0,
        "passing_task_ids": [r["id"] for r in exec_passes],
        "by_category": by_cat,
        "exception_types": dict(exc_types.most_common()),
        "top_exact_errors": [
            {"error": err, "count": cnt} for err, cnt in exact_errors.most_common(15)
        ],
    }


def main() -> None:
    baseline_data = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    run1_data = json.loads(RUN1_PATH.read_text(encoding="utf-8"))

    summary = {
        "baseline": summarize_run(baseline_data),
        "run1": summarize_run(run1_data),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    b = summary["baseline"]
    r1 = summary["run1"]

    print("## SionnaPyBench Metrics Summary\n")
    print("| Metric | Baseline (`Qwen/Qwen3.5-4B`) | Run 1 (Adapted) |")
    print("| :--- | :---: | :---: |")
    print(f"| Overall Exec Pass@1 | `{b['exec_pass_count']}/{b['total_tasks']} ({b['exec_pass_rate']*100:.1f}%)` | `{r1['exec_pass_count']}/{r1['total_tasks']} ({r1['exec_pass_rate']*100:.1f}%)` |")
    print(f"| Zero Legacy/TF Leakage | `{b['zero_legacy_tf_rate']*100:.1f}%` | `{r1['zero_legacy_tf_rate']*100:.1f}%` |")
    print(f"| Valid Numeric Output | `{b['valid_numeric_output_rate']*100:.1f}%` | `{r1['valid_numeric_output_rate']*100:.1f}%` |")

    print("\n### Category Breakdown\n")
    print("| Category | Baseline | Run 1 |")
    print("| :--- | :---: | :---: |")
    for cat, r1_cat in r1["by_category"].items():
        b_cat = b["by_category"].get(cat, {"passed": 0, "total": 0, "pass_rate": 0.0})
        print(
            f"| `{cat}` | `{b_cat['passed']}/{b_cat['total']} ({b_cat['pass_rate']*100:.1f}%)` "
            f"| `{r1_cat['passed']}/{r1_cat['total']} ({r1_cat['pass_rate']*100:.1f}%)` |"
        )

    print(f"\nPassing task IDs (Run 1): {r1['passing_task_ids']}")
    print("\n### Run 1 Exception Types")
    for k, v in r1["exception_types"].items():
        print(f"- `{k}`: {v}")

    print("\n### Top Run 1 Exact Errors")
    for item in r1["top_exact_errors"][:10]:
        print(f"- `{item['count']}x`: {item['error']}")

    print(f"\nWrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
