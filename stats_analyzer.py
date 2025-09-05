"""
Compute average prompt and response lengths for preference datasets.

Scans both real and synthetic datasets and writes JSON/text reports
under data/analysis with filenames stats_report_*.
"""
import os
import json
from datetime import datetime
from typing import Dict, Any, List, Tuple

from utils import load_json, save_json


def word_count(text: str) -> int:
    if not text:
        return 0
    return len(text.split())


def collect_stats(records: List[Dict[str, Any]]) -> Dict[str, float]:
    n = len(records)
    if n == 0:
        return {
            "n_examples": 0,
            "prompt_chars_avg": 0.0,
            "prompt_words_avg": 0.0,
            "response0_chars_avg": 0.0,
            "response0_words_avg": 0.0,
            "response1_chars_avg": 0.0,
            "response1_words_avg": 0.0,
            "responses_chars_avg": 0.0,
            "responses_words_avg": 0.0,
        }

    sum_prompt_chars = 0
    sum_prompt_words = 0
    sum_r0_chars = 0
    sum_r0_words = 0
    sum_r1_chars = 0
    sum_r1_words = 0

    for ex in records:
        p = ex.get("prompt", "") or ""
        r0 = ex.get("response_0", "") or ""
        r1 = ex.get("response_1", "") or ""

        sum_prompt_chars += len(p)
        sum_prompt_words += word_count(p)
        sum_r0_chars += len(r0)
        sum_r0_words += word_count(r0)
        sum_r1_chars += len(r1)
        sum_r1_words += word_count(r1)

    # Averages per example
    prompt_chars_avg = sum_prompt_chars / float(n)
    prompt_words_avg = sum_prompt_words / float(n)
    r0_chars_avg = sum_r0_chars / float(n)
    r0_words_avg = sum_r0_words / float(n)
    r1_chars_avg = sum_r1_chars / float(n)
    r1_words_avg = sum_r1_words / float(n)

    # Average response length combining both responses (mean of r0 and r1 per example)
    responses_chars_avg = (r0_chars_avg + r1_chars_avg) / 2.0
    responses_words_avg = (r0_words_avg + r1_words_avg) / 2.0

    return {
        "n_examples": n,
        "prompt_chars_avg": prompt_chars_avg,
        "prompt_words_avg": prompt_words_avg,
        "response0_chars_avg": r0_chars_avg,
        "response0_words_avg": r0_words_avg,
        "response1_chars_avg": r1_chars_avg,
        "response1_words_avg": r1_words_avg,
        "responses_chars_avg": responses_chars_avg,
        "responses_words_avg": responses_words_avg,
    }


def infer_dataset_name(filepath: str, records: List[Dict[str, Any]]) -> str:
    # Prefer metadata if present
    meta_name = None
    for ex in records:
        meta = ex.get("metadata") or {}
        src = meta.get("source_dataset")
        if src:
            meta_name = src
            break
    if meta_name:
        return meta_name
    # Fallback to filename pattern
    base = os.path.basename(filepath)
    # Handle common filename patterns
    if base.startswith("real_data_"):
        # e.g., real_data_helpsteer_50examples_... => helpsteer
        parts = base.split("_")
        if len(parts) >= 3:
            return parts[2]
    if base.startswith("synthetic_dataset_"):
        return "synthetic"
    return base


def main() -> Tuple[Dict[str, Any], str, str]:
    real_dir = os.path.join("data", "datasets", "real")
    synthetic_dir = os.path.join("data", "datasets", "synthetic")
    analysis_dir = os.path.join("data", "analysis")
    os.makedirs(analysis_dir, exist_ok=True)

    # Collect dataset JSON files from both real and synthetic
    files: List[Tuple[str, str]] = []  # (kind, path)
    if os.path.isdir(real_dir):
        for name in os.listdir(real_dir):
            if name.endswith(".json"):
                files.append(("real", os.path.join(real_dir, name)))
    if os.path.isdir(synthetic_dir):
        for name in os.listdir(synthetic_dir):
            if name.endswith(".json"):
                files.append(("synthetic", os.path.join(synthetic_dir, name)))

    results: Dict[str, Any] = {}
    for kind, path in sorted(files, key=lambda kv: kv[1]):
        records = load_json(path) or []
        ds_name = infer_dataset_name(path, records)
        stats = collect_stats(records)
        results[ds_name] = {
            "file": path,
            "kind": kind,
            "stats": stats,
        }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_out = os.path.join(analysis_dir, f"stats_report_{timestamp}.json")
    text_out = os.path.join(analysis_dir, f"stats_report_{timestamp}.txt")

    # Save JSON
    save_json({"datasets": results, "generated_at": datetime.now().isoformat()}, json_out)

    # Save text report
    lines = []
    lines.append("=" * 60)
    lines.append("DATASET STATS REPORT")
    lines.append("=" * 60)
    for ds, info in results.items():
        s = info["stats"]
        lines.append(f"Dataset: {ds} ({info['kind']})")
        lines.append(f"  File: {info['file']}")
        lines.append(f"  Examples: {s['n_examples']}")
        lines.append(f"  Prompt avg: {s['prompt_words_avg']:.1f} words, {s['prompt_chars_avg']:.1f} chars")
        lines.append(f"  Response0 avg: {s['response0_words_avg']:.1f} words, {s['response0_chars_avg']:.1f} chars")
        lines.append(f"  Response1 avg: {s['response1_words_avg']:.1f} words, {s['response1_chars_avg']:.1f} chars")
        lines.append(f"  Responses avg (both): {s['responses_words_avg']:.1f} words, {s['responses_chars_avg']:.1f} chars")
        lines.append("")
    with open(text_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return results, json_out, text_out


if __name__ == "__main__":
    main()
