#!/usr/bin/env python3
"""Combine summary.json files from numbered ablation run directories."""

import argparse
import csv
import json
import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_DIRECTORY = re.compile(r"^\d{2}_")
FIELDS = [
    "run",
    "model",
    "data_set",
    "input_size",
    "epochs",
    "batch_size",
    "max_accuracy",
    "n_parameters",
    "total_flops",
    "total_time_sec",
    "peak_vram_mb",
    "attn_mode",
    "stage_attn",
    "kernel_fn",
    "use_lepe",
    "use_gate",
    "use_rope",
    "use_cpe",
    "norm_type",
    "subconv",
]


def load_summaries(root):
    summaries = []
    for run_dir in sorted(root.iterdir()):
        summary_path = run_dir / "summary.json"
        if not RUN_DIRECTORY.match(run_dir.name) or not summary_path.is_file():
            continue

        try:
            summary = json.loads(summary_path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            raise SystemExit(f"Could not read {summary_path}: {error}") from error

        ablation = summary.get("ablation", {})
        row = {field: summary.get(field) for field in FIELDS}
        row["run"] = run_dir.name
        for field in FIELDS:
            if field in ablation:
                row[field] = ablation[field]
        summaries.append(row)

    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT / "outputs",
        help="Directory containing numbered ablation run folders (default: outputs).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Where to write the combined files (default: the input root).",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    output_dir = (args.output_dir or root).resolve()

    if not root.is_dir():
        parser.error(f"input directory does not exist: {root}")

    rows = load_summaries(root)
    if not rows:
        parser.error(f"no numbered ablation summary.json files found under {root}")

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "ablation_summaries.json"
    csv_path = output_dir / "ablation_summaries.csv"

    json_path.write_text(json.dumps(rows, indent=2) + "\n")
    with csv_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Aggregated {len(rows)} runs")
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")


if __name__ == "__main__":
    main()