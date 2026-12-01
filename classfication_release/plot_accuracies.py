#!/usr/bin/env python3
"""
Plot validation top-1, top-5 accuracy, peak VRAM and runtime from experiment log.txt files.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_runs(root: Path):
    runs = []
    for log_path in sorted(root.rglob("log.txt")):
        epochs = []
        top1 = []
        top5 = []
        with log_path.open() as log_file:
            for line_number, line in enumerate(log_file, start=1):
                try:
                    record = json.loads(line)
                    epochs.append(record["epoch"])
                    top1.append(record["test_acc1"])
                    top5.append(record["test_acc5"])
                except (json.JSONDecodeError, KeyError, TypeError) as error:
                    print(f"Skipping {log_path}:{line_number}: {error}")

        if epochs:
            label = str(log_path.parent.relative_to(root))
            runs.append((label, epochs, top1, top5))
    return runs


def load_runtimes(root: Path):
    runs = []
    for summary_path in sorted(root.rglob("summary.json")):
        try:
            summary = json.loads(summary_path.read_text())
            runtime = float(summary["total_time_sec"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            print(f"Skipping {summary_path}: {error}")
            continue

        label = str(summary_path.parent.relative_to(root))
        runs.append((label, runtime / 3600))
    return runs


def load_peak_vram(root: Path):
    runs = []
    for summary_path in sorted(root.rglob("summary.json")):
        try:
            summary = json.loads(summary_path.read_text())
            peak_vram = float(summary["peak_vram_mb"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            print(f"Skipping {summary_path}: {error}")
            continue

        label = str(summary_path.parent.relative_to(root))
        runs.append((label, peak_vram))
    return runs


def plot_runtimes(runs, output: Path):
    labels, hours = zip(*runs)
    figure_width = max(10, len(labels) * 1.15)
    figure, axis = plt.subplots(figsize=(figure_width, 6))
    bars = axis.bar(range(len(labels)), hours, color="#3973ac")
    axis.set_title("Runtime por ablação")
    axis.set_xlabel("Experimento")
    axis.set_ylabel("Runtime (horas)")
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.grid(axis="y", alpha=0.25)
    axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_peak_vram(runs, output: Path):
    labels, memory_mb = zip(*runs)
    figure_width = max(10, len(labels) * 1.15)
    figure, axis = plt.subplots(figsize=(figure_width, 6))
    bars = axis.bar(range(len(labels)), memory_mb, color="#d97941")
    axis.set_title("Máximo de VRAM por ablação")
    axis.set_xlabel("Experimento")
    axis.set_ylabel("VRAM (MB)")
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.grid(axis="y", alpha=0.25)
    axis.bar_label(bars, fmt="%.0f", padding=3, fontsize=8)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"),
                        help="directory to scan recursively for log.txt (default: outputs)")
    parser.add_argument("--output", type=Path, default=None,
                        help="plot path (default: <root>/accuracy_by_epoch.png)")
    parser.add_argument("--runtime-output", type=Path, default=None,
                        help="runtime bar chart path (default: <root>/runtime_by_ablation.png)")
    parser.add_argument("--vram-output", type=Path, default=None,
                        help="peak VRAM bar chart path (default: <root>/peak_vram_by_ablation.png)")
    args = parser.parse_args()

    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f"log root is not a directory: {root}")

    accuracy_runs = load_runs(root)
    if accuracy_runs:
        figure, axes = plt.subplots(1, 2, figsize=(15, 6), sharex=True)
        for label, epochs, top1, top5 in accuracy_runs:
            axes[0].plot(epochs, top1, marker=".", linewidth=1.5, label=label)
            axes[1].plot(epochs, top5, marker=".", linewidth=1.5, label=label)

        for axis, title in zip(axes, ("Top-1 accuracy", "Top-5 accuracy")):
            axis.set_title(title)
            axis.set_xlabel("Epoch")
            axis.set_ylabel("Accuracy (%)")
            axis.grid(True, alpha=0.25)
            axis.legend(fontsize="small")

        figure.tight_layout()
        accuracy_output = args.output or (root / "accuracy_by_epoch.png")
        accuracy_output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(accuracy_output, dpi=160, bbox_inches="tight")
        plt.close(figure)
        print(f"Plotted accuracy for {len(accuracy_runs)} run(s) to {accuracy_output}")
    else:
        print(f"No logs with test_acc1 and test_acc5 found under {root}")

    runtime_runs = load_runtimes(root)
    if not runtime_runs:
        parser.error(f"no summary.json files with total_time_sec found under {root}")
    runtime_output = args.runtime_output or (root / "runtime_by_ablation.png")
    plot_runtimes(runtime_runs, runtime_output)
    print(f"Plotted runtime for {len(runtime_runs)} run(s) to {runtime_output}")

    vram_runs = load_peak_vram(root)
    if not vram_runs:
        parser.error(f"no summary.json files with peak_vram_mb found under {root}")
    vram_output = args.vram_output or (root / "peak_vram_by_ablation.png")
    plot_peak_vram(vram_runs, vram_output)
    print(f"Plotted peak VRAM for {len(vram_runs)} run(s) to {vram_output}")


if __name__ == "__main__":
    main()