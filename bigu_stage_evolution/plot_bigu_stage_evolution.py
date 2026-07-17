#!/usr/bin/env python3
"""Plot BIGU stage evolution from fixed experimental results."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
MPL_CACHE_DIR = SCRIPT_DIR / "figures" / ".matplotlib-cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR.resolve()))

import matplotlib.pyplot as plt


STAGES = ("coarse", "stage1", "final")
STAGE_POINTS = {"coarse": 512, "stage1": 1024, "final": 2048}
STAGE_LABELS = [
    "Coarse\n$\\mathcal{P}^{c}_{512}$",
    "Stage 1\n$\\mathcal{P}^{1}_{1024}$",
    "Final\n$\\mathcal{P}^{com}_{2048}$",
]

SHOW_FULL_GAINS = True
OUTPUT_DIR = SCRIPT_DIR / "figures"
X_OFFSETS = {
    "Conventional Upsampling": 0.0,
    "w/o Multi-scale Image Guidance": 0.0,
    "Full BIGU": 0.0,
}

VariantData = Dict[str, Dict[str, object]]
OffsetMap = Mapping[str, Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]]


def get_experiment_data() -> VariantData:
    return {
        "Conventional Upsampling": {
            "model_file": "model3.py",
            "color": "#4C72B0",
            "linestyle": "--",
            "marker": "s",
            "linewidth": 2.0,
            "markersize": 7,
            "zorder": 3,
            "cd": [1.366, 1.108, 0.741],
            "fscore": [0.731, 0.835, 0.939],
        },
        "w/o Multi-scale Image Guidance": {
            "model_file": "model1.py",
            "color": "#DD8452",
            "linestyle": "-.",
            "marker": "^",
            "linewidth": 2.0,
            "markersize": 7,
            "zorder": 4,
            "cd": [1.411, 1.006, 0.673],
            "fscore": [0.723, 0.867, 0.954],
        },
        "Full BIGU": {
            "model_file": "model.py",
            "color": "#55A868",
            "linestyle": "-",
            "marker": "o",
            "linewidth": 2.8,
            "markersize": 8,
            "zorder": 6,
            "cd": [1.399, 0.990, 0.634],
            "fscore": [0.727, 0.872, 0.961],
        },
    }


def get_full_model_gains() -> Dict[str, float]:
    return {
        "cd_coarse_to_stage1": -29.21,
        "cd_stage1_to_final": -36.03,
        "fscore_coarse_to_stage1": 19.97,
        "fscore_stage1_to_final": 10.20,
    }


def validate_experiment_data(data: VariantData) -> None:
    expected_variants = [
        "Conventional Upsampling",
        "w/o Multi-scale Image Guidance",
        "Full BIGU",
    ]
    if list(data.keys()) != expected_variants:
        raise ValueError(f"Unexpected variant order: {list(data.keys())}")
    if data["Conventional Upsampling"]["model_file"] != "model3.py":
        raise ValueError("Conventional Upsampling must correspond to model3.py")
    if data["w/o Multi-scale Image Guidance"]["model_file"] != "model1.py":
        raise ValueError("w/o Multi-scale Image Guidance must correspond to model1.py")
    if data["Full BIGU"]["model_file"] != "model.py":
        raise ValueError("Full BIGU must correspond to model.py")

    for variant, values in data.items():
        for metric in ("cd", "fscore"):
            metric_values = values[metric]
            if not isinstance(metric_values, list) or len(metric_values) != len(STAGES):
                raise ValueError(f"{variant} {metric} must contain exactly three values")
            for value in metric_values:
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"{variant} {metric} contains a non-finite value: {value}")
                if metric == "cd" and value <= 0:
                    raise ValueError(f"{variant} CD must be positive, got {value}")
                if metric == "fscore" and not 0 <= value <= 1:
                    raise ValueError(f"{variant} F-score must be in [0, 1], got {value}")

    full_cd = data["Full BIGU"]["cd"]
    full_f = data["Full BIGU"]["fscore"]
    if full_cd[-1] != 0.634:
        raise ValueError(f"Full BIGU final CD must be 0.634, got {full_cd[-1]}")
    if full_f[-1] != 0.961:
        raise ValueError(f"Full BIGU final F-score must be 0.961, got {full_f[-1]}")


def save_data_csv(data: VariantData, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "bigu_stage_evolution_data.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["variant", "model_file", "stage", "num_points", "cd", "fscore"],
        )
        writer.writeheader()
        for variant, values in data.items():
            for idx, stage in enumerate(STAGES):
                writer.writerow(
                    {
                        "variant": variant,
                        "model_file": values["model_file"],
                        "stage": stage,
                        "num_points": STAGE_POINTS[stage],
                        "cd": f"{values['cd'][idx]:.3f}",
                        "fscore": f"{values['fscore'][idx]:.3f}",
                    }
                )
    return path


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def style_axis(ax: plt.Axes, ylabel: str, ylim: Tuple[float, float]) -> None:
    ax.set_xticks(range(len(STAGES)))
    ax.set_xticklabels(STAGE_LABELS)
    ax.set_xlim(-0.12, len(STAGES) - 1 + 0.12)
    ax.set_xlabel("Refinement Stage")
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", direction="out")


def plot_metric_lines(
    ax: plt.Axes,
    data: VariantData,
    metric: str,
) -> List[plt.Line2D]:
    handles: List[plt.Line2D] = []
    for variant, values in data.items():
        x = [idx + X_OFFSETS[variant] for idx in range(len(STAGES))]
        line, = ax.plot(
            x,
            values[metric],
            label=variant,
            color=values["color"],
            linestyle=values["linestyle"],
            marker=values["marker"],
            linewidth=values["linewidth"],
            markersize=values["markersize"],
            markeredgecolor="white",
            markeredgewidth=1.0,
            zorder=values["zorder"],
        )
        handles.append(line)
    return handles


def annotate_values(
    ax: plt.Axes,
    data: VariantData,
    metric: str,
    offsets: OffsetMap,
) -> None:
    for variant, values in data.items():
        color = values["color"]
        for idx, value in enumerate(values[metric]):
            ax.annotate(
                f"{value:.3f}",
                xy=(idx + X_OFFSETS[variant], value),
                xytext=offsets[variant][idx],
                textcoords="offset points",
                ha="center",
                va="center",
                color=color,
                fontsize=8.8,
                bbox={
                    "boxstyle": "round,pad=0.08",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.86,
                },
                zorder=10,
            )


def annotate_full_model_gains(
    ax: plt.Axes,
    full_values: Iterable[float],
    labels: Tuple[str, str],
    color: str,
    y_offsets: Tuple[float, float],
) -> None:
    values = list(full_values)
    for idx, label in enumerate(labels):
        x_mid = idx + 0.5 + X_OFFSETS["Full BIGU"]
        y_mid = (values[idx] + values[idx + 1]) / 2.0 + y_offsets[idx]
        ax.text(
            x_mid,
            y_mid,
            label,
            ha="center",
            va="center",
            fontsize=8.5,
            color=color,
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
            },
            zorder=11,
        )


def plot_cd_evolution(
    ax: plt.Axes,
    data: VariantData,
    show_gains: bool,
) -> List[plt.Line2D]:
    ax.set_title("(a) Chamfer Distance Evolution")
    handles = plot_metric_lines(ax, data, "cd")
    style_axis(ax, r"CD ($\times 10^{3}$) $\downarrow$", (0.60, 1.43))
    cd_offsets: OffsetMap = {
        "Conventional Upsampling": ((18, -25), (22, 14), (24, 15)),
        "w/o Multi-scale Image Guidance": ((-6, 20), (-42, 19), (-34, 15)),
        "Full BIGU": ((38, -2), (34, -18), (38, -8)),
    }
    annotate_values(ax, data, "cd", cd_offsets)
    if show_gains:
        annotate_full_model_gains(
            ax,
            data["Full BIGU"]["cd"],
            (r"$-29.21\%$", r"$-36.03\%$"),
            data["Full BIGU"]["color"],
            (0.085, 0.070),
        )
    return handles


def plot_fscore_evolution(
    ax: plt.Axes,
    data: VariantData,
    show_gains: bool,
) -> List[plt.Line2D]:
    ax.set_title("(b) F-score Evolution")
    handles = plot_metric_lines(ax, data, "fscore")
    style_axis(ax, r"F-score@0.001 $\uparrow$", (0.710, 0.970))
    fscore_offsets: OffsetMap = {
        "Conventional Upsampling": ((24, 19), (0, -19), (28, -17)),
        "w/o Multi-scale Image Guidance": ((-22, -3), (-42, -20), (-44, 11)),
        "Full BIGU": ((48, 0), (38, 17), (42, 18)),
    }
    annotate_values(ax, data, "fscore", fscore_offsets)
    if show_gains:
        annotate_full_model_gains(
            ax,
            data["Full BIGU"]["fscore"],
            (r"$+19.97\%$", r"$+10.20\%$"),
            data["Full BIGU"]["color"],
            (-0.050, -0.040),
        )
    return handles


def plot_stage_evolution(
    data: VariantData,
    output_dir: Path,
    show_gains: bool,
) -> Tuple[Path, Path]:
    configure_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 6.2), dpi=300)
    handles = plot_cd_evolution(axes[0], data, show_gains)
    plot_fscore_evolution(axes[1], data, show_gains)
    fig.legend(
        handles,
        list(data.keys()),
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.985),
    )
    fig.subplots_adjust(
        left=0.095,
        right=0.985,
        bottom=0.15,
        top=0.84,
        wspace=0.34,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "bigu_stage_evolution.pdf"
    png_path = output_dir / "bigu_stage_evolution.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.08,
        facecolor="white",
        transparent=False,
    )
    plt.close(fig)
    return pdf_path, png_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create the BIGU stage evolution AB figure from fixed data."
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR),
        help="Directory for PDF, PNG, and CSV outputs.",
    )
    parser.add_argument(
        "--no-gain-labels",
        action="store_true",
        help="Disable Full BIGU stage-gain labels inside the figure.",
    )
    return parser.parse_args()


def print_data(data: VariantData) -> None:
    print("Experiment data:")
    for variant, values in data.items():
        print(f"{variant} ({values['model_file']}):")
        print(f"  CD: {values['cd']}")
        print(f"  F-score: {values['fscore']}")


def print_gains(gains: Mapping[str, float]) -> None:
    print("\nFull BIGU stage gains:")
    print(f"CD coarse -> stage1: {abs(gains['cd_coarse_to_stage1']):.2f}% reduction")
    print(f"CD stage1 -> final: {abs(gains['cd_stage1_to_final']):.2f}% reduction")
    print(
        f"F-score coarse -> stage1: {gains['fscore_coarse_to_stage1']:.2f}% improvement"
    )
    print(
        f"F-score stage1 -> final: {gains['fscore_stage1_to_final']:.2f}% improvement"
    )


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    data = get_experiment_data()
    gains = get_full_model_gains()
    validate_experiment_data(data)
    csv_path = save_data_csv(data, output_dir)
    pdf_path, png_path = plot_stage_evolution(
        data,
        output_dir,
        show_gains=SHOW_FULL_GAINS and not args.no_gain_labels,
    )

    print_data(data)
    print_gains(gains)
    print("\nSaved:")
    print(pdf_path)
    print(png_path)
    print(csv_path)


if __name__ == "__main__":
    main()
