#!/usr/bin/env python3
"""
Analyze visible/missing GT region coverage of UPINet coarse-generator branches.

Important interpretation:
  - *_part.ply is the raw incomplete input and is used only to split GT into
    visible and missing regions. It is not plotted as a branch.
  - Part-FPS is read from *_part_points.ply.
  - Prediction-All is the direct concatenation of I1/I2/I3 points. It keeps the
    real 3-scale candidate budget, normally 1536 points, without FPS, sampling,
    truncation, padding, voxelization, or deduplication.
  - Branch point counts are intentionally different. Prediction-All measures
    joint multi-scale candidate coverage, not equal-budget efficiency.

Examples:
  python analyze_branch_region_coverage.py \
      --root /data/student/daihaotian/upinet_coarse_branches \
      --output-dir ./branch_coverage_results

  python analyze_branch_region_coverage.py \
      --root /data/student/daihaotian/upinet_coarse_branches \
      --output-dir ./branch_coverage_results \
      --visible-factor 2.5 \
      --coverage-factor 2.0 \
      --normalize none \
      --seed 42 \
      --annotate

  python analyze_branch_region_coverage.py \
      --root /data/student/daihaotian/upinet_coarse_branches \
      --output-dir ./branch_coverage_results_joint \
      --normalize joint \
      --annotate

  python analyze_branch_region_coverage.py \
      --root /data/student/daihaotian/upinet_coarse_branches \
      --output-dir ./branch_coverage_results \
      --no-per-category

  python analyze_branch_region_coverage.py \
      --root /data/student/daihaotian/upinet_coarse_branches \
      --output-dir ./branch_coverage_results \
      --save-debug-stats \
      --log-level DEBUG
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

try:
    import open3d as o3d
except ImportError:
    o3d = None

try:
    from plyfile import PlyData
except ImportError:
    PlyData = None


BRANCH_SUFFIXES = {
    "Part-FPS": "_part_points.ply",
    "External": "_external_points.ply",
    "Prediction-I1": "_I1_points.ply",
    "Prediction-I2": "_I2_points.ply",
    "Prediction-I3": "_I3_points.ply",
    "Fused coarse": "_x_coarse_out.ply",
}

BRANCH_ORDER = [
    "Part-FPS",
    "External",
    "Prediction-I1",
    "Prediction-I2",
    "Prediction-I3",
    "Prediction-All",
    "Fused coarse",
]

PLOT_BRANCH_ORDER = [
    "External",
    "Prediction-I1",
    "Prediction-I2",
    "Prediction-I3",
    "Prediction-All",
    "Fused coarse",
]

PLOT_BRANCH_LABELS = {
    "External": r"Img $\mathcal{P}^{img}$",
    "Prediction-I1": r"Pred-0 $\mathcal{P}^{pre}_{0}$",
    "Prediction-I2": r"Pred-1 $\mathcal{P}^{pre}_{1}$",
    "Prediction-I3": r"Pred-2 $\mathcal{P}^{pre}_{2}$",
    "Prediction-All": r"Pred-All $\mathcal{P}^{pre}_{all}$",
    "Fused coarse": r"Coarse $\mathcal{P}^{c}$",
}

PREDICTION_BRANCHES = [
    "Prediction-I1",
    "Prediction-I2",
    "Prediction-I3",
]

PREDICTION_ALL_STANDARD_COUNT = 1536
DIRECT_BRANCH_ORDER = [
    "Part-FPS",
    "External",
    "Prediction-I1",
    "Prediction-I2",
    "Prediction-I3",
    "Fused coarse",
]

PLOT_COLORS = {
    "Visible region": "#4C78A8",
    "Missing region": "#D68A3A",
}
PLOT_HATCHES = {
    "Visible region": "//",
    "Missing region": "\\\\",
}


@dataclass
class SampleRecord:
    category: str
    sample_id: str
    directory: Path
    prefix: str
    raw_partial_path: Path
    gt_path: Path
    branch_paths: dict[str, Path]


LOGGER = logging.getLogger("branch_region_coverage")


def setup_logging(log_level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(levelname)s: %(message)s",
    )


def load_point_cloud(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(str(path))

    if o3d is not None:
        pcd = o3d.io.read_point_cloud(str(path))
        points = np.asarray(pcd.points)
    elif PlyData is not None:
        ply = PlyData.read(str(path))
        vertex = ply["vertex"]
        points = np.column_stack([vertex["x"], vertex["y"], vertex["z"]])
    else:
        raise RuntimeError(
            "Neither open3d nor plyfile is installed. Install one of them with:\n"
            "pip install open3d\n"
            "or:\n"
            "pip install plyfile"
        )

    return np.asarray(points, dtype=np.float64)


def validate_points(points: np.ndarray, name: str) -> bool:
    if points is None:
        LOGGER.warning("%s is None", name)
        return False
    if not isinstance(points, np.ndarray):
        LOGGER.warning("%s is not a NumPy array", name)
        return False
    if points.ndim != 2:
        LOGGER.warning("%s is not 2D: shape=%s", name, points.shape)
        return False
    if points.shape[1] != 3:
        LOGGER.warning("%s does not have 3 coordinate columns: shape=%s", name, points.shape)
        return False
    if points.shape[0] <= 0:
        LOGGER.warning("%s has no points", name)
        return False
    if np.isnan(points).any():
        LOGGER.warning("%s contains NaN", name)
        return False
    if np.isinf(points).any():
        LOGGER.warning("%s contains Inf", name)
        return False
    return True


def discover_samples(root: Path) -> list[SampleRecord]:
    samples: list[SampleRecord] = []
    for raw_partial_path in sorted(root.rglob("*_part.ply")):
        if not raw_partial_path.name.endswith("_part.ply"):
            continue

        prefix = raw_partial_path.name[: -len("_part.ply")]
        rel_parent = raw_partial_path.parent.relative_to(root)
        category = rel_parent.parts[0] if rel_parent.parts else raw_partial_path.parent.name
        branch_paths = {
            branch: raw_partial_path.parent / f"{prefix}{suffix}"
            for branch, suffix in BRANCH_SUFFIXES.items()
        }
        samples.append(
            SampleRecord(
                category=category,
                sample_id=prefix,
                directory=raw_partial_path.parent,
                prefix=prefix,
                raw_partial_path=raw_partial_path,
                gt_path=raw_partial_path.parent / f"{prefix}_gt.ply",
                branch_paths=branch_paths,
            )
        )

    return samples


def joint_normalize_sample(
    gt_points: np.ndarray,
    point_sets: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    center = gt_points.mean(axis=0, keepdims=True)
    gt_centered = gt_points - center
    scale = np.max(np.linalg.norm(gt_centered, axis=1))
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError(f"Invalid joint normalization scale: {scale}")

    normalized_gt = gt_centered / scale
    normalized_sets = {
        name: (points - center) / scale
        for name, points in point_sets.items()
    }
    return normalized_gt, normalized_sets


def compute_gt_spacing(gt_points: np.ndarray) -> float:
    if gt_points.shape[0] < 2:
        raise ValueError("GT point cloud must contain at least 2 points")

    tree = cKDTree(gt_points)
    distances, _indices = tree.query(gt_points, k=2)
    nearest_nonself = distances[:, 1]
    spacing = float(np.median(nearest_nonself))
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError(f"Invalid GT spacing: {spacing}")
    return spacing


def split_visible_missing_gt(
    gt_points: np.ndarray,
    raw_partial_points: np.ndarray,
    tau_visible: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tree_partial = cKDTree(raw_partial_points)
    distances, _indices = tree_partial.query(gt_points, k=1)
    visible_mask = distances <= tau_visible
    visible_gt = gt_points[visible_mask]
    missing_gt = gt_points[~visible_mask]
    return visible_gt, missing_gt, distances


def compute_region_coverage(
    branch_points: np.ndarray,
    visible_gt: np.ndarray,
    missing_gt: np.ndarray,
    tau_coverage: float,
) -> tuple[float, float]:
    tree_branch = cKDTree(branch_points)
    visible_distances, _ = tree_branch.query(visible_gt, k=1)
    missing_distances, _ = tree_branch.query(missing_gt, k=1)

    visible_coverage = float(np.mean(visible_distances <= tau_coverage))
    missing_coverage = float(np.mean(missing_distances <= tau_coverage))
    return visible_coverage, missing_coverage


def build_prediction_all(
    prediction_i1: np.ndarray,
    prediction_i2: np.ndarray,
    prediction_i3: np.ndarray,
) -> np.ndarray:
    return np.concatenate(
        [
            prediction_i1,
            prediction_i2,
            prediction_i3,
        ],
        axis=0,
    )


def make_invalid_record(
    sample: SampleRecord,
    branch: str,
    reason: str,
    missing_file: str = "",
    exception_message: str = "",
) -> dict:
    return {
        "category": sample.category,
        "sample_id": sample.sample_id,
        "branch": branch,
        "reason": reason,
        "missing_file": missing_file,
        "exception_message": exception_message,
    }


def load_valid_points(
    path: Path,
    name: str,
    sample: SampleRecord,
    invalid_records: list[dict],
    branch: str,
    required: bool = False,
) -> Optional[np.ndarray]:
    if not path.exists():
        LOGGER.warning("missing %s file: %s", name, path)
        invalid_records.append(
            make_invalid_record(
                sample=sample,
                branch=branch,
                reason="missing_file",
                missing_file=str(path),
            )
        )
        if required:
            LOGGER.warning("required file missing for sample %s: %s", sample.sample_id, path)
        return None

    try:
        points = load_point_cloud(path)
    except Exception as exc:
        LOGGER.warning("failed to load %s for sample %s: %s", name, sample.sample_id, exc)
        invalid_records.append(
            make_invalid_record(
                sample=sample,
                branch=branch,
                reason="load_failed",
                missing_file=str(path),
                exception_message=str(exc),
            )
        )
        return None

    if not validate_points(points, f"{sample.sample_id}:{name}"):
        invalid_records.append(
            make_invalid_record(
                sample=sample,
                branch=branch,
                reason="invalid_points",
                missing_file=str(path),
            )
        )
        return None

    return points


def make_sample_record_row(
    sample: SampleRecord,
    branch: str,
    branch_points: np.ndarray,
    gt_points: np.ndarray,
    raw_partial_points: np.ndarray,
    visible_gt: np.ndarray,
    missing_gt: np.ndarray,
    gt_spacing: float,
    tau_visible: float,
    tau_coverage: float,
    visible_coverage: float,
    missing_coverage: float,
    args: argparse.Namespace,
    is_concatenated_branch: bool = False,
    source_counts: Optional[tuple[int, int, int]] = None,
) -> dict:
    if source_counts is None:
        source_counts = (np.nan, np.nan, np.nan)

    return {
        "category": sample.category,
        "sample_id": sample.sample_id,
        "branch": branch,
        "branch_point_count": int(branch_points.shape[0]),
        "gt_point_count": int(gt_points.shape[0]),
        "raw_partial_point_count": int(raw_partial_points.shape[0]),
        "visible_gt_count": int(visible_gt.shape[0]),
        "missing_gt_count": int(missing_gt.shape[0]),
        "gt_spacing": gt_spacing,
        "visible_factor": args.visible_factor,
        "coverage_factor": args.coverage_factor,
        "tau_visible": tau_visible,
        "tau_coverage": tau_coverage,
        "visible_coverage": visible_coverage,
        "missing_coverage": missing_coverage,
        "is_concatenated_branch": bool(is_concatenated_branch),
        "source_point_count_i1": source_counts[0],
        "source_point_count_i2": source_counts[1],
        "source_point_count_i3": source_counts[2],
        "normalize_mode": args.normalize,
        "valid": True,
    }


def process_sample(
    sample: SampleRecord,
    args: argparse.Namespace,
) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    invalid_records: list[dict] = []

    gt_points = load_valid_points(
        sample.gt_path, "GT", sample, invalid_records, "sample", required=True
    )
    raw_partial_points = load_valid_points(
        sample.raw_partial_path, "raw_partial_part", sample, invalid_records, "sample", required=True
    )
    if gt_points is None or raw_partial_points is None:
        return rows, invalid_records

    branch_points_by_name: dict[str, np.ndarray] = {}
    loaded_prediction_points: dict[str, np.ndarray] = {}

    for branch in DIRECT_BRANCH_ORDER:
        points = load_valid_points(
            sample.branch_paths[branch],
            branch,
            sample,
            invalid_records,
            branch,
        )
        if points is None:
            continue
        branch_points_by_name[branch] = points
        if branch in PREDICTION_BRANCHES:
            loaded_prediction_points[branch] = points

    if args.normalize == "joint":
        point_sets = {"raw_partial": raw_partial_points}
        point_sets.update(branch_points_by_name)
        try:
            gt_points, normalized_sets = joint_normalize_sample(gt_points, point_sets)
        except Exception as exc:
            LOGGER.warning("skip sample %s because joint normalization failed: %s", sample.sample_id, exc)
            invalid_records.append(
                make_invalid_record(
                    sample=sample,
                    branch="sample",
                    reason="joint_normalize_failed",
                    exception_message=str(exc),
                )
            )
            return rows, invalid_records

        raw_partial_points = normalized_sets["raw_partial"]
        branch_points_by_name = {
            name: points
            for name, points in normalized_sets.items()
            if name != "raw_partial"
        }
        loaded_prediction_points = {
            branch: branch_points_by_name[branch]
            for branch in PREDICTION_BRANCHES
            if branch in branch_points_by_name
        }

    try:
        gt_spacing = compute_gt_spacing(gt_points)
    except Exception as exc:
        LOGGER.warning("skip sample %s because GT spacing failed: %s", sample.sample_id, exc)
        invalid_records.append(
            make_invalid_record(
                sample=sample,
                branch="sample",
                reason="gt_spacing_failed",
                exception_message=str(exc),
            )
        )
        return rows, invalid_records

    tau_visible = args.visible_factor * gt_spacing
    tau_coverage = args.coverage_factor * gt_spacing
    visible_gt, missing_gt, _distances_to_raw_part = split_visible_missing_gt(
        gt_points,
        raw_partial_points,
        tau_visible,
    )

    if visible_gt.shape[0] == 0 or missing_gt.shape[0] == 0:
        reason = "empty_visible_gt" if visible_gt.shape[0] == 0 else "empty_missing_gt"
        LOGGER.warning(
            "skip sample %s because region split is invalid: visible=%d missing=%d",
            sample.sample_id,
            visible_gt.shape[0],
            missing_gt.shape[0],
        )
        invalid_records.append(
            make_invalid_record(sample=sample, branch="sample", reason=reason)
        )
        return rows, invalid_records

    LOGGER.debug(
        "%s/%s: gt_spacing=%.8f tau_visible=%.8f tau_coverage=%.8f "
        "visible=%d missing=%d",
        sample.category,
        sample.sample_id,
        gt_spacing,
        tau_visible,
        tau_coverage,
        visible_gt.shape[0],
        missing_gt.shape[0],
    )

    for branch in DIRECT_BRANCH_ORDER:
        branch_points = branch_points_by_name.get(branch)
        if branch_points is None:
            continue
        try:
            visible_coverage, missing_coverage = compute_region_coverage(
                branch_points,
                visible_gt,
                missing_gt,
                tau_coverage,
            )
        except Exception as exc:
            LOGGER.warning("branch %s failed for sample %s: %s", branch, sample.sample_id, exc)
            invalid_records.append(
                make_invalid_record(
                    sample=sample,
                    branch=branch,
                    reason="coverage_failed",
                    exception_message=str(exc),
                )
            )
            continue

        rows.append(
            make_sample_record_row(
                sample=sample,
                branch=branch,
                branch_points=branch_points,
                gt_points=gt_points,
                raw_partial_points=raw_partial_points,
                visible_gt=visible_gt,
                missing_gt=missing_gt,
                gt_spacing=gt_spacing,
                tau_visible=tau_visible,
                tau_coverage=tau_coverage,
                visible_coverage=visible_coverage,
                missing_coverage=missing_coverage,
                args=args,
            )
        )

    missing_prediction_branches = [
        branch for branch in PREDICTION_BRANCHES if branch not in loaded_prediction_points
    ]
    if missing_prediction_branches:
        for branch in missing_prediction_branches:
            missing_path = sample.branch_paths[branch]
            LOGGER.warning(
                "Prediction-All invalid for sample %s: missing/invalid %s (%s)",
                sample.sample_id,
                branch,
                missing_path,
            )
        invalid_records.append(
            make_invalid_record(
                sample=sample,
                branch="Prediction-All",
                reason="missing_prediction_scale",
                missing_file=";".join(str(sample.branch_paths[b]) for b in missing_prediction_branches),
            )
        )
    else:
        prediction_i1 = loaded_prediction_points["Prediction-I1"]
        prediction_i2 = loaded_prediction_points["Prediction-I2"]
        prediction_i3 = loaded_prediction_points["Prediction-I3"]
        prediction_all = build_prediction_all(prediction_i1, prediction_i2, prediction_i3)
        if prediction_all.shape[0] != PREDICTION_ALL_STANDARD_COUNT:
            LOGGER.warning(
                "Prediction-All point count for sample %s is %d, expected %d; keep actual points",
                sample.sample_id,
                prediction_all.shape[0],
                PREDICTION_ALL_STANDARD_COUNT,
            )
            invalid_records.append(
                make_invalid_record(
                    sample=sample,
                    branch="Prediction-All",
                    reason="nonstandard_prediction_all_count",
                    exception_message=(
                        f"actual={prediction_all.shape[0]}, "
                        f"expected={PREDICTION_ALL_STANDARD_COUNT}"
                    ),
                )
            )

        if validate_points(prediction_all, f"{sample.sample_id}:Prediction-All"):
            try:
                visible_coverage, missing_coverage = compute_region_coverage(
                    prediction_all,
                    visible_gt,
                    missing_gt,
                    tau_coverage,
                )
                rows.append(
                    make_sample_record_row(
                        sample=sample,
                        branch="Prediction-All",
                        branch_points=prediction_all,
                        gt_points=gt_points,
                        raw_partial_points=raw_partial_points,
                        visible_gt=visible_gt,
                        missing_gt=missing_gt,
                        gt_spacing=gt_spacing,
                        tau_visible=tau_visible,
                        tau_coverage=tau_coverage,
                        visible_coverage=visible_coverage,
                        missing_coverage=missing_coverage,
                        args=args,
                        is_concatenated_branch=True,
                        source_counts=(
                            int(prediction_i1.shape[0]),
                            int(prediction_i2.shape[0]),
                            int(prediction_i3.shape[0]),
                        ),
                    )
                )
            except Exception as exc:
                LOGGER.warning("Prediction-All coverage failed for sample %s: %s", sample.sample_id, exc)
                invalid_records.append(
                    make_invalid_record(
                        sample=sample,
                        branch="Prediction-All",
                        reason="coverage_failed",
                        exception_message=str(exc),
                    )
                )
        else:
            invalid_records.append(
                make_invalid_record(
                    sample=sample,
                    branch="Prediction-All",
                    reason="invalid_concatenated_points",
                )
            )

    return rows, invalid_records


def process_sample_with_debug(
    sample: SampleRecord,
    args: argparse.Namespace,
) -> tuple[list[dict], list[dict], Optional[dict]]:
    rows, invalid_records = process_sample(sample, args)
    if not rows:
        return rows, invalid_records, None

    first = rows[0]
    counts = {row["branch"]: row["branch_point_count"] for row in rows}
    debug_row = {
        "category": sample.category,
        "sample_id": sample.sample_id,
        "gt_spacing": first["gt_spacing"],
        "tau_visible": first["tau_visible"],
        "tau_coverage": first["tau_coverage"],
        "visible_gt_ratio": first["visible_gt_count"] / first["gt_point_count"],
        "missing_gt_ratio": first["missing_gt_count"] / first["gt_point_count"],
        "part_raw_count": first["raw_partial_point_count"],
        "part_fps_count": counts.get("Part-FPS", np.nan),
        "external_count": counts.get("External", np.nan),
        "i1_count": counts.get("Prediction-I1", np.nan),
        "i2_count": counts.get("Prediction-I2", np.nan),
        "i3_count": counts.get("Prediction-I3", np.nan),
        "prediction_all_count": counts.get("Prediction-All", np.nan),
        "fused_coarse_count": counts.get("Fused coarse", np.nan),
    }
    return rows, invalid_records, debug_row


def aggregate_one_group(group: pd.DataFrame) -> pd.Series:
    return pd.Series(
        {
            "num_samples": int(len(group)),
            "mean_point_count": group["branch_point_count"].mean(),
            "std_point_count": group["branch_point_count"].std(ddof=1) if len(group) > 1 else 0.0,
            "mean_visible_coverage": group["visible_coverage"].mean(),
            "std_visible_coverage": group["visible_coverage"].std(ddof=1) if len(group) > 1 else 0.0,
            "median_visible_coverage": group["visible_coverage"].median(),
            "mean_missing_coverage": group["missing_coverage"].mean(),
            "std_missing_coverage": group["missing_coverage"].std(ddof=1) if len(group) > 1 else 0.0,
            "median_missing_coverage": group["missing_coverage"].median(),
        }
    )


def aggregate_results(
    sample_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_df = (
        sample_df.groupby("branch", sort=False)
        .apply(aggregate_one_group)
        .reset_index()
    )
    summary_df["branch"] = pd.Categorical(
        summary_df["branch"],
        categories=BRANCH_ORDER,
        ordered=True,
    )
    summary_df = summary_df.sort_values("branch").reset_index(drop=True)
    summary_df["branch"] = summary_df["branch"].astype(str)

    category_summary_df = (
        sample_df.groupby(["category", "branch"], sort=False)
        .apply(aggregate_one_group)
        .reset_index()
    )
    category_summary_df["branch"] = pd.Categorical(
        category_summary_df["branch"],
        categories=BRANCH_ORDER,
        ordered=True,
    )
    category_summary_df = category_summary_df.sort_values(
        ["category", "branch"]
    ).reset_index(drop=True)
    category_summary_df["branch"] = category_summary_df["branch"].astype(str)
    return summary_df, category_summary_df


def ordered_plot_values(summary_df: pd.DataFrame) -> pd.DataFrame:
    indexed = summary_df.set_index("branch")
    rows = []
    for branch in PLOT_BRANCH_ORDER:
        if branch in indexed.index:
            row = indexed.loc[branch].to_dict()
            row["branch"] = branch
        else:
            row = {
                "branch": branch,
                "num_samples": 0,
                "mean_visible_coverage": np.nan,
                "std_visible_coverage": 0.0,
                "mean_missing_coverage": np.nan,
                "std_missing_coverage": 0.0,
            }
        rows.append(row)
    return pd.DataFrame(rows)


def plot_grouped_bar(
    summary_df: pd.DataFrame,
    output_paths: list[Path],
    annotate: bool,
) -> None:
    plot_df = ordered_plot_values(summary_df)

    x = np.arange(len(PLOT_BRANCH_ORDER))
    width = 0.36
    visible_mean = plot_df["mean_visible_coverage"].to_numpy(dtype=float) * 100.0
    missing_mean = plot_df["mean_missing_coverage"].to_numpy(dtype=float) * 100.0

    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    ):
        fig, ax = plt.subplots(figsize=(7.2, 3.8), constrained_layout=True)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.8)

        bars_visible = ax.bar(
            x - width / 2,
            visible_mean,
            width,
            label="Visible region",
            color=PLOT_COLORS["Visible region"],
            hatch=PLOT_HATCHES["Visible region"],
            edgecolor="black",
            linewidth=0.7,
        )
        bars_missing = ax.bar(
            x + width / 2,
            missing_mean,
            width,
            label="Missing region",
            color=PLOT_COLORS["Missing region"],
            hatch=PLOT_HATCHES["Missing region"],
            edgecolor="black",
            linewidth=0.7,
        )

        ax.set_ylabel("Coverage (%)")
        ax.set_ylim(0, 100)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [PLOT_BRANCH_LABELS[branch] for branch in PLOT_BRANCH_ORDER],
            rotation=0,
            ha="center",
        )
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.17),
            ncol=2,
            frameon=False,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if annotate:
            annotate_bars(ax, bars_visible)
            annotate_bars(ax, bars_missing)

        for output_path in output_paths:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            dpi = 600 if output_path.suffix.lower() == ".png" else None
            fig.savefig(output_path, dpi=dpi, facecolor="white")
        plt.close(fig)


def annotate_bars(ax, bars) -> None:
    for bar in bars:
        height = bar.get_height()
        if not np.isfinite(height):
            continue
        y = min(height + 1.5, 98.5)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            f"{height:.1f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )


def save_per_category_plots(
    category_summary_df: pd.DataFrame,
    output_dir: Path,
    formats: list[str],
    annotate: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for category in sorted(category_summary_df["category"].unique()):
        category_df = category_summary_df[category_summary_df["category"] == category]
        available = set(category_df["branch"])
        missing = [branch for branch in PLOT_BRANCH_ORDER if branch not in available]
        if missing:
            LOGGER.warning("category %s missing branches: %s", category, ", ".join(missing))

        output_paths = [
            output_dir / f"{category}_branch_region_coverage.{fmt}"
            for fmt in formats
        ]
        plot_grouped_bar(category_df, output_paths, annotate)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    except Exception as exc:
        raise RuntimeError(f"failed to write CSV {path}: {exc}") from exc


def sort_sample_results(sample_df: pd.DataFrame) -> pd.DataFrame:
    sorted_df = sample_df.copy()
    sorted_df["branch"] = pd.Categorical(
        sorted_df["branch"],
        categories=BRANCH_ORDER,
        ordered=True,
    )
    sorted_df = sorted_df.sort_values(["category", "sample_id", "branch"]).reset_index(drop=True)
    sorted_df["branch"] = sorted_df["branch"].astype(str)
    return sorted_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze visible/missing GT region coverage of coarse-generator branches."
    )
    parser.add_argument("--root", required=True, type=Path, help="Root directory of exported branch PLY files.")
    parser.add_argument("--output-dir", default=Path("./branch_coverage_results"), type=Path)
    parser.add_argument("--visible-factor", type=float, default=2.5)
    parser.add_argument("--coverage-factor", type=float, default=2.0)
    parser.add_argument("--normalize", choices=["none", "joint"], default="none")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--annotate", action="store_true")
    parser.add_argument("--no-per-category", action="store_true")
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"])
    parser.add_argument("--save-debug-stats", action="store_true")
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.visible_factor <= 0:
        raise ValueError("--visible-factor must be positive")
    if args.coverage_factor <= 0:
        raise ValueError("--coverage-factor must be positive")
    normalized_formats = []
    for fmt in args.formats:
        fmt = fmt.lower().lstrip(".")
        if fmt not in {"pdf", "png"}:
            raise ValueError("--formats currently supports pdf and png")
        normalized_formats.append(fmt)
    args.formats = normalized_formats


def log_discovery(root: Path, output_dir: Path, args: argparse.Namespace, samples: list[SampleRecord]) -> None:
    category_counts = Counter(sample.category for sample in samples)
    LOGGER.info("data root: %s", root)
    LOGGER.info("output dir: %s", output_dir)
    LOGGER.info("normalize mode: %s", args.normalize)
    LOGGER.info("visible_factor: %.4f", args.visible_factor)
    LOGGER.info("coverage_factor: %.4f", args.coverage_factor)
    LOGGER.info("seed: %d", args.seed)
    LOGGER.info("found categories: %d", len(category_counts))
    LOGGER.info("found samples: %d", len(samples))
    for category, count in sorted(category_counts.items()):
        LOGGER.info("category %s: %d samples", category, count)
    LOGGER.info("branch order: %s", " | ".join(BRANCH_ORDER))


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    validate_args(args)
    np.random.seed(args.seed)

    root = args.root
    output_dir = args.output_dir
    if not root.exists():
        LOGGER.error("data root does not exist: %s", root)
        sys.exit(1)
    if not root.is_dir():
        LOGGER.error("data root is not a directory: %s", root)
        sys.exit(1)

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        LOGGER.error("cannot create output directory %s: %s", output_dir, exc)
        sys.exit(1)

    samples = discover_samples(root)
    if not samples:
        LOGGER.error("no samples found under %s using suffix *_part.ply", root)
        sys.exit(1)

    log_discovery(root, output_dir, args, samples)

    all_rows: list[dict] = []
    invalid_records: list[dict] = []
    debug_rows: list[dict] = []
    region_success_samples = 0
    skipped_samples = 0

    for idx, sample in enumerate(samples, start=1):
        LOGGER.debug("processing sample %d/%d: %s/%s", idx, len(samples), sample.category, sample.sample_id)
        rows, invalids, debug_row = process_sample_with_debug(sample, args)
        invalid_records.extend(invalids)
        if rows:
            all_rows.extend(rows)
            region_success_samples += 1
            if debug_row is not None:
                debug_rows.append(debug_row)
        else:
            skipped_samples += 1

    if region_success_samples == 0:
        LOGGER.error("all samples failed before valid GT region coverage could be computed")
        sys.exit(1)
    if not all_rows:
        LOGGER.error("no valid branch results were produced")
        sys.exit(1)

    sample_df = sort_sample_results(pd.DataFrame(all_rows))
    summary_df, category_summary_df = aggregate_results(sample_df)
    invalid_df = pd.DataFrame(invalid_records)

    sample_csv = output_dir / "sample_level_coverage.csv"
    summary_csv = output_dir / "summary_coverage.csv"
    category_summary_csv = output_dir / "category_summary_coverage.csv"
    invalid_csv = output_dir / "invalid_samples.csv"
    debug_csv = output_dir / "debug_sample_statistics.csv"

    write_csv(sample_df, sample_csv)
    write_csv(summary_df, summary_csv)
    write_csv(category_summary_df, category_summary_csv)
    if not invalid_df.empty:
        write_csv(invalid_df, invalid_csv)
    if args.save_debug_stats:
        write_csv(pd.DataFrame(debug_rows), debug_csv)

    main_plot_paths = [
        output_dir / f"branch_region_coverage.{fmt}"
        for fmt in args.formats
    ]
    try:
        plot_grouped_bar(summary_df, main_plot_paths, args.annotate)
    except Exception as exc:
        LOGGER.error("failed to save main plot: %s", exc)
        sys.exit(1)

    per_category_dir = output_dir / "per_category"
    if not args.no_per_category:
        try:
            save_per_category_plots(
                category_summary_df,
                per_category_dir,
                args.formats,
                args.annotate,
            )
        except Exception as exc:
            LOGGER.error("failed to save per-category plots: %s", exc)
            sys.exit(1)

    branch_counts = sample_df.groupby("branch")["sample_id"].count().to_dict()
    prediction_all_invalid_reasons = Counter(
        row["reason"]
        for row in invalid_records
        if row.get("branch") == "Prediction-All"
    )

    LOGGER.info("finished")
    LOGGER.info("discovered samples: %d", len(samples))
    LOGGER.info("samples with valid GT region split: %d", region_success_samples)
    LOGGER.info("skipped samples: %d", skipped_samples)
    for branch in BRANCH_ORDER:
        count = int(branch_counts.get(branch, 0))
        if count == 0:
            LOGGER.warning("branch %s has no valid samples", branch)
        LOGGER.info("valid samples for %s: %d", branch, count)
    LOGGER.info("Prediction-All valid samples: %d", int(branch_counts.get("Prediction-All", 0)))
    LOGGER.info("Prediction-All invalid reasons: %s", dict(prediction_all_invalid_reasons))
    LOGGER.info("sample CSV: %s", sample_csv)
    LOGGER.info("summary CSV: %s", summary_csv)
    LOGGER.info("category summary CSV: %s", category_summary_csv)
    if not invalid_df.empty:
        LOGGER.info("invalid samples CSV: %s", invalid_csv)
    if args.save_debug_stats:
        LOGGER.info("debug stats CSV: %s", debug_csv)
    for path in main_plot_paths:
        LOGGER.info("main plot: %s", path)
    if not args.no_per_category:
        LOGGER.info("per-category plot dir: %s", per_category_dir)


if __name__ == "__main__":
    main()
