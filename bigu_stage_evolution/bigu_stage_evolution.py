#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import params
from dataloader import ViPCDataLoader
from decoder.utils.utils import F1Score, L2_ChamferEval_1000, farthest_point_sample
from model import Network as FullModel
from ablation.model1 import Network as NoMultiScaleModel
from ablation.model3 import Network as ConventionalModel
from bigu_stage_evolution.stage_outputs import normalize_stage_output


STAGES = ("coarse", "stage1", "final")
STAGE_POINTS = {"coarse": 512, "stage1": 1024, "final": 2048}
STAGE_LABELS = [
    "Coarse\n$\\mathcal{P}^{c}_{512}$",
    "Stage 1\n$\\mathcal{P}^{1}_{1024}$",
    "Final\n$\\mathcal{P}^{com}_{2048}$",
]

VARIANT_SPECS = {
    "conventional": {
        "label": "Conventional Upsampling",
        "module_file": "model3.py",
        "checkpoint_arg": "checkpoint_conventional",
        "reference_cd": 0.741,
        "reference_fscore": 0.939,
        "linestyle": "--",
        "marker": "s",
        "linewidth": 1.5,
    },
    "no_multiscale": {
        "label": "w/o Multi-scale Image Guidance",
        "module_file": "model1.py",
        "checkpoint_arg": "checkpoint_no_multiscale",
        "reference_cd": 0.673,
        "reference_fscore": 0.953,
        "linestyle": "-.",
        "marker": "^",
        "linewidth": 1.5,
    },
    "full": {
        "label": "Full BIGU",
        "module_file": "model.py",
        "checkpoint_arg": "checkpoint_full",
        "reference_cd": 0.633,
        "reference_fscore": 0.960,
        "linestyle": "-",
        "marker": "o",
        "linewidth": 2.5,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate BIGU stage-wise CD/F-score evolution."
    )
    parser.add_argument("--checkpoint-full", required=True)
    parser.add_argument("--checkpoint-no-multiscale", required=True)
    parser.add_argument("--checkpoint-conventional", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "results" / "bigu_stage_evolution"),
    )
    parser.add_argument("--fscore-threshold", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-errorbar", action="store_true")
    parser.add_argument("--annotate-stage-gain", action="store_true")
    parser.add_argument("--strict-load", action="store_true", default=True)
    parser.add_argument(
        "--non-strict-load",
        action="store_false",
        dest="strict_load",
        help="Continue after real missing/unexpected checkpoint keys.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Reserved for run records; current project uses config.params().",
    )
    parser.add_argument("--test-list", default="test_list2.txt")
    parser.add_argument("--dataroot", default=None)
    parser.add_argument("--category", default=None)
    parser.add_argument(
        "--averaging-mode",
        choices=("category_macro", "sample"),
        default="category_macro",
    )
    return parser.parse_args()


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def resolve_device(device_arg):
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        print(f"CUDA is unavailable; falling back from {device_arg} to cpu.")
        return torch.device("cpu")
    device = torch.device(device_arg)
    if device.type == "cuda":
        if device.index is None:
            torch.cuda.set_device(0)
            device = torch.device("cuda:0")
        else:
            torch.cuda.set_device(device.index)
        print(f"Using CUDA device: {torch.cuda.current_device()}")
    return device


def build_test_loader(args, opt):
    dataroot = args.dataroot or opt.dataroot
    category = args.category if args.category is not None else opt.cat
    categories = opt.categories if category == "all" else None
    dataset = ViPCDataLoader(
        args.test_list,
        data_path=dataroot,
        status="test",
        category=category,
        categories=categories,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        drop_last=False,
    )
    return loader


def build_variant_model(variant_name, _args):
    if variant_name == "full":
        return FullModel()
    if variant_name == "no_multiscale":
        return NoMultiScaleModel()
    if variant_name == "conventional":
        return ConventionalModel()
    raise ValueError(f"Unknown variant: {variant_name}")


def _is_state_dict(value):
    return isinstance(value, dict) and all(torch.is_tensor(v) for v in value.values())


def _extract_state_dict(checkpoint):
    if _is_state_dict(checkpoint):
        return checkpoint
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint type: {type(checkpoint).__name__}")
    for key in ("model_state_dict", "state_dict", "model"):
        value = checkpoint.get(key)
        if _is_state_dict(value):
            return value
    raise KeyError(
        "Checkpoint does not contain a state_dict, model_state_dict, state_dict, or model entry."
    )


def remove_module_prefix(state_dict):
    return {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state_dict.items()
    }


def add_module_prefix(state_dict):
    return {
        (key if key.startswith("module.") else f"module.{key}"): value
        for key, value in state_dict.items()
    }


def _choose_prefix_state_dict(model, state_dict):
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(state_dict.keys())
    if model_keys == ckpt_keys:
        return state_dict
    stripped = remove_module_prefix(state_dict)
    if model_keys == set(stripped.keys()):
        return stripped
    prefixed = add_module_prefix(state_dict)
    if model_keys == set(prefixed.keys()):
        return prefixed
    return state_dict


def load_checkpoint_safely(model, checkpoint_path, device, strict=True, spec=None):
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    checkpoint = torch.load(path, map_location=device)
    state_dict = _choose_prefix_state_dict(model, _extract_state_dict(checkpoint))
    result = model.load_state_dict(state_dict, strict=False)
    missing = list(result.missing_keys)
    unexpected = list(result.unexpected_keys)

    if spec is not None:
        print(f"Variant: {spec['label']}")
        print(f"Model file: {spec['module_file']}")
    print(f"Checkpoint: {path}")
    print(f"Missing keys: {missing}")
    print(f"Unexpected keys: {unexpected}")

    if strict and (missing or unexpected):
        raise RuntimeError(
            "Checkpoint key mismatch under strict loading. Re-run with "
            "--non-strict-load only after confirming the mismatch is acceptable."
        )
    return str(path), missing, unexpected


def normalize_point_shape(points, expected_points=None, name="points"):
    if expected_points is None:
        if not torch.is_tensor(points) or points.dim() != 3:
            expected_points = -1
        elif points.shape[-1] == 3:
            expected_points = points.shape[1]
        elif points.shape[1] == 3:
            expected_points = points.shape[2]
        else:
            expected_points = -1
    normalized = normalize_stage_output(
        points,
        expected_points,
        name,
        "bigu_stage_evolution/bigu_stage_evolution.py",
    )
    return normalized


def validate_stage_tensor(stage, tensor, batch_size, device, variant_label):
    expected = STAGE_POINTS[stage]
    normalized = normalize_stage_output(
        tensor,
        expected,
        stage,
        f"{variant_label} stages",
    )
    if normalized.shape[0] != batch_size:
        raise RuntimeError(
            f"{variant_label} {stage}: batch mismatch, expected {batch_size}, got {normalized.shape[0]}"
        )
    if normalized.device != device:
        raise RuntimeError(
            f"{variant_label} {stage}: device mismatch, expected {device}, got {normalized.device}"
        )
    if normalized.dtype not in (torch.float16, torch.float32, torch.float64):
        raise RuntimeError(f"{variant_label} {stage}: invalid dtype {normalized.dtype}")
    return normalized


def _metadata_for_indices(dataset, start, count):
    categories = []
    sample_ids = []
    for offset in range(count):
        idx = start + offset
        if hasattr(dataset, "cat") and idx < len(dataset.cat):
            category = str(dataset.cat[idx])
        else:
            category = "unknown"
        if hasattr(dataset, "key") and idx < len(dataset.key):
            sample_id = dataset.key[idx].strip().replace(";", "/")
        else:
            sample_id = f"sample_{idx:08d}"
        categories.append(category)
        sample_ids.append(sample_id)
    return categories, sample_ids


def extract_batch_data(batch, device, dataset=None, start_index=0):
    if isinstance(batch, dict):
        image = first_present(batch, ("image", "view", "views"))
        partial = first_present(batch, ("partial", "pc_part"))
        gt = first_present(batch, ("gt", "complete"))
        category = batch.get("category")
        sample_id = first_optional(batch, ("sample_id", "id"))
    elif isinstance(batch, (tuple, list)):
        if len(batch) < 3:
            raise RuntimeError(f"Expected at least image, gt, partial; got {len(batch)} fields")
        image, gt, partial = batch[0], batch[1], batch[2]
        category = batch[3] if len(batch) > 3 else None
        sample_id = batch[4] if len(batch) > 4 else None
    else:
        raise TypeError(f"Unsupported batch type: {type(batch).__name__}")

    image = image.to(device, non_blocking=True)
    partial = partial.to(device, non_blocking=True)
    gt = gt.to(device, non_blocking=True)

    partial = normalize_point_shape(partial, name="partial")
    gt = normalize_point_shape(gt, name="gt")
    if partial.shape[1] != 2048:
        partial = farthest_point_sample(partial, 2048)
    if gt.shape[1] != 2048:
        gt = farthest_point_sample(gt, 2048)
    partial_for_model = partial.permute(0, 2, 1).contiguous()
    gt_2048 = normalize_point_shape(gt, 2048, "gt_2048")

    batch_size = image.shape[0]
    if category is None or sample_id is None:
        meta_categories, meta_sample_ids = _metadata_for_indices(dataset, start_index, batch_size)
        if category is None:
            category = meta_categories
        if sample_id is None:
            sample_id = meta_sample_ids
    category = to_list(category, batch_size, "unknown")
    sample_id = to_list(sample_id, batch_size, "sample")
    return partial_for_model, image, gt_2048, category, sample_id


def first_present(mapping, keys):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    raise KeyError(f"Batch is missing required keys. Tried: {keys}")


def first_optional(mapping, keys):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def to_list(value, batch_size, prefix):
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    if torch.is_tensor(value):
        if value.dim() == 0:
            return [str(value.item())] * batch_size
        if value.dim() == 2:
            value = torch.argmax(value, dim=1)
        return [str(v.item()) for v in value.detach().cpu()]
    if isinstance(value, np.ndarray):
        return [str(v) for v in value.tolist()]
    if value is None:
        return [f"{prefix}_{idx:08d}" for idx in range(batch_size)]
    return [str(value)] * batch_size


def forward_with_stages(model, partial, image):
    output = model(partial, image, return_stages=True)
    if not (isinstance(output, tuple) and len(output) == 2 and isinstance(output[1], dict)):
        raise RuntimeError("Model did not return (original_output, stages) with return_stages=True")
    stages = output[1]
    required = set(STAGES)
    missing = required.difference(stages)
    if missing:
        raise RuntimeError(f"Missing stage outputs: {sorted(missing)}")
    return stages


def compute_cd_per_sample(stage_points, gt_2048, cd_metric):
    dist1, dist2 = cd_metric.chamfer_dist(stage_points, gt_2048)
    return (dist1.mean(dim=1) + dist2.mean(dim=1)) * 1000.0


def compute_fscore_per_sample(stage_points, gt_2048, fscore_metric, threshold):
    fscore, _, _ = fscore_metric(stage_points, gt_2048, threshold=threshold)
    return fscore


def evaluate_variant(variant, model, loader, args, device, checkpoint_path):
    spec = VARIANT_SPECS[variant]
    model.eval()
    cd_metric = L2_ChamferEval_1000()
    fscore_metric = F1Score()
    rows = []
    first_printed = False
    cursor = 0

    with torch.inference_mode():
        for batch in loader:
            partial, image, gt_2048, categories, sample_ids = extract_batch_data(
                batch,
                device,
                dataset=loader.dataset,
                start_index=cursor,
            )
            cursor += image.shape[0]
            stages = forward_with_stages(model, partial, image)
            for stage in STAGES:
                stages[stage] = validate_stage_tensor(
                    stage, stages[stage], image.shape[0], device, spec["label"]
                )
            if not first_printed:
                print(f"[{spec['label']}]")
                print(f"Model file: {spec['module_file']}")
                for stage in STAGES:
                    print(f"{stage} shape: {tuple(stages[stage].shape)}")
                first_printed = True
            for stage in STAGES:
                cd_values = compute_cd_per_sample(stages[stage], gt_2048, cd_metric)
                f_values = compute_fscore_per_sample(
                    stages[stage], gt_2048, fscore_metric, args.fscore_threshold
                )
                if torch.isnan(cd_values).any() or torch.isnan(f_values).any():
                    raise RuntimeError(f"{spec['label']} {stage}: metric contains NaN")
                for idx in range(image.shape[0]):
                    rows.append(
                        {
                            "sample_id": sample_ids[idx],
                            "category": categories[idx],
                            "variant": variant,
                            "variant_label": spec["label"],
                            "model_file": spec["module_file"],
                            "stage": stage,
                            "num_points": STAGE_POINTS[stage],
                            "cd": float(cd_values[idx].detach().cpu()),
                            "fscore": float(f_values[idx].detach().cpu()),
                            "checkpoint_path": checkpoint_path,
                        }
                    )
    if not rows:
        raise RuntimeError(f"No valid test samples for {spec['label']}")
    return rows


def compute_confidence_interval(values):
    values = np.asarray(values, dtype=np.float64)
    n = int(values.size)
    mean = float(np.mean(values)) if n else math.nan
    std = float(np.std(values, ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n else math.nan
    ci95 = 1.96 * se if n else math.nan
    return mean, std, se, ci95, n


def aggregate_category_metrics(sample_rows):
    grouped = defaultdict(list)
    for row in sample_rows:
        grouped[(row["category"], row["variant"], row["stage"])].append(row)
    out = []
    for (category, variant, stage), rows in sorted(grouped.items()):
        cds = [row["cd"] for row in rows]
        fs = [row["fscore"] for row in rows]
        cd_mean, cd_std, _cd_se, cd_ci95, count = compute_confidence_interval(cds)
        f_mean, f_std, _f_se, f_ci95, _ = compute_confidence_interval(fs)
        spec = VARIANT_SPECS[variant]
        out.append(
            {
                "category": category,
                "variant": variant,
                "variant_label": spec["label"],
                "model_file": spec["module_file"],
                "stage": stage,
                "sample_count": count,
                "cd_mean": cd_mean,
                "cd_std": cd_std,
                "cd_ci95": cd_ci95,
                "fscore_mean": f_mean,
                "fscore_std": f_std,
                "fscore_ci95": f_ci95,
            }
        )
    return out


def aggregate_sample_metrics(sample_rows):
    grouped = defaultdict(list)
    for row in sample_rows:
        grouped[(row["variant"], row["stage"])].append(row)
    out = {}
    for key, rows in grouped.items():
        cds = [row["cd"] for row in rows]
        fs = [row["fscore"] for row in rows]
        cd_mean, cd_std, _cd_se, cd_ci95, count = compute_confidence_interval(cds)
        f_mean, f_std, _f_se, f_ci95, _ = compute_confidence_interval(fs)
        out[key] = {
            "sample_count": count,
            "cd_mean": cd_mean,
            "cd_std": cd_std,
            "cd_ci95": cd_ci95,
            "fscore_mean": f_mean,
            "fscore_std": f_std,
            "fscore_ci95": f_ci95,
        }
    return out


def aggregate_summary(sample_rows, category_rows, averaging_mode):
    sample_stats = aggregate_sample_metrics(sample_rows)
    category_group = defaultdict(list)
    for row in category_rows:
        category_group[(row["variant"], row["stage"])].append(row)
    rows = []
    for variant in VARIANT_SPECS:
        spec = VARIANT_SPECS[variant]
        for stage in STAGES:
            if averaging_mode == "sample":
                stats = sample_stats[(variant, stage)]
            else:
                cat_rows = category_group[(variant, stage)]
                cd_mean, cd_std, _cd_se, cd_ci95, count = compute_confidence_interval(
                    [row["cd_mean"] for row in cat_rows]
                )
                f_mean, f_std, _f_se, f_ci95, _ = compute_confidence_interval(
                    [row["fscore_mean"] for row in cat_rows]
                )
                stats = {
                    "sample_count": count,
                    "cd_mean": cd_mean,
                    "cd_std": cd_std,
                    "cd_ci95": cd_ci95,
                    "fscore_mean": f_mean,
                    "fscore_std": f_std,
                    "fscore_ci95": f_ci95,
                }
            rows.append(
                {
                    "variant": variant,
                    "variant_label": spec["label"],
                    "model_file": spec["module_file"],
                    "stage": stage,
                    "num_points": STAGE_POINTS[stage],
                    "averaging_mode": averaging_mode,
                    "cd_mean": stats["cd_mean"],
                    "cd_std": stats["cd_std"],
                    "cd_ci95": stats["cd_ci95"],
                    "fscore_mean": stats["fscore_mean"],
                    "fscore_std": stats["fscore_std"],
                    "fscore_ci95": stats["fscore_ci95"],
                    "sample_or_category_count": stats["sample_count"],
                    "reference_final_cd": spec["reference_cd"] if stage == "final" else "",
                    "reference_final_fscore": spec["reference_fscore"] if stage == "final" else "",
                    "full_cd_gain_from_previous_percent": "",
                    "full_fscore_gain_from_previous_percent": "",
                }
            )
    return rows


def verify_variant_sample_alignment(sample_rows):
    by_variant = defaultdict(set)
    for row in sample_rows:
        by_variant[row["variant"]].add(row["sample_id"])
    variants = list(VARIANT_SPECS)
    baseline = by_variant[variants[0]]
    for variant in variants[1:]:
        if by_variant[variant] != baseline:
            missing = sorted(baseline - by_variant[variant])[:20]
            extra = sorted(by_variant[variant] - baseline)[:20]
            raise RuntimeError(
                f"Sample mismatch for {variant}. Missing: {missing}; extra: {extra}"
            )


def verify_plot_data(summary_rows):
    seen = {(row["variant"], row["stage"]) for row in summary_rows}
    expected = {(variant, stage) for variant in VARIANT_SPECS for stage in STAGES}
    missing = expected.difference(seen)
    if missing:
        raise RuntimeError(f"Missing plot data: {sorted(missing)}")
    for row in summary_rows:
        if not np.isfinite(row["cd_mean"]) or row["cd_mean"] < 0:
            raise RuntimeError(f"Invalid CD value: {row}")
        if not np.isfinite(row["fscore_mean"]) or not 0 <= row["fscore_mean"] <= 1:
            raise RuntimeError(f"Invalid F-score value: {row}")


def verify_final_metrics(summary_rows):
    final_rows = [row for row in summary_rows if row["stage"] == "final"]
    comparisons = []
    print("Variant | Model file | Stage | CD | F-score")
    for row in summary_rows:
        print(
            f"{row['variant_label']} | {row['model_file']} | {row['stage']} | "
            f"{row['cd_mean']:.3f} | {row['fscore_mean']:.3f}"
        )
    for row in final_rows:
        spec = VARIANT_SPECS[row["variant"]]
        cd_diff = abs(row["cd_mean"] - spec["reference_cd"])
        f_diff = abs(row["fscore_mean"] - spec["reference_fscore"])
        item = {
            "variant": row["variant"],
            "variant_label": spec["label"],
            "model_file": spec["module_file"],
            "measured_cd": row["cd_mean"],
            "reference_cd": spec["reference_cd"],
            "absolute_cd_difference": cd_diff,
            "measured_fscore": row["fscore_mean"],
            "reference_fscore": spec["reference_fscore"],
            "absolute_fscore_difference": f_diff,
        }
        comparisons.append(item)
        print(f"{spec['label']}:")
        print(f"    measured CD = {row['cd_mean']:.3f}")
        print(f"    reference CD = {spec['reference_cd']:.3f}")
        print(f"    absolute CD difference = {cd_diff:.3f}")
        print(f"    measured F-score = {row['fscore_mean']:.3f}")
        print(f"    reference F-score = {spec['reference_fscore']:.3f}")
        print(f"    absolute F-score difference = {f_diff:.3f}")
        if cd_diff > 0.02 or f_diff > 0.01:
            print(
                "    Possible causes: checkpoint/test list/category split/GT FPS/CD scaling/"
                "F-score threshold/normalization/averaging mode/model-checkpoint mapping/eval mode/"
                "incomplete checkpoint load."
            )
    return comparisons


def compute_stage_gain(summary_rows):
    full = {row["stage"]: row for row in summary_rows if row["variant"] == "full"}
    cd_coarse = full["coarse"]["cd_mean"]
    cd_stage1 = full["stage1"]["cd_mean"]
    cd_final = full["final"]["cd_mean"]
    f_coarse = full["coarse"]["fscore_mean"]
    f_stage1 = full["stage1"]["fscore_mean"]
    f_final = full["final"]["fscore_mean"]
    gains = {
        "gain_cd_stage1_percent": (cd_coarse - cd_stage1) / cd_coarse * 100.0,
        "gain_cd_final_percent": (cd_stage1 - cd_final) / cd_stage1 * 100.0,
        "gain_fscore_stage1_percent": (f_stage1 - f_coarse) / f_coarse * 100.0,
        "gain_fscore_final_percent": (f_final - f_stage1) / f_stage1 * 100.0,
    }
    print("Full BIGU stage gains:")
    for key, value in gains.items():
        print(f"    {key}: {value:.2f}%")
    for row in summary_rows:
        if row["variant"] != "full":
            continue
        if row["stage"] == "stage1":
            row["full_cd_gain_from_previous_percent"] = gains["gain_cd_stage1_percent"]
            row["full_fscore_gain_from_previous_percent"] = gains[
                "gain_fscore_stage1_percent"
            ]
        elif row["stage"] == "final":
            row["full_cd_gain_from_previous_percent"] = gains["gain_cd_final_percent"]
            row["full_fscore_gain_from_previous_percent"] = gains[
                "gain_fscore_final_percent"
            ]
    return gains


def save_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_csv_files(output_dir, sample_rows, category_rows, summary_rows):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_csv(
        output / "bigu_stage_metrics_sample.csv",
        sample_rows,
        [
            "sample_id",
            "category",
            "variant",
            "variant_label",
            "model_file",
            "stage",
            "num_points",
            "cd",
            "fscore",
            "checkpoint_path",
        ],
    )
    save_csv(
        output / "bigu_stage_metrics_category.csv",
        category_rows,
        [
            "category",
            "variant",
            "variant_label",
            "model_file",
            "stage",
            "sample_count",
            "cd_mean",
            "cd_std",
            "cd_ci95",
            "fscore_mean",
            "fscore_std",
            "fscore_ci95",
        ],
    )
    save_csv(
        output / "bigu_stage_metrics_summary.csv",
        summary_rows,
        [
            "variant",
            "variant_label",
            "model_file",
            "stage",
            "num_points",
            "averaging_mode",
            "cd_mean",
            "cd_std",
            "cd_ci95",
            "fscore_mean",
            "fscore_std",
            "fscore_ci95",
            "sample_or_category_count",
            "reference_final_cd",
            "reference_final_fscore",
            "full_cd_gain_from_previous_percent",
            "full_fscore_gain_from_previous_percent",
        ],
    )


def save_json_summary(output_dir, args, checkpoint_records, summary_rows, final_checks, gains, elapsed):
    output = Path(output_dir)
    payload = {
        "args": vars(args),
        "checkpoint_records": checkpoint_records,
        "variant_specs": VARIANT_SPECS,
        "test_list": args.test_list,
        "fscore_threshold": args.fscore_threshold,
        "averaging_mode": args.averaging_mode,
        "summary": summary_rows,
        "final_metric_comparison": final_checks,
        "stage_gains": gains,
        "elapsed_seconds": elapsed,
    }
    with open(output / "bigu_stage_metrics.json", "w") as handle:
        json.dump(payload, handle, indent=2)


def save_npz(output_dir, sample_rows):
    np.savez(
        Path(output_dir) / "bigu_stage_metrics.npz",
        cd=np.asarray([row["cd"] for row in sample_rows], dtype=np.float64),
        fscore=np.asarray([row["fscore"] for row in sample_rows], dtype=np.float64),
        variant=np.asarray([row["variant"] for row in sample_rows]),
        stage=np.asarray([row["stage"] for row in sample_rows]),
        sample_id=np.asarray([row["sample_id"] for row in sample_rows]),
        category=np.asarray([row["category"] for row in sample_rows]),
    )


def plot_stage_evolution(output_dir, summary_rows, no_errorbar, annotate_stage_gain, gains):
    verify_plot_data(summary_rows)
    by_key = {(row["variant"], row["stage"]): row for row in summary_rows}
    x = np.arange(len(STAGES))
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), constrained_layout=True)
    metrics = [
        ("cd_mean", "cd_ci95", "(a) Chamfer Distance Evolution", "CD ($\\times 10^3$) $\\downarrow$"),
        ("fscore_mean", "fscore_ci95", "(b) F-score Evolution", "F-score @ 0.001 $\\uparrow$"),
    ]
    for ax, (mean_key, ci_key, title, ylabel) in zip(axes, metrics):
        for variant in ("conventional", "no_multiscale", "full"):
            spec = VARIANT_SPECS[variant]
            means = [by_key[(variant, stage)][mean_key] for stage in STAGES]
            ci = [by_key[(variant, stage)][ci_key] for stage in STAGES]
            ax.errorbar(
                x,
                means,
                yerr=None if no_errorbar else ci,
                label=spec["label"],
                linestyle=spec["linestyle"],
                marker=spec["marker"],
                linewidth=spec["linewidth"],
                capsize=3 if not no_errorbar else 0,
            )
            for xpos, value in zip(x, means):
                ax.annotate(
                    f"{value:.3f}",
                    (xpos, value),
                    textcoords="offset points",
                    xytext=(0, 6),
                    ha="center",
                    fontsize=7,
                )
        ax.set_title(title, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(STAGE_LABELS, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    if annotate_stage_gain:
        full_cd = [by_key[("full", stage)]["cd_mean"] for stage in STAGES]
        full_f = [by_key[("full", stage)]["fscore_mean"] for stage in STAGES]
        axes[0].annotate(
            f"{gains['gain_cd_stage1_percent']:.1f}%",
            (0.5, (full_cd[0] + full_cd[1]) / 2),
            textcoords="offset points",
            xytext=(0, -12),
            ha="center",
            fontsize=7,
        )
        axes[0].annotate(
            f"{gains['gain_cd_final_percent']:.1f}%",
            (1.5, (full_cd[1] + full_cd[2]) / 2),
            textcoords="offset points",
            xytext=(0, -12),
            ha="center",
            fontsize=7,
        )
        axes[1].annotate(
            f"{gains['gain_fscore_stage1_percent']:.1f}%",
            (0.5, (full_f[0] + full_f[1]) / 2),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=7,
        )
        axes[1].annotate(
            f"{gains['gain_fscore_final_percent']:.1f}%",
            (1.5, (full_f[1] + full_f[2]) / 2),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=7,
        )
    axes[1].legend(loc="best", fontsize=7, frameon=False)
    output = Path(output_dir)
    fig.savefig(output / "bigu_stage_evolution.pdf")
    fig.savefig(output / "bigu_stage_evolution.png", dpi=600)
    plt.close(fig)


def main():
    start = time.time()
    args = parse_args()
    set_random_seed(args.seed)
    device = resolve_device(args.device)
    opt = params()
    loader = build_test_loader(args, opt)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Averaging mode used for figure:")
    print(f"    {'sample mean' if args.averaging_mode == 'sample' else 'category macro mean'}")

    all_rows = []
    checkpoint_records = {}
    for variant in ("conventional", "no_multiscale", "full"):
        spec = VARIANT_SPECS[variant]
        model = build_variant_model(variant, args).to(device)
        checkpoint_path = getattr(args, spec["checkpoint_arg"])
        resolved_path, missing, unexpected = load_checkpoint_safely(
            model,
            checkpoint_path,
            device,
            strict=args.strict_load,
            spec=spec,
        )
        checkpoint_records[variant] = {
            "path": resolved_path,
            "missing_keys": missing,
            "unexpected_keys": unexpected,
        }
        all_rows.extend(evaluate_variant(variant, model, loader, args, device, resolved_path))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    verify_variant_sample_alignment(all_rows)
    category_rows = aggregate_category_metrics(all_rows)
    summary_rows = aggregate_summary(all_rows, category_rows, args.averaging_mode)
    gains = compute_stage_gain(summary_rows)
    final_checks = verify_final_metrics(summary_rows)
    save_csv_files(output_dir, all_rows, category_rows, summary_rows)
    save_npz(output_dir, all_rows)
    plot_stage_evolution(
        output_dir,
        summary_rows,
        args.no_errorbar,
        args.annotate_stage_gain,
        gains,
    )
    save_json_summary(
        output_dir,
        args,
        checkpoint_records,
        summary_rows,
        final_checks,
        gains,
        time.time() - start,
    )
    print(f"Saved outputs to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
