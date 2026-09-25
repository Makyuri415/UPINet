#!/usr/bin/env python3
"""
Run UPINet branch extraction and region-coverage analysis in one pass.

This script does not save per-branch point clouds. It uses all valid examples
from plane, watercraft, cabinet, and car by default, runs the model, computes
branch coverage in memory, and writes both branch-level rows and one wide row
per sample.
"""

from __future__ import annotations

import argparse
import gc
import logging
import math
import os
import pickle
import random
import sys
import types
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

os.environ["CUDA_VISIBLE_DEVICES"] = "5"
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions_upinet")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_upinet")

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from branch.analyze_branch_region_coverage import (
    BRANCH_ORDER,
    PREDICTION_ALL_STANDARD_COUNT,
    aggregate_results,
    build_prediction_all,
    compute_gt_spacing,
    compute_region_coverage,
    plot_grouped_bar,
    save_per_category_plots,
    sort_sample_results,
    split_visible_missing_gt,
    validate_points,
    write_csv,
)
from config import params
from dataloader import rotation_x, rotation_y


_FPS_PATH = Path(__file__).resolve().parent / "decoder" / "utils" / "furthestPointSampling"
sys.path.append(str(_FPS_PATH))
import fps


def farthest_point_sample(xyz, npoints):
    idx = fps.furthest_point_sample(xyz, npoints)
    new_points = fps.gather_operation(
        xyz.transpose(1, 2).contiguous(), idx
    ).transpose(1, 2).contiguous()
    return new_points


_utils_shim = types.ModuleType("utils")
_utils_shim.farthest_point_sample = farthest_point_sample
sys.modules["utils"] = _utils_shim
sys.modules["decoder.utils.utils"] = _utils_shim

from decoder.dec_net import DeltaGroundedImageCoarseGenerator0
from model import Network as BaseNetwork


LOGGER = logging.getLogger("branch_region_coverage_from_model")
OPT = params()

CATEGORY_NAME_TO_ID = {
    "plane": "02691156",
    "watercraft": "04530566",
    "cabinet": "02933112",
    "car": "02958343",
}
CATEGORY_ID_TO_NAME = {cat_id: name for name, cat_id in CATEGORY_NAME_TO_ID.items()}
DEFAULT_CATEGORIES = ["plane", "watercraft", "cabinet", "car"]

DEFAULT_CKPT_PATHS = {
    "plane": "/data/student/daihaotian/log/MAENet/bMAENet_0.1_72_plane_train_Sun May 31 19:20:35 2026/ckpt_180.pt",
    "watercraft": "/data/student/daihaotian/log/MAENet/bbMAENet_0.1_64_watercraft_train_Thu Jun 11 06:44:08 2026/ckpt_240.pt",
    "cabinet": "/data/student/daihaotian/log/MAENet/bMAENet_0.1_72_cabinet_train_Thu May 28 20:18:59 2026/ckpt_300.pt",
    "car": "/data/student/daihaotian/log/MAENet/bMAENet_0.1_72_car_train_Sun May 31 08:51:29 2026/ckpt_180.pt",
}

BRANCH_TENSOR_NAMES = {
    "Part-FPS": "part_points",
    "External": "external_points",
    "Prediction-I1": "I1_points",
    "Prediction-I2": "I2_points",
    "Prediction-I3": "I3_points",
}


@dataclass
class ModelSampleRecord:
    category: str
    category_id: str
    object_id: str
    view_id: str
    sample_id: str
    raw_partial_path: Path
    gt_path: Path
    image_path: Path


class ExportableDeltaGroundedImageCoarseGenerator0(DeltaGroundedImageCoarseGenerator0):
    def __init__(self):
        super().__init__()
        self.last_branch_points = {}

    def forward(self, pc_feat, img_feats, partial_xyz, external_img_xyz):
        pc_global, _ = pc_feat.max(dim=2, keepdim=True)

        I3_raw = img_feats[2].flatten(2)
        I3_global_feat = self.img3_global_proj(I3_raw)
        img_global, _ = I3_global_feat.max(dim=2, keepdim=True)

        q = pc_global.transpose(1, 2).contiguous()
        k = img_global.transpose(1, 2).contiguous()

        fused_global, _ = self.global_attn(q, k, k)
        fused_global = self.global_norm(fused_global + q)
        fused_global = fused_global.transpose(1, 2).contiguous()
        global_coarse = self.global_to_coarse(fused_global)

        pc_feat_proj = self.pc_feat_projector(pc_feat)

        part_points = farthest_point_sample(
            partial_xyz.transpose(1, 2).contiguous(),
            self.num_part,
        ).transpose(1, 2).contiguous()
        external_points = farthest_point_sample(
            external_img_xyz.transpose(1, 2).contiguous(),
            self.num_external,
        ).transpose(1, 2).contiguous()

        I1_points = self._predict_from_scale(0, img_feats[0], pc_feat_proj, global_coarse)
        I2_points = self._predict_from_scale(1, img_feats[1], pc_feat_proj, global_coarse)
        I3_points = self._predict_from_scale(2, img_feats[2], pc_feat_proj, global_coarse)

        candidate_pc = torch.cat(
            [part_points, external_points, I1_points, I2_points, I3_points],
            dim=2,
        )
        coarse_pc = farthest_point_sample(
            candidate_pc.transpose(1, 2).contiguous(),
            self.num_coarse,
        ).transpose(1, 2).contiguous()

        self.last_branch_points = {
            "part_points": part_points,
            "external_points": external_points,
            "I1_points": I1_points,
            "I2_points": I2_points,
            "I3_points": I3_points,
        }
        return coarse_pc.contiguous()


class CoarseBranchAnalysisNetwork(BaseNetwork):
    def __init__(self):
        super().__init__()
        self.coarse = ExportableDeltaGroundedImageCoarseGenerator0()

    def forward(self, x_part, view):
        pc_feat = self.pc_encoder(x_part)
        batch_size = view.shape[0]

        view0 = self.layer1(view)
        view1 = self.layer2(view0)
        view2 = self.layer3(view1)
        view3 = self.layer4(view2)

        de1_img = self.up3(view3, view2)
        de2_img = self.up2(de1_img, view1)
        de3_img = self.up1(de2_img, view0)

        de3_for_pc = self.conv6_1(de3_img)
        de3_for_pc = self.conv6_2(de3_for_pc)
        de3_for_pc = de3_for_pc.view(batch_size, 56 * 56, 3)

        pc_generate = farthest_point_sample(de3_for_pc, 1024)
        pc_gen = pc_generate.transpose(1, 2).contiguous()
        img_feats = [view0, view1, view2]
        x_coarse = self.coarse(
            pc_feat,
            img_feats,
            partial_xyz=x_part,
            external_img_xyz=pc_gen,
        )
        return x_coarse.transpose(1, 2).contiguous()


def setup_logging(log_level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(levelname)s: %(message)s",
    )


def read_point_cloud_dat(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        points = pickle.load(f)
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"expected Nx3 point cloud, got {points.shape}")
    return points[:, :3]


def read_image(path: Path) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
    ])
    image = Image.open(path).convert("RGB")
    return transform(image)[:3, :, :]


def align_partial_to_image_view(partial: np.ndarray, partial_path: Path, image_path: Path) -> np.ndarray:
    metadata_path = image_path.parent / "rendering_metadata.txt"
    if not metadata_path.exists():
        LOGGER.warning("rendering metadata not found, skip partial rotation: %s", metadata_path)
        return partial.astype(np.float32)

    view_metadata = np.loadtxt(metadata_path)
    part_view_id = int(partial_path.stem)
    image_view_id = int(image_path.stem)

    theta_part = math.radians(view_metadata[part_view_id, 0])
    phi_part = math.radians(view_metadata[part_view_id, 1])
    theta_img = math.radians(view_metadata[image_view_id, 0])
    phi_img = math.radians(view_metadata[image_view_id, 1])

    partial = rotation_y(rotation_x(partial, -phi_part), np.pi + theta_part)
    partial = rotation_x(rotation_y(partial, np.pi - theta_img), phi_img)
    return partial.astype(np.float32)


def normalize_with_gt(
    gt_points: np.ndarray,
    raw_partial_points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    center = gt_points.mean(axis=0, keepdims=True).astype(np.float32)
    gt_centered = gt_points - center
    scale = float(np.max(np.sqrt(np.sum(np.abs(gt_centered ** 2), axis=-1))))
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError(f"invalid GT normalization scale: {scale}")

    gt_norm = (gt_points - center) / scale
    partial_norm = (raw_partial_points - center) / scale
    return gt_norm.astype(np.float64), partial_norm.astype(np.float32), center, scale


def repeat_if_needed(points: np.ndarray, target_num: int) -> np.ndarray:
    if points.shape[0] >= target_num:
        return points
    repeat_num = target_num // points.shape[0] + 1
    return np.repeat(points, repeat_num, axis=0)[:target_num]


def tensor_to_points(tensor: torch.Tensor) -> np.ndarray:
    points = tensor.squeeze(0).detach().cpu().numpy()
    if points.ndim != 2:
        raise ValueError(f"expected 2D tensor after squeeze, got {points.shape}")
    if points.shape[1] == 3:
        return points.astype(np.float64)
    if points.shape[0] == 3:
        return points.T.astype(np.float64)
    raise ValueError(f"expected Nx3 or 3xN tensor, got {points.shape}")


def extract_state_dict(checkpoint):
    for key in ("model_state_dict", "model", "state_dict"):
        if isinstance(checkpoint, dict) and key in checkpoint:
            return checkpoint[key]
    return checkpoint


def normalize_key(key: str) -> str:
    return key.replace("module.", "", 1) if key.startswith("module.") else key


def load_compatible_checkpoint(model: torch.nn.Module, ckpt_path: Path, device: torch.device) -> None:
    checkpoint = torch.load(str(ckpt_path), map_location=device)
    checkpoint_state = {
        normalize_key(key): value
        for key, value in extract_state_dict(checkpoint).items()
    }

    model_state = model.state_dict()
    compatible_state = {}
    shape_mismatch = []
    unexpected = []
    for key, value in checkpoint_state.items():
        if key not in model_state:
            unexpected.append(key)
            continue
        if model_state[key].shape != value.shape:
            shape_mismatch.append((key, tuple(value.shape), tuple(model_state[key].shape)))
            continue
        compatible_state[key] = value

    missing = [key for key in model_state if key not in compatible_state]
    if missing:
        preview = "\n".join(missing[:30])
        raise RuntimeError(
            "Checkpoint does not contain all weights required by Network. "
            f"Missing {len(missing)} keys:\n{preview}"
        )

    model.load_state_dict(compatible_state, strict=False)
    LOGGER.info("loaded checkpoint %s (%d compatible weights)", ckpt_path, len(compatible_state))
    if unexpected:
        LOGGER.info("ignored unexpected checkpoint keys: %d", len(unexpected))
    if shape_mismatch:
        LOGGER.warning("ignored shape-mismatched checkpoint keys: %d", len(shape_mismatch))


def parse_list_line(line: str) -> Optional[tuple[str, str, str]]:
    parts = line.strip().split(";")
    if len(parts) != 3:
        return None
    cat_id, object_id, view_id = parts
    return cat_id, object_id, view_id


def make_sample_record(cat_id: str, object_id: str, view_id: str, dataroot: Path) -> ModelSampleRecord:
    category = CATEGORY_ID_TO_NAME[cat_id]
    sample_id = f"{object_id}_{view_id}"
    return ModelSampleRecord(
        category=category,
        category_id=cat_id,
        object_id=object_id,
        view_id=view_id,
        sample_id=sample_id,
        raw_partial_path=dataroot / "ShapeNetViPC-Partial" / cat_id / object_id / f"{view_id}.dat",
        gt_path=dataroot / "ShapeNetViPC-GT" / cat_id / object_id / f"{view_id}.dat",
        image_path=dataroot / "ShapeNetViPC-View" / cat_id / object_id / "rendering" / f"{view_id}.png",
    )


def discover_and_sample_records(args: argparse.Namespace) -> list[ModelSampleRecord]:
    rng = random.Random(args.seed)
    dataroot = args.dataroot
    wanted_ids = {CATEGORY_NAME_TO_ID[name] for name in args.categories}
    by_category: dict[str, list[ModelSampleRecord]] = {name: [] for name in args.categories}

    with open(args.list_file, "r") as f:
        for line in f:
            parsed = parse_list_line(line)
            if parsed is None:
                continue
            cat_id, object_id, view_id = parsed
            if cat_id not in wanted_ids:
                continue
            record = make_sample_record(cat_id, object_id, view_id, dataroot)
            if not record.raw_partial_path.exists() or not record.gt_path.exists() or not record.image_path.exists():
                continue
            by_category[record.category].append(record)

    selected: list[ModelSampleRecord] = []
    for category in args.categories:
        records = by_category[category]
        if args.samples_per_category is None:
            selected.extend(records)
            LOGGER.info("selected all %d samples for %s", len(records), category)
            continue

        if len(records) < args.samples_per_category:
            raise RuntimeError(
                f"category {category} only has {len(records)} valid records, "
                f"need {args.samples_per_category}"
            )
        rng.shuffle(records)
        selected.extend(records[: args.samples_per_category])
        LOGGER.info("selected %d samples for %s", args.samples_per_category, category)

    return selected


def run_model_for_sample(
    model: CoarseBranchAnalysisNetwork,
    sample: ModelSampleRecord,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    gt_points = read_point_cloud_dat(sample.gt_path)
    raw_partial = read_point_cloud_dat(sample.raw_partial_path)
    raw_partial = align_partial_to_image_view(raw_partial, sample.raw_partial_path, sample.image_path)
    gt_norm, partial_norm, _center, _scale = normalize_with_gt(gt_points, raw_partial)

    partial_norm = repeat_if_needed(partial_norm, args.input_point_num)
    partial_tensor = torch.from_numpy(partial_norm).float().unsqueeze(0).to(device)
    image_tensor = read_image(sample.image_path).unsqueeze(0).to(device)

    with torch.inference_mode():
        partial_tensor = farthest_point_sample(partial_tensor, args.input_point_num)
        raw_partial_for_analysis = tensor_to_points(partial_tensor)
        partial_tensor = partial_tensor.permute(0, 2, 1).contiguous()
        x_coarse_out = model(partial_tensor, image_tensor)

    branch_points = {
        branch: tensor_to_points(model.coarse.last_branch_points[tensor_name])
        for branch, tensor_name in BRANCH_TENSOR_NAMES.items()
    }
    branch_points["Fused coarse"] = tensor_to_points(x_coarse_out)
    model.coarse.last_branch_points = {}
    del partial_tensor, image_tensor, x_coarse_out
    return gt_norm.astype(np.float64), raw_partial_for_analysis, branch_points


def make_invalid_record(
    sample: ModelSampleRecord,
    branch: str,
    reason: str,
    exception_message: str = "",
) -> dict:
    return {
        "category": sample.category,
        "sample_id": sample.sample_id,
        "object_id": sample.object_id,
        "view_id": sample.view_id,
        "branch": branch,
        "reason": reason,
        "exception_message": exception_message,
    }


def make_row(
    sample: ModelSampleRecord,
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
    source_counts: tuple[float, float, float] = (np.nan, np.nan, np.nan),
) -> dict:
    return {
        "category": sample.category,
        "sample_id": sample.sample_id,
        "object_id": sample.object_id,
        "view_id": sample.view_id,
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
        "normalize_mode": "gt_joint_for_model",
        "valid": True,
    }


def process_model_sample(
    model: CoarseBranchAnalysisNetwork,
    sample: ModelSampleRecord,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[dict], Optional[dict], list[dict]]:
    invalids: list[dict] = []
    try:
        gt_points, raw_partial_points, branch_points = run_model_for_sample(model, sample, args, device)
    except Exception as exc:
        LOGGER.warning("sample %s/%s forward failed: %s", sample.category, sample.sample_id, exc)
        cleanup_cuda(device)
        return [], None, [make_invalid_record(sample, "sample", "forward_failed", str(exc))]

    if not validate_points(gt_points, f"{sample.sample_id}:gt"):
        return [], None, [make_invalid_record(sample, "sample", "invalid_gt")]
    if not validate_points(raw_partial_points, f"{sample.sample_id}:raw_partial"):
        return [], None, [make_invalid_record(sample, "sample", "invalid_raw_partial")]

    try:
        gt_spacing = compute_gt_spacing(gt_points)
        tau_visible = args.visible_factor * gt_spacing
        tau_coverage = args.coverage_factor * gt_spacing
        visible_gt, missing_gt, _ = split_visible_missing_gt(gt_points, raw_partial_points, tau_visible)
    except Exception as exc:
        LOGGER.warning("sample %s/%s region split failed: %s", sample.category, sample.sample_id, exc)
        return [], None, [make_invalid_record(sample, "sample", "region_split_failed", str(exc))]

    if visible_gt.shape[0] == 0 or missing_gt.shape[0] == 0:
        reason = "empty_visible_gt" if visible_gt.shape[0] == 0 else "empty_missing_gt"
        LOGGER.warning(
            "sample %s/%s skipped: visible=%d missing=%d",
            sample.category,
            sample.sample_id,
            visible_gt.shape[0],
            missing_gt.shape[0],
        )
        return [], None, [make_invalid_record(sample, "sample", reason)]

    rows: list[dict] = []
    for branch in ["Part-FPS", "External", "Prediction-I1", "Prediction-I2", "Prediction-I3", "Fused coarse"]:
        points = branch_points[branch]
        if not validate_points(points, f"{sample.sample_id}:{branch}"):
            invalids.append(make_invalid_record(sample, branch, "invalid_branch_points"))
            continue
        visible_coverage, missing_coverage = compute_region_coverage(
            points,
            visible_gt,
            missing_gt,
            tau_coverage,
        )
        rows.append(
            make_row(
                sample,
                branch,
                points,
                gt_points,
                raw_partial_points,
                visible_gt,
                missing_gt,
                gt_spacing,
                tau_visible,
                tau_coverage,
                visible_coverage,
                missing_coverage,
                args,
            )
        )

    try:
        prediction_all = build_prediction_all(
            branch_points["Prediction-I1"],
            branch_points["Prediction-I2"],
            branch_points["Prediction-I3"],
        )
        if prediction_all.shape[0] != PREDICTION_ALL_STANDARD_COUNT:
            LOGGER.warning(
                "Prediction-All count for %s/%s is %d, expected %d; keeping actual points",
                sample.category,
                sample.sample_id,
                prediction_all.shape[0],
                PREDICTION_ALL_STANDARD_COUNT,
            )
            invalids.append(
                make_invalid_record(
                    sample,
                    "Prediction-All",
                    "nonstandard_prediction_all_count",
                    f"actual={prediction_all.shape[0]}, expected={PREDICTION_ALL_STANDARD_COUNT}",
                )
            )
        visible_coverage, missing_coverage = compute_region_coverage(
            prediction_all,
            visible_gt,
            missing_gt,
            tau_coverage,
        )
        rows.append(
            make_row(
                sample,
                "Prediction-All",
                prediction_all,
                gt_points,
                raw_partial_points,
                visible_gt,
                missing_gt,
                gt_spacing,
                tau_visible,
                tau_coverage,
                visible_coverage,
                missing_coverage,
                args,
                is_concatenated_branch=True,
                source_counts=(
                    branch_points["Prediction-I1"].shape[0],
                    branch_points["Prediction-I2"].shape[0],
                    branch_points["Prediction-I3"].shape[0],
                ),
            )
        )
    except Exception as exc:
        LOGGER.warning("Prediction-All failed for %s/%s: %s", sample.category, sample.sample_id, exc)
        invalids.append(make_invalid_record(sample, "Prediction-All", "prediction_all_failed", str(exc)))

    wide_row = build_wide_sample_row(sample, rows)
    if not args.no_print_sample_results and wide_row is not None:
        LOGGER.info(format_sample_result(wide_row))

    return rows, wide_row, invalids


def cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type != "cuda" or not torch.cuda.is_available():
        return
    try:
        torch.cuda.empty_cache()
    except RuntimeError as exc:
        LOGGER.warning("torch.cuda.empty_cache() failed after CUDA error: %s", exc)


def build_wide_sample_row(sample: ModelSampleRecord, rows: list[dict]) -> Optional[dict]:
    if not rows:
        return None
    first = rows[0]
    wide = {
        "category": sample.category,
        "sample_id": sample.sample_id,
        "object_id": sample.object_id,
        "view_id": sample.view_id,
        "gt_point_count": first["gt_point_count"],
        "raw_partial_point_count": first["raw_partial_point_count"],
        "visible_gt_count": first["visible_gt_count"],
        "missing_gt_count": first["missing_gt_count"],
        "gt_spacing": first["gt_spacing"],
        "tau_visible": first["tau_visible"],
        "tau_coverage": first["tau_coverage"],
    }
    for row in rows:
        key = row["branch"].lower().replace("-", "_").replace(" ", "_")
        wide[f"{key}_point_count"] = row["branch_point_count"]
        wide[f"{key}_visible_coverage"] = row["visible_coverage"]
        wide[f"{key}_missing_coverage"] = row["missing_coverage"]
    return wide


def format_sample_result(wide_row: dict) -> str:
    parts = [
        f"{branch}:V={wide_row.get(branch.lower().replace('-', '_').replace(' ', '_') + '_visible_coverage', np.nan) * 100:.1f}"
        f"/M={wide_row.get(branch.lower().replace('-', '_').replace(' ', '_') + '_missing_coverage', np.nan) * 100:.1f}"
        for branch in BRANCH_ORDER
    ]
    return f"sample_result {wide_row['category']}/{wide_row['sample_id']} " + " | ".join(parts)


def load_model_for_category(
    category: str,
    ckpt_path: Path,
    device: torch.device,
) -> CoarseBranchAnalysisNetwork:
    model = CoarseBranchAnalysisNetwork().to(device)
    load_compatible_checkpoint(model, ckpt_path, device)
    model.eval()
    return model


def get_ckpt_paths(args: argparse.Namespace) -> dict[str, Path]:
    ckpt_paths = {
        "plane": args.plane_ckpt,
        "watercraft": args.watercraft_ckpt,
        "cabinet": args.cabinet_ckpt,
        "car": args.car_ckpt,
    }
    return {
        category: Path(path)
        for category, path in ckpt_paths.items()
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", type=Path, default=Path(OPT.dataroot))
    parser.add_argument("--list-file", type=Path, default=Path("test_list2.txt"))
    parser.add_argument("--output-dir", type=Path, default=Path("./branch_coverage_model_results"))
    parser.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES, choices=DEFAULT_CATEGORIES)
    parser.add_argument(
        "--samples-per-category",
        type=int,
        default=None,
        help="Optional random subset size per category. Default uses all valid samples.",
    )
    parser.add_argument("--input-point-num", type=int, default=2048)
    parser.add_argument("--visible-factor", type=float, default=2.5)
    parser.add_argument("--coverage-factor", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="PyTorch device after CUDA_VISIBLE_DEVICES remapping. Default cuda:0 maps to physical GPU 5.",
    )
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"])
    parser.add_argument("--annotate", action="store_true")
    parser.add_argument("--no-per-category", action="store_true")
    parser.add_argument("--no-print-sample-results", action="store_true")
    parser.add_argument("--empty-cache-every", type=int, default=25)
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    parser.add_argument("--plane-ckpt", default=DEFAULT_CKPT_PATHS["plane"])
    parser.add_argument("--watercraft-ckpt", default=DEFAULT_CKPT_PATHS["watercraft"])
    parser.add_argument("--cabinet-ckpt", default=DEFAULT_CKPT_PATHS["cabinet"])
    parser.add_argument("--car-ckpt", default=DEFAULT_CKPT_PATHS["car"])
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.samples_per_category is not None and args.samples_per_category <= 0:
        raise ValueError("--samples-per-category must be positive")
    if args.empty_cache_every < 0:
        raise ValueError("--empty-cache-every must be non-negative")
    if args.visible_factor <= 0 or args.coverage_factor <= 0:
        raise ValueError("visible and coverage factors must be positive")
    if not args.dataroot.exists():
        raise FileNotFoundError(f"dataroot does not exist: {args.dataroot}")
    if not args.list_file.exists():
        raise FileNotFoundError(f"list file does not exist: {args.list_file}")
    args.formats = [fmt.lower().lstrip(".") for fmt in args.formats]
    bad_formats = [fmt for fmt in args.formats if fmt not in {"pdf", "png"}]
    if bad_formats:
        raise ValueError(f"unsupported formats: {bad_formats}")

    for category, ckpt_path in get_ckpt_paths(args).items():
        if category in args.categories and not ckpt_path.exists():
            raise FileNotFoundError(f"checkpoint for {category} does not exist: {ckpt_path}")


def resolve_device(args: argparse.Namespace) -> torch.device:
    device_name = args.device
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        LOGGER.warning("CUDA is not available; falling back to CPU")
        return torch.device("cpu")
    return torch.device(device_name)


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    validate_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args)
    LOGGER.info("device: %s", device)
    LOGGER.info("dataroot: %s", args.dataroot)
    LOGGER.info("list file: %s", args.list_file)
    LOGGER.info("output dir: %s", args.output_dir)
    LOGGER.info("categories: %s", ", ".join(args.categories))
    if args.samples_per_category is None:
        LOGGER.info("samples per category: all valid samples")
    else:
        LOGGER.info("samples per category: %d", args.samples_per_category)
    LOGGER.info("branch order: %s", " | ".join(BRANCH_ORDER))

    samples = discover_and_sample_records(args)
    category_counts = Counter(sample.category for sample in samples)
    for category in args.categories:
        LOGGER.info("selected %s: %d", category, category_counts[category])

    ckpt_paths = get_ckpt_paths(args)
    all_rows: list[dict] = []
    wide_rows: list[dict] = []
    invalid_rows: list[dict] = []

    for category in args.categories:
        LOGGER.info("processing category %s", category)
        model = load_model_for_category(category, ckpt_paths[category], device)
        category_samples = [sample for sample in samples if sample.category == category]
        for index, sample in enumerate(category_samples, start=1):
            LOGGER.info("processing %s sample %d/%d: %s", category, index, len(category_samples), sample.sample_id)
            rows, wide_row, invalids = process_model_sample(model, sample, args, device)
            all_rows.extend(rows)
            if wide_row is not None:
                wide_rows.append(wide_row)
            invalid_rows.extend(invalids)
            if args.empty_cache_every > 0 and index % args.empty_cache_every == 0:
                cleanup_cuda(device)
        del model
        cleanup_cuda(device)

    if not all_rows:
        raise RuntimeError("no valid branch coverage rows were produced")
    if not wide_rows:
        raise RuntimeError("no valid per-sample rows were produced")

    sample_df = sort_sample_results(pd.DataFrame(all_rows))
    summary_df, category_summary_df = aggregate_results(sample_df)
    wide_df = pd.DataFrame(wide_rows).sort_values(["category", "sample_id"]).reset_index(drop=True)
    invalid_df = pd.DataFrame(invalid_rows)

    sample_csv = args.output_dir / "sample_level_coverage.csv"
    wide_csv = args.output_dir / "per_sample_coverage_all.csv"
    summary_csv = args.output_dir / "summary_coverage.csv"
    category_summary_csv = args.output_dir / "category_summary_coverage.csv"
    invalid_csv = args.output_dir / "invalid_samples.csv"

    write_csv(sample_df, sample_csv)
    write_csv(wide_df, wide_csv)
    write_csv(summary_df, summary_csv)
    write_csv(category_summary_df, category_summary_csv)
    if not invalid_df.empty:
        write_csv(invalid_df, invalid_csv)

    main_plot_paths = [
        args.output_dir / f"branch_region_coverage.{fmt}"
        for fmt in args.formats
    ]
    plot_grouped_bar(summary_df, main_plot_paths, args.annotate)
    if not args.no_per_category:
        save_per_category_plots(
            category_summary_df,
            args.output_dir / "per_category",
            args.formats,
            args.annotate,
        )

    branch_counts = sample_df.groupby("branch")["sample_id"].count().to_dict()
    LOGGER.info("finished integrated model analysis")
    LOGGER.info("selected samples: %d", len(samples))
    LOGGER.info("valid per-sample rows: %d", len(wide_df))
    for branch in BRANCH_ORDER:
        LOGGER.info("valid branch rows for %s: %d", branch, int(branch_counts.get(branch, 0)))
    LOGGER.info("branch-level sample CSV: %s", sample_csv)
    LOGGER.info("per-sample wide CSV: %s", wide_csv)
    LOGGER.info("summary CSV: %s", summary_csv)
    LOGGER.info("category summary CSV: %s", category_summary_csv)
    if not invalid_df.empty:
        LOGGER.info("invalid samples CSV: %s", invalid_csv)
    for path in main_plot_paths:
        LOGGER.info("main plot: %s", path)


if __name__ == "__main__":
    main()
