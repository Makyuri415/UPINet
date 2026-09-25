import argparse
import csv
import importlib
import math
import os
import pickle
import re
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import params
from dataloader import rotation_x, rotation_y
from decoder.utils.utils import F1Score, L2_ChamferEval_1000, farthest_point_sample


DEFAULT_CHECKPOINT = (
    "/data/student/daihaotian/log/MAENet/MAENet_0.1_64_chair_train_Thu Jun  4 20:27:13 2026/ckpt_185.pt"
)
DEFAULT_CATEGORY = None


CAT_MAP = {
    "plane": "02691156",
    "bench": "02828884",
    "cabinet": "02933112",
    "car": "02958343",
    "chair": "03001627",
    "monitor": "03211117",
    "lamp": "03636649",
    "speaker": "03691459",
    "firearm": "04090263",
    "couch": "04256520",
    "table": "04379243",
    "cellphone": "04401088",
    "watercraft": "04530566",
}


class FixedPartialImageSwapDataset(Dataset):
    """Return one fixed raw partial with matched and deliberately swapped images."""

    def __init__(
        self,
        list_path,
        data_path,
        category="all",
        pc_input_num=3500,
        image_size=224,
        diff_view_offset=12,
        max_samples=None,
    ):
        self.data_path = data_path
        self.pc_input_num = pc_input_num
        self.diff_view_offset = diff_view_offset
        self.partial_root = os.path.join(data_path, "ShapeNetViPC-Partial")
        self.gt_root = os.path.join(data_path, "ShapeNetViPC-GT")
        self.view_root = os.path.join(data_path, "ShapeNetViPC-View")
        self.transform = transforms.Compose(
            [transforms.Resize(image_size), transforms.ToTensor()]
        )

        selected_cat = CAT_MAP.get(category, category)
        if category == "all":
            selected_cat = None

        entries = []
        with open(list_path, "r") as f:
            for line in f:
                cat_id, model_id, view_id = line.strip().split(";")
                if selected_cat is not None and cat_id != selected_cat:
                    continue
                entries.append((cat_id, model_id, view_id))

        by_cat = defaultdict(list)
        for entry in entries:
            by_cat[entry[0]].append(entry)

        self.samples = []
        for cat_id, model_id, view_id in entries:
            mismatched = self._find_same_category_mismatch(
                by_cat[cat_id], model_id, view_id
            )
            if mismatched is None:
                continue
            diff_view_id = self._different_view_id(view_id)
            self.samples.append(
                {
                    "cat_id": cat_id,
                    "model_id": model_id,
                    "view_id": view_id,
                    "diff_view_id": diff_view_id,
                    "mismatch_model_id": mismatched[1],
                    "mismatch_view_id": view_id,
                }
            )
            if max_samples is not None and len(self.samples) >= max_samples:
                break

    def _find_same_category_mismatch(self, entries, model_id, preferred_view_id):
        for cat_id, other_model_id, other_view_id in entries:
            if other_model_id != model_id and other_view_id == preferred_view_id:
                return cat_id, other_model_id, other_view_id
        for cat_id, other_model_id, other_view_id in entries:
            if other_model_id != model_id:
                return cat_id, other_model_id, other_view_id
        return None

    def _different_view_id(self, view_id):
        return f"{(int(view_id) + self.diff_view_offset) % 24:02d}"

    def _image_path(self, cat_id, model_id, view_id):
        return os.path.join(
            self.view_root, cat_id, model_id, "rendering", f"{view_id}.png"
        )

    def _point_path(self, root, cat_id, model_id, view_id):
        return os.path.join(root, cat_id, model_id, f"{view_id}.dat")

    def _load_image(self, cat_id, model_id, view_id):
        image = self.transform(Image.open(self._image_path(cat_id, model_id, view_id)))
        return image[:3, :, :].float()

    def _load_points(self, path):
        with open(path, "rb") as f:
            return pickle.load(f).astype(np.float32)

    def _load_aligned_partial_and_gt(
        self, cat_id, model_id, part_view_id, image_view_id
    ):
        gt_path = self._point_path(self.gt_root, cat_id, model_id, image_view_id)
        partial_path = self._point_path(
            self.partial_root, cat_id, model_id, part_view_id
        )
        metadata_path = os.path.join(
            self.view_root, cat_id, model_id, "rendering", "rendering_metadata.txt"
        )

        gt = self._load_points(gt_path)
        partial = self._load_points(partial_path)
        if partial.shape[0] < self.pc_input_num:
            repeat = self.pc_input_num // partial.shape[0] + 1
            partial = np.repeat(partial, repeat, axis=0)[: self.pc_input_num]

        view_metadata = np.loadtxt(metadata_path)
        theta_part = math.radians(view_metadata[int(part_view_id), 0])
        phi_part = math.radians(view_metadata[int(part_view_id), 1])
        theta_img = math.radians(view_metadata[int(image_view_id), 0])
        phi_img = math.radians(view_metadata[int(image_view_id), 1])

        partial = rotation_y(rotation_x(partial, -phi_part), np.pi + theta_part)
        partial = rotation_x(rotation_y(partial, np.pi - theta_img), phi_img)

        gt_mean = gt.mean(axis=0)
        gt = gt - gt_mean
        scale = np.max(np.sqrt(np.sum(np.abs(gt**2), axis=-1)))
        gt = gt / scale
        partial = (partial - gt_mean) / scale
        return torch.from_numpy(gt).float(), torch.from_numpy(partial).float()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        cat_id = sample["cat_id"]
        model_id = sample["model_id"]
        view_id = sample["view_id"]
        mismatch_model_id = sample["mismatch_model_id"]
        diff_view_id = sample["diff_view_id"]

        matched = self._load_image(cat_id, model_id, view_id)
        same_instance_diff_view = self._load_image(cat_id, model_id, diff_view_id)
        same_category_mismatch = self._load_image(cat_id, mismatch_model_id, view_id)
        gt_matched, partial_matched = self._load_aligned_partial_and_gt(
            cat_id, model_id, view_id, view_id
        )
        gt_diff_view, partial_diff_view = self._load_aligned_partial_and_gt(
            cat_id, model_id, view_id, diff_view_id
        )
        gt_mismatch, partial_mismatch = self._load_aligned_partial_and_gt(
            cat_id, model_id, view_id, view_id
        )

        return {
            "matched": matched,
            "same_instance_diff_view": same_instance_diff_view,
            "same_category_mismatch": same_category_mismatch,
            "gt_matched": gt_matched,
            "gt_same_instance_diff_view": gt_diff_view,
            "gt_same_category_mismatch": gt_mismatch,
            "partial_matched": partial_matched,
            "partial_same_instance_diff_view": partial_diff_view,
            "partial_same_category_mismatch": partial_mismatch,
            "cat_id": cat_id,
            "model_id": model_id,
            "view_id": view_id,
            "diff_view_id": diff_view_id,
            "mismatch_model_id": mismatch_model_id,
        }


def build_model(module_name, class_name, checkpoint, device):
    module = importlib.import_module(module_name)
    model = getattr(module, class_name)().to(device)
    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def infer_category_from_checkpoint(checkpoint):
    checkpoint_name = os.path.basename(os.path.dirname(checkpoint))
    for category in CAT_MAP:
        if f"_{category}_train_" in checkpoint_name:
            return category
    return None


def default_csv_from_checkpoint(checkpoint):
    run_name = os.path.basename(os.path.dirname(checkpoint))
    ckpt_name = os.path.splitext(os.path.basename(checkpoint))[0]
    csv_name = f"image_instance_prior_eval_{run_name}_{ckpt_name}.csv"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", csv_name).strip("_")


def update_stats(stats, condition, cd, f1):
    stats[condition]["cd_sum"] += cd.detach().sum().item()
    stats[condition]["f1_sum"] += f1.detach().sum().item()
    stats[condition]["count"] += cd.numel()


def chamfer_per_sample(loss_eval, array1, array2):
    dist1, dist2 = loss_eval.chamfer_dist(array1, array2)
    return (dist1.mean(dim=1) + dist2.mean(dim=1)) * 1000


def write_rows(path, rows):
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fieldnames = [
        "cat_id",
        "model_id",
        "view_id",
        "diff_view_id",
        "mismatch_model_id",
        "cd_matched",
        "cd_same_instance_diff_view",
        "cd_same_category_mismatch",
        "f1_matched",
        "f1_same_instance_diff_view",
        "f1_same_category_mismatch",
        "delta_cd_diff_view",
        "delta_cd_mismatch",
        "pred_cd_diff_view_to_matched",
        "pred_cd_mismatch_to_matched",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    opt = params()
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate whether the image branch uses instance-level cues or only "
            "same-category ShapeNet priors by fixing partial input and swapping images."
        )
    )
    parser.add_argument("--list-path", default="test_list2.txt")
    parser.add_argument("--dataroot", default=opt.dataroot)
    parser.add_argument("--category", default=None)
    parser.add_argument("--model-module", default="model")
    parser.add_argument("--model-class", default="Network")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--num-workers", type=int, default=opt.nThreads)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--diff-view-offset", type=int, default=12)
    parser.add_argument(
        "--csv",
        default=None,
        help="Output CSV path. Defaults to a name inferred from the checkpoint.",
    )
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Torch device. Use CUDA_VISIBLE_DEVICES outside the command to select a physical GPU.",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    category = (
        args.category
        or DEFAULT_CATEGORY
        or infer_category_from_checkpoint(args.checkpoint)
        or opt.cat
    )
    if args.csv is None:
        args.csv = default_csv_from_checkpoint(args.checkpoint)

    dataset = FixedPartialImageSwapDataset(
        args.list_path,
        args.dataroot,
        category=category,
        diff_view_offset=args.diff_view_offset,
        max_samples=args.max_samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        drop_last=False,
    )

    model = build_model(args.model_module, args.model_class, args.checkpoint, device)
    loss_eval = L2_ChamferEval_1000()
    loss_f1 = F1Score()

    conditions = [
        "matched",
        "same_instance_diff_view",
        "same_category_mismatch",
    ]
    stats = {
        condition: {"cd_sum": 0.0, "f1_sum": 0.0, "count": 0}
        for condition in conditions
    }
    gap_stats = defaultdict(list)
    rows = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="image-swap eval"):
            preds = {}
            cds = {}
            f1s = {}
            for condition in conditions:
                image = batch[condition].to(device)
                partial = batch[f"partial_{condition}"].to(device)
                gt = batch[f"gt_{condition}"].to(device)
                partial = farthest_point_sample(partial, 2048).permute(0, 2, 1)
                gt = farthest_point_sample(gt, 2048)
                _, _, pred = model(partial, image)
                cd = chamfer_per_sample(loss_eval, pred, gt)
                f1, _, _ = loss_f1(pred, gt)
                preds[condition] = pred
                cds[condition] = cd.reshape(-1)
                f1s[condition] = f1.reshape(-1)
                update_stats(stats, condition, cds[condition], f1s[condition])

            pred_cd_diff_view = torch.full_like(cds["matched"], float("nan"))
            pred_cd_mismatch = chamfer_per_sample(
                loss_eval,
                preds["same_category_mismatch"], preds["matched"]
            ).reshape(-1)

            delta_diff_view = cds["same_instance_diff_view"] - cds["matched"]
            delta_mismatch = cds["same_category_mismatch"] - cds["matched"]
            gap_stats["delta_cd_diff_view"].extend(delta_diff_view.cpu().tolist())
            gap_stats["delta_cd_mismatch"].extend(delta_mismatch.cpu().tolist())
            gap_stats["pred_cd_mismatch_to_matched"].extend(
                pred_cd_mismatch.cpu().tolist()
            )

            batch_size = cds["matched"].shape[0]
            for i in range(batch_size):
                rows.append(
                    {
                        "cat_id": batch["cat_id"][i],
                        "model_id": batch["model_id"][i],
                        "view_id": batch["view_id"][i],
                        "diff_view_id": batch["diff_view_id"][i],
                        "mismatch_model_id": batch["mismatch_model_id"][i],
                        "cd_matched": cds["matched"][i].item(),
                        "cd_same_instance_diff_view": cds[
                            "same_instance_diff_view"
                        ][i].item(),
                        "cd_same_category_mismatch": cds[
                            "same_category_mismatch"
                        ][i].item(),
                        "f1_matched": f1s["matched"][i].item(),
                        "f1_same_instance_diff_view": f1s[
                            "same_instance_diff_view"
                        ][i].item(),
                        "f1_same_category_mismatch": f1s[
                            "same_category_mismatch"
                        ][i].item(),
                        "delta_cd_diff_view": delta_diff_view[i].item(),
                        "delta_cd_mismatch": delta_mismatch[i].item(),
                        "pred_cd_diff_view_to_matched": pred_cd_diff_view[i].item(),
                        "pred_cd_mismatch_to_matched": pred_cd_mismatch[i].item(),
                    }
                )

    write_rows(args.csv, rows)

    print("\n=== Fixed-partial image swap evaluation ===")
    print(f"Samples: {len(dataset)}")
    print(f"Category: {category}")
    print(f"Model: {args.model_module}.{args.model_class}")
    print(f"Checkpoint: {args.checkpoint}")
    for condition in conditions:
        count = max(stats[condition]["count"], 1)
        cd = stats[condition]["cd_sum"] / count
        f1 = stats[condition]["f1_sum"] / count
        print(f"The evaluation loss for {category} [{condition}] is :{cd}")
        print(f"The F1-score for {category} [{condition}] is :{f1}")

    print("\n=== Paired gaps relative to matched image ===")
    for name, values in gap_stats.items():
        values = np.asarray(values, dtype=np.float64)
        print(f"{name:30s} mean={values.mean():.6f} std={values.std():.6f}")
    if args.csv:
        print(f"\nPer-sample CSV saved to: {args.csv}")


if __name__ == "__main__":
    main()
