import argparse
import csv
import heapq
import importlib
import math
import os
import pickle
import sys
from pathlib import Path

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
    "/data/student/daihaotian/log/MAENet/bbMAENet_0.1_64_watercraft_train_Thu Jun 11 06:44:08 2026/ckpt_240.pt"
)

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


class ExtremeViewFailureDataset(Dataset):
    def __init__(
        self,
        list_path,
        data_path,
        category,
        pc_input_num=3500,
        image_size=224,
        view_mode="opposite",
        extreme_offset=12,
        max_samples=None,
    ):
        self.data_path = data_path
        self.pc_input_num = pc_input_num
        self.view_mode = view_mode
        self.extreme_offset = extreme_offset
        self.partial_root = os.path.join(data_path, "ShapeNetViPC-Partial")
        self.gt_root = os.path.join(data_path, "ShapeNetViPC-GT")
        self.view_root = os.path.join(data_path, "ShapeNetViPC-View")
        self.transform = transforms.Compose(
            [transforms.Resize(image_size), transforms.ToTensor()]
        )

        if category not in CAT_MAP:
            raise ValueError(f"Unknown category: {category}")
        selected_cat_id = CAT_MAP[category]

        self.samples = []
        with open(list_path, "r") as f:
            for line in f:
                cat_id, model_id, partial_view_id = line.strip().split(";")
                if cat_id != selected_cat_id:
                    continue
                for image_view_id in self._image_view_ids(partial_view_id):
                    self.samples.append(
                        {
                            "cat_id": cat_id,
                            "model_id": model_id,
                            "partial_view_id": partial_view_id,
                            "image_view_id": image_view_id,
                        }
                    )
                if max_samples is not None and len(self.samples) >= max_samples:
                    self.samples = self.samples[:max_samples]
                    break

        print(f"{category} extreme-view data num: {len(self.samples)}", flush=True)

    def _image_view_ids(self, partial_view_id):
        if self.view_mode == "same":
            return [partial_view_id]
        if self.view_mode == "opposite":
            return [f"{(int(partial_view_id) + self.extreme_offset) % 24:02d}"]
        if self.view_mode == "all":
            return [f"{idx:02d}" for idx in range(24)]
        raise ValueError(f"Unknown view_mode: {self.view_mode}")

    def _point_path(self, root, cat_id, model_id, view_id):
        return os.path.join(root, cat_id, model_id, f"{view_id}.dat")

    def _image_path(self, cat_id, model_id, view_id):
        return os.path.join(
            self.view_root, cat_id, model_id, "rendering", f"{view_id}.png"
        )

    def _metadata_path(self, cat_id, model_id):
        return os.path.join(
            self.view_root, cat_id, model_id, "rendering", "rendering_metadata.txt"
        )

    def _load_points(self, path):
        with open(path, "rb") as f:
            return pickle.load(f).astype(np.float32)

    def _load_image(self, cat_id, model_id, view_id):
        image = self.transform(Image.open(self._image_path(cat_id, model_id, view_id)))
        return image[:3, :, :].float()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        cat_id = sample["cat_id"]
        model_id = sample["model_id"]
        partial_view_id = sample["partial_view_id"]
        image_view_id = sample["image_view_id"]

        partial_path = self._point_path(
            self.partial_root, cat_id, model_id, partial_view_id
        )
        gt_path = self._point_path(self.gt_root, cat_id, model_id, image_view_id)

        image = self._load_image(cat_id, model_id, image_view_id)
        gt = self._load_points(gt_path)
        partial = self._load_points(partial_path)
        if partial.shape[0] < self.pc_input_num:
            repeat = self.pc_input_num // partial.shape[0] + 1
            partial = np.repeat(partial, repeat, axis=0)[: self.pc_input_num]

        view_metadata = np.loadtxt(self._metadata_path(cat_id, model_id))
        theta_part = math.radians(view_metadata[int(partial_view_id), 0])
        phi_part = math.radians(view_metadata[int(partial_view_id), 1])
        theta_img = math.radians(view_metadata[int(image_view_id), 0])
        phi_img = math.radians(view_metadata[int(image_view_id), 1])

        partial = rotation_y(rotation_x(partial, -phi_part), np.pi + theta_part)
        partial = rotation_x(rotation_y(partial, np.pi - theta_img), phi_img)

        gt_mean = gt.mean(axis=0)
        gt = gt - gt_mean
        scale = np.max(np.sqrt(np.sum(np.abs(gt**2), axis=-1)))
        gt = gt / scale
        partial = (partial - gt_mean) / scale

        partial_key = f"{cat_id}/{model_id}/{partial_view_id}"
        image_key = f"{cat_id}/{model_id}/{image_view_id}"
        return {
            "image": image,
            "gt": torch.from_numpy(gt).float(),
            "partial": torch.from_numpy(partial).float(),
            "cat_id": cat_id,
            "model_id": model_id,
            "partial_view_id": partial_view_id,
            "image_view_id": image_view_id,
            "partial_key": partial_key,
            "image_key": image_key,
        }


def build_model(module_name, class_name, checkpoint, device):
    module = importlib.import_module(module_name)
    model = getattr(module, class_name)().to(device)
    checkpoint_state = torch.load(checkpoint, map_location=device)
    if isinstance(checkpoint_state, dict) and "model_state_dict" in checkpoint_state:
        checkpoint_state = checkpoint_state["model_state_dict"]
    model.load_state_dict(checkpoint_state, strict=False)
    model.eval()
    return model


def chamfer_per_sample(loss_eval, pred, gt):
    dist1, dist2 = loss_eval.chamfer_dist(pred, gt)
    return (dist1.mean(dim=1) + dist2.mean(dim=1)) * 1000


def update_topk(top_failures, row, k):
    if k <= 0:
        return
    item = (row["cd"], row["partial_key"], row["image_key"], row)
    if len(top_failures) < k:
        heapq.heappush(top_failures, item)
    elif row["cd"] > top_failures[0][0]:
        heapq.heapreplace(top_failures, item)


def write_csv(path, rows):
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fieldnames = [
        "category",
        "cat_id",
        "model_id",
        "partial_view_id",
        "image_view_id",
        "partial_key",
        "image_key",
        "cd",
        "fscore",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_category(args, category, model, device, loss_eval, loss_f1):
    dataset = ExtremeViewFailureDataset(
        args.list_path,
        args.dataroot,
        category=category,
        view_mode=args.view_mode,
        extreme_offset=args.extreme_offset,
        max_samples=args.max_samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        drop_last=False,
    )

    cd_sum = 0.0
    fscore_sum = 0.0
    count = 0
    top_failures = []
    rows = []

    with torch.no_grad():
        for batch in tqdm(
            loader,
            desc=f"eval {category}",
            file=sys.stdout,
            dynamic_ncols=True,
            mininterval=0.5,
        ):
            image = batch["image"].to(device)
            partial = batch["partial"].to(device)
            gt = batch["gt"].to(device)

            partial = farthest_point_sample(partial, 2048).permute(0, 2, 1)
            gt = farthest_point_sample(gt, 2048)
            _, _, final = model(partial, image)

            cd = chamfer_per_sample(loss_eval, final, gt).reshape(-1)
            fscore, _, _ = loss_f1(final, gt)
            fscore = fscore.reshape(-1)

            cd_sum += cd.sum().item()
            fscore_sum += fscore.sum().item()
            count += cd.numel()

            for idx in range(cd.shape[0]):
                row = {
                    "category": category,
                    "cat_id": batch["cat_id"][idx],
                    "model_id": batch["model_id"][idx],
                    "partial_view_id": batch["partial_view_id"][idx],
                    "image_view_id": batch["image_view_id"][idx],
                    "partial_key": batch["partial_key"][idx],
                    "image_key": batch["image_key"][idx],
                    "cd": cd[idx].item(),
                    "fscore": fscore[idx].item(),
                }
                rows.append(row)
                update_topk(top_failures, row, args.topk)

    mean_cd = cd_sum / max(count, 1)
    mean_fscore = fscore_sum / max(count, 1)
    top_rows = [
        item[3] for item in sorted(top_failures, key=lambda value: value[0], reverse=True)
    ]
    return mean_cd, mean_fscore, top_rows, rows


def parse_args():
    opt = params()
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate extreme-view failures and report the top-K largest-CD cases "
            "for each category."
        )
    )
    parser.add_argument("--list-path", default="test_list2.txt")
    parser.add_argument("--dataroot", default=opt.dataroot)
    parser.add_argument("--category", default=opt.cat, help="Category name or all.")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=opt.categories,
        help="Categories used when --category all.",
    )
    parser.add_argument("--model-module", default="model")
    parser.add_argument("--model-class", default="Network")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--num-workers", type=int, default=opt.nThreads)
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument(
        "--view-mode",
        default="opposite",
        choices=["opposite", "all", "same"],
        help="opposite uses partial_view + --extreme-offset; all enumerates all 24 image views.",
    )
    parser.add_argument("--extreme-offset", type=int, default=12)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--csv",
        default=None,
        help="Optional CSV for all evaluated samples.",
    )
    parser.add_argument(
        "--topk-csv",
        default="extreme_view_top_failures.csv",
        help="CSV for the top-K failures from each category.",
    )
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    args = parse_args()
    device = torch.device(args.device)
    categories = args.categories if args.category == "all" else [args.category]

    model = build_model(args.model_module, args.model_class, args.checkpoint, device)
    loss_eval = L2_ChamferEval_1000()
    loss_f1 = F1Score()

    all_rows = []
    topk_rows = []
    print("\n=== Extreme-view failure evaluation ===")
    print(f"Model: {args.model_module}.{args.model_class}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"View mode: {args.view_mode}")

    for category in categories:
        mean_cd, mean_fscore, top_rows, rows = evaluate_category(
            args, category, model, device, loss_eval, loss_f1
        )
        all_rows.extend(rows)
        topk_rows.extend(top_rows)

        print(f"\nThe evaluation loss for {category} is :{mean_cd}")
        print(f"The F1-score for {category} is :{mean_fscore}")
        print(f"Top {len(top_rows)} largest-CD failures for {category}:")
        for rank, row in enumerate(top_rows, 1):
            print(
                f"  {rank}. partial={row['partial_key']} "
                f"image={row['image_key']} cd={row['cd']:.6f} "
                f"fscore={row['fscore']:.6f}"
            )

    write_csv(args.csv, all_rows)
    write_csv(args.topk_csv, topk_rows)
    if args.csv:
        print(f"\nAll per-sample rows saved to: {args.csv}")
    if args.topk_csv:
        print(f"Top failure rows saved to: {args.topk_csv}")


if __name__ == "__main__":
    main()
