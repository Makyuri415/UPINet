import argparse
import math
import os
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from PIL import Image
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_CHECKPOINT = "/data/student/daihaotian/log/MAENet/MAENet_0.1_8_ljsjj_train_Sun Sep 20 23:18:14 2026/ckpt_70.pt"
DEFAULT_SAMPLE_ID = "21"
DEFAULT_VIEW_ID = "11"
DEFAULT_OUTPUT_ROOT = "/data/student/daihaotian/upinet_ljsjj"
DEFAULT_GPU = "6"
DEFAULT_SPLIT = "test_ljsjj_list.txt"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run UPINet inference on the ljsjj dataset.")
    parser.add_argument("--data-root", default="/data/student/daihaotian/ljsjj")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--sample-id", default=DEFAULT_SAMPLE_ID, help="Sample folder name, e.g. 01.")
    parser.add_argument("--view-id", default=DEFAULT_VIEW_ID, help="Two-digit view id, e.g. 00.")
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--gpu", default=DEFAULT_GPU)
    parser.add_argument("--input-point-num", type=int, default=2048)
    parser.add_argument("--single", action="store_true", help="Run only --sample-id/--view-id instead of the full split.")
    return parser.parse_args()


args = parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions_upinet_ljsjj")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_upinet_ljsjj")

_FPS_PATH = os.path.join(
    str(REPO_ROOT),
    "decoder",
    "utils",
    "furthestPointSampling",
)
sys.path.append(_FPS_PATH)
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

from model import Network


def rotation_y(pts, theta):
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    rotation_matrix = np.array([[cos_theta, 0.0, -sin_theta],
                                [0.0, 1.0, 0.0],
                                [sin_theta, 0.0, cos_theta]])
    return pts @ rotation_matrix.T


def rotation_x(pts, theta):
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    rotation_matrix = np.array([[1.0, 0.0, 0.0],
                                [0.0, cos_theta, -sin_theta],
                                [0.0, sin_theta, cos_theta]])
    return pts @ rotation_matrix.T


def center_square_crop(image):
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def load_dat_points(path):
    try:
        points = np.load(path, allow_pickle=True)
    except Exception:
        with open(path, "rb") as f:
            points = pickle.load(f)
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"{path} is not an Nx3 point cloud")
    return points[:, :3]


def read_image(path):
    image = Image.open(path).convert("RGB")
    transform = transforms.Compose([
        transforms.Lambda(center_square_crop),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    return transform(image)[:3, :, :]


def align_partial_to_image_view(partial, partial_path, image_path):
    metadata_path = image_path.parent / "rendering_metadata.txt"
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


def normalize_pair_like_dataloader(gt, partial):
    mean = gt.mean(axis=0, keepdims=True)
    gt_centered = gt - mean
    scale = np.max(np.sqrt(np.sum(np.abs(gt_centered ** 2), axis=-1)))
    if scale <= 0:
        raise ValueError("Invalid normalization scale.")
    gt_norm = gt_centered / scale
    partial_norm = (partial - mean) / scale
    return gt_norm.astype(np.float32), partial_norm.astype(np.float32), mean.astype(np.float32), float(scale)


def repeat_if_needed(points, target_num):
    if points.shape[0] >= target_num:
        return points
    repeat_num = target_num // points.shape[0] + 1
    return np.repeat(points, repeat_num, axis=0)[:target_num]


def tensor_to_points(tensor, normalize_mean, normalize_scale):
    points = tensor.squeeze(0).detach().cpu().numpy()
    if points.ndim != 2:
        raise ValueError(f"Expected point tensor with 2 dims after squeeze, got {points.shape}")
    if points.shape[1] == 3:
        pass
    elif points.shape[0] == 3:
        points = points.T
    else:
        raise ValueError(f"Expected point tensor as Nx3 or 3xN, got {points.shape}")
    return points * normalize_scale + normalize_mean


def extract_state_dict(checkpoint):
    for key in ("model_state_dict", "model", "state_dict"):
        if isinstance(checkpoint, dict) and key in checkpoint:
            return checkpoint[key]
    return checkpoint


def normalize_key(key):
    return key.replace("module.", "", 1) if key.startswith("module.") else key


def load_compatible_checkpoint(model, ckpt_path, device):
    checkpoint = torch.load(ckpt_path, map_location=device)
    checkpoint_state = extract_state_dict(checkpoint)
    checkpoint_state = {
        normalize_key(key): value
        for key, value in checkpoint_state.items()
    }
    model.load_state_dict(checkpoint_state, strict=False)
    print("loaded checkpoint:", ckpt_path)


def save_ply(path, points):
    path.parent.mkdir(parents=True, exist_ok=True)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    o3d.io.write_point_cloud(str(path), pcd)


def split_key(line):
    fields = line.strip().replace("/", ";").split(";")
    if len(fields) == 3:
        return fields[1], fields[2].zfill(2)
    if len(fields) == 2:
        return fields[0], fields[1].zfill(2)
    raise ValueError(f"Bad split line: {line!r}")


def load_split_items(split_path):
    path = Path(split_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    with open(path, "r", encoding="utf-8") as f:
        return [split_key(line) for line in f if line.strip()]


def run_one(model, device, data_root, sample_id, view_id):
    view_id = view_id.zfill(2)

    gt_path = data_root / "GT" / sample_id / f"{view_id}.dat"
    part_path = data_root / "partial" / sample_id / f"{view_id}.dat"
    image_path = data_root / "images" / sample_id / "rendering" / f"{view_id}.png"
    for path in [gt_path, part_path, image_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    image = read_image(image_path).unsqueeze(0).to(device)
    gt_raw = load_dat_points(gt_path)
    part_raw = load_dat_points(part_path)
    part_aligned = align_partial_to_image_view(part_raw.copy(), part_path, image_path)

    gt_norm, part_norm, mean, scale = normalize_pair_like_dataloader(gt_raw, part_aligned)
    part_input = repeat_if_needed(part_norm, args.input_point_num)
    part_input = torch.from_numpy(part_input).float().unsqueeze(0).to(device)

    with torch.no_grad():
        part_input = farthest_point_sample(part_input, args.input_point_num)
        part_input = part_input.permute(0, 2, 1)
        _, _, complete = model(part_input, image)

    complete = tensor_to_points(complete, mean, scale)

    out_dir = Path(args.output_root) / sample_id / view_id
    save_ply(out_dir / "gt.ply", gt_raw)
    save_ply(out_dir / "part.ply", part_aligned)
    save_ply(out_dir / "complete.ply", complete)

    print("saved gt:", out_dir / "gt.ply")
    print("saved part:", out_dir / "part.ply")
    print("saved complete:", out_dir / "complete.ply")
    print("points:", {"gt": gt_raw.shape, "part": part_aligned.shape, "complete": complete.shape})


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data_root = Path(args.data_root)

    model = Network().to(device)
    load_compatible_checkpoint(model, args.checkpoint, device)
    model.eval()

    if args.single:
        items = [(args.sample_id, args.view_id.zfill(2))]
    else:
        items = load_split_items(args.split)

    print(f"inference samples: {len(items)}")
    for index, (sample_id, view_id) in enumerate(items, start=1):
        print(f"[{index}/{len(items)}] sample:{sample_id} view:{view_id}")
        run_one(model, device, data_root, sample_id, view_id)


if __name__ == "__main__":
    main()
