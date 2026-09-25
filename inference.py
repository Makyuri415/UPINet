import os
os.environ["CUDA_VISIBLE_DEVICES"] = "6"
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions_maenet")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_maenet")
import pickle
import sys
import types

import numpy as np
import open3d as o3d
import torch
from PIL import Image
from torchvision import transforms

from config import params
from dataloader import rotation_x, rotation_y


_FPS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "decoder",
    "utils",
    "furthestPointSampling",
)
sys.path.append(_FPS_PATH)
import fps

_CHAMFER_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "decoder",
    "utils",
    "pyTorchChamferDistance",
    "chamfer_distance",
)
sys.path.append(_CHAMFER_PATH)
from chamfer_distance import ChamferDistance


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


# ===================== Modify these paths =====================
opt = params()
CKPT_PATH = "/data/student/daihaotian/log/MAENet/MAENet_0.1_64_chair_train_Thu Jun  4 20:27:13 2026/ckpt_185.pt"
INPUT_PC_PATH = "/data/student/daihaotian/ShapeNetViPC/ShapeNetViPC-Dataset/ShapeNetViPC-Dataset/ShapeNetViPC-Partial/03001627/3a8b5f5a627bb2e199b439fff97886d6/04.dat"
INPUT_IMAGE_PATH = "/data/student/daihaotian/ShapeNetViPC/ShapeNetViPC-Dataset/ShapeNetViPC-Dataset/ShapeNetViPC-View/03001627/3a8b5f5a627bb2e199b439fff97886d6/rendering/04.png"
OUTPATH = "/data/student/daihaotian/maenet"
# ==============================================================

INPUT_POINT_NUM = 2048
USE_DATALOADER_NORMALIZE = True
NORMALIZE_REF_PC_PATH = ""

CATEGORY_ID_TO_NAME = {
    "02691156": "plane",
    "02828884": "bench",
    "02933112": "cabinet",
    "02958343": "car",
    "03001627": "chair",
    "03211117": "monitor",
    "03636649": "lamp",
    "03691459": "speaker",
    "04090263": "firearm",
    "04256520": "couch",
    "04379243": "table",
    "04401088": "cellphone",
    "04530566": "watercraft",
}


def read_point_cloud(path):
    ext = os.path.splitext(path)[1].lower()

    if ext == ".dat":
        with open(path, "rb") as f:
            points = pickle.load(f)
    elif ext == ".npy":
        points = np.load(path)
    elif ext in [".txt", ".xyz", ".pts"]:
        points = np.loadtxt(path)
    elif ext in [".ply", ".pcd"]:
        pcd = o3d.io.read_point_cloud(path)
        points = np.asarray(pcd.points)
    else:
        raise ValueError("Unsupported point cloud format: " + ext)

    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("Point cloud must be Nx3.")
    return points[:, :3]


def read_image(path):
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
    ])
    image = Image.open(path).convert("RGB")
    return transform(image)[:3, :, :]


def save_ply(path, points):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    o3d.io.write_point_cloud(path, pcd)


def infer_vipc_gt_path(partial_path, image_path):
    if "ShapeNetViPC-Partial" not in partial_path:
        return ""

    gt_path = partial_path.replace("ShapeNetViPC-Partial", "ShapeNetViPC-GT")
    image_view_id = os.path.splitext(os.path.basename(image_path))[0]
    gt_path = os.path.join(os.path.dirname(gt_path), image_view_id + ".dat")
    return gt_path if os.path.exists(gt_path) else ""


def get_normalize_reference_path():
    if NORMALIZE_REF_PC_PATH:
        return NORMALIZE_REF_PC_PATH
    return infer_vipc_gt_path(INPUT_PC_PATH, INPUT_IMAGE_PATH)


def infer_category_name(partial_path):
    parts = os.path.normpath(partial_path).split(os.sep)
    for part in parts:
        if part in CATEGORY_ID_TO_NAME:
            return CATEGORY_ID_TO_NAME[part]
    return "unknown"


def get_sample_name(partial_path, image_path):
    object_id = os.path.basename(os.path.dirname(partial_path))
    view_id = os.path.splitext(os.path.basename(image_path))[0]
    if object_id:
        return object_id + "_" + view_id
    return os.path.splitext(os.path.basename(partial_path))[0]


def get_output_path(outpath, partial_path, image_path, stage):
    category_name = infer_category_name(partial_path)
    sample_name = get_sample_name(partial_path, image_path)
    return os.path.join(outpath, category_name, sample_name + f"_{stage}p.ply")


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


def save_stage_points(stage, tensor, normalize_mean, normalize_scale):
    points = tensor_to_points(tensor, normalize_mean, normalize_scale)
    output_path = get_output_path(OUTPATH, INPUT_PC_PATH, INPUT_IMAGE_PATH, stage)
    save_ply(output_path, points)
    print(f"saved {stage}:", output_path)
    print(f"{stage} points:", points.shape)


def save_array_points(stage, points, normalize_mean, normalize_scale):
    points = points * normalize_scale + normalize_mean
    output_path = get_output_path(OUTPATH, INPUT_PC_PATH, INPUT_IMAGE_PATH, stage)
    save_ply(output_path, points)
    print(f"saved {stage}:", output_path)
    print(f"{stage} points:", points.shape)


def align_partial_to_image_view(partial, partial_path, image_path):
    metadata_path = os.path.join(os.path.dirname(image_path), "rendering_metadata.txt")
    if not os.path.exists(metadata_path):
        print("rendering metadata not found, skip partial rotation:", metadata_path)
        return partial

    view_metadata = np.loadtxt(metadata_path)
    part_view_id = int(os.path.splitext(os.path.basename(partial_path))[0])
    image_view_id = int(os.path.splitext(os.path.basename(image_path))[0])

    theta_part = np.radians(view_metadata[part_view_id, 0])
    phi_part = np.radians(view_metadata[part_view_id, 1])
    theta_img = np.radians(view_metadata[image_view_id, 0])
    phi_img = np.radians(view_metadata[image_view_id, 1])

    partial = rotation_y(rotation_x(partial, -phi_part), np.pi + theta_part)
    partial = rotation_x(rotation_y(partial, np.pi - theta_img), phi_img)
    return partial.astype(np.float32)


def normalize_like_dataloader(partial):
    ref_path = get_normalize_reference_path()
    if ref_path:
        ref = read_point_cloud(ref_path)
        print("normalize reference:", ref_path)
    else:
        ref = partial
        print("normalize reference: input partial point cloud")

    mean = ref.mean(axis=0, keepdims=True)
    ref_centered = ref - mean
    scale = np.max(np.sqrt(np.sum(np.abs(ref_centered ** 2), axis=-1)))
    if scale <= 0:
        raise ValueError("Invalid normalization scale.")

    partial = (partial - mean) / scale
    return partial.astype(np.float32), mean.astype(np.float32), float(scale)


def repeat_if_needed(points, target_num=2048):
    if points.shape[0] >= target_num:
        return points
    repeat_num = target_num // points.shape[0] + 1
    return np.repeat(points, repeat_num, axis=0)[:target_num]


def load_normalized_gt(normalize_mean, normalize_scale):
    gt_path = infer_vipc_gt_path(INPUT_PC_PATH, INPUT_IMAGE_PATH)
    if not gt_path:
        print("GT not found, skip CD/F-score.")
        return None

    gt = read_point_cloud(gt_path)
    gt = (gt - normalize_mean) / normalize_scale
    print("metric GT:", gt_path)
    return gt.astype(np.float32)


def compute_cd_fscore(pred, gt, chamfer_dist, threshold=0.001):
    pred = pred.contiguous()
    gt = gt.contiguous()
    dist1, dist2 = chamfer_dist(pred, gt)
    cd = (dist1.mean(dim=1) + dist2.mean(dim=1)) * 1000
    precision_1 = torch.mean((dist1 < threshold).float(), dim=1)
    precision_2 = torch.mean((dist2 < threshold).float(), dim=1)
    fscore = 2 * precision_1 * precision_2 / (precision_1 + precision_2)
    fscore[torch.isnan(fscore)] = 0
    return cd, fscore


def print_inference_metrics(stage_tensors, gt_points, device):
    if gt_points is None:
        return

    gt = torch.from_numpy(gt_points).float().unsqueeze(0).to(device)
    gt = farthest_point_sample(gt, INPUT_POINT_NUM)
    chamfer_dist = ChamferDistance()

    print("\n=== Inference metrics ===")
    for stage, pred in stage_tensors:
        cd, fscore = compute_cd_fscore(pred, gt, chamfer_dist)
        print(f"{stage}: CD={cd.mean().item():.6f}, F-score={fscore.mean().item():.6f}")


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
    print("loaded compatible weights:", len(compatible_state))
    if unexpected:
        print("ignored unexpected checkpoint keys:", len(unexpected))
    if shape_mismatch:
        print("ignored shape-mismatched checkpoint keys:", len(shape_mismatch))
        for key, ckpt_shape, model_shape in shape_mismatch[:20]:
            print(f"  {key}: checkpoint {ckpt_shape}, model {model_shape}")


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = Network().to(device)
    load_compatible_checkpoint(model, CKPT_PATH, device)
    model.eval()

    image = read_image(INPUT_IMAGE_PATH).unsqueeze(0).to(device)

    partial_raw = read_point_cloud(INPUT_PC_PATH)
    partial_aligned = align_partial_to_image_view(
        partial_raw.copy(), INPUT_PC_PATH, INPUT_IMAGE_PATH
    )

    if USE_DATALOADER_NORMALIZE:
        partial, normalize_mean, normalize_scale = normalize_like_dataloader(partial_aligned)
    else:
        partial = partial_aligned
        normalize_mean = np.zeros((1, 3), dtype=np.float32)
        normalize_scale = 1.0

    partial = repeat_if_needed(partial, INPUT_POINT_NUM)
    gt_points = load_normalized_gt(normalize_mean, normalize_scale)
    save_array_points("partial", partial, normalize_mean, normalize_scale)
    if gt_points is not None:
        save_array_points("gt", gt_points, normalize_mean, normalize_scale)

    partial = torch.from_numpy(partial).float().unsqueeze(0).to(device)

    with torch.no_grad():
        partial = farthest_point_sample(partial, INPUT_POINT_NUM)
        partial = partial.permute(0, 2, 1)
        coarse, x1024, complete = model(partial, image)

    save_stage_points("coarse", coarse, normalize_mean, normalize_scale)
    save_stage_points("x1024", x1024, normalize_mean, normalize_scale)
    save_stage_points("complete", complete, normalize_mean, normalize_scale)
    print_inference_metrics(
        [("coarse", coarse), ("x1024", x1024), ("complete", complete)],
        gt_points,
        device,
    )


if __name__ == "__main__":
    main()
