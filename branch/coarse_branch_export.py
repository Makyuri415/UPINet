import os

os.environ["CUDA_VISIBLE_DEVICES"] = "5"
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions_upinet")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_upinet")

import argparse
import pickle
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from config import params
from dataloader import rotation_x, rotation_y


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

from decoder.dec_net import DeltaGroundedImageCoarseGenerator0
from model import Network as BaseNetwork


opt = params()

# Edit these defaults or pass command-line arguments.
CKPT_PATH = "/data/student/daihaotian/log/MAENet/bMAENet_0.1_72_plane_train_Sun May 31 19:20:35 2026/ckpt_180.pt"
INPUT_PC_PATH = "/data/student/daihaotian/ShapeNetViPC/ShapeNetViPC-Dataset/ShapeNetViPC-Dataset/ShapeNetViPC-Partial/02691156/1a888c2c86248bbcf2b0736dd4d8afe0/03.dat"
INPUT_IMAGE_PATH = "/data/student/daihaotian/ShapeNetViPC/ShapeNetViPC-Dataset/ShapeNetViPC-Dataset/ShapeNetViPC-View/02691156/1a888c2c86248bbcf2b0736dd4d8afe0/rendering/03.png"
OUTPATH = "/data/student/daihaotian/upinet_coarse_branches"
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
        )
        part_points = part_points.transpose(1, 2).contiguous()

        external_points = farthest_point_sample(
            external_img_xyz.transpose(1, 2).contiguous(),
            self.num_external,
        )
        external_points = external_points.transpose(1, 2).contiguous()

        I1_points = self._predict_from_scale(
            scale_idx=0,
            img_feat=img_feats[0],
            pc_feat_proj=pc_feat_proj,
            global_coarse=global_coarse,
        )
        I2_points = self._predict_from_scale(
            scale_idx=1,
            img_feat=img_feats[1],
            pc_feat_proj=pc_feat_proj,
            global_coarse=global_coarse,
        )
        I3_points = self._predict_from_scale(
            scale_idx=2,
            img_feat=img_feats[2],
            pc_feat_proj=pc_feat_proj,
            global_coarse=global_coarse,
        )

        candidate_pc = torch.cat(
            [part_points, external_points, I1_points, I2_points, I3_points],
            dim=2,
        )

        coarse_pc = farthest_point_sample(
            candidate_pc.transpose(1, 2).contiguous(),
            self.num_coarse,
        )
        coarse_pc = coarse_pc.transpose(1, 2).contiguous()

        self.last_branch_points = {
            "part_points": part_points,
            "external_points": external_points,
            "I1_points": I1_points,
            "I2_points": I2_points,
            "I3_points": I3_points,
        }
        return coarse_pc.contiguous()


class CoarseBranchExportNetwork(BaseNetwork):
    def __init__(self):
        super().__init__()
        self.coarse = ExportableDeltaGroundedImageCoarseGenerator0()


def read_point_cloud(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".dat":
        with open(path, "rb") as f:
            points = pickle.load(f)
    elif ext == ".npy":
        points = np.load(path)
    elif ext in [".txt", ".xyz", ".pts"]:
        points = np.loadtxt(path)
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
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected Nx3 points, got {points.shape}")

    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {points.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("end_header\n")
        np.savetxt(f, points, fmt="%.8f %.8f %.8f")


def infer_vipc_gt_path(partial_path, image_path):
    if "ShapeNetViPC-Partial" not in partial_path:
        return ""

    gt_path = partial_path.replace("ShapeNetViPC-Partial", "ShapeNetViPC-GT")
    image_view_id = os.path.splitext(os.path.basename(image_path))[0]
    gt_path = os.path.join(os.path.dirname(gt_path), image_view_id + ".dat")
    return gt_path if os.path.exists(gt_path) else ""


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
    return os.path.join(outpath, category_name, sample_name + f"_{stage}.ply")


def tensor_to_points(tensor, normalize_mean, normalize_scale):
    points = tensor.squeeze(0).detach().cpu().numpy()
    if points.ndim != 2:
        raise ValueError(f"Expected point tensor with 2 dims, got {points.shape}")
    if points.shape[1] == 3:
        pass
    elif points.shape[0] == 3:
        points = points.T
    else:
        raise ValueError(f"Expected Nx3 or 3xN points, got {points.shape}")
    return points * normalize_scale + normalize_mean


def save_tensor_points(stage, tensor, args, normalize_mean, normalize_scale):
    points = tensor_to_points(tensor, normalize_mean, normalize_scale)
    output_path = get_output_path(args.outpath, args.input_pc, args.input_image, stage)
    save_ply(output_path, points)
    print(f"saved {stage}: {output_path} {points.shape}")


def save_array_points(stage, points, args):
    output_path = get_output_path(args.outpath, args.input_pc, args.input_image, stage)
    save_ply(output_path, points)
    print(f"saved {stage}: {output_path} {points.shape}")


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


def get_normalize_reference_path(args):
    if args.normalize_ref_pc:
        return args.normalize_ref_pc
    return infer_vipc_gt_path(args.input_pc, args.input_image)


def normalize_like_dataloader(partial, args):
    ref_path = get_normalize_reference_path(args)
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


def repeat_if_needed(points, target_num):
    if points.shape[0] >= target_num:
        return points
    repeat_num = target_num // points.shape[0] + 1
    return np.repeat(points, repeat_num, axis=0)[:target_num]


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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=CKPT_PATH)
    parser.add_argument("--input-pc", default=INPUT_PC_PATH)
    parser.add_argument("--input-image", default=INPUT_IMAGE_PATH)
    parser.add_argument("--outpath", default=OUTPATH)
    parser.add_argument("--input-point-num", type=int, default=INPUT_POINT_NUM)
    parser.add_argument("--normalize-ref-pc", default=NORMALIZE_REF_PC_PATH)
    parser.add_argument(
        "--no-dataloader-normalize",
        action="store_true",
        help="Use input coordinates directly instead of ViPC dataloader normalization.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = CoarseBranchExportNetwork().to(device)
    load_compatible_checkpoint(model, args.ckpt, device)
    model.eval()

    image = read_image(args.input_image).unsqueeze(0).to(device)

    partial_raw = read_point_cloud(args.input_pc)
    partial_aligned = align_partial_to_image_view(
        partial_raw.copy(), args.input_pc, args.input_image
    )

    if not args.no_dataloader_normalize and USE_DATALOADER_NORMALIZE:
        partial, normalize_mean, normalize_scale = normalize_like_dataloader(
            partial_aligned, args
        )
    else:
        partial = partial_aligned
        normalize_mean = np.zeros((1, 3), dtype=np.float32)
        normalize_scale = 1.0

    partial = repeat_if_needed(partial, args.input_point_num)
    partial_tensor = torch.from_numpy(partial).float().unsqueeze(0).to(device)

    with torch.no_grad():
        partial_tensor = farthest_point_sample(partial_tensor, args.input_point_num)
        partial_tensor = partial_tensor.permute(0, 2, 1)
        _pc_generate, x_coarse_out, _final = model(partial_tensor, image)

    save_tensor_points("part", partial_tensor, args, normalize_mean, normalize_scale)
    gt_path = infer_vipc_gt_path(args.input_pc, args.input_image)
    if gt_path:
        save_array_points("gt", read_point_cloud(gt_path), args)
    else:
        print("gt not found, skip gt ply")

    save_tensor_points("x_coarse_out", x_coarse_out, args, normalize_mean, normalize_scale)

    for stage, tensor in model.coarse.last_branch_points.items():
        save_tensor_points(stage, tensor, args, normalize_mean, normalize_scale)

    print(
        "branch allocation:",
        f"part={model.coarse.num_part}",
        f"external={model.coarse.num_external}",
        f"I1/I2/I3 each={model.coarse.num_img_each}",
    )


if __name__ == "__main__":
    main()
