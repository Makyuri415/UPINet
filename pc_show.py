import os
import math
import pickle
import numpy as np
import open3d as o3d


def rotation_x(pts, theta):
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    rotation_matrix = np.array([
        [1.0, 0.0, 0.0],
        [0.0, cos_theta, -sin_theta],
        [0.0, sin_theta, cos_theta]
    ])
    return pts @ rotation_matrix.T


def rotation_y(pts, theta):
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    rotation_matrix = np.array([
        [cos_theta, 0.0, -sin_theta],
        [0.0, 1.0, 0.0],
        [sin_theta, 0.0, cos_theta]
    ])
    return pts @ rotation_matrix.T


def normalize_points(points):
    points = points[:, :3]
    points = points[np.isfinite(points).all(axis=1)]

    center = points.mean(axis=0)
    points = points - center

    scale = np.max(np.linalg.norm(points, axis=1))
    points = points / scale

    return points


# partial 点云路径
pc_part_path = "/data/student/daihaotian/ShapeNetViPC/ShapeNetViPC-Dataset/ShapeNetViPC-Dataset/ShapeNetViPC-Partial/03636649/1a5ebc8575a4e5edcc901650bbbbb0b5/02.dat"

# 图像路径，决定你要对齐到哪个图像视角
view_path = "/data/student/daihaotian/ShapeNetViPC/ShapeNetViPC-Dataset/ShapeNetViPC-Dataset/ShapeNetViPC-View/03636649/1a48f00729981afbc01ff6a6aade8d2/rendering/01.png"

with open(pc_part_path, "rb") as f:
    pc_part = pickle.load(f).astype(np.float32)

pc_part = pc_part[:, :3]
pc_part = pc_part[np.isfinite(pc_part).all(axis=1)]

image_view_id = os.path.splitext(os.path.basename(view_path))[0]
part_view_id = os.path.splitext(os.path.basename(pc_part_path))[0]

metadata_path = os.path.join(os.path.dirname(view_path), "rendering_metadata.txt")
view_metadata = np.loadtxt(metadata_path)

theta_part = math.radians(view_metadata[int(part_view_id), 0])
phi_part = math.radians(view_metadata[int(part_view_id), 1])

theta_img = math.radians(view_metadata[int(image_view_id), 0])
phi_img = math.radians(view_metadata[int(image_view_id), 1])

# 和 dataloader 完全一致的旋转操作
pc_part = rotation_y(rotation_x(pc_part, -phi_part), np.pi + theta_part)
pc_part = rotation_x(rotation_y(pc_part, np.pi - theta_img), phi_img)

# 为了可视化，额外做归一化
pc_part = normalize_points(pc_part)

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(pc_part)
save_path = "/home/daihaotian/MAENet/figs/rotated_pc_gt6.ply"
o3d.io.write_point_cloud(save_path, pcd)
print("saved rotated_pc_part.ply")