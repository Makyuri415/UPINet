import math
import os
import os.path
import pickle
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def collate_fn(batch):
    batch = list(filter(lambda x: x is not None, batch))
    return torch.utils.data.dataloader.default_collate(batch)


def rotation_z(pts, theta):
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    rotation_matrix = np.array([[cos_theta, -sin_theta, 0.0],
                                [sin_theta, cos_theta, 0.0],
                                [0.0, 0.0, 1.0]])
    return pts @ rotation_matrix.T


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
    return np.asarray(points, dtype=np.float32)


class LJSJJDataLoader(Dataset):
    def __init__(self, filepath, data_path, status, pc_input_num=3500,
                 view_align=True, image_size=224):
        super(LJSJJDataLoader, self).__init__()
        self.pc_input_num = pc_input_num
        self.status = status
        self.filelist = []
        self.key = []
        self.cat = []
        self.view_align = view_align
        self.category = "ljsjj"

        with open(filepath, "r") as f:
            line = f.readline()
            while line:
                self.filelist.append(line)
                line = f.readline()

        self.imcomplete_path = os.path.join(data_path, "partial")
        self.gt_path = os.path.join(data_path, "GT")
        self.rendering_path = os.path.join(data_path, "images")

        for key in self.filelist:
            fields = key.strip().replace("/", ";").split(";")
            if len(fields) == 3:
                cat_id, sample_id, view_id = fields
            elif len(fields) == 2:
                cat_id = "ljsjj"
                sample_id, view_id = fields
            else:
                raise ValueError(f"Bad ljsjj split line: {key!r}")
            if cat_id != "ljsjj":
                continue
            self.cat.append(cat_id)
            self.key.append(f"{cat_id};{sample_id};{view_id.zfill(2)}\n")

        self.transform = transforms.Compose([
            transforms.Lambda(center_square_crop),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor()
        ])

        print(f"{status} data num: {len(self.key)}")

    def __getitem__(self, idx):
        key = self.key[idx]
        cat_id, sample_id, part_view_id = key.strip().split(";")

        pc_part_path = os.path.join(
            self.imcomplete_path, sample_id, part_view_id + ".dat")

        if self.view_align:
            image_view_id = part_view_id
        else:
            image_view_id = str(random.randint(0, 23)).rjust(2, "0")

        pc_path = os.path.join(self.gt_path, sample_id, image_view_id + ".dat")
        view_path = os.path.join(
            self.rendering_path, sample_id, "rendering", image_view_id + ".png")

        views = self.transform(Image.open(view_path).convert("RGB"))
        views = views[:3, :, :]

        pc = load_dat_points(pc_path)
        pc_part = load_dat_points(pc_part_path)

        if pc_part.shape[0] < self.pc_input_num:
            repeat = (self.pc_input_num // pc_part.shape[0]) + 1
            pc_part = np.repeat(pc_part, repeat, axis=0)[0:self.pc_input_num]

        image_view_id = view_path.split(".")[0].split("/")[-1]
        part_view_id = pc_part_path.split(".")[0].split("/")[-1]

        view_metadata = np.loadtxt(view_path[:-6] + "rendering_metadata.txt")

        theta_part = math.radians(view_metadata[int(part_view_id), 0])
        phi_part = math.radians(view_metadata[int(part_view_id), 1])

        theta_img = math.radians(view_metadata[int(image_view_id), 0])
        phi_img = math.radians(view_metadata[int(image_view_id), 1])

        pc_part = rotation_y(rotation_x(pc_part, -phi_part), np.pi + theta_part)
        pc_part = rotation_x(rotation_y(pc_part, np.pi - theta_img), phi_img)

        gt_mean = pc.mean(axis=0)
        pc = pc - gt_mean
        pc_L_max = np.max(np.sqrt(np.sum(abs(pc ** 2), axis=-1)))
        pc = pc / pc_L_max

        pc_part = pc_part - gt_mean
        pc_part = pc_part / pc_L_max

        return views.float(), torch.from_numpy(pc).float(), torch.from_numpy(pc_part).float()

    def __len__(self):
        return len(self.key)


if __name__ == "__main__":
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    LJSJJDataset = LJSJJDataLoader(
        "test_ljsjj_list.txt",
        data_path="/data/student/daihaotian/ljsjj",
        status="test",
        view_align=True)
    test_loader = DataLoader(LJSJJDataset,
                             batch_size=1,
                             num_workers=1,
                             shuffle=True,
                             drop_last=True)

    for image, gt, partial in tqdm(test_loader):
        print(image.shape, gt.shape, partial.shape)
        pass
