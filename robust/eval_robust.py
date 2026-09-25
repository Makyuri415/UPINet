import torch
import os
import random
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "5"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataloader import ViPCDataLoader
from tqdm import tqdm
from torch.utils.data import DataLoader
from config import params
from model import Network
import torchvision.transforms.functional as vision_F
from decoder.utils.utils import *
opt = params()


IMAGE_BLUR_PROB = 0.4
IMAGE_AFFINE_PROB = 0.4
IMAGE_NOISE_PROB = 0.4
IMAGE_NOISE_STD = 0.04
IMAGE_BLUR_KERNEL_SIZE = 5
IMAGE_AFFINE_ROTATION = 8.0
IMAGE_AFFINE_SHEAR = 8.0
POINT_NOISE_STD = 0.015
POINT_NOISE_MIN_RATIO = 0.03
POINT_NOISE_MAX_RATIO = 0.08


def apply_image_gaussian_blur(image):
    perturbed = []
    for sample in image:
        if random.random() < IMAGE_BLUR_PROB:
            sample = vision_F.gaussian_blur(
                sample, kernel_size=IMAGE_BLUR_KERNEL_SIZE
            )
        perturbed.append(sample)
    return torch.stack(perturbed, dim=0)


def apply_image_affine(image):
    perturbed = []
    for sample in image:
        if random.random() < IMAGE_AFFINE_PROB:
            angle = random.uniform(-IMAGE_AFFINE_ROTATION, IMAGE_AFFINE_ROTATION)
            shear = [
                random.uniform(-IMAGE_AFFINE_SHEAR, IMAGE_AFFINE_SHEAR),
                random.uniform(-IMAGE_AFFINE_SHEAR, IMAGE_AFFINE_SHEAR),
            ]
            sample = vision_F.affine(
                sample,
                angle=angle,
                translate=[0, 0],
                scale=1.0,
                shear=shear,
            )
        perturbed.append(sample)
    return torch.stack(perturbed, dim=0)


def apply_image_gaussian_noise(image):
    mask = torch.rand(
        image.shape[0], 1, 1, 1, device=image.device
    ) < IMAGE_NOISE_PROB
    noisy = image + torch.randn_like(image) * IMAGE_NOISE_STD
    return torch.where(mask, noisy.clamp(0.0, 1.0), image)


def apply_point_gaussian_noise(partial):
    perturbed = partial.clone()
    batch_size, num_points, _ = perturbed.shape
    for batch_idx in range(batch_size):
        ratio = random.uniform(POINT_NOISE_MIN_RATIO, POINT_NOISE_MAX_RATIO)
        noise_num = max(1, int(num_points * ratio))
        point_idx = torch.randperm(num_points, device=partial.device)[:noise_num]
        perturbed[batch_idx, point_idx] += (
            torch.randn_like(perturbed[batch_idx, point_idx]) * POINT_NOISE_STD
        )
    return perturbed


def apply_robust_perturbations(image, partial):
    image = apply_image_gaussian_blur(image)
    image = apply_image_affine(image)
    image = apply_image_gaussian_noise(image)
    partial = apply_point_gaussian_noise(partial)
    return image, partial

ViPCDataset_test = ViPCDataLoader('test_list2.txt', data_path=opt.dataroot, status= "test", category = opt.cat)
test_loader = DataLoader(ViPCDataset_test,
                            batch_size=8,
                            num_workers=opt.nThreads,
                            shuffle=True,
                            drop_last=True)



model = Network().to(device)
model.load_state_dict(torch.load("/data/student/daihaotian/log/MAENet/MAENet_0.1_48_cabinet_train_Wed Sep 16 18:12:01 2026/ckpt_200.pt")['model_state_dict'], strict=False)
loss_eval = L2_ChamferEval_1000()
loss_f1 = F1Score()

loss_de = Loss_Density()

with torch.no_grad():
    model.eval()
    i = 0
    Loss = 0
    Loss_de_complete = 0
    Loss_de_final = 0
    f1_final = 0
    for data in tqdm(test_loader):
        i += 1
        image = data[0].to(device)
        partial = data[2].to(device)
        gt = data[1].to(device)  

        partial = farthest_point_sample(partial, 2048)
        gt = farthest_point_sample(gt, 2048)
        image, partial = apply_robust_perturbations(image, partial)
        partial = partial.permute(0, 2, 1)
        pc_generate,x_1024, final = model(partial, image)
        #Compute the eval loss
        loss = loss_eval(final, gt)
        f1, _, _  = loss_f1(final, gt)
        f1 = f1.mean()

        Loss += loss
        f1_final += f1

    Loss = Loss/i
    f1_final = f1_final/i


print(f"The evaluation loss for {opt.cat} is :{Loss}")
print(f"The F1-score for {opt.cat} is :{f1_final}")
