import os
import sys

import torch
import torch.nn as nn

path = os.path.dirname(os.path.abspath(__file__)) + "/"
sys.path.append(path + "furthestPointSampling/")
sys.path.append(path + "pyTorchChamferDistance/chamfer_distance/")

import fps
from chamfer_distance import ChamferDistance


def farthest_point_sample(xyz, npoints):
    idx = fps.furthest_point_sample(xyz, npoints)
    new_points = fps.gather_operation(
        xyz.transpose(1, 2).contiguous(), idx
    ).transpose(1, 2).contiguous()
    return new_points


class L2_ChamferLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.chamfer_dist = ChamferDistance()

    def forward(self, array1, array2):
        dist1, dist2 = self.chamfer_dist(array1, array2)
        return (torch.mean(dist1) + torch.mean(dist2)) * 10


class L2_ChamferEval(nn.Module):
    def __init__(self):
        super().__init__()
        self.chamfer_dist = ChamferDistance()

    def forward(self, array1, array2):
        dist1, dist2 = self.chamfer_dist(array1, array2)
        return (torch.mean(dist1) + torch.mean(dist2)) * 10000


class L2_ChamferEval_1000(nn.Module):
    def __init__(self):
        super().__init__()
        self.chamfer_dist = ChamferDistance()

    def forward(self, array1, array2):
        dist1, dist2 = self.chamfer_dist(array1, array2)
        return (torch.mean(dist1) + torch.mean(dist2)) * 1000


def compute_knn_distances(points, k):
    distances = torch.cdist(points, points, p=2)
    knn_distances, _ = torch.topk(distances, k + 1, largest=False, dim=-1)
    knn_distances = knn_distances[:, :, 1:]
    return torch.std(knn_distances, dim=-1).mean(dim=-1)


class Loss_Density(nn.Module):
    def __init__(self, K=5):
        super().__init__()
        self.K = K

    def forward(self, pred):
        return compute_knn_distances(pred, self.K).mean()


class F1Score(nn.Module):
    def __init__(self):
        super().__init__()
        self.chamfer_dist = ChamferDistance()

    def forward(self, array1, array2, threshold=0.001):
        dist1, dist2 = self.chamfer_dist(array1, array2)
        precision_1 = torch.mean((dist1 < threshold).float(), dim=1)
        precision_2 = torch.mean((dist2 < threshold).float(), dim=1)
        fscore = 2 * precision_1 * precision_2 / (precision_1 + precision_2)
        fscore[torch.isnan(fscore)] = 0
        return fscore, precision_1, precision_2
