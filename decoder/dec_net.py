import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
import inspect
path = os.path.dirname(os.path.abspath(__file__))+'/'
sys.path.append(path+'utils/')
from pointnet2_ops.pointnet2_utils import grouping_operation
from utils import *

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir) 

from config import params

opt = params()

class MappingNet(nn.Module):
    def __init__(self, K1):
        super(MappingNet, self).__init__()
        self.K1 = K1

        self.fc1 = nn.Linear(256, 512)
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, 512)
        self.fc4 = nn.Linear(512, self.K1)
        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(512)
        self.bn3 = nn.BatchNorm1d(512)
        self.bn4 = nn.BatchNorm1d(self.K1)

    def forward(self, x):
        
        x = F.relu(self.bn1(self.fc1(x).permute(0,2,1)))
       
        x = x.permute(0,2,1)
        x = F.relu(self.bn2(self.fc2(x).permute(0,2,1)))
      
        x = x.permute(0,2,1)
        x = F.relu(self.bn3(self.fc3(x).permute(0,2,1)))
        x = x.permute(0,2,1)
        x = F.relu(self.bn4(self.fc4(x).permute(0,2,1)))
        
        x = x.permute(0,2,1)
       
        return x

class AXform(nn.Module):
    def __init__(self, K1, K2, N):
        super(AXform, self).__init__()
        self.K1 = K1
        self.K2 = K2
        self.N = N  

        self.conv1 = nn.Conv1d(K1, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 128, 1)  
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.softmax = nn.Softmax(dim=2)
        self.conv4 = nn.Conv1d(K2, 3, 1)

    def forward(self, x):
        x_base = x
        x = x.transpose(1, 2).contiguous()
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.conv3(x)
       
        x_weights = self.softmax(x)
        
        x = torch.bmm(x_weights, x_base)  
        
        x = x.transpose(1, 2).contiguous()
        x = self.conv4(x)
        x = x.transpose(1, 2).contiguous()

    
        return x


class MLP_Res(nn.Module):
    def __init__(self, in_dim=128, hidden_dim=None, out_dim=128):
        super(MLP_Res, self).__init__()
        if hidden_dim is None:
            hidden_dim = in_dim
        self.conv_1 = nn.Conv1d(in_dim, hidden_dim, 1)
        self.conv_2 = nn.Conv1d(hidden_dim, out_dim, 1)
        self.conv_shortcut = nn.Conv1d(in_dim, out_dim, 1)

    def forward(self, x):
        """
        Args:
            x: (B, out_dim, n)
        """
        shortcut = self.conv_shortcut(x)
        out = self.conv_2(torch.relu(self.conv_1(x))) + shortcut
        return out


class MLP_CONV(nn.Module):
    def __init__(self, in_channel, layer_dims, bn=None):
        super(MLP_CONV, self).__init__()
        layers = []
        last_channel = in_channel
        for out_channel in layer_dims[:-1]:
            layers.append(nn.Conv1d(last_channel, out_channel, 1))
            if bn:
                layers.append(nn.BatchNorm1d(out_channel))
            layers.append(nn.ReLU())
            last_channel = out_channel
        layers.append(nn.Conv1d(last_channel, layer_dims[-1], 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.mlp(inputs)

def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.

    src^T * dst = xn * xm + yn * ym + zn * zm；
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst

    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))  # B, N, M
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist

def query_knn(nsample, xyz, new_xyz, include_self=True):
    """Find k-NN of new_xyz in xyz"""
    pad = 0 if include_self else 1
    sqrdists = square_distance(new_xyz, xyz)  # B, S, N
    idx = torch.argsort(sqrdists, dim=-1, descending=False)[:, :, pad: nsample+pad]
    return idx.int()


class LearnableSimilarityMLP(nn.Module):
    def __init__(self, in_channel):
        super().__init__()
        self.in_channel = in_channel
        self.mlp = nn.Linear(in_channel * 2, 1)

    def forward(self, q, k, chunk_size=64):
        """
        q: (B, C, M)
        k: (B, C, N)
        返回:
            sim: (B, M, N)
        """
        B, C, M = q.shape
        _, _, N = k.shape

        sim_list = []
        for start in range(0, M, chunk_size):
            end = min(start + chunk_size, M)
            q_chunk = q[:, :, start:end].permute(0, 2, 1).unsqueeze(2)  # B, chunk, 1, C
            k_expand = k.permute(0, 2, 1).unsqueeze(1)                    # B, 1, N, C

            feat = torch.cat([q_chunk - k_expand, q_chunk * k_expand], dim=-1)  # B, chunk, N, 2C
            sim_chunk = self.mlp(feat).squeeze(-1)                             # B, chunk, N
            sim_list.append(sim_chunk)

        sim = torch.cat(sim_list, dim=1)  # B, M, N
        return sim

class BIGUImagePointFusion(nn.Module):
    def __init__(self, in_channel, dim=256, n_knn=16, pos_hidden_dim=64, num_heads=4):
        super().__init__()
        self.n_knn = n_knn
        self.conv_key = nn.Conv1d(in_channel, dim, 1)
        self.conv_value = nn.Conv1d(in_channel, dim, 1)
        self.conv_query = nn.Conv1d(in_channel, dim, 1)
        
        self.sim_mlp = LearnableSimilarityMLP(in_channel)
        
        self.pos_mlp = nn.Sequential(
            nn.Conv2d(3, pos_hidden_dim, 1),
            nn.BatchNorm2d(pos_hidden_dim),
            nn.ReLU(),
            nn.Conv2d(pos_hidden_dim, dim, 1)
        )

        self.attn_mlp_view = nn.Sequential(
            nn.Conv2d(dim, dim * num_heads, 1),
            nn.BatchNorm2d(dim * num_heads),
            nn.ReLU(),
            nn.Conv2d(dim * num_heads, dim, 1)
        )

        self.attn_mlp_geo = nn.Sequential(
            nn.Conv2d(dim, dim * num_heads, 1),
            nn.BatchNorm2d(dim * num_heads),
            nn.ReLU(),
            nn.Conv2d(dim * num_heads, dim, 1)
        )
        self.conv_view = nn.Conv1d(dim, in_channel, 1)
        self.conv_geo = nn.Conv1d(in_channel, in_channel, 1)

    def forward(self, pos, query_im, key_pc, value, include_self=True):
        identity = value
        query = self.conv_query(query_im)
        key = self.conv_key(key_pc)
        value = self.conv_value(value)

        qn = F.normalize(query, p=2, dim=1)
        kn = F.normalize(key, p=2, dim=1)
        sim_mat = torch.matmul(qn.permute(0, 2, 1), kn)
        _, idx_knn_view = torch.topk(sim_mat, k=self.n_knn, dim=-1, largest=True, sorted=False)
        idx_knn_view = idx_knn_view.int()
        key_view = grouping_operation(key, idx_knn_view)
        attention_view = self.attn_mlp_view(key_view)
        attention_view = torch.softmax(attention_view, -1)
        value_view = grouping_operation(value, idx_knn_view)
        agg_view = torch.sum(attention_view * value_view, dim=-1)
        feat_view = torch.bmm(torch.softmax(sim_mat.permute(0, 2, 1), dim=-1), agg_view.permute(0, 2, 1)).permute(0, 2, 1)
        
        feat_out = identity + self.conv_view(feat_view)
        return feat_out


class BIGUViewAwareUpsample(nn.Module):
    def __init__(self, dim_feat, up_factor=2, n_knn=16):
        super().__init__()
        self.dim_ps = 64
        self.n_knn = n_knn
        self.up_factor = up_factor

        self.mlp_1 = MLP_CONV(in_channel=3,
                              layer_dims=[int(dim_feat / 2), dim_feat])
        self.mlp_2 = MLP_CONV(in_channel=dim_feat * 3,
                              layer_dims=[dim_feat * 2, dim_feat])
        self.vgtransformer = BIGUImagePointFusion(in_channel=dim_feat,
                                                  dim=int(dim_feat / 2),
                                                  n_knn=n_knn)
        self.mlp_ps = MLP_CONV(in_channel=dim_feat,
                               layer_dims=[int(dim_feat / 2), self.dim_ps])
        self.ps = nn.ConvTranspose1d(self.dim_ps,
                                     dim_feat,
                                     up_factor,
                                     up_factor,
                                     bias=False)
        self.up_sampler = nn.Upsample(scale_factor=up_factor)

        self.pos_mlp = nn.Sequential(
            nn.Conv2d(3, dim_feat, 1),
            nn.BatchNorm2d(dim_feat),
            nn.ReLU()
        )
        self.attn_mlp = nn.Sequential(
            nn.Conv2d(dim_feat, dim_feat, 1),
            nn.BatchNorm2d(dim_feat),
            nn.ReLU(),
            nn.Conv2d(dim_feat, dim_feat, 1)
        )
        self.mlp_delta_feature = MLP_Res(in_dim=dim_feat * 2,
                                         hidden_dim=dim_feat,
                                         out_dim=int(dim_feat/2))
        
        self.mlp_delta = MLP_CONV(in_channel=int(dim_feat/2),
                                  layer_dims=[int(dim_feat/2), 3])
        self.child_feat_mlp = nn.Sequential(
            nn.Conv1d(dim_feat, dim_feat * up_factor, 1),
            nn.BatchNorm1d(dim_feat * up_factor),
            nn.ReLU(inplace=True),
            nn.Conv1d(dim_feat * up_factor, dim_feat * up_factor, 1),
            nn.BatchNorm1d(dim_feat * up_factor),
            nn.ReLU(inplace=True)
        )

    def forward(self, pcd_prev, feat_pc, feat_im, K_prev=None):
        B, C, N = feat_pc.shape

        H = self.vgtransformer(
            pcd_prev,
            feat_im,
            K_prev if K_prev is not None else feat_pc,
            K_prev if K_prev is not None else feat_pc
        )

        idx_knn = query_knn(self.n_knn, pcd_prev.permute(0,2,1), pcd_prev.permute(0,2,1))
        H_neighbors = grouping_operation(H.contiguous(), idx_knn)
        pos_neighbors = grouping_operation(pcd_prev, idx_knn)
        pos_rel = pos_neighbors - pcd_prev.unsqueeze(-1)
        pos_emb = self.pos_mlp(pos_rel)
        feat_rel = H_neighbors - H.unsqueeze(-1) + pos_emb
        attn = torch.softmax(self.attn_mlp(feat_rel), dim=-1)
        H_local = torch.sum(attn * (H_neighbors + pos_emb), dim=-1)

        H_fused = H + H_local
        B, C, N = H_fused.shape
        r = self.up_factor

        H_child = self.child_feat_mlp(H_fused)
        H_child = H_child.view(B, C, r, N)
        H_child = H_child.permute(0, 1, 3, 2)
        H_child = H_child.reshape(B, C, N * r)

        H_parent = H_fused.repeat_interleave(r, dim=2)
        delta_feat = torch.cat([H_child, H_parent], dim=1)
        delta_input = self.mlp_delta_feature(delta_feat)
        pcd_parent = pcd_prev.repeat_interleave(r, dim=2)
        delta = 0.05*torch.tanh(self.mlp_delta(delta_input))

        pcd_child = pcd_parent + delta

        return pcd_child, delta_input


class PointCloudLocalUpLayer(nn.Module):
    """Point-cloud-only local aggregation followed by offset upsampling."""

    def __init__(self, dim_feat, up_factor=2, n_knn=16):
        super().__init__()
        self.n_knn = n_knn
        self.up_factor = up_factor

        self.pos_mlp = nn.Sequential(
            nn.Conv2d(3, dim_feat, 1),
            nn.BatchNorm2d(dim_feat),
            nn.ReLU()
        )
        self.attn_mlp = nn.Sequential(
            nn.Conv2d(dim_feat, dim_feat, 1),
            nn.BatchNorm2d(dim_feat),
            nn.ReLU(),
            nn.Conv2d(dim_feat, dim_feat, 1)
        )
        self.child_feat_mlp = nn.Sequential(
            nn.Conv1d(dim_feat, dim_feat * up_factor, 1),
            nn.BatchNorm1d(dim_feat * up_factor),
            nn.ReLU(inplace=True),
            nn.Conv1d(dim_feat * up_factor, dim_feat * up_factor, 1),
            nn.BatchNorm1d(dim_feat * up_factor),
            nn.ReLU(inplace=True)
        )
        self.mlp_delta_feature = MLP_Res(
            in_dim=dim_feat * 2,
            hidden_dim=dim_feat,
            out_dim=dim_feat // 2
        )
        self.mlp_delta = MLP_CONV(
            in_channel=dim_feat // 2,
            layer_dims=[dim_feat // 2, 3]
        )

    def forward(self, pcd_prev, feat_pc, K_prev=None):
        """
        Args:
            pcd_prev: (B, 3, N)
            feat_pc: (B, C, N)
            K_prev: optional propagated point feature (B, C, N)
        """
        H = K_prev if K_prev is not None else feat_pc
        B, C, N = H.shape

        idx_knn = query_knn(
            self.n_knn,
            pcd_prev.permute(0, 2, 1),
            pcd_prev.permute(0, 2, 1)
        )
        H_neighbors = grouping_operation(H.contiguous(), idx_knn)
        pos_neighbors = grouping_operation(pcd_prev.contiguous(), idx_knn)
        pos_rel = pos_neighbors - pcd_prev.unsqueeze(-1)
        pos_emb = self.pos_mlp(pos_rel)

        feat_rel = H_neighbors - H.unsqueeze(-1) + pos_emb
        attn = torch.softmax(self.attn_mlp(feat_rel), dim=-1)
        H_local = torch.sum(attn * (H_neighbors + pos_emb), dim=-1)
        H_fused = H + H_local

        r = self.up_factor
        H_child = self.child_feat_mlp(H_fused)
        H_child = H_child.view(B, C, r, N)
        H_child = H_child.permute(0, 1, 3, 2).reshape(B, C, N * r)
        H_parent = H_fused.repeat_interleave(r, dim=2)

        child_feat = self.mlp_delta_feature(
            torch.cat([H_child, H_parent], dim=1)
        )
        delta = 0.05 * torch.tanh(self.mlp_delta(child_feat))
        pcd_parent = pcd_prev.repeat_interleave(r, dim=2)
        return pcd_parent + delta, child_feat


class SingleStageBIGUUpsample(BIGUViewAwareUpsample):
    """One-stage BIGU upsampling, normally 512 directly to 2048."""

    def __init__(self, dim_feat=256, up_factor=4, n_knn=16):
        super().__init__(
            dim_feat=dim_feat,
            up_factor=up_factor,
            n_knn=n_knn
        )


class RepeatMLPOffsetUpLayer(nn.Module):
    """Repeat parent points and predict child-specific offsets with MLPs."""

    def __init__(self, dim_feat, out_dim, up_factor=2, delta_scale=0.05):
        super().__init__()
        self.out_dim = out_dim
        self.up_factor = up_factor
        self.delta_scale = delta_scale

        self.child_feat_mlp = nn.Sequential(
            nn.Conv1d(dim_feat, dim_feat, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(dim_feat, out_dim * up_factor, 1)
        )
        self.offset_mlp = nn.Sequential(
            nn.Conv1d(dim_feat, dim_feat // 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(dim_feat // 2, 3 * up_factor, 1)
        )

    def forward(self, pcd_prev, feat_pc):
        """
        Args:
            pcd_prev: (B, 3, N)
            feat_pc: (B, C, N)
        """
        B, _, N = feat_pc.shape
        r = self.up_factor

        child_feat = self.child_feat_mlp(feat_pc)
        child_feat = child_feat.view(B, self.out_dim, r, N)
        child_feat = child_feat.permute(0, 1, 3, 2)
        child_feat = child_feat.reshape(B, self.out_dim, N * r)

        delta = self.offset_mlp(feat_pc)
        delta = delta.view(B, 3, r, N)
        delta = delta.permute(0, 1, 3, 2).reshape(B, 3, N * r)
        delta = self.delta_scale * torch.tanh(delta)

        pcd_parent = pcd_prev.repeat_interleave(r, dim=2)
        return pcd_parent + delta, child_feat


class DeltaGroundedImageCoarseGenerator(nn.Module):
    def __init__(
        self,
        feat_dim=256,
        img_dims=(64, 128, 256),
        coarse_feat_dim=256,
        nhead=4,
        dropout=0.0,
        coord_scale=1.0,
    ):
        super().__init__()

        self.feat_dim = feat_dim
        self.coarse_feat_dim = coarse_feat_dim
        self.coord_scale = coord_scale

        # =========================================================
        # Fixed candidate allocation
        # =========================================================
        self.num_part = 1024          # partial branch: FPS 1024
        self.num_external = 256       # external image point cloud: FPS 256
        self.num_img_each = 512       # I1 / I2 / I3 each predicts 512

        self.num_candidate = (
            self.num_part +
            self.num_external +
            3 * self.num_img_each
        )
        # 1024 + 256 + 3*512 = 2816

        self.num_coarse = 1024        # final FPS: num_candidate -> 1024

        # pc_feat is assumed to be [B, 256, 128]
        self.base_pc_tokens = 128

        assert self.num_img_each % self.base_pc_tokens == 0, \
            "num_img_each must be divisible by base_pc_tokens=128."

        self.seed_factor = self.num_img_each // self.base_pc_tokens
        # 512 // 128 = 4

        # =========================================================
        # 1. Global feature fusion: pc_global <-> img_global
        # =========================================================
        self.img3_global_proj = nn.Conv1d(img_dims[2], feat_dim, 1)

        self.global_attn = nn.MultiheadAttention(
            embed_dim=feat_dim,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True
        )
        self.global_norm = nn.LayerNorm(feat_dim)

        self.global_to_coarse = nn.Conv1d(
            feat_dim,
            coarse_feat_dim,
            1
        )

        # =========================================================
        # 2. Multi-scale image feature projectors
        #    I1/I2/I3 -> coarse_feat_dim
        # =========================================================
        self.img_projectors = nn.ModuleList([
            nn.Conv1d(img_dims[0], coarse_feat_dim, 1),
            nn.Conv1d(img_dims[1], coarse_feat_dim, 1),
            nn.Conv1d(img_dims[2], coarse_feat_dim, 1),
        ])

        # =========================================================
        # 3. PC-anchored seed MLPs
        #    直接处理 pc_feat，不再使用 pc_feat_projector
        # =========================================================
        self.pc_seed_mlps = nn.ModuleList([
            MLP_Res(
                in_dim=coarse_feat_dim,
                hidden_dim=coarse_feat_dim,
                out_dim=coarse_feat_dim
            ),
            MLP_Res(
                in_dim=coarse_feat_dim,
                hidden_dim=coarse_feat_dim,
                out_dim=coarse_feat_dim
            ),
            MLP_Res(
                in_dim=coarse_feat_dim,
                hidden_dim=coarse_feat_dim,
                out_dim=coarse_feat_dim
            ),
        ])

        # =========================================================
        # 4. Seed expanders
        #    [B, C, 128] -> [B, C*r, 128] -> [B, C, 128*r]
        #    r = self.seed_factor
        # =========================================================
        self.seed_expanders = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(
                    coarse_feat_dim,
                    coarse_feat_dim * self.seed_factor,
                    1
                ),
                nn.BatchNorm1d(coarse_feat_dim * self.seed_factor),
                nn.ReLU(inplace=True),
                nn.Conv1d(
                    coarse_feat_dim * self.seed_factor,
                    coarse_feat_dim * self.seed_factor,
                    1
                )
            ),
            nn.Sequential(
                nn.Conv1d(
                    coarse_feat_dim,
                    coarse_feat_dim * self.seed_factor,
                    1
                ),
                nn.BatchNorm1d(coarse_feat_dim * self.seed_factor),
                nn.ReLU(inplace=True),
                nn.Conv1d(
                    coarse_feat_dim * self.seed_factor,
                    coarse_feat_dim * self.seed_factor,
                    1
                )
            ),
            nn.Sequential(
                nn.Conv1d(
                    coarse_feat_dim,
                    coarse_feat_dim * self.seed_factor,
                    1
                ),
                nn.BatchNorm1d(coarse_feat_dim * self.seed_factor),
                nn.ReLU(inplace=True),
                nn.Conv1d(
                    coarse_feat_dim * self.seed_factor,
                    coarse_feat_dim * self.seed_factor,
                    1
                )
            ),
        ])

        # =========================================================
        # 5. Image attention for I1/I2/I3
        # =========================================================
        self.img_attns = nn.ModuleList([
            nn.MultiheadAttention(
                embed_dim=coarse_feat_dim,
                num_heads=nhead,
                dropout=dropout,
                batch_first=True
            ),
            nn.MultiheadAttention(
                embed_dim=coarse_feat_dim,
                num_heads=nhead,
                dropout=dropout,
                batch_first=True
            ),
            nn.MultiheadAttention(
                embed_dim=coarse_feat_dim,
                num_heads=nhead,
                dropout=dropout,
                batch_first=True
            ),
        ])

        self.img_norms = nn.ModuleList([
            nn.LayerNorm(coarse_feat_dim),
            nn.LayerNorm(coarse_feat_dim),
            nn.LayerNorm(coarse_feat_dim),
        ])

        # =========================================================
        # 6. Fusion MLPs for I1/I2/I3
        #    concat(pc_seed, img_ctx, global_expand)
        # =========================================================
        self.fusion_mlps = nn.ModuleList([
            MLP_Res(
                in_dim=coarse_feat_dim * 3,
                hidden_dim=512,
                out_dim=coarse_feat_dim
            ),
            MLP_Res(
                in_dim=coarse_feat_dim * 3,
                hidden_dim=512,
                out_dim=coarse_feat_dim
            ),
            MLP_Res(
                in_dim=coarse_feat_dim * 3,
                hidden_dim=512,
                out_dim=coarse_feat_dim
            ),
        ])

        # =========================================================
        # 7. Coordinate predictors for I1/I2/I3
        # =========================================================
        self.coord_predictors = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(coarse_feat_dim, 128, 1),
                nn.ReLU(inplace=True),
                nn.Conv1d(128, 64, 1),
                nn.ReLU(inplace=True),
                nn.Conv1d(64, 3, 1)
            ),
            nn.Sequential(
                nn.Conv1d(coarse_feat_dim, 128, 1),
                nn.ReLU(inplace=True),
                nn.Conv1d(128, 64, 1),
                nn.ReLU(inplace=True),
                nn.Conv1d(64, 3, 1)
            ),
            nn.Sequential(
                nn.Conv1d(coarse_feat_dim, 128, 1),
                nn.ReLU(inplace=True),
                nn.Conv1d(128, 64, 1),
                nn.ReLU(inplace=True),
                nn.Conv1d(64, 3, 1)
            ),
        ])

    def _predict_from_scale(
        self,
        scale_idx,
        img_feat,
        pc_feat,
        global_coarse,
    ):
        """
        scale_idx:
            0 -> I1
            1 -> I2
            2 -> I3

        img_feat:
            [B, C_img, H, W]

        pc_feat:
            [B, 256, 128]

        global_coarse:
            [B, 256, 1]

        return:
            points: [B, 3, num_img_each]
        """

        B, C, N = pc_feat.shape

        assert C == self.coarse_feat_dim, \
            "pc_feat channel must be equal to coarse_feat_dim."

        assert N == self.base_pc_tokens, \
            "This version assumes pc_feat has 128 tokens."

        # =========================================================
        # 1. Project image feature
        # =========================================================
        img_feat = img_feat.flatten(2)
        img_feat = self.img_projectors[scale_idx](img_feat)
        # [B, Cc, H*W]

        # =========================================================
        # 2. Build pc-anchored seed
        #    不使用 F.adaptive_max_pool1d
        #    直接从 pc_feat 经过 pc_seed_mlp 得到基础 seed
        # =========================================================
        pc_seed = self.pc_seed_mlps[scale_idx](pc_feat)
        # [B, Cc, 128]

        # =========================================================
        # 3. Expand seed: 128 -> num_img_each
        #    [B, Cc, 128] -> [B, Cc*r, 128] -> [B, Cc, 128*r]
        # =========================================================
        pc_seed = self.seed_expanders[scale_idx](pc_seed)
        # [B, Cc*r, 128]

        r = self.seed_factor

        pc_seed = pc_seed.view(B, self.coarse_feat_dim, r, N)
        pc_seed = pc_seed.permute(0, 1, 3, 2).contiguous()
        pc_seed = pc_seed.view(B, self.coarse_feat_dim, N * r)
        # [B, Cc, num_img_each]

        # =========================================================
        # 4. Add global condition
        # =========================================================
        global_expand = global_coarse.expand(
            -1,
            -1,
            self.num_img_each
        )
        # [B, Cc, num_img_each]

        pc_seed = pc_seed + global_expand
        # [B, Cc, num_img_each]

        # =========================================================
        # 5. Image-guided enhancement
        # =========================================================
        q = pc_seed.transpose(1, 2).contiguous()
        k = img_feat.transpose(1, 2).contiguous()

        img_ctx, _ = self.img_attns[scale_idx](q, k, k)
        img_ctx = self.img_norms[scale_idx](img_ctx + q)
        img_ctx = img_ctx.transpose(1, 2).contiguous()
        # [B, Cc, num_img_each]

        # =========================================================
        # 6. Fuse pc anchor + image context + global condition
        # =========================================================
        fused = torch.cat(
            [
                pc_seed,
                img_ctx,
                global_expand
            ],
            dim=1
        )
        # [B, 3*Cc, num_img_each]

        point_feat = self.fusion_mlps[scale_idx](fused)
        # [B, Cc, num_img_each]

        # =========================================================
        # 7. Predict coordinates
        # =========================================================
        points = self.coord_scale * torch.tanh(
            self.coord_predictors[scale_idx](point_feat)
        )
        # [B, 3, num_img_each]

        return points

    def forward(self, pc_feat, img_feats, partial_xyz, external_img_xyz):
        """
        pc_feat:
            [B, 256, 128]

        img_feats:
            img_feats[0] = I1: [B, 64,  H1, W1]
            img_feats[1] = I2: [B, 128, H2, W2]
            img_feats[2] = I3: [B, 256, H3, W3]

        partial_xyz:
            [B, 3, N]

        external_img_xyz:
            [B, 3, M]

        return:
            coarse_pc: [B, 3, 1024]
        """

        # =========================================================
        # 1. Global fusion
        # =========================================================
        pc_global, _ = pc_feat.max(dim=2, keepdim=True)
        # [B, 256, 1]

        I3_raw = img_feats[2].flatten(2)
        # [B, 256, H3*W3]

        I3_global_feat = self.img3_global_proj(I3_raw)
        img_global, _ = I3_global_feat.max(dim=2, keepdim=True)
        # [B, 256, 1]

        q = pc_global.transpose(1, 2).contiguous()
        k = img_global.transpose(1, 2).contiguous()

        fused_global, _ = self.global_attn(q, k, k)
        fused_global = self.global_norm(fused_global + q)
        fused_global = fused_global.transpose(1, 2).contiguous()
        # [B, 256, 1]

        global_coarse = self.global_to_coarse(fused_global)
        # [B, Cc, 1]

        # =========================================================
        # 2. Branch 1: partial point cloud
        #    不做 delta，直接 FPS
        # =========================================================
        part_points = farthest_point_sample(
            partial_xyz.transpose(1, 2).contiguous(),
            self.num_part
        )
        part_points = part_points.transpose(1, 2).contiguous()
        # [B, 3, num_part]

        # =========================================================
        # 3. Branch 2: external image-predicted point cloud
        #    模块外输入，直接 FPS
        # =========================================================
        external_points = farthest_point_sample(
            external_img_xyz.transpose(1, 2).contiguous(),
            self.num_external
        )
        external_points = external_points.transpose(1, 2).contiguous()
        # [B, 3, num_external]

        # =========================================================
        # 4. Branch 3: I1 / I2 / I3 image-enhanced pc seed
        # =========================================================
        I1_points = self._predict_from_scale(
            scale_idx=0,
            img_feat=img_feats[0],
            pc_feat=pc_feat,
            global_coarse=global_coarse
        )
        # [B, 3, num_img_each]

        I2_points = self._predict_from_scale(
            scale_idx=1,
            img_feat=img_feats[1],
            pc_feat=pc_feat,
            global_coarse=global_coarse
        )
        # [B, 3, num_img_each]

        I3_points = self._predict_from_scale(
            scale_idx=2,
            img_feat=img_feats[2],
            pc_feat=pc_feat,
            global_coarse=global_coarse
        )
        # [B, 3, num_img_each]

        # =========================================================
        # 5. Candidate coarse pool
        #    current:
        #       part:      1024
        #       external:   256
        #       I1/I2/I3: 3*512
        #       total:     2816
        # =========================================================
        candidate_pc = torch.cat(
            [
                part_points,
                external_points,
                I1_points,
                I2_points,
                I3_points
            ],
            dim=2
        )
        # [B, 3, num_candidate]

        # =========================================================
        # 6. Final FPS: num_candidate -> 1024
        # =========================================================
        coarse_pc = farthest_point_sample(
            candidate_pc.transpose(1, 2).contiguous(),
            self.num_coarse
        )
        coarse_pc = coarse_pc.transpose(1, 2).contiguous()
        # [B, 3, 1024]

        return coarse_pc.contiguous()


class DeltaGroundedImageCoarseGenerator0(nn.Module):
    def __init__(
        self,
        feat_dim=256,
        img_dims=(64, 128, 256),
        coarse_feat_dim=256,
        nhead=4,
        dropout=0.0,
        coord_scale=1.0,
    ):
        super().__init__()

        self.feat_dim = feat_dim
        self.coarse_feat_dim = coarse_feat_dim
        self.coord_scale = coord_scale

        # =========================================================
        # Fixed candidate allocation
        # =========================================================
        self.num_part = 1024          # partial branch: FPS 1024
        self.num_external = 512      # external image point cloud: FPS 256
        self.num_img_each = 512      # I1 / I2 / I3 each predicts 512

        self.num_candidate = (
            self.num_part +
            self.num_external +
            3 * self.num_img_each
        )
        # 512 + 512 + 3*256 = 1792

        self.num_coarse = 1024       # final FPS: 1792 -> 1024

        # =========================================================
        # 1. Global feature fusion: pc_global <-> img_global
        #    只用于生成全局条件，不再用全局特征 shuffle 生成点
        # =========================================================
        self.img3_global_proj = nn.Conv1d(img_dims[2], feat_dim, 1)

        self.global_attn = nn.MultiheadAttention(
            embed_dim=feat_dim,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True
        )
        self.global_norm = nn.LayerNorm(feat_dim)

        self.global_to_coarse = nn.Conv1d(
            feat_dim,
            coarse_feat_dim,
            1
        )

        # =========================================================
        # 2. Project pc feature
        #    后续 I1/I2/I3 分支都以 pc_feat_proj 作为基础 seed
        # =========================================================
        self.pc_feat_projector = nn.Conv1d(
            feat_dim,
            coarse_feat_dim,
            1
        )

        # =========================================================
        # 3. Multi-scale image feature projectors
        #    把 I1/I2/I3 都投影到 coarse_feat_dim
        # =========================================================
        self.img_projectors = nn.ModuleList([
            nn.Conv1d(img_dims[0], coarse_feat_dim, 1),  # I1: [B, 64, H1, W1]
            nn.Conv1d(img_dims[1], coarse_feat_dim, 1),  # I2: [B,128, H2, W2]
            nn.Conv1d(img_dims[2], coarse_feat_dim, 1),  # I3: [B,256, H3, W3]
        ])

        # =========================================================
        # 4. PC-anchored seed MLPs
        #    不再使用 learnable query
        #    每个尺度从 pc_feat_proj 中得到自己的 seed
        # =========================================================
        self.pc_seed_mlps = nn.ModuleList([
            MLP_Res(
                in_dim=coarse_feat_dim,
                hidden_dim=coarse_feat_dim,
                out_dim=coarse_feat_dim
            ),
            MLP_Res(
                in_dim=coarse_feat_dim,
                hidden_dim=coarse_feat_dim,
                out_dim=coarse_feat_dim
            ),
            MLP_Res(
                in_dim=coarse_feat_dim,
                hidden_dim=coarse_feat_dim,
                out_dim=coarse_feat_dim
            ),
        ])

        # =========================================================
        # 5. Image attention for I1/I2/I3
        #    query: pc_seed
        #    key/value: image tokens
        # =========================================================
        self.img_attns = nn.ModuleList([
            nn.MultiheadAttention(
                embed_dim=coarse_feat_dim,
                num_heads=nhead,
                dropout=dropout,
                batch_first=True
            ),
            nn.MultiheadAttention(
                embed_dim=coarse_feat_dim,
                num_heads=nhead,
                dropout=dropout,
                batch_first=True
            ),
            nn.MultiheadAttention(
                embed_dim=coarse_feat_dim,
                num_heads=nhead,
                dropout=dropout,
                batch_first=True
            ),
        ])

        self.img_norms = nn.ModuleList([
            nn.LayerNorm(coarse_feat_dim),
            nn.LayerNorm(coarse_feat_dim),
            nn.LayerNorm(coarse_feat_dim),
        ])

        # =========================================================
        # 6. Fusion MLPs for I1/I2/I3
        #    concat(pc_seed, img_ctx, global_expand)
        # =========================================================
        self.fusion_mlps = nn.ModuleList([
            MLP_Res(
                in_dim=coarse_feat_dim * 3,
                hidden_dim=512,
                out_dim=coarse_feat_dim
            ),
            MLP_Res(
                in_dim=coarse_feat_dim * 3,
                hidden_dim=512,
                out_dim=coarse_feat_dim
            ),
            MLP_Res(
                in_dim=coarse_feat_dim * 3,
                hidden_dim=512,
                out_dim=coarse_feat_dim
            ),
        ])

        # =========================================================
        # 7. Coordinate predictors for I1/I2/I3
        # =========================================================
        self.coord_predictors = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(coarse_feat_dim, 128, 1),
                nn.ReLU(inplace=True),
                nn.Conv1d(128, 64, 1),
                nn.ReLU(inplace=True),
                nn.Conv1d(64, 3, 1)
            ),
            nn.Sequential(
                nn.Conv1d(coarse_feat_dim, 128, 1),
                nn.ReLU(inplace=True),
                nn.Conv1d(128, 64, 1),
                nn.ReLU(inplace=True),
                nn.Conv1d(64, 3, 1)
            ),
            nn.Sequential(
                nn.Conv1d(coarse_feat_dim, 128, 1),
                nn.ReLU(inplace=True),
                nn.Conv1d(128, 64, 1),
                nn.ReLU(inplace=True),
                nn.Conv1d(64, 3, 1)
            ),
        ])

    def _predict_from_scale(
        self,
        scale_idx,
        img_feat,
        pc_feat_proj,
        global_coarse,
    ):
        """
        scale_idx:
            0 -> I1
            1 -> I2
            2 -> I3

        img_feat:
            [B, C_img, H, W]

        pc_feat_proj:
            [B, Cc, N_pc]

        global_coarse:
            [B, Cc, 1]

        return:
            points: [B, 3, num_img_each]
        """

        # =========================================================
        # 1. Project image feature
        # =========================================================
        img_feat = img_feat.flatten(2)
        img_feat = self.img_projectors[scale_idx](img_feat)
        # [B, Cc, H*W]

        # =========================================================
        # 2. Build pc-anchored seed
        #    从 pc_feat_proj 中压缩出固定 256 个 seed token
        # =========================================================
        pc_seed = F.adaptive_max_pool1d(
            pc_feat_proj,
            self.num_img_each
        )
        # [B, Cc, 256]

        pc_seed = self.pc_seed_mlps[scale_idx](pc_seed)
        # [B, Cc, 256]

        # =========================================================
        # 3. Add global condition
        # =========================================================
        global_expand = global_coarse.expand(
            -1,
            -1,
            self.num_img_each
        )
        # [B, Cc, 256]

        pc_seed = pc_seed + global_expand
        # [B, Cc, 256]

        # =========================================================
        # 4. Image-guided enhancement
        #    pc_seed attends to I1 / I2 / I3
        # =========================================================
        q = pc_seed.transpose(1, 2).contiguous()
        k = img_feat.transpose(1, 2).contiguous()

        img_ctx, _ = self.img_attns[scale_idx](q, k, k)
        img_ctx = self.img_norms[scale_idx](img_ctx + q)
        img_ctx = img_ctx.transpose(1, 2).contiguous()
        # [B, Cc, 256]

        # =========================================================
        # 5. Fuse pc anchor + image context + global condition
        # =========================================================
        fused = torch.cat(
            [
                pc_seed,
                img_ctx,
                global_expand
            ],
            dim=1
        )
        # [B, 3*Cc, 256]

        point_feat = self.fusion_mlps[scale_idx](fused)
        # [B, Cc, 256]

        # =========================================================
        # 6. Predict coordinates
        # =========================================================
        points = self.coord_scale * torch.tanh(
            self.coord_predictors[scale_idx](point_feat)
        )
        # [B, 3, 256]

        return points

    def forward(self, pc_feat, img_feats, partial_xyz, external_img_xyz):
        """
        pc_feat:
            [B, 256, N_pc]

        img_feats:
            img_feats[0] = I1: [B, 64,  H1, W1]
            img_feats[1] = I2: [B, 128, H2, W2]
            img_feats[2] = I3: [B, 256, H3, W3]

        partial_xyz:
            [B, 3, N]

        external_img_xyz:
            [B, 3, M]

        return:
            coarse_pc: [B, 3, 1024]
        """

        # =========================================================
        # 1. Global fusion
        # =========================================================
        pc_global, _ = pc_feat.max(dim=2, keepdim=True)
        # [B, 256, 1]

        I3_raw = img_feats[2].flatten(2)
        # [B, 256, H3*W3]

        I3_global_feat = self.img3_global_proj(I3_raw)
        img_global, _ = I3_global_feat.max(dim=2, keepdim=True)
        # [B, 256, 1]

        q = pc_global.transpose(1, 2).contiguous()
        k = img_global.transpose(1, 2).contiguous()

        fused_global, _ = self.global_attn(q, k, k)
        fused_global = self.global_norm(fused_global + q)
        fused_global = fused_global.transpose(1, 2).contiguous()
        # [B, 256, 1]

        global_coarse = self.global_to_coarse(fused_global)
        # [B, Cc, 1]

        # =========================================================
        # 2. Project pc feature
        # =========================================================
        pc_feat_proj = self.pc_feat_projector(pc_feat)
        # [B, Cc, N_pc]

        # =========================================================
        # 3. Branch 1: partial point cloud
        #    不做 delta，直接 FPS 到 512
        # =========================================================
        part_points = farthest_point_sample(
            partial_xyz.transpose(1, 2).contiguous(),
            self.num_part
        )
        part_points = part_points.transpose(1, 2).contiguous()
        # [B, 3, 512]

        # =========================================================
        # 4. Branch 2: external image-predicted point cloud
        #    模块外输入，直接 FPS 到 512
        # =========================================================
        external_points = farthest_point_sample(
            external_img_xyz.transpose(1, 2).contiguous(),
            self.num_external
        )
        external_points = external_points.transpose(1, 2).contiguous()
        # [B, 3, 512]

        # =========================================================
        # 5. Branch 3: I1 / I2 / I3 image-enhanced pc feature
        #    每个尺度预测 256 个点
        # =========================================================
        I1_points = self._predict_from_scale(
            scale_idx=0,
            img_feat=img_feats[0],
            pc_feat_proj=pc_feat_proj,
            global_coarse=global_coarse
        )
        # [B, 3, 256]

        I2_points = self._predict_from_scale(
            scale_idx=1,
            img_feat=img_feats[1],
            pc_feat_proj=pc_feat_proj,
            global_coarse=global_coarse
        )
        # [B, 3, 256]

        I3_points = self._predict_from_scale(
            scale_idx=2,
            img_feat=img_feats[2],
            pc_feat_proj=pc_feat_proj,
            global_coarse=global_coarse
        )
        # [B, 3, 256]

        # =========================================================
        # 6. Candidate coarse pool
        #    part:      512
        #    external:  512
        #    I1/I2/I3:  3*256
        #    total:     1792
        # =========================================================
        candidate_pc = torch.cat(
            [
                part_points,
                external_points,
                I1_points,
                I2_points,
                I3_points
            ],
            dim=2
        )
        # [B, 3, 1792]

        # =========================================================
        # 7. Final FPS: 1792 -> 1024
        # =========================================================
        coarse_pc = farthest_point_sample(
            candidate_pc.transpose(1, 2).contiguous(),
            self.num_coarse
        )
        coarse_pc = coarse_pc.transpose(1, 2).contiguous()
        # [B, 3, 1024]

        return coarse_pc.contiguous()

class UNetUpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()

        # 上采样（deconv）
        self.up = nn.ConvTranspose2d(
            in_ch, out_ch, kernel_size=2, stride=2
        )

        # concat 后的双卷积
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),

        )

    def forward(self, x, skip):
        x = self.up(x)                 # 上采样
        x = torch.cat([x, skip], dim=1)  # concat（不是 add）
        x = self.conv(x)               # 重新编码
        return x

class CrossAttnBlock(nn.Module):
    def __init__(self, dim=128, num_heads=4, ffn_dim=256):
        super().__init__()
 
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.ReLU(inplace=True),
            nn.Linear(ffn_dim, dim)
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, queries, img_tokens):
        """
        queries:    (B, N, D)
        img_tokens: (B, HW, D)
        """
        attn_out, _ = self.cross_attn(
            query=queries,
            key=img_tokens,
            value=img_tokens
        )
        queries = self.norm1(queries + attn_out)

        ffn_out = self.ffn(queries)
        queries = self.norm2(queries + ffn_out)

        return queries

class ImageToPointCoarseDecoder(nn.Module):
    def __init__(
        self,num_points=1024,hidden_dim=128,num_layers=1,num_heads=4,
    ):
        super().__init__()
        self.num_points = num_points
        self.hidden_dim = hidden_dim
        # learnable point queries 
        self.point_queries = nn.Parameter( torch.randn(num_points, hidden_dim) )
        # L = 2 cross-attn blocks
        self.layers = nn.ModuleList([
            CrossAttnBlock(
                dim=hidden_dim,
                num_heads=num_heads,
                ffn_dim=hidden_dim * 2
            )
            for _ in range(num_layers)
        ])

        # xyz head
        self.xyz_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 3)
        )
        self._init_weights() 
    
    def _init_weights(self): nn.init.normal_(self.point_queries, std=0.02)
        
    def forward(self, de3_view):

        B, C, H, W = de3_view.shape
       
        # ---- image tokens ----
        img_tokens = de3_view.flatten(2).transpose(1, 2)
        # (B, 784, 128)

        # ---- point queries ---- 
        queries = self.point_queries.unsqueeze(0).expand( B, -1, -1 ) # (B, N, 128)
        # ---- L cross-attn layers ----
        for layer in self.layers:
            queries = layer(queries, img_tokens)
        # ---- xyz prediction ----
        coarse_xyz = self.xyz_head(queries)

        return coarse_xyz
