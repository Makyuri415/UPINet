import torch
import torch.nn as nn

from encoder_dgcnn.dgcnn import DGCNN, DGCNNFeature512
from config import params
from torchvision import models
from decoder.dec_net import *
from decoder.utils.utils import *
#from propagation import Propagation
import matplotlib.pyplot as plt
import os
from sklearn.decomposition import PCA
from bigu_stage_evolution.stage_outputs import make_stage_outputs
p = params()

def visualize_feature_map_pca(feat, name, vis_id):
    """
    feat: (B, C, H, W)
    使用 PCA 可视化 feature map
    """
    feat = feat.detach().cpu()
    B, C, H, W = feat.shape
    save_dir = "/data/student/daihaotian/feature_vis"
    os.makedirs("/data/student/daihaotian/feature_vis", exist_ok=True)

    for b in range(B):
        f = feat[b]  # (C, H, W)

        # reshape → (H*W, C)
        f_flat = f.view(C, -1).permute(1, 0)  # (H*W, C)

        # PCA降到3维
        pca = PCA(n_components=3)
        f_pca = pca.fit_transform(f_flat)

        # reshape回图像
        f_pca = f_pca.reshape(H, W, 3)

        # normalize到[0,1]
                # 保留 RGB PCA 语义，但增强显示效果
        for c in range(3):
            low = np.percentile(f_pca[:, :, c], 1)
            high = np.percentile(f_pca[:, :, c], 99)
            f_pca[:, :, c] = np.clip(
                (f_pca[:, :, c] - low) / (high - low + 1e-6),
                0,
                1
            )

        gamma = 0.75
        f_pca = np.power(f_pca, gamma)

        mean = f_pca.mean(axis=2, keepdims=True)
        saturation = 1.25
        f_pca = np.clip(mean + saturation * (f_pca - mean), 0, 1)

        plt.imshow(f_pca)
        plt.axis('off')
        plt.title(f"{name}_b{b}")
        save_path = os.path.join(save_dir, f"{vis_id}_{name}_b{b}.png")

        plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
        plt.close()

class Network(nn.Module):
    def __init__(self):
        super(Network, self).__init__()
        self.pc_encoder = DGCNN()
        self.coarse_encoder = DGCNNFeature512()
        
        base = models.resnet34(pretrained=False)
        self.layer1 = nn.Sequential(*list(base.children())[:5])
        self.layer2 = nn.Sequential(*list(base.children())[5])
        self.layer3 = nn.Sequential(*list(base.children())[6])
        self.layer4 = nn.Sequential(*list(base.children())[7])

        self.deconv1_1 = nn.ConvTranspose2d(512,256,5,stride=2,padding=2,output_padding=1)
        self.deconv1_2 = nn.ConvTranspose2d(256,128,5,stride=2,padding=2,output_padding=1)
        self.deconv1_3 = nn.ConvTranspose2d(128,64,3,stride=2,padding=1,output_padding=1)
        self.deconv1_4 = nn.ConvTranspose2d(64,32,3,stride=2,padding=1,output_padding=1)

        self.conv6_1 = nn.Conv2d(64,32,3,stride=1,padding=1)
        self.conv6_2 = nn.Conv2d(32,3,3,stride=1,padding=1)


        self.up3 = UNetUpBlock(
            in_ch=512,   # view3
            skip_ch=256, # view2
            out_ch=256
        )

        self.up2 = UNetUpBlock(
            in_ch=256,
            skip_ch=128, # view1
            out_ch=128
        )

        self.up1 = UNetUpBlock(
            in_ch=128,
            skip_ch=64,  # view0
            out_ch=64
        )

        self.num_branch = p.num_branch
        self.K1 = p.K1
        self.K2 = p.K2
        self.N = p.N
        
        self.fc0_up = nn.Linear(3, 256)
        #self.fc0_down = nn.Linear(256, 3)
        self.cross_attn0_0 = nn.MultiheadAttention(
            256, 4, batch_first=True)
        self.layer_norm0_0 = nn.LayerNorm(256)
        self.cross_attn0_1 = nn.MultiheadAttention(
            256, 4, batch_first=True)
        self.layer_norm0_1 = nn.LayerNorm(256)

        self.fc1_up = nn.Linear(3, 128)
        #self.fc1_down = nn.Linear(128, 3)
        self.cross_attn1_0 = nn.MultiheadAttention(
            128, 4, batch_first=True)
        self.layer_norm1_0 = nn.LayerNorm(128)
        self.cross_attn1_1 = nn.MultiheadAttention(
            128, 4, batch_first=True)
        self.layer_norm1_1 = nn.LayerNorm(128)

        self.fc2_up = nn.Linear(3, 64)
        #self.fc2_down = nn.Linear(64, 3)
        self.cross_attn2_0 = nn.MultiheadAttention(
            64, 4, batch_first=True)
        self.layer_norm2_0 = nn.LayerNorm(64)
        self.cross_attn2_1 = nn.MultiheadAttention(
            64, 4, batch_first=True)
        self.layer_norm2_1 = nn.LayerNorm(64)

        self.featmap = nn.ModuleList([MappingNet(self.K1) for i in range(self.num_branch)])
        self.pointgen = nn.ModuleList([AXform(self.K1, self.K2, self.N) for i in range(self.num_branch)])


        #self.featmap1 = nn.ModuleList([MappingNet1(self.K1) for i in range(self.num_branch)])
        #self.pointgen1 = nn.ModuleList([AXform1(self.K1, self.K2, self.N) for i in range(self.num_branch)])

        self.coarse = DeltaGroundedImageCoarseGenerator0()

        self.propagation_1 = ViewGuidedUpLayer(dim_feat=256, up_factor=2,n_knn=16)
        self.propagation_2 = ViewGuidedUpLayer(dim_feat=128, up_factor=2,n_knn=16)
        self.propagation_3 = ViewGuidedUpLayer(dim_feat=64, up_factor=2)
        
        self.coarse_decoder = ImageToPointCoarseDecoder(
            num_points=1024,    # 输出点数
            hidden_dim=128,     # 与 de2_view 通道对应
            num_layers=1,       # L=2
            num_heads=4
            )
    
    def forward(self, x_part, view,visualize=False, vis_id=0, return_stages=False):
        pc_feat = self.pc_encoder(x_part)
        #pc_feat = pc_feat.permute(0, 2, 1)
        batch_size = view.shape[0]
        
        view0 = self.layer1(view)
        view1 = self.layer2(view0)
        view2 = self.layer3(view1)
        view3 = self.layer4(view2)
        
        if visualize:
            visualize_feature_map_pca(view0, "view0", vis_id)
            visualize_feature_map_pca(view1, "view1", vis_id)
            visualize_feature_map_pca(view2, "view2", vis_id)

        de1_img = self.up3(view3, view2)  # [B,256,14,14]
        de2_img = self.up2(de1_img, view1)
        de3_img = self.up1(de2_img, view0)
        de3_for_pc = de3_img

        de3_for_pc = self.conv6_1(de3_for_pc)
        de3_for_pc = self.conv6_2(de3_for_pc)
        de3_for_pc = de3_for_pc.view(batch_size, 56 * 56, 3)

        pc_generate = farthest_point_sample(de3_for_pc, 1024)
        pc_gen = pc_generate.transpose(1, 2).contiguous()
        
        
        x_feat = pc_feat
        img_feats = [view0, view1, view2]
        x_coarse = self.coarse(x_feat,img_feats,partial_xyz=x_part,external_img_xyz=pc_gen)
        x_coarse_out = x_coarse.transpose(1, 2).contiguous()
        #x_part_1024 = farthest_point_sample(x_part.transpose(1, 2).contiguous(), 1024)
        # x_part_512: [B, 512, 3]
        #x_part_1024 = x_part_1024.transpose(1, 2).contiguous()
        # x_part_512: [B, 3, 512]
        #x_coarse_all = torch.cat([x_coarse, x_part_1024], dim=2)
        # x_coarse_all: [B, 3, 1024]
        
        x_coarse = farthest_point_sample(x_coarse.transpose(1, 2).contiguous(), 512)
        # x_coarse: [B, 512, 3]

        x_coarse = x_coarse.transpose(1, 2).contiguous()
        # x_coarse: [B, 3, 512]，用于 coarse_encoder
        
        fused_feat = self.coarse_encoder(x_coarse)
        
        #part_anchor = coverage_aware_anchor(x_coarse,x_part,k_anchor=256)
        #x_mix = torch.cat([x_coarse, part_anchor], dim=2)

        #x_coarse = farthest_point_sample(x_mix.transpose(1, 2).contiguous(),512)

        
        K_prev = None
        
        de1_view = de1_img.view(batch_size, 256, -1).permute(0, 2, 1)  # (B,256,H/16,W/16)
        fused_feat = fused_feat.permute(0, 2, 1)
        x, _ = self.cross_attn0_0(de1_view, fused_feat, fused_feat)
        de1_view = self.layer_norm0_0(x + de1_view)
        x, _ = self.cross_attn0_1(fused_feat, de1_view, de1_view)
        fused_feat = self.layer_norm0_1(x + fused_feat).permute(0, 2, 1)
        
        
        x_1024_out, K_prev = self.propagation_1(x_coarse, fused_feat, de1_view.permute(0, 2, 1), K_prev)
        x_1024 = x_1024_out.permute(0, 2, 1)
        
        K_prev = K_prev.permute(0, 2, 1)
        
        de2_view = de2_img.view(batch_size, 128, -1).permute(0, 2, 1)
        x, _ = self.cross_attn1_0(de2_view, K_prev, K_prev)
        de2_view = self.layer_norm1_0(x + de2_view)
        x, _ = self.cross_attn1_1(K_prev, de2_view, de2_view)
        K_prev = self.layer_norm1_1(x + K_prev).permute(0, 2, 1)
        
        x_2048,K_prev = self.propagation_2(x_1024_out, K_prev, de2_view.permute(0, 2, 1), K_prev)
        final = x_2048.permute(0, 2, 1)        
        #x_part_1024 = farthest_point_sample(x_part.transpose(1, 2).contiguous(), 1024)
        #final = torch.cat((x_part_1024, x_2048), dim=1)
        #de2_view = de2_view.reshape(batch_size, 128, 28, 28)
        #de3_view = self.deconv1_3(de2_view)
        #de3_view = self.conv6_1(de3_view)
        #de3_view = self.conv6_2(de3_view)
        #de3_view = de3_view.view(batch_size,56*56,3)
        #pc_generate = farthest_point_sample(de3_view, 2048)
        #final = farthest_point_sample(x_2048.contiguous() , 2048)
        if visualize:
            visualize_feature_map_pca(de1_img, "de1_img", vis_id)
            visualize_feature_map_pca(de2_img, "de2_img", vis_id)
        
        
        original_output = (pc_generate, x_coarse_out, final)
        if return_stages:
            stages = make_stage_outputs(
                coarse=x_coarse,
                stage1=x_1024,
                final=final,
                model_file="model.py",
            )
            return original_output, stages
        return original_output  


if __name__ == "__main__":
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建模型实例
    model = Network().to(device)
    # 创建模拟输入数据
    batch_size = 8  # 示例批次大小
    x_part = torch.randn(batch_size, 3, 2048).to(device)  # 点云数据: (B, 3, 2048)
    view = torch.randn(batch_size, 3, 224, 224).to(device)  # 图像数据: (B, 3, 224, 224)
    
    # 前向传播
    model.eval()
    with torch.no_grad():
         pc,x_1024 ,x_2048 = model(x_part, view)
    
    # 打印输出形状

    print(f"x_1 shape: {pc.shape}")  # 应该是 (B, 1024, 3)
    print(f"x_1_256 shape: {x_1024.shape}")  # 应该是 (B, N, 3)
    print(f"x_1_128 shape: {x_2048.shape}")  # 应该是 (B, N, 3)
    #print(f"final shape: {final.shape}")  # 应该是 (B, 2048, 3)
   
