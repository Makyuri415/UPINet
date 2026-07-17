import torch
import os
import matplotlib.pyplot as plt

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

from dataloader import ViPCDataLoader
from tqdm import tqdm
from torch.utils.data import DataLoader
from config import params
from model import Network
from decoder.utils.utils import *

# ================= 保存特征图函数 =================
def save_heatmap(feature, save_path, title=""):
    """
    feature: [C, H, W]  (如 256×14×14)
    自动平均成单通道 (H×W) 再保存
    """
    if feature.dim() == 3:  
        # [C, H, W] → mean channel → [H, W]
        fmap = feature.mean(dim=0).detach().cpu().numpy()
    elif feature.dim() == 2:
        fmap = feature.detach().cpu().numpy()
    else:
        raise ValueError(f"Unsupported feature map shape: {feature.shape}")

    plt.figure(figsize=(4, 4))
    plt.imshow(fmap, cmap='jet')
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

# ================= 初始化 =================
opt = params()
save_dir = "/home/daihaotian/MAENet/figs"
os.makedirs(save_dir, exist_ok=True)

ViPCDataset_test = ViPCDataLoader(
    'test_list2.txt',
    data_path=opt.dataroot,
    status="test",
    category=opt.cat
)

test_loader = DataLoader(
    ViPCDataset_test,
    batch_size=8,
    num_workers=opt.nThreads,
    shuffle=True,
    drop_last=True
)

model = Network().to(device)
model.load_state_dict(
    torch.load(
        "/data/student/daihaotian/log/MAENet/MAENet_0.1_12_cabinet_train_Sun Nov 30 13:06:19 2025/ckpt_125.pt"
    )['model_state_dict'],
    strict=True
)

loss_eval = L2_ChamferEval_1000()
loss_f1 = F1Score()
loss_de = Loss_Density()


# ================= eval 循环 =================
with torch.no_grad():
    model.eval()
    i = 0
    Loss = 0
    f1_final = 0

    for batch_id, data in enumerate(tqdm(test_loader)):

        if batch_id >= 5:
            continue
        
        i += 1
        image = data[0].to(device)
        partial = data[2].to(device)
        gt = data[1].to(device)

        partial = farthest_point_sample(partial, 2048)
        gt = farthest_point_sample(gt, 2048)
        partial = partial.permute(0, 2, 1)

        # ====== 获取中间特征（关键） ======
        x_1, x_1024, x_2048, pc_generate, de1_view, de2_view = model(partial, image , return_intermediate=True)

        # de1_view: [B, 1, 14, 14]
        # de2_view: [B, 1, 28, 28]

        B = de1_view.size(0)
        save_num = min(5, B)  # 每个 batch 只保存前 10 个

        # ======== 保存特征图 ========
        for idx in range(save_num):

            save_heatmap(
                de1_view[idx],
                f"{save_dir}/batch{batch_id}_sample{idx}_de1_view_14x14.png",
                title="de1_view 14×14"
            )

            save_heatmap(
                de2_view[idx],
                f"{save_dir}/batch{batch_id}_sample{idx}_de2_view_28x28.png",
                title="de2_view 28×28"
            )

print("中间特征图已全部保存到:", save_dir)
