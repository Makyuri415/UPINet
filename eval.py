import torch
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "2"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


from dataloader import ViPCDataLoader
from tqdm import tqdm
from torch.utils.data import DataLoader
from config import params
from model3 import Network
from decoder.utils.utils import *
import numpy as np
opt = params()
def save_ply(points, save_path):
    """
    points: (N, 3), torch.Tensor 或 numpy.ndarray
    保存为 CloudCompare 可直接导入的 .ply 文件
    """
    if isinstance(points, torch.Tensor):
        points = points.detach().cpu().numpy()

    points = points.astype(np.float32)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(save_path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {points.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("end_header\n")

        for x, y, z in points:
            f.write(f"{x} {y} {z}\n")

ViPCDataset_test = ViPCDataLoader('test_list2.txt', data_path=opt.dataroot, status= "test", category = opt.cat)
test_loader = DataLoader(ViPCDataset_test,
                            batch_size=8,
                            num_workers=opt.nThreads,
                            shuffle=True,
                            drop_last=True)



model = Network().to(device)
model.load_state_dict(torch.load("/data/student/daihaotian/log/MAENet/x3MAENet_0.1_64_watercraft_train_Thu Jun 11 12:16:07 2026/ckpt_185.pt")['model_state_dict'], strict=False)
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
        visualize_flag = (i < 3)
        i += 1
        image = data[0].to(device)
        partial = data[2].to(device)
        gt = data[1].to(device)  

        partial = farthest_point_sample(partial, 2048)
        part = partial
        gt = farthest_point_sample(gt, 2048)
        partial = partial.permute(0, 2, 1)
        pc_generate,x_1024, final = model(partial, image,vis_id=i)
        save_root = "/data/student/daihaotian/eval_cloudcompare/1"

        if i <= 5:
            save_dir = os.path.join(save_root, f"batch_{i:03d}")
            os.makedirs(save_dir, exist_ok=True)
            save_ply(part[0], os.path.join(save_dir, "part.ply"))
            save_ply(gt[0], os.path.join(save_dir, "gt.ply"))
            save_ply(final[0], os.path.join(save_dir, "final.ply"))
            save_ply(pc_generate[0], os.path.join(save_dir, "gen.ply"))
            save_ply(x_1024[0], os.path.join(save_dir, "coarse.ply"))
            #save_ply(x512[0], os.path.join(save_dir, "512.ply"))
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