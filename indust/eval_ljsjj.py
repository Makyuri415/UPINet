import os
import sys
from pathlib import Path

import torch

os.environ["CUDA_VISIBLE_DEVICES"] = "7"
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions_upinet_ljsjj")
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import params
from indust.dataloader_ljsjj import LJSJJDataLoader
from decoder.utils.utils import *
from model import Network
from torch.utils.data import DataLoader
from tqdm import tqdm


def clean_state_dict(state):
    if any(k.startswith("module.") for k in state):
        return {k.replace("module.", "", 1): v for k, v in state.items()}
    return state


def split_key(key):
    fields = key.strip().replace("/", ";").split(";")
    if len(fields) == 3:
        return fields[1], fields[2]
    if len(fields) == 2:
        return fields[0], fields[1]
    return key.strip(), ""


def per_sample_cd_1000(pred, gt, chamfer_dist):
    dist1, dist2 = chamfer_dist(pred, gt)
    return (dist1.mean(dim=1) + dist2.mean(dim=1)) * 1000


opt = params()

LJSJJ_DATA_ROOT = os.environ.get("LJSJJ_DATA_ROOT", "/data/student/daihaotian/ljsjj")
TEST_LIST = os.environ.get("LJSJJ_TEST_LIST", "test_ljsjj_list.txt")
CHECKPOINT = os.environ.get("/data/student/daihaotian/log/MAENet/MAENet_0.1_8_ljsjj_train_Sun Sep 20 23:18:14 2026/ckpt_70.pt", opt.ckp_dir)

ViPCDataset_test = LJSJJDataLoader(
    TEST_LIST,
    data_path=LJSJJ_DATA_ROOT,
    status="test")
test_loader = DataLoader(ViPCDataset_test,
                         batch_size=8,
                         num_workers=opt.nThreads,
                         shuffle=False,
                         drop_last=False)


model = Network().to(device)
ckpt = torch.load(CHECKPOINT, map_location=device)
state = ckpt.get("model_state_dict") or ckpt.get("model") or ckpt
model.load_state_dict(clean_state_dict(state), strict=False)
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
    top_candidates = []
    sample_offset = 0
    for data in tqdm(test_loader):
        i += 1
        image = data[0].to(device)
        partial = data[2].to(device)
        gt = data[1].to(device)

        partial = farthest_point_sample(partial, 2048)
        gt = farthest_point_sample(gt, 2048)
        partial = partial.permute(0, 2, 1)
        pc_generate, x_1024, final = model(partial, image)

        loss = loss_eval(final, gt)
        f1, _, _ = loss_f1(final, gt)
        f1 = f1.mean()
        sample_cd = per_sample_cd_1000(final, gt, loss_eval.chamfer_dist)
        for batch_i, cd_value in enumerate(sample_cd.detach().cpu().tolist()):
            key = ViPCDataset_test.key[sample_offset + batch_i]
            sample_id, view_id = split_key(key)
            top_candidates.append((cd_value, sample_id, view_id))
        sample_offset += image.size(0)

        Loss += loss
        f1_final += f1

    Loss = Loss / i
    f1_final = f1_final / i


print(f"Checkpoint: {CHECKPOINT}")
print(f"The evaluation loss for ljsjj is :{Loss}")
print(f"The F1-score for ljsjj is :{f1_final}")
print("Top 10 lowest-CD sample views:")
for rank, (cd_value, sample_id, view_id) in enumerate(sorted(top_candidates)[:20], start=1):
    print(f"{rank:02d}\tsample:{sample_id}\tview:{view_id}\tCD:{cd_value:.6f}")
