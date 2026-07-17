import torch
import os
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "1,2,3"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from torch.utils.tensorboard import SummaryWriter
from datetime import datetime, timedelta
from config import params
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import torch.optim as optim
import torch.nn.functional as F
import torch.nn as nn
import logging
import shutil
from dataloader import ViPCDataLoader
from model import Network
from decoder.utils.utils import *


opt = params()

if opt.cat != None:

    CLASS = opt.cat
else:
    CLASS = 'plane'


MODEL = 'MAENet'
FLAG = 'train'
DEVICE = 'cuda:0'
VERSION = '0.1'
BATCH_SIZE = int(opt.batch_size)
MAX_EPOCH = int(opt.n_epochs)
EVAL_EPOCH = int(opt.eval_epoch)
RESUME = False
LR = opt.lr


TIME_FLAG = time.asctime(time.localtime(time.time()))
CKPT_RECORD_FOLDER = f'/data/student/daihaotian/log/{MODEL}/{MODEL}_{VERSION}_{BATCH_SIZE}_{CLASS}_{FLAG}_{TIME_FLAG}/record/'
CKPT_FILE = f'/data/student/daihaotian/log/{MODEL}/{MODEL}_{VERSION}_{BATCH_SIZE}_{CLASS}_{FLAG}_{TIME_FLAG}/ckpt.pth'
CONFIG_FILE = f'/data/student/daihaotian/log/{MODEL}/{MODEL}_{VERSION}_{BATCH_SIZE}_{CLASS}_{FLAG}_{TIME_FLAG}/CONFIG.txt'
CODE_FOLDER = f'/data/student/daihaotian/log/{MODEL}/{MODEL}_{VERSION}_{BATCH_SIZE}_{CLASS}_{FLAG}_{TIME_FLAG}/code_backup/'
ignore_hidden = shutil.ignore_patterns(".", "..", ".git*", "*pycache*",
                                       "log", "runs", "checkpoints_supervised")

if not os.path.exists(os.path.join(CKPT_RECORD_FOLDER)):
    os.makedirs(os.path.join(CKPT_RECORD_FOLDER))

if not os.path.exists(os.path.join(CODE_FOLDER)):
    os.makedirs(os.path.join(CODE_FOLDER))




def get_logger(filename, verbosity=1, name=None):
    level_dict = {0: logging.DEBUG, 1: logging.INFO, 2: logging.WARNING}
    formatter = logging.Formatter(
        "[%(asctime)s][%(filename)s][line:%(lineno)d][%(levelname)s] %(message)s"
    )
    logger = logging.getLogger(name)
    logger.setLevel(level_dict[verbosity])

    fh = logging.FileHandler(filename, "w")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger

def backup_source_code(backup_directory):
    if os.path.exists(backup_directory):
        shutil.rmtree(backup_directory)
    shutil.copytree('.', backup_directory, ignore=ignore_hidden)

terminal_logger = get_logger('{}logging.log'.format(CKPT_RECORD_FOLDER))
backup_source_code(CODE_FOLDER)

def save_record(epoch, prec1, net: nn.Module):
    state_dict = net.state_dict()
    torch.save(state_dict,
               os.path.join(CKPT_RECORD_FOLDER, f'epoch{epoch}_{prec1:.4f}.pth'))


def save_ckpt(epoch, net, optimizer_all):
    ckpt = dict(
        epoch=epoch,
        model=net.state_dict(),
        optimizer_all=optimizer_all.state_dict(),
    )
    torch.save(ckpt, CKPT_FILE)


def set_seed(seed=42):
    if seed is not None:
        random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        # some cudnn methods can be random even after fixing the seed
        # unless you tell it to be deterministic
        torch.backends.cudnn.deterministic = True


def weights_init_normal(m):
    """ Weights initialization with normal distribution.. Xavier """
    classname = m.__class__.__name__
    if classname.find("Conv2d") != -1:
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("Conv1d") != -1:
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm2d") != -1:
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0.0)
    elif classname.find("BatchNorm1d") != -1:
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0.0)


def train_one_step(data, optimizer, epoch, network,batch_idx=0, device=device):

    image = data[0].to(device)
    gt = data[1].to(device)
    partial = data[2].to(device)

    partial = farthest_point_sample(partial, 2048)
    
    gt_2048 = farthest_point_sample(gt, 2048)
    gt_1024 = farthest_point_sample(gt_2048, 1024)
    
    partial = partial.permute(0, 2, 1)
    network.train()

    #x_1 , x_1024 ,x_2048,  pc_generate = network(partial, image)
    pc_generate,x_1024,x_2048 = network(partial, image)

    loss_img = loss_cd(pc_generate, gt_1024) *0.25
    loss_1024 = loss_cd(x_1024, gt_1024) 
    loss_2048 = loss_cd(x_2048, gt_2048) 
    #loss_final = loss_cd(final, gt_2048) 
    #loss_coarse = loss_cd(x_coarse, gt_1024) * 0.5
    
    loss_total =     loss_img +loss_1024+ loss_2048 
    #loss_total =  loss_pc + loss_1024 +  loss_generate + loss_2048
    
    if batch_idx % 10 == 0:
        print(f"img Loss: {loss_img:.4f}  ,1024 Loss: {loss_1024:.4f} ,2048 Loss: {loss_2048:.4f} , Total Loss: { loss_total:.4f}")        
        terminal_logger.info(f"epoch:{epoch}\t,img Loss: {loss_img:.4f},1024 Loss: {loss_1024:.4f} ,2048 Loss: {loss_2048:.4f},  Total Loss: {loss_total:.4f}")
    #print(f"pc Loss:{loss_pc:.4f},1024 Loss: {loss_1024:.4f},2048 Loss: {loss_2048:.4f}, Generate Loss: {loss_generate:.4f},  Total Loss: { loss_total:.4f}")        
    #terminal_logger.info(f"epoch:{epoch}\t,pc Loss:{loss_pc:.4f},1024 Loss: {loss_1024:.4f},2048 Loss: {loss_2048:.4f}, Generate Loss: {loss_generate:.4f},  Total Loss: {loss_total:.4f}")
                    
    optimizer.zero_grad()
    loss_total.backward()
    optimizer.step()


    return loss_total


best_loss = 99999
best_epoch = 0
resume_epoch = 0
board_writer = SummaryWriter(
    comment=f'{MODEL}_{VERSION}_{BATCH_SIZE}_{FLAG}_{CLASS}_{TIME_FLAG}')

model = Network().apply(weights_init_normal)
if torch.cuda.device_count() > 1:
    print("Using", torch.cuda.device_count(), "GPUs")
    model = torch.nn.DataParallel(model)
model.to(device)
# model = nn.DataParallel(model)
loss_cd = L2_ChamferLoss()
loss_density = Loss_Density()
loss_cd_eval = L2_ChamferEval()

optimizer = torch.optim.Adam(filter(
    lambda p: p.requires_grad, model.parameters()), lr=opt.lr, betas=(0.9, 0.999))

train_categories = [
    'plane',       # Airplane
    'cabinet',
    'car',
    'chair',
    'lamp',
    'couch',       # Sofa
    'table',
    'watercraft'
]

test_categories = [
    #'bench',
    'monitor',
    #'speaker',
    #'cellphone'
]

ViPCDataset_train = ViPCDataLoader(
    'train_8cls_800shape_4view.txt',
    data_path=opt.dataroot,
    status="train",
    category='all',
    categories=train_categories
)

train_loader = DataLoader(
    ViPCDataset_train,
    batch_size=opt.batch_size,
    num_workers=opt.nThreads,
    pin_memory=True,
    shuffle=True,
    drop_last=True
)

ViPCDataset_test = ViPCDataLoader(
    'test_list2.txt',
    data_path=opt.dataroot,
    status="test",
    category='all',
    categories=test_categories
)

test_loader = DataLoader(
    ViPCDataset_test,
    batch_size=opt.batch_size,
    num_workers=opt.nThreads,
    shuffle=True,
    drop_last=True
)
RESUME = opt.resume

if RESUME:
    print("******************Resume Successfully******************")
    ckpt_path = opt.ckp_dir
    ckpt_dict = torch.load(ckpt_path)

    # 给每个 key 加上 "module." 前缀
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in ckpt_dict['model_state_dict'].items():
        new_state_dict['module.' + k] = v

    model.load_state_dict(new_state_dict, strict=True)
    optimizer.load_state_dict(ckpt_dict['optimizer_state_dict'])
    resume_epoch = ckpt_dict['epoch'] + 1

with open(CONFIG_FILE, 'w') as f:
    f.write('RESUME:'+str(RESUME)+'\n')
    f.write('FLAG:'+str(FLAG)+'\n')
    f.write('DEVICE:'+str(DEVICE)+'\n')
    f.write('BATCH_SIZE:'+str(BATCH_SIZE)+'\n')
    f.write('MAX_EPOCH:'+str(MAX_EPOCH)+'\n')
    f.write('CLASS:'+str(CLASS)+'\n')
    f.write('VERSION:'+str(VERSION)+'\n')
    f.write(str(opt.__dict__))


model.train()

print('--------------------')
print('Training Starting')
print(f'Training Class: {CLASS}')
print(f"Using GPU: {torch.cuda.current_device()}")
print('--------------------')

set_seed()

for epoch in range(resume_epoch,  opt.n_epochs+1):
    

    if epoch < 80:
        LR = opt.lr
    elif epoch < 150:
        LR = opt.lr * 0.1
    else:
        LR = opt.lr * 0.01


    for param_group in optimizer.param_groups:
        param_group['lr'] = LR
    
    Loss = 0
    i = 0

    for i, data in enumerate(tqdm(train_loader)):
        loss = train_one_step(data, optimizer, epoch, network=model, batch_idx=i)
        Loss += loss.item()

    Loss = Loss/(1+i)
    print(f"epoch {epoch}: Loss = {Loss}")
    board_writer.add_scalar("Average_Loss_epochs", Loss, epoch)

    terminal_logger.info('epoch:{}\t Training Loss:{}\t '.format(epoch, Loss))

    if epoch % EVAL_EPOCH == 0: 
        
        with torch.no_grad():
            model.eval()
            i = 0
            Loss = 0
            for data in tqdm(test_loader):

                i += 1
                image = data[0].to(device)
                partial = data[2].to(device)
                gt = data[1].to(device)

                partial = farthest_point_sample(partial, 2048)
                gt = farthest_point_sample(gt, 2048)

                partial = partial.permute(0, 2, 1)

                pc_generate,x_coarse, final  = model(partial, image)

                loss = loss_cd_eval(final , gt)
                
                Loss += loss.item()

            Loss = Loss/i
            board_writer.add_scalar(
                "Average_Loss_epochs_test", Loss, epoch)
            
            terminal_logger.info('epoch:{}\t Testing Loss:{}\t '.format(epoch, Loss))

            if Loss < best_loss:
                best_loss = Loss
                best_epoch = epoch
            print(best_epoch, ' ', best_loss)

    print('****************************')
    print(best_epoch, ' ', best_loss)
    terminal_logger.info('best_epoch:{}\t Best Loss:{}\t '.format(best_epoch, best_loss))
    print('****************************')

    if epoch % opt.ckp_epoch == 0:  

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.module.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': Loss
        }, f'/data/student/daihaotian/log/{MODEL}/{MODEL}_{VERSION}_{BATCH_SIZE}_{CLASS}_{FLAG}_{TIME_FLAG}/ckpt_{epoch}.pt')


print('Train Finished!!')