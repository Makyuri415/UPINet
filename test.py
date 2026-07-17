base_lr = opt.lr
decay_rate = 0.7      # 规定的下降比率
decay_step = 20

for epoch in range(resume_epoch, resume_epoch + opt.n_epochs + 1):

    decay_times = epoch // decay_step
    LR = base_lr * (decay_rate ** decay_times)

    for param_group in optimizer.param_groups:
        param_group['lr'] = LR