import importlib
import tqdm
import os
import torch
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import torch.distributed as dist
import sys
import time
import shutil
import matplotlib.pyplot as plt
import torch.nn as nn

# -----------------------------------------------------------------------------
# 修正后的导入逻辑：直接从具体文件导入
# -----------------------------------------------------------------------------
from utils.arg_reader import read_args
from utils.env_check import check_device
from utils.load_model import load_model
from utils.loss import CCD_loss, CKA_loss, DiversityLoss

# 从 general.py 导入核心计算函数
from utils.general import info_log, cal_acc, cal_cov_component, cal_concept, cal_cov, cal_class_MCP

# =============================================================================
# 工具类定义
# =============================================================================
class AverageMeter():
    """计算并存储平均值和当前值"""
    def __init__(self):
        self.reset()
    def reset(self):
        self.value = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    def update(self, value, batch):
        self.value = value
        self.sum += value * batch
        self.count += batch
        self.avg = self.sum / self.count

class GatherLayer(torch.autograd.Function):
    """从所有进程收集张量，支持反向传播。"""
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        if not dist.is_initialized():
            return (input,)
        output = [torch.zeros_like(input) for _ in range(dist.get_world_size())]
        dist.all_gather(output, input)
        return tuple(output)

    @staticmethod
    def backward(ctx, *grads):
        (input,) = ctx.saved_tensors
        grad_out = torch.zeros_like(input)
        if not dist.is_initialized():
            return grads[0]
        grad_out[:] = grads[dist.get_rank()]
        return grad_out

class AuxHead(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']

# =============================================================================
# 训练单步执行：集成 Diversity Loss (冗余抑制)
# =============================================================================
def get_div_weight(epoch, args):
    # Warm-up schedule: weights are applied across segments defined by DIV_warmup_epochs
    # Example: epochs<=3 -> 0.0, epochs<=6 -> 0.5, else -> 1.0
    epochs = getattr(args, "DIV_warmup_epochs", None)
    weights = getattr(args, "DIV_warmup_weights", None)
    if not epochs or not weights or len(weights) != len(epochs) + 1:
        return getattr(args, "DIV_weight", 0.0)
    for i, e in enumerate(epochs):
        if epoch <= e:
            return weights[i]
    return weights[-1]

def one_step(model, data, label, loss_funcs, optimizer, args, epoch, concept_vectors=None, concept_means=None, class_MCP_dist=None, aux_head=None, aux_weight=0.0):
    dev = args.device_id
    b_data = data.to(dev)
    b_label = label.to(dev)
        
    optimizer.zero_grad() 
    
    # 模型前向传播
    l1, l2, l3, l4 = model(b_data)

    # 1. CKA Loss
    if l1.shape[0] > 2:
        cka_loss = loss_funcs["CKA_loss"]((l1, l2, l3, l4), (1, 2, 3, 4))
    else:
        cka_loss = torch.tensor(0.0).to(dev)

    # 2. CCD Loss
    ccd_loss = loss_funcs["CCD_loss"]((l1, l2, l3, l4), concept_vectors, concept_means, (1, 2, 3, 4), b_label, class_MCP_dist) * args.CCD_weight

    # 3. 提升方案：Diversity Loss (减少 Concept 冗余)
    div_weight = get_div_weight(epoch, args)
    div_layers = getattr(args, "DIV_layers", None)
    div_loss = loss_funcs["Diversity_loss"](
        (l1, l2, l3, l4),
        concept_vectors,
        concept_means,
        (1, 2, 3, 4),
        layers=div_layers
    ) * div_weight

    # 4. Auxiliary classification loss (GAP + FC on l4)
    aux_loss = torch.tensor(0.0).to(dev)
    if aux_head is not None and aux_weight > 0:
        logits = aux_head(l4)
        aux_loss = nn.functional.cross_entropy(logits, b_label) * aux_weight

    # 汇总总损失
    loss = cka_loss + ccd_loss + div_loss + aux_loss

    loss.backward()
    optimizer.step()
    
    return {
        "CKA_loss": cka_loss.detach(),
        "CCD_loss": ccd_loss.detach(),
        "DIV_loss": div_loss.detach(),
        "AUX_loss": aux_loss.detach()
    }

def test(model, data, label, loss_func, args):
    dev = args.device_id
    b_data = data.to(dev)
    b_label = label.to(dev)

    l1, l2, l3, l4 = model(b_data)
    if args.world_size > 1 and dist.is_initialized():
        l1 = torch.cat(GatherLayer.apply(l1.contiguous()), dim=0)
        l2 = torch.cat(GatherLayer.apply(l2.contiguous()), dim=0)
        l3 = torch.cat(GatherLayer.apply(l3.contiguous()), dim=0)
        l4 = torch.cat(GatherLayer.apply(l4.contiguous()), dim=0)
        b_label = torch.cat(GatherLayer.apply(b_label), dim=0)

    return {}, l1, l2, l3, l4

def eval_val(model, dataloader, class_MCP, concept_vectors, concept_means, args, aux_head=None):
    model.eval()
    total = 0
    top1_correct = 0
    top5_correct = 0
    aux_top1_correct = 0
    aux_top5_correct = 0
    dev = args.device_id
    with torch.no_grad():
        pbar = tqdm.tqdm(enumerate(dataloader), total=len(dataloader)) if args.global_rank in [-1, 0] else enumerate(dataloader)
        for _, (data, label) in pbar:
            b_data = data.to(dev)
            l1, l2, l3, l4 = model(b_data)
            top1, top5 = cal_acc((l1, l2, l3, l4), class_MCP, concept_vectors, concept_means, args)
            if aux_head is not None:
                logits = aux_head(l4)
                aux_top1 = torch.topk(logits, k=1, dim=1).indices.cpu()
                aux_top5 = torch.topk(logits, k=5, dim=1).indices.cpu()
            top1 = top1.cpu()
            top5 = top5.cpu()
            label = label.view(-1, 1)
            top1_correct += (top1 == label).sum().item()
            top5_correct += (top5 == label).any(dim=1).sum().item()
            if aux_head is not None:
                aux_top1_correct += (aux_top1 == label).sum().item()
                aux_top5_correct += (aux_top5 == label).any(dim=1).sum().item()
            total += label.size(0)
    top1_acc = top1_correct / max(total, 1)
    top5_acc = top5_correct / max(total, 1)
    if aux_head is not None:
        aux_top1_acc = aux_top1_correct / max(total, 1)
        aux_top5_acc = aux_top5_correct / max(total, 1)
        return top1_acc, top5_acc, aux_top1_acc, aux_top5_acc
    return top1_acc, top5_acc, None, None

# =============================================================================
# 运行主逻辑
# =============================================================================
def runs(args):
    # 加载数据集
    dataloader = importlib.import_module(args.dataloader)
    dataset, dataset_sizes, all_image_datasets = dataloader.load_data(args)
    
    if args.global_rank in [-1, 0]:
        if not os.path.exists(args.dst): os.makedirs(args.dst)
        with open('{}/logging.txt'.format(args.dst), "a") as f:
            print('Index : {}'.format(args.index), file=f)
            print("dataset : {}".format(args.dataset_name), file=f)
        writer = SummaryWriter('./logs/{}/{}_{}'.format(args.index, args.model.lower(), args.basic_model.lower()))
    
    start_epoch = 1
    if args.resume:
        resume_data = torch.load(args.weight_path)
        args.concept_cha = resume_data['concept_cha']
        start_epoch = resume_data["Epoch"] + 1

    model = load_model(args)

    # Build auxiliary head based on l4 channel dimension
    aux_head = None
    if getattr(args, "aux_weight", 0.0) > 0:
        with torch.no_grad():
            sample = next(iter(dataset["train"]))[0].to(args.device_id)
            _, _, _, l4 = model(sample)
            aux_head = AuxHead(l4.shape[1], args.category).to(args.device_id)
    
    # 初始化所有 Loss
    loss_funcs = {}
    loss_funcs["CCD_loss"] = CCD_loss(args.concept_cha, args.margin)
    loss_funcs["CKA_loss"] = CKA_loss(args.concept_cha)
    loss_funcs["Diversity_loss"] = DiversityLoss(args.concept_cha) 
    
    if args.global_rank in [0, -1]:
        print(loss_funcs)

    # 优化器设置（包含辅助分类头参数）
    params = list(model.parameters())
    if aux_head is not None:
        params += list(aux_head.parameters())
    train_optimizer = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(train_optimizer, step_size=args.lr_scheduler, gamma=0.1)
    
    max_acc = {'train': AverageMeter(), 'val': AverageMeter()}
    
    concept_vectors, concept_means = [[],[],[],[]], [[],[],[],[]]
    train_transform = dataset["train"].dataset.transform
    val_transform = dataset["val"].dataset.transform

    for epoch in range(start_epoch, args.epoch + 1):
        if args.global_rank in [-1, 0]:
            info_log('-' * 15, args.global_rank, args.log_type, args.log)
            info_log('Epoch {}/{}'.format(epoch, args.epoch), args.global_rank, args.log_type, args.log)
        
        # 协方差累加器初始化 (显存驻留设备 dev)
        dev = args.device_id
        cov_xxs = [torch.zeros(args.concept_per_layer[i], args.concept_cha[i], args.concept_cha[i], dtype=torch.float64).to(dev) for i in range(4)]
        cov_means = [torch.zeros(args.concept_per_layer[i], args.concept_cha[i], 1, dtype=torch.float64).to(dev) for i in range(4)]
        Sum_As = [torch.zeros(args.concept_per_layer[i], dtype=torch.float64).to(dev) for i in range(4)]
        Square_Sum_As = [torch.zeros(args.concept_per_layer[i], dtype=torch.float64).to(dev) for i in range(4)]
        
        # 阶段 1：特征提取 (Concept Extraction - 第一轮或每轮更新)
        if epoch == 1:
            dataset["train"].dataset.transform = val_transform
            model.train(False)
            with torch.no_grad():
                nb = len(dataset["train"])
                pbar = tqdm.tqdm(enumerate(dataset["train"]), total=nb) if args.global_rank in [-1, 0] else enumerate(dataset["train"])
                for step, (data, label) in pbar:
                    _, l1, l2, l3, l4 = test(model, data, label, loss_funcs, args)
                    features = [l1, l2, l3, l4]
                    Sum_As, Square_Sum_As, cov_xxs, cov_means = cal_cov_component(features, Sum_As, Square_Sum_As, cov_xxs, cov_means, args)
                
                # 计算 Concept
                covs = []
                for i in range(4):
                    cov, cov_mean = cal_cov(cov_xxs[i], cov_means[i], Sum_As[i])
                    covs.append(cov)
                    concept_vectors[i], concept_means[i] = cal_concept(cov, cov_mean)
                
                class_MCP = cal_class_MCP(model, concept_vectors, concept_means, dataset["train"], args.category, args)

        # 阶段 2：正式训练阶段
        dataset["train"].dataset.transform = train_transform
        model.train(True)
        pbar = tqdm.tqdm(enumerate(dataset["train"]), total=len(dataset["train"])) if args.global_rank in [-1, 0] else enumerate(dataset["train"])
        # 统计每个 epoch 的平均损失（仅主进程记录）
        loss_sums = {"CKA_loss": 0.0, "CCD_loss": 0.0, "DIV_loss": 0.0, "AUX_loss": 0.0}
        loss_count = 0
        
        for step, (data, label) in pbar:
            losses = one_step(
                model, data, label, loss_funcs, train_optimizer, args, epoch,
                concept_vectors, concept_means, class_MCP,
                aux_head=aux_head, aux_weight=getattr(args, "aux_weight", 0.0)
            )
            if args.global_rank in [-1, 0]:
                pbar.set_postfix({k: f"{v.item():.4f}" for k, v in losses.items()})
                for k in loss_sums.keys():
                    if k in losses:
                        loss_sums[k] += float(losses[k].item())
                loss_count += 1
        
        lr_scheduler.step()

        # Validation evaluation
        if args.global_rank in [-1, 0]:
            # 计算 epoch 平均 loss
            loss_avgs = {k: (loss_sums[k] / max(loss_count, 1)) for k in loss_sums}
            top1, top5, aux_top1, aux_top5 = eval_val(model, dataset["val"], class_MCP, concept_vectors, concept_means, args, aux_head=aux_head)
            actual_div = get_div_weight(epoch, args)
            mode = "baseline" if actual_div == 0 else f"diversity(actual={actual_div})"
            if aux_head is not None:
                info_log(f"[VAL][{mode}] top1={top1:.4f} top5={top5:.4f} aux_top1={aux_top1:.4f} aux_top5={aux_top5:.4f}", args.global_rank, args.log_type, args.log)
            else:
                info_log(f"[VAL][{mode}] top1={top1:.4f} top5={top5:.4f}", args.global_rank, args.log_type, args.log)
            # 追加写入 metrics.csv
            metrics_path = os.path.join(args.dst, "metrics.csv")
            if not os.path.exists(metrics_path):
                with open(metrics_path, "w") as mf:
                    mf.write("epoch,mode,top1,top5,aux_top1,aux_top5,cka_avg,ccd_avg,div_avg,aux_loss_avg\n")
            with open(metrics_path, "a") as mf:
                mf.write(
                    f"{epoch},{mode},{top1:.6f},{top5:.6f},"
                    f"{aux_top1 if aux_top1 is not None else ''},"
                    f"{aux_top5 if aux_top5 is not None else ''},"
                    f"{loss_avgs['CKA_loss']:.6f},{loss_avgs['CCD_loss']:.6f},"
                    f"{loss_avgs['DIV_loss']:.6f},{loss_avgs['AUX_loss']:.6f}\n"
                )

if __name__ == '__main__':
    args = read_args()
    
    # 处理 DDP 环境变量（支持单卡启动）
    args.world_size = int(os.environ['WORLD_SIZE']) if 'WORLD_SIZE' in os.environ else 1
    args.global_rank = int(os.environ['RANK']) if 'RANK' in os.environ else 0
    
    # 自动识别显卡设备
    device_id = check_device(args.devices, args.train_batch_size, args.val_batch_size)
    args.device_id = device_id
    
    # 强制修正负 rank 问题
    if args.global_rank < 0:
        args.global_rank = 0 

    args.dst = f"{args.saved_dir}/pkl/{args.index}/{args.model.lower()}_{args.basic_model.lower()}"
    # Default log file path for info_log calls
    if not hasattr(args, "log") or args.log is None:
        args.log = f"{args.dst}/logging.txt"
    runs(args)
