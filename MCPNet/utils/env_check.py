import os
import torch
import torch.distributed as dist
from contextlib import contextmanager

@contextmanager
def main_process_first(local_rank):
    """
    兼容分布式和单机环境的上下文管理器。
    在分布式训练中，确保主进程先执行（如数据下载/预处理），其他进程等待。
    """
    # 核心修复：增加对分布式环境是否初始化的检查
    is_distributed = dist.is_available() and dist.is_initialized()

    if is_distributed and local_rank not in [-1, 0]:
        dist.barrier()
        
    yield
    
    if is_distributed and local_rank == 0:
        dist.barrier()

def check_device(device, train_batch_size, val_batch_size = None):
    """
    检查并配置计算设备（CPU/GPU）。
    """
    if val_batch_size is None:
        val_batch_size = train_batch_size
    
    # device 通常是一个列表，如 [0] 或 [0, 1]
    use_cpu = device == "cpu" or not device
    
    if use_cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    else:
        # 确保传入的是列表格式，转化为字符串传给系统环境变量
        if isinstance(device, int):
            device = [device]
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(num) for num in device)

    use_cuda = not use_cpu and torch.cuda.is_available()

    if use_cuda:
        num_gpu = torch.cuda.device_count()
        # 验证 Batch Size 是否能被显卡数量整除（多卡 DDP 必须）
        if num_gpu > 1:
            if train_batch_size:
                assert train_batch_size % num_gpu == 0, f"The batch size {train_batch_size} must divided by gpu number {num_gpu}."
            if val_batch_size:
                assert val_batch_size % num_gpu == 0, f"The batch size {val_batch_size} must divided by gpu number {num_gpu}."
        
        # 返回主设备
        return torch.device("cuda:0")
    else:
        return torch.device("cpu")