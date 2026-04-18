import torchvision
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from utils import info_log, main_process_first, prepare_transforms
import torch
import torch.distributed as dist # 必须导入此模块
import os

def create_dataloader(path, batch_size, shuffle, n_workers, rank, mode, args):
    # 这里的 main_process_first 已经在 env_check.py 中被我们修复为兼容模式了
    with main_process_first(rank):
        data_transforms = prepare_transforms(args)
        if rank in [-1, 0]:
            print("{} data_transforms : ".format(mode))
            print(data_transforms)
        dataset = torchvision.datasets.ImageFolder(path, data_transforms[mode])

    # 核心修复逻辑：
    # 只有在分布式环境真正初始化（torchrun/launch 启动）时才使用 DistributedSampler
    is_dist = dist.is_available() and dist.is_initialized()
    
    if is_dist:
        sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=shuffle)
    else:
        sampler = None

    # 计算 CPU 线程数
    world_size = args.world_size if hasattr(args, 'world_size') else 1
    num_workers = min([os.cpu_count() // world_size, batch_size if batch_size > 1 else 0, n_workers])

    # 根据是否使用 sampler 来决定 shuffle 参数
    loader = DataLoader(dataset,
                        batch_size = batch_size,
                        sampler = sampler,
                        # 如果没有 sampler，则允许 DataLoader 自己处理 shuffle
                        shuffle = shuffle if sampler is None else None,
                        num_workers = num_workers,
                        pin_memory = True) 

    return loader, dataset 

def load_data(args):
    dataloader = []
    dataset_sizes = []
    
    # 加载训练集
    trainloader, traindataset = create_dataloader(args.train_dataset_path, 
                                                args.train_batch_size, 
                                                True, # shuffle
                                                args.train_num_workers,
                                                args.global_rank,
                                                "train", args)

    # 加载验证集
    valloader, valdataset = create_dataloader(args.val_dataset_path, 
                                            args.val_batch_size, 
                                            False, # 验证集通常不需要 shuffle，设为 False 更规范
                                            args.val_num_workers,
                                            args.global_rank, 
                                            "val", args)
    
    # 组合返回
    dataloader = {"train" : trainloader, "val" : valloader}
    dataset_sizes = {"train" : len(traindataset), "val" : len(valdataset) if valdataset is not None else 0}
    
    return dataloader, dataset_sizes, None