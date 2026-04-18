import torch.nn as nn
import torch
import importlib
from torch.nn.parallel import DistributedDataParallel
import torch.distributed as dist
import sys

def has_batchnorms(model):
    bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
    for name, module in model.named_modules():
        if isinstance(module, bn_types):
            return True
    return False

# =============================================================================
# Return model
# =============================================================================
def load_model(args):
    # 确定是否处于真正的分布式初始化状态
    is_dist = dist.is_available() and dist.is_initialized()
    
    if args.global_rank in [-1, 0]:
        print(args.model.lower())
    
    use_cuda = args.device_id != "cpu"
    
    # 动态加载模型文件
    if args.model.lower() == "resnet":
        if args.global_rank in [-1, 0]: print("load ResNet.py")
        model_class = importlib.import_module("ResNet")
        model = model_class.load_model(args.basic_model, num_classes = args.category)
    elif args.model.lower() == "convnext":
        model_class = importlib.import_module("convnext")
        model = model_class.load_model(args.basic_model, num_classes = args.category)
    elif args.model.lower() == "convnext_isotropic":
        model_class = importlib.import_module("convnext_isotropic")
        model = model_class.load_model(args.basic_model, num_classes = args.category)
    elif args.model.lower() == "inception_net":
        model_class = importlib.import_module("inception_net")
        model = model_class.load_model(args.basic_model, num_classes = args.category)
    elif args.model.lower() == "mobilenet":
        model_class = importlib.import_module("mobilenet")
        model = model_class.load_model(args.basic_model, num_classes = args.category)
    elif args.model.lower() == "vit":
        model_class = importlib.import_module("vit")
        model = model_class.load_model(args.basic_model, num_classes = args.category)
    elif args.model.lower() == "vit_wo_cls":
        model_class = importlib.import_module("vit_wo_CLS")
        model = model_class.load_model(args.basic_model, num_classes = args.category)
    elif args.model.lower() == "vgg":
        model_class = importlib.import_module("VGG")
        model = model_class.load_model(args.basic_model, num_classes = args.category)
    elif args.model.lower() == "densenet":
        model_class = importlib.import_module("densenet")
        model = model_class.load_model(args.basic_model, num_classes = args.category)
    else:
        model_class = importlib.import_module(args.model)
        model = model_class.load_model(num_classes = args.category, basic_model = args.basic_model)
    
    # 1. 只有在分布式模式下才使用 SyncBatchNorm
    if use_cuda and is_dist and has_batchnorms(model):
        if args.global_rank in [-1, 0]: print("Using SyncBatchNorm on ", args.device_id)
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model).to(args.device_id)
    else:
        # 单卡模式下直接移至设备
        model = model.to(args.device_id)

    # 加载预训练参数 (固定 path 问题)
    if "parameter_path" in args and args.parameter_path is not None:
        if args.global_rank in [-1, 0]:
            print("load pretrained : {}".format(args.parameter_path))
        model = model_class.load_pretrained(args.parameter_path, model).to(args.device_id)

    # 2. 核心修复：只有在分布式环境真正初始化时才包装 DDP
    if use_cuda and is_dist:
        if args.global_rank in [0]:
            print("DDP mode")
        model = DistributedDataParallel(model, device_ids = [args.local_rank])
    else:
        if args.global_rank in [-1, 0]:
            print("Single-GPU mode")

    if args.resume:
        if args.global_rank in [-1, 0]: print("load resume weight : {}".format(args.weight_path))
        model = model_class.load_weight(args.weight_path, model)
        
    return model


# =============================================================================
# Load pretrain model parameter
# =============================================================================
def load_parameter(model, args):
    params = torch.load(args.parameter_path, map_location='cpu')
    load = []
    not_load = []
    state_dict = model.state_dict()
    for name, param in params.items():
        if name in state_dict:
            try:
                state_dict[name].copy_(param)
                load.append(name)
            except:
                not_load.append(name)
        else:
            not_load.append(name)
    print("Load {} layers".format(len(load)))
    print("Not load {} layers".format(len(not_load)))
    return model
    
# =============================================================================
# Load model weight
# =============================================================================
def load_param(model):
    # 此处路径根据你的实际存放位置调整，建议统一使用 args 里的路径
    params = torch.load("../pretrained/resnet50.pth", map_location='cpu')
    load = []
    not_load = []
    state_dict = model.state_dict()
    for name, param in params.items():
        if name in state_dict:
            try:
                state_dict[name].copy_(param)
                load.append(name)
            except:
                not_load.append(name)
        else:
            not_load.append(name)
    print("Load {} layers".format(len(load)))
    print("Not load {} layers".format(len(not_load)))
    return model