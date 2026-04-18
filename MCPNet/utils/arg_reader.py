import argparse
import os
from easydict import EasyDict as edict

def read_args():
    cfg = edict()
    parser = argparse.ArgumentParser(description='The options of the MCPNet.')

    parser.add_argument("--index", type = str, default = None, required = True, help = "Name of the experiments")
    parser.add_argument("--saved_dir", default = ".", type = str)
    parser.add_argument("--log_type", default = ["std", "log"], type = str, nargs = "+")

    # training hyper parameters
    parser.add_argument("--local_rank", type = int, default = -1, help = "DDP parameter.")
    parser.add_argument("--devices", type = int, default = None, required = True, nargs = "+")
    parser.add_argument("--epoch", type = int, default = 50)
    parser.add_argument("--optimizer", type = str, default = None, required = True, choices = ["adam", "sgd", "adamw"])
    parser.add_argument("--lr", type = float, default = 1e-4, help = "Learning rate")
    parser.add_argument("--weight_decay", type = float, default = 1e-4)
    parser.add_argument("--lr_scheduler", type = int, default = 20)
    parser.add_argument("--resume", default = False, action = "store_true")

    # model setting
    parser.add_argument("--parameter_path", type = str, default = None)
    parser.add_argument("--weight_path", type = str, default = None)
    parser.add_argument("--model", type = str, default = None, required = True)
    parser.add_argument("--basic_model", type = str, default = None, required = True)

    # dataset
    parser.add_argument("--dataloader", type = str, default = "load_data_train_val_classify")
    parser.add_argument("--dataset_name", type = str, default = None, required = True)
    parser.add_argument("--mean", type = float, default = [0.485, 0.456, 0.406])
    parser.add_argument("--std", type = float, default = [0.229, 0.224, 0.225])
    
    # 路径参数
    parser.add_argument("--train_dataset_path", type = str, default = None)
    parser.add_argument("--val_dataset_path", type = str, default = None)

    ## batch setting
    parser.add_argument("--train_batch_size", type = int, default = 64)
    parser.add_argument("--train_num_workers", type = int, default = 8)
    parser.add_argument("--val_batch_size", type = int, default = 64)
    parser.add_argument("--val_num_workers", type = int, default = 8)

    # MCPNet & Loss setting
    parser.add_argument('--concept_per_layer', default = [8, 16, 32, 64], type = int, nargs = "+")
    parser.add_argument('--concept_cha', default = [32, 32, 32, 32], type = int, nargs = "+")
    parser.add_argument("--m_is_concept_num", default = False, action = "store_true")
    parser.add_argument("--margin", type = float, default = 0.01)
    parser.add_argument("--CCD_weight", type = float, default = 100.)
    # 新增正则化权重参数
    parser.add_argument("--DIV_weight", type = float, default = 10.0, help="Weight for diversity loss")
    # Diversity warm-up schedule
    parser.add_argument("--DIV_warmup_epochs", type = int, nargs = "+", default = [3, 6],
                        help="Epoch boundaries for DIV weight warm-up, e.g. 3 6")
    parser.add_argument("--DIV_warmup_weights", type = float, nargs = "+", default = [0.0, 0.2, 0.5],
                        help="DIV weights for warm-up segments, e.g. 0 0.2 0.5")
    # Diversity loss layer selection (0-based layer indices, default: only higher layers l3/l4)
    parser.add_argument("--DIV_layers", type = int, nargs = "+", default = [2, 3],
                        help="Layer indices for diversity loss (0-based for l1-l4). Default: 2 3")
    # Auxiliary classifier head
    parser.add_argument("--aux_weight", type = float, default = 1.0,
                        help="Weight for auxiliary classification loss (GAP+FC on l4)")

    args = vars(parser.parse_args())
    cfg.update(args)
    cfg = edict(cfg)

    # 预训练权重路径逻辑
    if cfg.parameter_path is None:
        if "resnet50" in cfg.basic_model:
            cfg.parameter_path = "../pretrained/resnet50.pth"
        elif cfg.basic_model == "inceptionv3":
            cfg.parameter_path = "../pretrained/inception_v3.pth"

    # 数据集类别与默认路径设置
    dataset_configs = {
        "CUB": {"cat": 200, "tr": "./data/CUB_200_2011/train", "val": "./data/CUB_200_2011/test"},
        "CUB_200_2011": {"cat": 200, "tr": "./data/CUB_200_2011/train", "val": "./data/CUB_200_2011/test"},
        "Oxford_Flowers_102": {"cat": 102, "tr": "./data/flowers102/train", "val": "./data/flowers102/test"}
    }

    if cfg.dataset_name in dataset_configs:
        config = dataset_configs[cfg.dataset_name]
        cfg.category = config["cat"]
        if cfg.train_dataset_path is None: cfg.train_dataset_path = config["tr"]
        if cfg.val_dataset_path is None: cfg.val_dataset_path = config["val"]

    size = 299 if cfg.basic_model == "inceptionv3" else 224
    cfg.train_random_sized_crop = size
    cfg.val_image_size = size

    return cfg
