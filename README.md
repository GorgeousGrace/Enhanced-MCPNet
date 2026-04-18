# Boosting Interpretable Fine-Grained Classification via Multi-Level Concept Prototypes

[![Python](https://img.shields.io/badge/Python-3.8-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.13.1-ee4c2c)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-CUB--200--2011-green)](https://www.vision.caltech.edu/datasets/cub_200_2011/)
[![Course Project](https://img.shields.io/badge/Type-Graduate%20Project-6c757d)](#overview)

This repository contains a graduate-level research project built on top of [NVlabs/MCPNet](https://github.com/NVlabs/MCPNet), the official PyTorch implementation of the CVPR 2024 paper [MCPNet: An Interpretable Classifier via Multi-Level Concept Prototypes](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_MCPNet_An_Interpretable_Classifier_via_Multi-Level_Concept_Prototypes_CVPR_2024_paper.html). It is an academic reproduction and extension, not an official NVIDIA release.

The project reproduces the MCPNet pipeline for fine-grained visual categorization and studies a simple but effective training enhancement: a training-time auxiliary supervision branch that improves optimization stability and boosts classification accuracy on CUB-200-2011 while preserving the model's interpretable multi-level concept structure.

[Project Report](./docs/ENGR501_Report.pdf) | [Official MCPNet Repository](https://github.com/NVlabs/MCPNet) | [Original Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_MCPNet_An_Interpretable_Classifier_via_Multi-Level_Concept_Prototypes_CVPR_2024_paper.html)

## Overview

Fine-grained visual categorization requires models to separate highly similar sub-classes while remaining trustworthy and interpretable. MCPNet addresses this challenge by learning concept prototypes from multiple feature levels rather than relying only on a final high-level representation.

This project focuses on a practical limitation observed during reproduction: supervision from the final classification objective can be too indirect for earlier feature stages, leading to slow or unstable optimization. To address this, the released code adds an auxiliary classification objective during training. The auxiliary branch is used only while training and introduces no additional inference-time cost.

## Highlights

- Reproduction of the MCPNet training and evaluation pipeline on CUB-200-2011.
- A training-time auxiliary supervision strategy for improving gradient flow.
- Comparative experiments across multiple auxiliary-loss weights.
- Public release of code, report, and a compact result visualization for academic reuse.

## Results

The table below summarizes the main results reported in the accompanying project report on CUB-200-2011.

| Configuration | Auxiliary Weight | Top-1 Accuracy (%) | Top-5 Accuracy (%) |
| --- | ---: | ---: | ---: |
| MCPNet baseline | 0.0 | 72.82 | 92.63 |
| Enhanced MCPNet | 0.1 | **77.55** | **94.67** |
| Enhanced MCPNet | 0.3 | 76.41 | 94.11 |
| Enhanced MCPNet | 0.5 | 73.78 | 93.49 |

<p align="center">
  <img src="./assets/mcpnet_comparison.png" width="760" alt="Top-1 accuracy comparison across auxiliary-loss settings">
</p>

The best setting in this study uses an auxiliary weight of `0.1`, yielding a `+4.73` absolute Top-1 improvement over the reproduced baseline.

## Repository Layout

```text
mcpnet-aux-supervision/
├── MCPNet/                  # Source code adapted from the official MCPNet release
├── assets/                  # Figures used in the README
├── docs/                    # Course report
├── pretrained/              # Place downloaded backbone weights here
├── LICENSE                  # Original upstream license
└── README.md
```

## Getting Started

### 1. Create the environment

```bash
conda env create -f MCPNet/environment.yml
conda activate MCPNet
```

### 2. Download pretrained backbone weights

Place the ResNet-50 checkpoint at:

```text
pretrained/resnet50.pth
```

See [pretrained/README.md](./pretrained/README.md) for the expected location.

### 3. Prepare the dataset

This project uses the CUB-200-2011 dataset. The public repository does **not** include the dataset, checkpoints, or training logs.

Expected layout:

```text
MCPNet/data/CUB_200_2011/
├── train/
└── test/
```

If needed, you can also override dataset paths through command-line arguments such as `--train_dataset_path` and `--val_dataset_path`.

## Training

Run the following commands from the source directory:

```bash
cd MCPNet
```

Baseline reproduction:

```bash
bash run_official.sh CUB_baseline 0.0
```

Improved model with auxiliary supervision:

```bash
bash run_official.sh CUB_aux_w01 0.1
```

Additional ablations:

```bash
bash run_official.sh CUB_aux_w03 0.3
bash run_official.sh CUB_aux_w05 0.5
```

## Evaluation and Prototype Visualization

After training, the original MCPNet workflow for concept extraction and prototype-based evaluation is preserved.

```bash
cd MCPNet
python extract_prototypes.py --case_name CUB_aux_w01 --device 0 --model ResNet --basic_model resnet50_relu --concept_per_layer 8 16 32 64 --cha 32 32 32 32
python ./classify_utils/cal_class_MCP.py --case_name CUB_aux_w01 --device 0 --model ResNet --basic_model resnet50_relu --concept_mode pca --concept_per_layer 8 16 32 64 --cha 32 32 32 32 --all_class
python ./classify_utils/cal_acc_MCP.py --case_name CUB_aux_w01 --device 0 --model ResNet --basic_model resnet50_relu --concept_per_layer 8 16 32 64 --cha 32 32 32 32 --all_class
```

Prototype visualization:

```bash
cd MCPNet
python extract_prototypes.py --case_name CUB_aux_w01 --device 0 --model ResNet --basic_model resnet50_relu --concept_per_layer 8 16 32 64 --cha 32 32 32 32
python ./vis_utils/find_topk_response.py --case_name CUB_aux_w01 --model ResNet --basic_model resnet50_relu --concept_per_layer 8 16 32 64 --cha 32 32 32 32 --device 0 --eigen_topk 1
python ./vis_utils/find_topk_area.py --case_name CUB_aux_w01 --model ResNet --basic_model resnet50_relu --concept_per_layer 8 16 32 64 --cha 32 32 32 32 --topk 5 --device 0 --eigen_topk 1 --masked --heatmap --individually
```

## Notes for Public Release

- Large assets such as raw datasets, experiment logs, TensorBoard files, checkpoints, and pretrained weights are intentionally excluded from version control.
- The implementation inherits its core structure from the official MCPNet release and is presented here as an academic reproduction and extension.
- The course report included in `docs/` provides the experimental motivation, design rationale, and detailed analysis.

## Acknowledgements

This project is built upon the official [NVlabs/MCPNet](https://github.com/NVlabs/MCPNet) repository and the corresponding CVPR 2024 paper by Wang, Wang, and Chiu.

## Citation

If you use this repository, please cite the original MCPNet paper:

```bibtex
@InProceedings{Wang2024MCPNet,
  author    = {Wang, Bor-Shiun and Wang, Chien-Yi and Chiu, Wei-Chen},
  title     = {MCPNet: An Interpretable Classifier via Multi-Level Concept Prototypes},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  month     = {June},
  year      = {2024},
  pages     = {10885--10894}
}
```

## License

This codebase is derived from the official MCPNet implementation. Please review the upstream [LICENSE](./LICENSE) before use or redistribution.
