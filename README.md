# Dyna-ViT: Parameter-Free Pre-Encoder Token Pruning for Efficient Vision Transformers

This repository contains research code and cleaned notebooks for the paper:

**Dyna-ViT: Parameter-Free Pre-Encoder Token Pruning for Efficient Vision Transformers**  
Syeda Fiza Rubab, Arslan Abdul Ghaffar, Malik Junaid Jami Gul, Sheriff Murtala, Ingyu Lee, Gyu Sang Choi  
Yeungnam University, South Korea

## Overview

Dyna-ViT is a parameter-free front end for Vision Transformers. It ranks image patches with a simple unsupervised saliency score, keeps the top-K patches, and sends the shortened token sequence to an otherwise unchanged ViT encoder.

```text
Input image
    |
    v
Patch extraction
    |
    v
Parameter-free saliency scoring: L2 / Sobel / Entropy
    |
    v
Top-K patch selection
    |
    v
Gather selected patch embeddings + matching positional embeddings
    |
    v
Unmodified ViT encoder
    |
    v
Classification output
```

## Main idea

For a ViT-B/16 model at 224 × 224 resolution, the dense baseline uses 196 patch tokens plus the `[CLS]` token. Dyna-ViT keeps only the most informative patches, for example K=70%, producing a shorter sequence of `1 + 137` tokens while preserving the standard ViT backbone.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── .gitattributes
├── CITATION.cff
├── src/
│   └── dynavit_token_pruning.py
├── examples/
│   └── minimal_inference.py
├── notebooks/
│   ├── dynavit_voc_tinyimagenet_experiments.ipynb
│   ├── dynavit_voc_tinyimagenet_experiments_variant.ipynb
│   ├── cifar100_experiment.ipynb
│   ├── dynamicvit_baseline_comparison.ipynb
│   ├── tome_baseline_comparison.ipynb
│   └── tome_baseline_comparison_variant.ipynb
├── paper/
│   ├── Dyna-ViT_CVPRF_2026_paper.pdf
│   └── Dyna-ViT_CVPRF_2026_supplemental.pdf
└── docs/
    └── NOTEBOOKS.md
```

## Installation

Create a Python environment and install the required packages:

```bash
pip install -r requirements.txt
```

For CUDA-enabled training, install the PyTorch build that matches your CUDA version from the official PyTorch installation page.

## Quick inference example

```bash
python examples/minimal_inference.py
```

## Running the notebooks

Open the notebooks with Jupyter or Google Colab:

```bash
jupyter notebook
```

Recommended order:

1. `notebooks/dynavit_voc_tinyimagenet_experiments.ipynb`
2. `notebooks/cifar100_experiment.ipynb`
3. `notebooks/dynamicvit_baseline_comparison.ipynb`
4. `notebooks/tome_baseline_comparison.ipynb`

## Datasets

The experiments use public datasets:

- PASCAL VOC 5-class subset
- CIFAR-100
- Tiny-ImageNet
- ImageNet-1k for scalability evaluation

Datasets, checkpoints, and generated outputs are not included in this repository. Place datasets under `data/` or update the dataset paths inside the notebooks.

## Main reported results

| Dataset | Method | Accuracy | Time / epoch | Sequence length |
|---|---:|---:|---:|---:|
| VOC-val | ViT-B/16 baseline | 96.8% | 16.7s | 197 |
| VOC-val | Dyna-ViT, K=70% | 97.1% | 12.5s | 1+137 |
| CIFAR-100 test | ViT-B/16 baseline | 92.0% | 163s | 197 |
| CIFAR-100 test | Dyna-ViT, K=70% | 91.7% | 117s | 1+137 |
| Tiny-ImageNet | ViT-B/16 baseline | 85.5% | 515s | 197 |
| Tiny-ImageNet | Dyna-ViT, K=70% | 88.31% | ~407s | 1+137 |

## Reproducibility notes

- Backbone: `vit_base_patch16_224` from `timm`
- Optimizer: AdamW
- Scheduler: StepLR
- Saliency proxies: L2, Sobel, Entropy
- Main keep ratio: K=70%
- Hardware used in the paper: single NVIDIA T4 GPU with AMP FP16
- Random seeds: 42, 43, 44

## Citation

```bibtex
@inproceedings{rubab2026dynavit,
  title     = {Dyna-ViT: Parameter-Free Pre-Encoder Token Pruning for Efficient Vision Transformers},
  author    = {Rubab, Syeda Fiza and Abdul Ghaffar, Arslan and Jami Gul, Malik Junaid and Murtala, Sheriff and Lee, Ingyu and Choi, Gyu Sang},
  booktitle = {CVPR Findings},
  year      = {2026}
}
```

## License

Please add a license file before public release if you want other researchers to reuse the code under clear terms.
