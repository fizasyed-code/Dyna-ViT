# Dyna-ViT

**Dyna-ViT: Parameter-Free Pre-Encoder Token Pruning for Efficient Vision Transformers**  
Syeda Fiza Rubab, Arslan Abdul Ghaffar, Malik Junaid Jami Gul, Sheriff Murtala, Ingyu Lee, and Gyu Sang Choi  
**CVPR Findings 2026**

[Read the paper](https://openaccess.thecvf.com/content/CVPR2026F/html/Rubab_Dyna-ViT_Parameter-Free_Pre-Encoder_Token_Pruning_for_Efficient_Vision_Transformers_CVPRF_2026_paper.html)

## Repository status

This repository currently contains **documentation, citation metadata, and a dependency list**. Implementation code, inference examples, experiment notebooks, datasets, and trained checkpoints are not included in the public `main` branch.

Consult the published paper for the method, experimental protocol, and reported results. This repository does not yet provide a runnable reproduction package.

## Overview

Dyna-ViT is a parameter-free front end for Vision Transformers. It ranks image patches using an unsupervised saliency score, retains the top-K patches, and sends the shortened token sequence to an otherwise unchanged ViT encoder.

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
Selected patch embeddings + matching positional embeddings
    |
    v
Unmodified ViT encoder
    |
    v
Classification output
```

For a ViT-B/16 model at 224 × 224 resolution, the dense input has 196 patch tokens plus a `[CLS]` token. A 70% keep ratio retains 137 patch tokens, producing a sequence of 138 tokens including `[CLS]`.

The research examines the accuracy–efficiency tradeoff of selecting tokens before encoder processing. Consult the paper for dataset-specific settings and comparisons; this repository does not currently provide a way to reproduce those experiments.

## Results reported in the paper

The following values are reported in **Table 2** of the [published paper](https://openaccess.thecvf.com/content/CVPR2026F/html/Rubab_Dyna-ViT_Parameter-Free_Pre-Encoder_Token_Pruning_for_Efficient_Vision_Transformers_CVPRF_2026_paper.html). They use matched ViT-B/16 backbones and 224 × 224 inputs. Dyna-ViT uses L2 saliency and a 70% keep ratio.

| Dataset and split | Baseline accuracy | Dyna-ViT accuracy | Baseline time/epoch | Dyna-ViT time/epoch |
|---|---:|---:|---:|---:|
| PASCAL VOC, 5-class validation | 96.8% | 97.1% | 16.7 s | 12.5 s |
| CIFAR-100, test | 92.0% | 91.7% | 163 s | 117 s |
| Tiny-ImageNet, validation | 85.5% | 88.31% | 515 s | approximately 407 s |

Timing is average seconds per epoch on a **single NVIDIA T4 with PyTorch AMP (FP16)**. The baseline processes 197 tokens; Dyna-ViT processes 138 tokens, including `[CLS]`.

The paper reports AdamW optimization, StepLR scheduling, and seeds 42, 43, and 44 under matched training recipes. These are paper-reported results, not independently reproduced benchmarks from the current public repository.

## Public repository contents

```text
.
├── .gitattributes
├── .gitignore
├── CITATION.cff
├── README.md
├── github_upload_commands.txt
└── requirements.txt
```

`github_upload_commands.txt` contains repository upload notes; it is not an inference or evaluation entry point. Datasets, trained checkpoints, and experiment outputs are not included.

## Citation

Please cite the published paper when referring to Dyna-ViT:

Syeda Fiza Rubab, Arslan Abdul Ghaffar, Malik Junaid Jami Gul, Sheriff Murtala, Ingyu Lee, and Gyu Sang Choi. **Dyna-ViT: Parameter-Free Pre-Encoder Token Pruning for Efficient Vision Transformers.** CVPR Findings, 2026.

The [official paper page](https://openaccess.thecvf.com/content/CVPR2026F/html/Rubab_Dyna-ViT_Parameter-Free_Pre-Encoder_Token_Pruning_for_Efficient_Vision_Transformers_CVPRF_2026_paper.html) provides the publication record. Repository citation metadata is also available in [CITATION.cff](CITATION.cff).

## License

A repository license has not been specified. The paper remains subject to the publisher's terms.
