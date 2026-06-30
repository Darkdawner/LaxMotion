# LaxMotion: Rethinking Supervision Granularity for 3D Human Motion Generation

<p align="center">
  <a href="https://arxiv.org/abs/2511.11368"><img src="https://img.shields.io/badge/arXiv-2511.11368-b31b1b.svg" alt="arXiv"></a>
  <a href="#"><img src="https://img.shields.io/badge/ECCV-2026-blue.svg" alt="ECCV 2026"></a>
</p>

> **LaxMotion: Rethinking Supervision Granularity for 3D Human Motion Generation**
>
> Sheng Liu, Yuanzhi Liang, Sidan Du
>
> *ECCV 2026*

## Overview

LaxMotion is a **token-based** text-driven 3D human motion generation framework that leverages **lax (weak) supervision** with 2D motion priors. The method adopts a **discrete tokenization** approach: 3D motions are first encoded into discrete tokens via a Residual VQ-VAE (RVQ-VAE), then a Masked Transformer autoregressively generates these motion tokens conditioned on CLIP text features using iterative unmasking.

The key innovation is training the RVQ-VAE with a frozen **2D motion prior** that provides multi-view consistency regularization, enabling high-quality 3D motion synthesis even under weak supervision settings.

### Training Pipeline

```
Stage 0: Train 2D Motion Prior    — RVQ-VAE on 2D projected bone vectors
Stage 1: Train 3D Motion RVQ-VAE  — Discrete tokenization with 2D prior regularization
Stage 2: Train MaskTransformer    — Text-conditioned masked token prediction (1st VQ layer)
Stage 3: Train ResidualTransformer — Residual VQ layers (2nd–6th) token prediction
```

## Installation

```bash
conda create -n laxmotion python=3.9 -y
conda activate laxmotion
pip install -r requirements.txt
```

The CLIP model (`ViT-B/32`) will be automatically downloaded on first run.

## Data Preparation

We use the [HumanML3D](https://github.com/EricGuo5513/HumanML3D) dataset. Set the data path:

```bash
export LAXMOTION_DATA_ROOT=/path/to/HumanML3D
```

Expected structure:
```
HumanML3D/
├── new_joints/          # 3D joint positions (.npy)
├── texts/               # Text descriptions (.txt)
├── train.txt
└── test.txt
```

## Training

### Stage 0: 2D Motion Prior

```bash
python scripts/train_prior.py --data_root /path/to/HumanML3D
```

### Stage 1: 3D Motion RVQ-VAE

```bash
python scripts/train_vq.py --prior_ckpt <path_to_prior_checkpoint>
```

### Stage 2: MaskTransformer

```bash
python scripts/train_transformer.py --vq_ckpt <path_to_vq_checkpoint>
```

### Stage 3: ResidualTransformer

```bash
python scripts/train_res_transformer.py \
    --vq_ckpt <path_to_vq_checkpoint> \
    --transformer_ckpt <path_to_transformer_checkpoint>
```

## Inference

```bash
python infer.py \
    --vq_ckpt <path_to_vq_checkpoint> \
    --transformer_ckpt <path_to_transformer_checkpoint> \
    --text "A person walks forward and sits down on a chair." \
    --motion_length 196
```

Results are saved to `./results/`.

## Project Structure

```
LaxMotion/
├── configs/                        # Configuration
│   └── config_humanml3d.py         # HumanML3D config
├── models/                         # Model architectures
│   ├── vq/                         # 3D Motion RVQ-VAE (discrete tokenizer)
│   │   ├── model.py                # RVQVAE / RVQVAE_MOMASK
│   │   ├── encdec.py               # Encoder / Decoder
│   │   ├── quantizer.py            # EMA codebook quantizer
│   │   ├── residual_vq.py          # Residual vector quantization
│   │   └── resnet.py               # 1D ResNet blocks
│   ├── transformer/                # Token-based generation models
│   │   ├── transformer.py          # MaskTransformer + ResidualTransformer
│   │   └── tools.py                # Masking, scheduling, loss utilities
│   └── prior2d/                    # 2D Motion Prior
│       ├── model.py                # Prior network architectures
│       └── rvq/                    # Prior-specific RVQ-VAE
├── datasets/                       # Dataset loaders + normalization stats
│   ├── humanml3d_transformer.py    # HumanML3D (Transformer training)
│   ├── humanml3d_vq.py             # HumanML3D (VQ training)
│   └── prior2d.py                  # HumanML3D (Prior training)
├── utils/                          # Utilities
│   ├── helpers.py                  # Optimizer, scheduler, checkpoint loading
│   ├── quaternion.py               # Quaternion operations
│   ├── skeleton.py                 # Forward/Inverse kinematics
│   └── visualization.py            # 3D motion visualization
├── scripts/                        # Training scripts
│   ├── train_prior.py              # Stage 0: 2D Prior
│   ├── train_vq.py                 # Stage 1: RVQ-VAE
│   ├── train_transformer.py        # Stage 2: MaskTransformer
│   └── train_res_transformer.py    # Stage 3: ResidualTransformer
├── infer.py                        # Inference script
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Citation

If you find this work useful, please consider citing:

```bibtex
@misc{liu2026laxmotionrethinkingsupervisiongranularity,
  title={LaxMotion: Rethinking Supervision Granularity for 3D Human Motion Generation},
  author={Sheng Liu and Yuanzhi Liang and Sidan Du},
  year={2026},
  eprint={2511.11368},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2511.11368},
}
```

## Acknowledgements

- [CLIP](https://github.com/openai/CLIP) for text encoding
- [MoMask](https://github.com/EricGuo5513/momask-codes) for the masked transformer architecture
- [HumanML3D](https://github.com/EricGuo5513/HumanML3D) for the motion dataset
- Quaternion utilities from [Facebook Research](https://github.com/facebookresearch/QuaterNet)

## License

This work is licensed under a [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/).

[![CC BY-NC-SA 4.0](https://licensebuttons.net/l/by-nc-sa/4.0/88x31.png)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
