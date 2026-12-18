# Human Motion Generation from Text, Scene, and Trajectory on NymeriaPlus

[![Report](https://img.shields.io/badge/Report-PDF-red?style=flat-square)](docs/paper/main.pdf)
[![Project Page](https://img.shields.io/badge/Project%20Page-Website-yellow?style=flat-square)](https://lucaspilla.github.io/3d-scanning-and-spatial-learning/)

<img width="864" height="656" alt="image" src="https://github.com/user-attachments/assets/6b6d6dfd-23c6-4b5c-8d9e-cf0f8c6d8f87" />

<img width="1562" height="1168" alt="image" src="https://github.com/user-attachments/assets/34cd224b-154a-4240-8201-e6ad8bead8fd" />


## Setup

```bash
git clone https://github.com/LucasPilla/3d-scanning-and-spatial-learning.git
cd 3d-scanning-and-spatial-learning
pip install -e ".[download,preprocess]"
```

## Data Preparation

Requires SMPL models.

```bash
# 1. Download
python -m src.datasets.nymeriaplus.download \
  --url-json /path/to/urls.json \
  --output data/nymeriaplus/download \
  --fps 10

# 2. Preprocess
python -m src.datasets.nymeriaplus.preprocess \
  --input data/nymeriaplus/download \
  --output data/nymeriaplus \
  --smpl-male-model /path/to/smpl/male.pkl \
  --smpl-female-model /path/to/smpl/female.pkl
```

## Training

```bash
# Pre-cache text features
for encoder in clip bert t5; do
  python -m src.cache --dataset data/nymeriaplus --text-encoder $encoder --split all --max-text-tokens 64
done

# Train
python -m src.train --config configs/default.yaml --name main_run --workers 4
```

## Evaluation

```bash
python -m src.test --config runs/main_run/config.yaml --checkpoint runs/main_run/checkpoints/main_run_epoch300.pth
```

## Demo

```bash
python -m demo.demo \
  --config runs/main_run/config.yaml \
  --checkpoint runs/main_run/checkpoints/main_run_epoch300.pth
```

## Directory Structure

```text
.
├── assets/     # README teaser image
├── configs/    # YAML configuration files
├── demo/       # Interactive demo tool & visualizer
├── docs/       # Paper source/PDF, slides
├── legacy/     # Compatibility shim for pre-token-redesign (v1) checkpoints
└── src/        # Source package
    ├── cache.py       # Text feature pre-caching
    ├── config.py      # Configuration loader
    ├── inference.py   # Autoregressive rollout state & generation engine
    ├── train.py       # Training script
    ├── test.py        # Test-set evaluation script
    ├── datasets/      # NymeriaPlus dataset implementation
    ├── models/        # Transformer denoiser & condition encoders
    └── utils/         # Geometry, scene, and statistics helpers
```

## Citation

```bibtex
@misc{pimentel2026humanmotion,
  author = {Pimentel, Lucas Pilla},
  title  = {Human Motion Generation from Text, Scene, and Trajectory on NymeriaPlus},
  year   = {2026},
  note   = {Technical University of Munich},
  url    = {https://github.com/LucasPilla/3d-scanning-and-spatial-learning}
}
```
