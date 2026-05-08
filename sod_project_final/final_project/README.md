# Salient Object Detection — End-to-End ML/DL Project

A fully custom CNN-based Salient Object Detection (SOD) system built from scratch in PyTorch.

## Project Structure

```
sod_project/
├── data_loader.py          # Dataset loading, preprocessing, augmentation
├── sod_model.py            # CNN encoder-decoder architecture
├── train.py                # Training loop, checkpointing, early stopping
├── evaluate.py             # Metrics (IoU, F1, P/R, MAE) + visualisation
├── app.py                  # Gradio demo app
├── demo_notebook.ipynb     # Jupyter demo notebook
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Dataset

Download DUTS from http://saliencydetection.net/duts/ and place it as:

```
data/
├── DUTS-TR/
│   ├── DUTS-TR-Image/   (*.jpg)
│   └── DUTS-TR-Mask/    (*.png)
└── DUTS-TE/
    ├── DUTS-TE-Image/   (*.jpg)
    └── DUTS-TE-Mask/    (*.png)
```

## Training

```bash
# Train improved model (recommended)
python train.py --model improved --epochs 25 --batch-size 8

# Train baseline model
python train.py --model baseline

# Run both and compare
python train.py --model both

# Resume from checkpoint
python train.py --resume checkpoints/improved/last_model.pth
```

## Evaluation

```bash
# Evaluate single model
python evaluate.py --checkpoint checkpoints/improved/best_model.pth --model improved

# Full comparison: baseline vs improved
python evaluate.py --compare
```

## Demo

```bash
# Single model demo
python app.py --model improved

# Side-by-side comparison demo
python app.py --compare
```

## Architecture

**Improved model** (U-Net style with skip connections):

```
Input (3×224×224)
  ├─ Encoder Block 1: Conv(3→32) + BN + ReLU ×2 → MaxPool → 112×112  [skip s1]
  ├─ Encoder Block 2: Conv(32→64)  + BN + ReLU ×2 → MaxPool → 56×56   [skip s2]
  ├─ Encoder Block 3: Conv(64→128) + BN + ReLU ×2 → MaxPool → 28×28   [skip s3]
  ├─ Encoder Block 4: Conv(128→256)+ BN + ReLU ×2 → MaxPool → 14×14   [skip s4]
  ├─ Bottleneck:  Conv(256→512) + BN + Dropout(0.5) + Conv→512         → 14×14
  ├─ Decoder Block 4: ConvTranspose + concat(s4) + Conv(512→256)        → 28×28
  ├─ Decoder Block 3: ConvTranspose + concat(s3) + Conv(256→128)        → 56×56
  ├─ Decoder Block 2: ConvTranspose + concat(s2) + Conv(128→64)         → 112×112
  ├─ Decoder Block 1: ConvTranspose + concat(s1) + Conv(64→32)          → 224×224
  └─ Output: Conv(32→1) + Sigmoid                                        → 1×224×224
```

## Loss Function

```
Loss = BCE(pred, target) + 0.5 × (1 - IoU(pred, target))
```

## Experiment Results

| Model    | IoU  | Precision | Recall | F1   | MAE  |
|----------|------|-----------|--------|------|------|
| Baseline | —    | —         | —      | —    | —    |
| Improved | —    | —         | —      | —    | —    |

*(Fill in after training)*

## Experiments

Two improvements over the baseline:
1. **BatchNormalization** — added after every Conv layer → more stable training
2. **Skip connections** — U-Net style encoder→decoder bridges → sharper mask edges
