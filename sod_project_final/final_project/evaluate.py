"""
evaluate.py
===========
Evaluation metrics and visualisation for Salient Object Detection.

Metrics:
    • IoU (Intersection over Union)
    • Precision, Recall, F1-Score
    • Mean Absolute Error (MAE)

Visualisations:
    • Input image
    • Ground-truth saliency mask
    • Predicted saliency mask
    • Overlay (predicted contour on input)
    • Side-by-side grid

Usage:
    # Evaluate best model on test set
    python evaluate.py --checkpoint checkpoints/improved/best_model.pth \\
                       --data data --model improved --output results/

    # Evaluate both models and compare
    python evaluate.py --compare \\
                       --baseline-ckpt checkpoints/baseline/best_model.pth \\
                       --improved-ckpt checkpoints/improved/best_model.pth \\
                       --data data --output results/
"""

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from data_loader import build_dataloaders, denormalise
from sod_model import build_baseline, build_improved
from metrics import compute_metrics
from train import load_checkpoint


# compute_metrics is imported from metrics.py

# ─────────────────────────────────────────────
# Full test-set evaluation
# ─────────────────────────────────────────────
@torch.no_grad()
def evaluate_model(model, loader: DataLoader, device: str,
                   threshold: float = 0.5) -> dict:
    """
    Run model on all batches in loader. Returns averaged metrics.
    """
    model.eval()
    sums = {'iou': 0.0, 'precision': 0.0,
            'recall': 0.0, 'f1': 0.0, 'mae': 0.0}
    n = 0

    for images, masks, _ in loader:
        images = images.to(device)
        masks  = masks.to(device)
        preds  = model(images)

        m = compute_metrics(preds, masks, threshold)
        for k in sums:
            sums[k] += m[k]
        n += 1

    return {k: v / n for k, v in sums.items()}


def print_metrics(metrics: dict, label: str = ''):
    tag = f" [{label}]" if label else ""
    print(f"\n{'─'*50}")
    print(f"  Evaluation Results{tag}")
    print(f"{'─'*50}")
    print(f"  IoU       : {metrics['iou']:.4f}")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  F1-Score  : {metrics['f1']:.4f}")
    print(f"  MAE       : {metrics['mae']:.4f}")
    print(f"{'─'*50}\n")


# ─────────────────────────────────────────────
# Visualisation helpers
# ─────────────────────────────────────────────
def make_overlay(image_rgb: np.ndarray,
                 pred_mask: np.ndarray,
                 threshold: float = 0.5,
                 colour: tuple = (0, 255, 0),
                 alpha: float = 0.4) -> np.ndarray:
    """
    Draw predicted mask as a semi-transparent coloured overlay on the image.

    Args:
        image_rgb  : (H, W, 3) uint8 RGB
        pred_mask  : (H, W) float [0, 1]
        threshold  : binarise threshold
        colour     : BGR-like but applied to RGB image (R, G, B)
        alpha      : overlay transparency

    Returns:
        overlay_rgb : (H, W, 3) uint8
    """
    binary = (pred_mask > threshold).astype(np.uint8)

    # Draw contour
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    overlay = image_rgb.copy()
    # Fill mask region
    mask_bool = binary.astype(bool)
    fill = np.zeros_like(overlay)
    fill[mask_bool] = colour
    overlay = cv2.addWeighted(overlay, 1 - alpha, fill, alpha, 0)
    # Draw contour border
    cv2.drawContours(overlay, contours, -1, colour, 2)
    return overlay


def visualise_batch(model, loader: DataLoader, device: str,
                    output_dir: Path, n_samples: int = 8,
                    threshold: float = 0.5, tag: str = ''):
    """
    Save a 4-panel visualisation grid for n_samples test images.
    Panels: Input | GT Mask | Predicted Mask | Overlay
    """
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)

    collected_imgs  = []
    collected_masks = []
    collected_preds = []
    collected_names = []

    with torch.no_grad():
        for images, masks, names in loader:
            preds = model(images.to(device)).cpu()
            for i in range(images.size(0)):
                collected_imgs.append(images[i])
                collected_masks.append(masks[i, 0].numpy())
                collected_preds.append(preds[i, 0].numpy())
                collected_names.append(names[i])
                if len(collected_imgs) >= n_samples:
                    break
            if len(collected_imgs) >= n_samples:
                break

    n = len(collected_imgs)
    fig = plt.figure(figsize=(18, 4 * n))
    gs  = gridspec.GridSpec(n, 4, figure=fig,
                            wspace=0.05, hspace=0.15)
    col_titles = ['Input Image', 'Ground Truth', 'Prediction', 'Overlay']

    for row in range(n):
        img_np   = denormalise(collected_imgs[row])       # H×W×3 uint8
        gt_np    = collected_masks[row]                   # H×W   float [0,1]
        pred_np  = collected_preds[row]                   # H×W   float [0,1]
        overlay  = make_overlay(img_np, pred_np, threshold)
        name     = collected_names[row]

        panels = [img_np, gt_np, pred_np, overlay]
        cmaps  = [None, 'gray', 'hot', None]

        for col in range(4):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(panels[col], cmap=cmaps[col],
                      vmin=0 if col in (1, 2) else None,
                      vmax=1 if col in (1, 2) else None)
            if row == 0:
                ax.set_title(col_titles[col], fontsize=12, fontweight='bold')
            if col == 0:
                ax.set_ylabel(name, fontsize=8, rotation=0,
                              labelpad=60, va='center')
            ax.axis('off')

    title = f"SOD Predictions{' — ' + tag if tag else ''}"
    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.005)
    save_path = output_dir / f"predictions{'_' + tag if tag else ''}.png"
    fig.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"  [Visualisation] Saved → {save_path}")
    return save_path


def plot_training_curves(log_csv: str, output_dir: Path, tag: str = ''):
    """
    Read training_log.csv and plot loss + IoU curves.
    """
    import csv as csv_mod
    rows = []
    with open(log_csv) as f:
        rows = list(csv_mod.DictReader(f))

    if not rows:
        print(f"  [Plot] Empty log: {log_csv}")
        return

    epochs     = [int(r['epoch'])      for r in rows]
    train_loss = [float(r['train_loss']) for r in rows]
    val_loss   = [float(r['val_loss'])   for r in rows]
    train_iou  = [float(r['train_iou'])  for r in rows]
    val_iou    = [float(r['val_iou'])    for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, train_loss, label='Train Loss', color='royalblue')
    axes[0].plot(epochs, val_loss,   label='Val Loss',   color='tomato', linestyle='--')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss Curves'); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, train_iou, label='Train IoU', color='royalblue')
    axes[1].plot(epochs, val_iou,   label='Val IoU',   color='tomato', linestyle='--')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('IoU')
    axes[1].set_title('IoU Curves'); axes[1].legend(); axes[1].grid(alpha=0.3)

    fig.suptitle(f"Training Curves{' — ' + tag if tag else ''}",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / f"training_curves{'_' + tag if tag else ''}.png"
    fig.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"  [Plot] Saved → {save_path}")


def compare_models(results: dict, output_dir: Path):
    """
    Print and save a comparison table: baseline vs improved.

    Args:
        results : {'baseline': metrics_dict, 'improved': metrics_dict}
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_keys = ['iou', 'precision', 'recall', 'f1', 'mae']

    # Terminal table
    header = f"{'Metric':<14}" + "".join(f"{k:>14}" for k in results.keys())
    divider = "─" * (14 + 14 * len(results))
    lines = ["\n" + "=" * len(divider),
             "  MODEL COMPARISON TABLE",
             "=" * len(divider),
             header, divider]

    for mk in metrics_keys:
        row = f"{mk:<14}"
        for m in results.values():
            row += f"{m[mk]:>14.4f}"
        lines.append(row)
    lines += [divider]

    # Deltas
    if 'baseline' in results and 'improved' in results:
        delta_line = f"{'Δ (improved)':<14}"
        for mk in metrics_keys:
            delta = results['improved'][mk] - results['baseline'][mk]
            sign  = '+' if delta >= 0 else ''
            delta_line_part = f"{sign}{delta:.4f}"
            # MAE lower is better
            if mk == 'mae':
                delta_line_part = (f"{sign}{delta:.4f}"
                                   + (' ↑worse' if delta > 0 else ' ↓better'))
            delta_line += f"{delta_line_part:>14}"
        lines.append(delta_line)
    lines.append("=" * len(divider) + "\n")

    table_str = "\n".join(lines)
    print(table_str)

    # Bar chart
    fig, axes = plt.subplots(1, len(metrics_keys),
                             figsize=(4 * len(metrics_keys), 5))
    colours = ['#4C72B0', '#DD8452']
    model_names = list(results.keys())

    for ax, mk in zip(axes, metrics_keys):
        values = [results[m][mk] for m in model_names]
        bars = ax.bar(model_names, values, color=colours[:len(model_names)],
                      edgecolor='white', linewidth=0.8)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{val:.3f}", ha='center', va='bottom', fontsize=9)
        ax.set_title(mk.upper(), fontweight='bold')
        ax.set_ylim(0, min(1.1, max(values) * 1.25))
        ax.grid(axis='y', alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)

    fig.suptitle("Baseline vs Improved — Test Set Metrics",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    chart_path = output_dir / 'model_comparison.png'
    fig.savefig(chart_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"  [Compare] Chart saved → {chart_path}")

    # Save text table
    txt_path = output_dir / 'comparison_table.txt'
    txt_path.write_text(table_str)
    print(f"  [Compare] Table saved → {txt_path}")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description='Evaluate SOD model')
    p.add_argument('--data',             default='data')
    p.add_argument('--model',            default='improved',
                   choices=['baseline', 'improved'])
    p.add_argument('--checkpoint',       default=None,
                   help='Path to .pth checkpoint')
    p.add_argument('--output',           default='results')
    p.add_argument('--batch-size',       type=int, default=4)
    p.add_argument('--workers',          type=int, default=4)
    p.add_argument('--image-size',       type=int, default=224)
    p.add_argument('--n-vis',            type=int, default=8,
                   help='Number of images to visualise')
    p.add_argument('--compare',          action='store_true',
                   help='Run comparison between baseline and improved')
    p.add_argument('--baseline-ckpt',    default='checkpoints/baseline/best_model.pth')
    p.add_argument('--improved-ckpt',    default='checkpoints/improved/best_model.pth')
    return p.parse_args()


def _load_model(model_name, ckpt_path, device):
    model_fn = build_baseline if model_name == 'baseline' else build_improved
    model = model_fn().to(device)
    if ckpt_path and Path(ckpt_path).exists():
        load_checkpoint(ckpt_path, model, device=device)
    else:
        print(f"  [Warning] Checkpoint not found: {ckpt_path} — using random weights")
    return model


if __name__ == '__main__':
    args   = parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    output_dir = Path(args.output)

    loaders = build_dataloaders(
        data_root   = args.data,
        image_size  = args.image_size,
        batch_size  = args.batch_size,
        num_workers = args.workers,
    )
    test_loader = loaders['test']

    if args.compare:
        # ── Compare both models ──────────────────
        results = {}
        for name, ckpt in [('baseline', args.baseline_ckpt),
                            ('improved', args.improved_ckpt)]:
            print(f"\n[Evaluate] {name.upper()}")
            model = _load_model(name, ckpt, device)
            m = evaluate_model(model, test_loader, device)
            print_metrics(m, label=name)
            results[name] = m

            # Visualise predictions
            visualise_batch(model, test_loader, device,
                            output_dir=output_dir,
                            n_samples=args.n_vis, tag=name)

            # Training curves (if log exists)
            log = Path(f'checkpoints/{name}/training_log.csv')
            if log.exists():
                plot_training_curves(str(log), output_dir, tag=name)

        compare_models(results, output_dir)

    else:
        # ── Evaluate single model ────────────────
        ckpt = args.checkpoint or f'checkpoints/{args.model}/best_model.pth'
        model = _load_model(args.model, ckpt, device)
        m = evaluate_model(model, test_loader, device)
        print_metrics(m, label=args.model)

        visualise_batch(model, test_loader, device,
                        output_dir=output_dir,
                        n_samples=args.n_vis, tag=args.model)

        log = Path(f'checkpoints/{args.model}/training_log.csv')
        if log.exists():
            plot_training_curves(str(log), output_dir, tag=args.model)
