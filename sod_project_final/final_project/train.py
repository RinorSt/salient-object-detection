"""
train.py
========
Full training and validation loop for the SOD model.

Features:
  • Training + validation loop with per-epoch metrics
  • BCE + IoU combined loss
  • Adam optimiser with ReduceLROnPlateau scheduler
  • Checkpoint save / resume (model weights + optimiser + scheduler + epoch)
  • Early stopping when validation loss stops improving
  • CSV log of all epoch metrics
  • Saves 'best_model.pth' (best val IoU) and 'last_model.pth'
  • Experiment comparison: baseline vs improved

Usage:
    # Train improved model (default)
    python train.py

    # Train baseline model
    python train.py --model baseline

    # Resume interrupted training
    python train.py --resume checkpoints/last_model.pth

    # Full options
    python train.py --data data --model improved --epochs 25 --batch-size 8 \\
                    --lr 1e-3 --workers 4 --output checkpoints
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import torch
import torch.optim as optim

# Project modules
sys.path.insert(0, str(Path(__file__).parent))
from data_loader import build_dataloaders
from sod_model import build_baseline, build_improved, SODLoss
from metrics import compute_metrics


# ─────────────────────────────────────────────
# Default hyper-parameters
# ─────────────────────────────────────────────
DEFAULTS = dict(
    data       = 'data',
    model      = 'improved',    # 'baseline' or 'improved'
    epochs     = 25,
    batch_size = 8,
    lr         = 1e-3,
    workers    = 4,
    output     = 'checkpoints',
    patience   = 7,             # early-stopping patience (epochs)
    image_size = 224,
)


# ─────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────
def save_checkpoint(path: str, model, optimiser, scheduler,
                    epoch: int, metrics: dict, is_best: bool):
    """Save model state + training state to a single .pth file."""
    state = {
        'epoch':          epoch,
        'model_state':    model.state_dict(),
        'optimiser_state': optimiser.state_dict(),
        'scheduler_state': scheduler.state_dict(),
        'metrics':        metrics,
    }
    torch.save(state, path)
    print(f"  [Checkpoint] Saved → {path}"
          + (" ★ BEST" if is_best else ""))


def load_checkpoint(path: str, model, optimiser=None, scheduler=None,
                    device: str = 'cpu'):
    """
    Load checkpoint. Returns (start_epoch, best_val_iou).
    Pass optimiser/scheduler=None to load weights only (inference mode).
    """
    print(f"\n[Resume] Loading checkpoint: {path}")
    state = torch.load(path, map_location=device)

    model.load_state_dict(state['model_state'])
    if optimiser is not None and 'optimiser_state' in state:
        optimiser.load_state_dict(state['optimiser_state'])
    if scheduler is not None and 'scheduler_state' in state:
        scheduler.load_state_dict(state['scheduler_state'])

    start_epoch   = state.get('epoch', 0) + 1
    best_val_iou  = state.get('metrics', {}).get('val_iou', 0.0)
    print(f"  Resuming from epoch {start_epoch} | best val IoU: {best_val_iou:.4f}")
    return start_epoch, best_val_iou


# ─────────────────────────────────────────────
# Training & validation passes
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimiser, device, epoch):
    """Run one full training epoch. Returns average metrics dict."""
    model.train()
    total_loss = total_bce = total_iou_loss = 0.0
    total_iou = total_prec = total_rec = total_f1 = 0.0
    n_batches = len(loader)

    for batch_idx, (images, masks, _) in enumerate(loader, 1):
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)

        optimiser.zero_grad()
        preds = model(images)
        loss, comps = criterion(preds, masks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()

        # Batch metrics
        metrics = compute_metrics(preds.detach(), masks.detach())
        total_loss     += comps['total']
        total_bce      += comps['bce']
        total_iou_loss += comps['iou']
        total_iou  += metrics['iou']
        total_prec += metrics['precision']
        total_rec  += metrics['recall']
        total_f1   += metrics['f1']

        # Progress bar
        if batch_idx % max(1, n_batches // 10) == 0 or batch_idx == n_batches:
            print(f"  Epoch {epoch:03d} [{batch_idx:4d}/{n_batches}]  "
                  f"loss={comps['total']:.4f}  "
                  f"iou={metrics['iou']:.4f}", end='\r')

    print()   # newline after \r
    return {
        'loss':      total_loss     / n_batches,
        'bce':       total_bce      / n_batches,
        'iou_loss':  total_iou_loss / n_batches,
        'iou':       total_iou      / n_batches,
        'precision': total_prec     / n_batches,
        'recall':    total_rec      / n_batches,
        'f1':        total_f1       / n_batches,
    }


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Run validation. Returns average metrics dict."""
    model.eval()
    total_loss = total_iou = total_prec = total_rec = total_f1 = 0.0
    n_batches = len(loader)

    for images, masks, _ in loader:
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)

        preds = model(images)
        _, comps  = criterion(preds, masks)
        metrics   = compute_metrics(preds, masks)

        total_loss += comps['total']
        total_iou  += metrics['iou']
        total_prec += metrics['precision']
        total_rec  += metrics['recall']
        total_f1   += metrics['f1']

    return {
        'loss':      total_loss / n_batches,
        'iou':       total_iou  / n_batches,
        'precision': total_prec / n_batches,
        'recall':    total_rec  / n_batches,
        'f1':        total_f1   / n_batches,
    }


# ─────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────
def train(cfg: dict):
    # ── Setup ───────────────────────────────────
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n{'='*60}")
    print(f"  SOD Training — model: {cfg['model']}  device: {device}")
    print(f"{'='*60}")

    output_dir = Path(cfg['output']) / cfg['model']
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Data ────────────────────────────────────
    loaders = build_dataloaders(
        data_root  = cfg['data'],
        image_size = cfg['image_size'],
        batch_size = cfg['batch_size'],
        num_workers = cfg['workers'],
    )

    # ── Model ───────────────────────────────────
    if cfg['model'] == 'baseline':
        model = build_baseline()
    else:
        model = build_improved()
    model = model.to(device)
    print(f"\n[Model] {cfg['model'].capitalize()} — {model.count_parameters():,} parameters")

    # ── Optimiser & scheduler ────────────────────
    criterion = SODLoss(bce_weight=1.0, iou_weight=0.5)
    optimiser = optim.Adam(model.parameters(), lr=cfg['lr'],
                           weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode='max', factor=0.5, patience=3,
        verbose=True, min_lr=1e-6
    )

    # ── Resume if requested ──────────────────────
    start_epoch  = 1
    best_val_iou = 0.0
    resume_path  = cfg.get('resume')
    if resume_path and Path(resume_path).exists():
        start_epoch, best_val_iou = load_checkpoint(
            resume_path, model, optimiser, scheduler, device
        )

    # ── CSV logger ──────────────────────────────
    log_path = output_dir / 'training_log.csv'
    log_fields = ['epoch', 'lr',
                  'train_loss', 'train_iou', 'train_f1',
                  'val_loss',   'val_iou',   'val_f1',   'val_precision', 'val_recall',
                  'epoch_time_s']

    log_exists = log_path.exists() and resume_path
    with open(log_path, 'a' if log_exists else 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=log_fields)
        if not log_exists:
            writer.writeheader()

    # ── Early stopping counter ───────────────────
    patience_counter = 0

    # ═══════════════════════════════════════════
    print(f"\n[Training] Epochs {start_epoch} → {cfg['epochs']}")
    print(f"  Patience: {cfg['patience']} epochs | Output: {output_dir}\n")

    for epoch in range(start_epoch, cfg['epochs'] + 1):
        t0 = time.time()
        current_lr = optimiser.param_groups[0]['lr']
        print(f"┌─ Epoch {epoch:03d}/{cfg['epochs']}  lr={current_lr:.2e} "
              f"{'─'*35}")

        # ── Train ───────────────────────────────
        train_m = train_one_epoch(model, loaders['train'],
                                  criterion, optimiser, device, epoch)

        # ── Validate ────────────────────────────
        val_m = validate(model, loaders['val'], criterion, device)

        elapsed = time.time() - t0
        is_best = val_m['iou'] > best_val_iou

        # ── Epoch summary ───────────────────────
        print(f"│  Train  loss={train_m['loss']:.4f}  iou={train_m['iou']:.4f}  "
              f"f1={train_m['f1']:.4f}")
        print(f"│  Val    loss={val_m['loss']:.4f}  iou={val_m['iou']:.4f}  "
              f"f1={val_m['f1']:.4f}  prec={val_m['precision']:.4f}  "
              f"rec={val_m['recall']:.4f}")
        print(f"│  Time: {elapsed:.1f}s"
              + (" │ ★ New best!" if is_best else ""))
        print(f"└{'─'*55}")

        # ── Update best ─────────────────────────
        if is_best:
            best_val_iou = val_m['iou']
            patience_counter = 0
            save_checkpoint(
                str(output_dir / 'best_model.pth'),
                model, optimiser, scheduler, epoch,
                {'val_iou': best_val_iou}, is_best=True
            )
        else:
            patience_counter += 1

        # ── Save last checkpoint (always) ───────
        save_checkpoint(
            str(output_dir / 'last_model.pth'),
            model, optimiser, scheduler, epoch,
            {'val_iou': val_m['iou']}, is_best=False
        )

        # ── Log to CSV ──────────────────────────
        row = {
            'epoch':       epoch,
            'lr':          current_lr,
            'train_loss':  round(train_m['loss'],      4),
            'train_iou':   round(train_m['iou'],       4),
            'train_f1':    round(train_m['f1'],        4),
            'val_loss':    round(val_m['loss'],        4),
            'val_iou':     round(val_m['iou'],         4),
            'val_f1':      round(val_m['f1'],          4),
            'val_precision': round(val_m['precision'], 4),
            'val_recall':    round(val_m['recall'],    4),
            'epoch_time_s':  round(elapsed,            1),
        }
        with open(log_path, 'a', newline='') as f:
            csv.DictWriter(f, fieldnames=log_fields).writerow(row)

        # ── LR scheduler step ───────────────────
        scheduler.step(val_m['iou'])

        # ── Early stopping ──────────────────────
        if patience_counter >= cfg['patience']:
            print(f"\n[Early Stop] No improvement for {cfg['patience']} epochs. "
                  f"Best val IoU: {best_val_iou:.4f}")
            break

    print(f"\n{'='*60}")
    print(f"  Training complete.  Best val IoU: {best_val_iou:.4f}")
    print(f"  Best model: {output_dir / 'best_model.pth'}")
    print(f"  Log:        {log_path}")
    print(f"{'='*60}\n")
    return best_val_iou


# ─────────────────────────────────────────────
# Experiment runner (baseline vs improved)
# ─────────────────────────────────────────────
def run_experiments(base_cfg: dict):
    """
    Train both variants and print a comparison table.
    Results written to experiments_summary.txt.
    """
    results = {}
    for variant in ['baseline', 'improved']:
        print(f"\n{'#'*60}")
        print(f"  EXPERIMENT: {variant.upper()}")
        print(f"{'#'*60}")
        cfg = {**base_cfg, 'model': variant}
        results[variant] = train(cfg)

    summary_lines = [
        "=" * 50,
        "  EXPERIMENT SUMMARY",
        "=" * 50,
        f"{'Model':<12} {'Best Val IoU':>14}",
        "-" * 30,
    ]
    for name, iou in results.items():
        summary_lines.append(f"{name:<12} {iou:>14.4f}")
    summary_lines.append("=" * 50)

    summary = "\n".join(summary_lines)
    print(f"\n{summary}")

    out_path = Path(base_cfg.get('output', 'checkpoints')) / 'experiments_summary.txt'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(summary)
    print(f"\n[Summary] Written to {out_path}")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description='Train SOD model')
    p.add_argument('--data',       default=DEFAULTS['data'],
                   help='Path to dataset root')
    p.add_argument('--model',      default=DEFAULTS['model'],
                   choices=['baseline', 'improved', 'both'],
                   help='"baseline", "improved", or "both" (runs experiments)')
    p.add_argument('--epochs',     type=int, default=DEFAULTS['epochs'])
    p.add_argument('--batch-size', type=int, default=DEFAULTS['batch_size'])
    p.add_argument('--lr',         type=float, default=DEFAULTS['lr'])
    p.add_argument('--workers',    type=int, default=DEFAULTS['workers'])
    p.add_argument('--output',     default=DEFAULTS['output'],
                   help='Directory for checkpoints and logs')
    p.add_argument('--patience',   type=int, default=DEFAULTS['patience'],
                   help='Early stopping patience (epochs)')
    p.add_argument('--image-size', type=int, default=DEFAULTS['image_size'])
    p.add_argument('--resume',     default=None,
                   help='Path to checkpoint to resume from')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    cfg = {
        'data':       args.data,
        'model':      args.model,
        'epochs':     args.epochs,
        'batch_size': args.batch_size,
        'lr':         args.lr,
        'workers':    args.workers,
        'output':     args.output,
        'patience':   args.patience,
        'image_size': args.image_size,
        'resume':     args.resume,
    }

    if args.model == 'both':
        run_experiments(cfg)
    else:
        train(cfg)
