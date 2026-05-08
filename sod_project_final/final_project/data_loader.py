"""
data_loader.py
==============
Dataset loading, preprocessing, and augmentation for Salient Object Detection.
Compatible with the DUTS dataset structure (DUTS-TR / DUTS-TE).

Dataset structure expected:
    data/
    ├── DUTS-TR/
    │   ├── DUTS-TR-Image/   (*.jpg)
    │   └── DUTS-TR-Mask/    (*.png)
    └── DUTS-TE/
        ├── DUTS-TE-Image/   (*.jpg)
        └── DUTS-TE-Mask/    (*.png)

Download DUTS:
    http://saliencydetection.net/duts/
"""

import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
IMAGE_SIZE = 224          # Resize all images to 224×224
MEAN = [0.485, 0.456, 0.406]   # ImageNet mean (good starting point)
STD  = [0.229, 0.224, 0.225]   # ImageNet std

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42


# ─────────────────────────────────────────────
# Augmentation helpers
# ─────────────────────────────────────────────
class PairedAugmentation:
    """
    Applies the same geometric transforms to both the image and its mask
    so they stay aligned. Photometric augmentations apply to the image only.
    """

    def __init__(self, image_size: int = IMAGE_SIZE, is_train: bool = True):
        self.image_size = image_size
        self.is_train   = is_train

    def __call__(self, image: np.ndarray, mask: np.ndarray):
        """
        Args:
            image : H×W×3 uint8 numpy array (BGR from cv2)
            mask  : H×W   uint8 numpy array (0 or 255)
        Returns:
            image : torch.Tensor (3×H×W) float32, normalised
            mask  : torch.Tensor (1×H×W) float32, in [0, 1]
        """
        # ── Resize ──────────────────────────────────────
        image = cv2.resize(image, (self.image_size, self.image_size),
                           interpolation=cv2.INTER_LINEAR)
        mask  = cv2.resize(mask,  (self.image_size, self.image_size),
                           interpolation=cv2.INTER_NEAREST)

        if self.is_train:
            # ── Horizontal flip ──────────────────────────
            if random.random() > 0.5:
                image = cv2.flip(image, 1)
                mask  = cv2.flip(mask,  1)

            # ── Random crop (crop 90-100% then resize back) ──
            if random.random() > 0.5:
                h, w = image.shape[:2]
                crop_ratio = random.uniform(0.85, 1.0)
                ch, cw = int(h * crop_ratio), int(w * crop_ratio)
                top  = random.randint(0, h - ch)
                left = random.randint(0, w - cw)
                image = image[top:top+ch, left:left+cw]
                mask  = mask [top:top+ch, left:left+cw]
                image = cv2.resize(image, (self.image_size, self.image_size),
                                   interpolation=cv2.INTER_LINEAR)
                mask  = cv2.resize(mask,  (self.image_size, self.image_size),
                                   interpolation=cv2.INTER_NEAREST)

            # ── Vertical flip (less frequent) ────────────
            if random.random() > 0.8:
                image = cv2.flip(image, 0)
                mask  = cv2.flip(mask,  0)

            # ── Brightness / contrast variation ──────────
            if random.random() > 0.5:
                alpha = random.uniform(0.7, 1.3)   # contrast
                beta  = random.randint(-30, 30)    # brightness
                image = np.clip(alpha * image.astype(np.float32) + beta,
                                0, 255).astype(np.uint8)

            # ── Gaussian noise ───────────────────────────
            if random.random() > 0.7:
                noise = np.random.normal(0, 5, image.shape).astype(np.float32)
                image = np.clip(image.astype(np.float32) + noise,
                                0, 255).astype(np.uint8)

        # ── Convert BGR → RGB, normalise image ──────────
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
        image = (image - np.array(MEAN)) / np.array(STD)
        image = torch.tensor(image).permute(2, 0, 1).float()   # 3×H×W

        # ── Normalise mask to [0, 1] ─────────────────────
        mask = (mask.astype(np.float32) / 255.0)
        mask = torch.tensor(mask).unsqueeze(0).float()          # 1×H×W

        return image, mask


# ─────────────────────────────────────────────
# Dataset class
# ─────────────────────────────────────────────
class SODDataset(Dataset):
    """
    Generic SOD dataset loader.

    Args:
        image_dir (str | Path): folder containing *.jpg images
        mask_dir  (str | Path): folder containing *.png masks
        augmentation (PairedAugmentation): transform object
        extensions (tuple): accepted image file extensions
    """

    def __init__(self,
                 image_dir: str,
                 mask_dir: str,
                 augmentation: PairedAugmentation,
                 extensions: tuple = ('.jpg', '.jpeg', '.png')):

        self.image_dir   = Path(image_dir)
        self.mask_dir    = Path(mask_dir)
        self.augmentation = augmentation

        # Collect all image paths and match with masks
        self.samples = []
        for img_path in sorted(self.image_dir.iterdir()):
            if img_path.suffix.lower() not in extensions:
                continue
            # Try .png mask first, then same extension
            mask_path = self.mask_dir / (img_path.stem + '.png')
            if not mask_path.exists():
                mask_path = self.mask_dir / img_path.name
            if mask_path.exists():
                self.samples.append((img_path, mask_path))

        if len(self.samples) == 0:
            raise FileNotFoundError(
                f"No image-mask pairs found.\n"
                f"  image_dir: {image_dir}\n"
                f"  mask_dir:  {mask_dir}"
            )

        print(f"  Loaded {len(self.samples)} samples from {self.image_dir.name}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, mask_path = self.samples[idx]

        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        mask  = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise IOError(f"Cannot read image: {img_path}")
        if mask is None:
            raise IOError(f"Cannot read mask: {mask_path}")

        image, mask = self.augmentation(image, mask)
        return image, mask, str(img_path.stem)   # stem = filename without extension


# ─────────────────────────────────────────────
# Dataset builder
# ─────────────────────────────────────────────
def build_datasets(data_root: str = 'data',
                   image_size: int = IMAGE_SIZE,
                   seed: int = RANDOM_SEED):
    """
    Build train / val / test Dataset objects.

    Uses DUTS-TR for the full pool (split 70/15/15)
    and DUTS-TE as the held-out test set (if both exist).

    If only one split folder is found, performs a random 70/15/15 split.

    Returns:
        dict with keys 'train', 'val', 'test' → Dataset objects
    """
    data_root = Path(data_root)

    train_img_dir = data_root / 'DUTS-TR' / 'DUTS-TR-Image'
    train_msk_dir = data_root / 'DUTS-TR' / 'DUTS-TR-Mask'
    test_img_dir  = data_root / 'DUTS-TE' / 'DUTS-TE-Image'
    test_msk_dir  = data_root / 'DUTS-TE' / 'DUTS-TE-Mask'

    train_aug = PairedAugmentation(image_size=image_size, is_train=True)
    eval_aug  = PairedAugmentation(image_size=image_size, is_train=False)

    # ── Case 1: DUTS-TR + DUTS-TE both present ──────────
    if train_img_dir.exists() and test_img_dir.exists():
        print("\n[DataLoader] DUTS-TR + DUTS-TE detected.")

        full_train = SODDataset(train_img_dir, train_msk_dir, train_aug)
        test_ds    = SODDataset(test_img_dir,  test_msk_dir,  eval_aug)

        # Split DUTS-TR → train + val
        n     = len(full_train)
        idx   = list(range(n))
        random.seed(seed)
        random.shuffle(idx)
        n_val  = int(n * VAL_RATIO / (TRAIN_RATIO + VAL_RATIO))
        val_idx   = idx[:n_val]
        train_idx = idx[n_val:]

        train_ds = Subset(full_train, train_idx)
        val_ds_raw = SODDataset(train_img_dir, train_msk_dir, eval_aug)
        val_ds   = Subset(val_ds_raw, val_idx)

        print(f"  Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
        return {'train': train_ds, 'val': val_ds, 'test': test_ds}

    # ── Case 2: Only one folder → auto-split ────────────
    # Search for any image/mask folder pair
    candidates = []
    for folder in sorted(data_root.rglob('*')):
        if 'image' in folder.name.lower() or 'img' in folder.name.lower():
            candidates.append(folder)

    if not candidates:
        raise FileNotFoundError(
            f"No dataset folders found under '{data_root}'.\n"
            "Expected structure:\n"
            "  data/DUTS-TR/DUTS-TR-Image/\n"
            "  data/DUTS-TR/DUTS-TR-Mask/"
        )

    img_dir = candidates[0]
    # Guess mask dir: replace 'image'/'img' with 'mask'
    msk_dir = Path(str(img_dir).replace('Image', 'Mask')
                               .replace('image', 'mask')
                               .replace('Img',   'Mask')
                               .replace('img',   'mask'))

    if not msk_dir.exists():
        raise FileNotFoundError(f"Mask directory not found: {msk_dir}")

    print(f"\n[DataLoader] Single split detected → auto split {TRAIN_RATIO}/{VAL_RATIO}/{TEST_RATIO}")

    full_ds = SODDataset(img_dir, msk_dir, train_aug)
    n = len(full_ds)
    idx = list(range(n))
    random.seed(seed)
    random.shuffle(idx)

    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    train_idx = idx[:n_train]
    val_idx   = idx[n_train:n_train + n_val]
    test_idx  = idx[n_train + n_val:]

    full_eval = SODDataset(img_dir, msk_dir, eval_aug)

    train_ds = Subset(full_ds,  train_idx)
    val_ds   = Subset(full_eval, val_idx)
    test_ds  = Subset(full_eval, test_idx)

    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    return {'train': train_ds, 'val': val_ds, 'test': test_ds}


# ─────────────────────────────────────────────
# DataLoader builder
# ─────────────────────────────────────────────
def build_dataloaders(data_root: str = 'data',
                      image_size: int = IMAGE_SIZE,
                      batch_size: int = 8,
                      num_workers: int = 4,
                      seed: int = RANDOM_SEED):
    """
    Returns a dict of PyTorch DataLoaders: {'train', 'val', 'test'}.

    Args:
        data_root   : path to dataset root
        image_size  : resize target (square)
        batch_size  : images per batch
        num_workers : parallel loading workers (set 0 on Windows)
        seed        : reproducibility seed
    """
    datasets = build_datasets(data_root, image_size, seed)

    def _make_loader(ds, shuffle):
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=(shuffle),   # drop last incomplete batch during training
        )

    loaders = {
        'train': _make_loader(datasets['train'], shuffle=True),
        'val':   _make_loader(datasets['val'],   shuffle=False),
        'test':  _make_loader(datasets['test'],  shuffle=False),
    }

    print(f"\n[DataLoader] Batch size: {batch_size} | Workers: {num_workers}")
    for split, loader in loaders.items():
        print(f"  {split:5s}: {len(loader)} batches")

    return loaders


# ─────────────────────────────────────────────
# Utility: denormalise image for visualisation
# ─────────────────────────────────────────────
def denormalise(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert a normalised image tensor (3×H×W) back to a uint8 numpy array (H×W×3, RGB).
    """
    mean = np.array(MEAN, dtype=np.float32)
    std  = np.array(STD,  dtype=np.float32)
    img  = tensor.cpu().permute(1, 2, 0).numpy()
    img  = img * std + mean
    img  = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


# ─────────────────────────────────────────────
# Quick smoke-test
# ─────────────────────────────────────────────
if __name__ == '__main__':
    import matplotlib.pyplot as plt

    loaders = build_dataloaders(data_root='data', batch_size=4, num_workers=0)
    images, masks, names = next(iter(loaders['train']))

    print(f"\nBatch shapes  — images: {images.shape}  masks: {masks.shape}")
    print(f"Image range   — min: {images.min():.3f}  max: {images.max():.3f}")
    print(f"Mask range    — min: {masks.min():.3f}   max: {masks.max():.3f}")
    print(f"Sample names  — {names[:2]}")

    # Visualise first 4 samples
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for i in range(4):
        img_np  = denormalise(images[i])
        mask_np = (masks[i, 0].numpy() * 255).astype(np.uint8)
        axes[0, i].imshow(img_np);    axes[0, i].set_title(f'Image [{names[i]}]')
        axes[1, i].imshow(mask_np, cmap='gray'); axes[1, i].set_title('GT Mask')
        axes[0, i].axis('off'); axes[1, i].axis('off')
    plt.tight_layout()
    plt.savefig('data_loader_sanity_check.png', dpi=100)
    plt.show()
    print("\n[OK] Sanity check saved to data_loader_sanity_check.png")
