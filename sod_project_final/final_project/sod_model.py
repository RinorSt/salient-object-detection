"""
sod_model.py
============
Salient Object Detection CNN — encoder-decoder architecture built from scratch.

Architecture (U-Net style with skip connections):
─────────────────────────────────────────────────
Input   :  3 × 224 × 224  (RGB)

ENCODER
  Block 1: Conv(3→32)   + BN + ReLU + Conv(32→32)   + BN + ReLU → MaxPool  → 112×112
  Block 2: Conv(32→64)  + BN + ReLU + Conv(64→64)   + BN + ReLU → MaxPool  → 56×56
  Block 3: Conv(64→128) + BN + ReLU + Conv(128→128) + BN + ReLU → MaxPool  → 28×28
  Block 4: Conv(128→256)+ BN + ReLU + Conv(256→256) + BN + ReLU → MaxPool  → 14×14

BOTTLENECK
  Conv(256→512) + BN + ReLU + Dropout(0.5) + Conv(512→512) + BN + ReLU     → 14×14

DECODER  (ConvTranspose2D doubles spatial dims; skip connection from encoder)
  Block 4: Up(512→256) → cat(skip4=256) → Conv(512→256) + BN + ReLU       → 28×28
  Block 3: Up(256→128) → cat(skip3=128) → Conv(256→128) + BN + ReLU       → 56×56
  Block 2: Up(128→64)  → cat(skip2=64)  → Conv(128→64)  + BN + ReLU       → 112×112
  Block 1: Up(64→32)   → cat(skip1=32)  → Conv(64→32)   + BN + ReLU       → 224×224

Output  :  Conv(32→1) + Sigmoid                                             → 1×224×224
           (saliency probability map, each pixel in [0,1])

Baseline variant  : no BatchNorm, no Dropout, no skip connections
Improved variant  : full U-Net (default)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────
class ConvBNReLU(nn.Module):
    """Conv2d → BatchNorm2d → ReLU (in-place)."""

    def __init__(self, in_ch: int, out_ch: int,
                 kernel_size: int = 3, padding: int = 1,
                 use_bn: bool = True):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, kernel_size,
                            padding=padding, bias=not use_bn)]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class EncoderBlock(nn.Module):
    """Two ConvBNReLU layers + MaxPool. Returns feature map and pool output."""

    def __init__(self, in_ch: int, out_ch: int, use_bn: bool = True):
        super().__init__()
        self.conv1 = ConvBNReLU(in_ch,  out_ch, use_bn=use_bn)
        self.conv2 = ConvBNReLU(out_ch, out_ch, use_bn=use_bn)
        self.pool  = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        feat = self.conv2(self.conv1(x))   # skip-connection output
        pool = self.pool(feat)
        return feat, pool


class DecoderBlock(nn.Module):
    """
    ConvTranspose2d (upsample ×2) → concatenate skip → two Conv layers.
    in_ch     : channels coming from the previous decoder level
    skip_ch   : channels from the matching encoder skip connection
    out_ch    : output channels
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int,
                 use_bn: bool = True):
        super().__init__()
        self.up    = nn.ConvTranspose2d(in_ch, in_ch // 2,
                                        kernel_size=2, stride=2)
        concat_ch  = in_ch // 2 + skip_ch
        self.conv1 = ConvBNReLU(concat_ch, out_ch, use_bn=use_bn)
        self.conv2 = ConvBNReLU(out_ch,    out_ch, use_bn=use_bn)

    def forward(self, x, skip):
        x = self.up(x)

        # Handle size mismatch from odd-dimension inputs
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear',
                              align_corners=False)

        x = torch.cat([skip, x], dim=1)
        return self.conv2(self.conv1(x))


# ─────────────────────────────────────────────
# Full SOD model
# ─────────────────────────────────────────────
class SODNet(nn.Module):
    """
    Salient Object Detection Network.

    Args:
        use_skip_connections (bool): U-Net style skip connections (default True)
        use_bn               (bool): BatchNormalization in conv blocks (default True)
        dropout_p            (float): Dropout probability in bottleneck (0 = disabled)
        base_channels        (int): Width multiplier — default 32
    """

    def __init__(self,
                 use_skip_connections: bool = True,
                 use_bn: bool = True,
                 dropout_p: float = 0.5,
                 base_channels: int = 32):
        super().__init__()

        self.use_skip = use_skip_connections
        C = base_channels   # 32, 64, 128, 256, 512

        # ── Encoder ─────────────────────────────────
        self.enc1 = EncoderBlock(3,       C,    use_bn=use_bn)   # → C
        self.enc2 = EncoderBlock(C,       C*2,  use_bn=use_bn)   # → 2C
        self.enc3 = EncoderBlock(C*2,     C*4,  use_bn=use_bn)   # → 4C
        self.enc4 = EncoderBlock(C*4,     C*8,  use_bn=use_bn)   # → 8C

        # ── Bottleneck ───────────────────────────────
        self.bottleneck = nn.Sequential(
            ConvBNReLU(C*8,  C*16, use_bn=use_bn),
            nn.Dropout2d(p=dropout_p) if dropout_p > 0 else nn.Identity(),
            ConvBNReLU(C*16, C*16, use_bn=use_bn),
        )

        # ── Decoder (with or without skips) ─────────
        if use_skip_connections:
            self.dec4 = DecoderBlock(C*16, C*8,  C*8,  use_bn=use_bn)
            self.dec3 = DecoderBlock(C*8,  C*4,  C*4,  use_bn=use_bn)
            self.dec2 = DecoderBlock(C*4,  C*2,  C*2,  use_bn=use_bn)
            self.dec1 = DecoderBlock(C*2,  C,    C,    use_bn=use_bn)
        else:
            # No skip connections: plain upsampling
            self.dec4 = self._up_block(C*16, C*8,  use_bn=use_bn)
            self.dec3 = self._up_block(C*8,  C*4,  use_bn=use_bn)
            self.dec2 = self._up_block(C*4,  C*2,  use_bn=use_bn)
            self.dec1 = self._up_block(C*2,  C,    use_bn=use_bn)

        # ── Output head ──────────────────────────────
        self.output_conv = nn.Conv2d(C, 1, kernel_size=1)
        self.sigmoid      = nn.Sigmoid()

        # Weight initialisation
        self._init_weights()

    @staticmethod
    def _up_block(in_ch: int, out_ch: int, use_bn: bool = True):
        """Simple upsample block (no skip) used in baseline variant."""
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),
            ConvBNReLU(out_ch, out_ch, use_bn=use_bn),
            ConvBNReLU(out_ch, out_ch, use_bn=use_bn),
        )

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, 3, H, W) normalised RGB image

        Returns:
            saliency_map : (B, 1, H, W) probability in [0, 1]
        """
        # ── Encode ──────────────────────────────────
        s1, x = self.enc1(x)   # s1: (B, C,   H/2,  W/2)
        s2, x = self.enc2(x)   # s2: (B, 2C,  H/4,  W/4)
        s3, x = self.enc3(x)   # s3: (B, 4C,  H/8,  W/8)
        s4, x = self.enc4(x)   # s4: (B, 8C,  H/16, W/16)

        # ── Bottleneck ───────────────────────────────
        x = self.bottleneck(x) # (B, 16C, H/16, W/16)

        # ── Decode ──────────────────────────────────
        if self.use_skip:
            x = self.dec4(x, s4)   # (B, 8C,  H/8,  W/8)
            x = self.dec3(x, s3)   # (B, 4C,  H/4,  W/4)
            x = self.dec2(x, s2)   # (B, 2C,  H/2,  W/2)
            x = self.dec1(x, s1)   # (B, C,   H,    W)
        else:
            x = self.dec4(x)
            x = self.dec3(x)
            x = self.dec2(x)
            x = self.dec1(x)

        # ── Output ──────────────────────────────────
        x = self.output_conv(x)   # (B, 1, H, W)
        return self.sigmoid(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────
# Named model variants
# ─────────────────────────────────────────────
def build_baseline() -> SODNet:
    """
    Baseline: no BatchNorm, no skip connections, no dropout.
    Matches the minimum spec in the project brief.
    """
    return SODNet(use_skip_connections=False, use_bn=False, dropout_p=0.0)


def build_improved() -> SODNet:
    """
    Improved: BatchNorm + skip connections + dropout in bottleneck.
    This is the default and recommended model.
    """
    return SODNet(use_skip_connections=True, use_bn=True, dropout_p=0.5)


# ─────────────────────────────────────────────
# Loss function
# ─────────────────────────────────────────────
class SODLoss(nn.Module):
    """
    Combined loss: BCE + 0.5 × (1 − IoU)

    BCE captures per-pixel classification accuracy.
    IoU loss encourages the predicted region to overlap the ground truth.

    Args:
        bce_weight (float): weight on BCE term (default 1.0)
        iou_weight (float): weight on IoU term (default 0.5)
        smooth     (float): small constant to avoid division by zero
    """

    def __init__(self, bce_weight: float = 1.0,
                 iou_weight: float = 0.5,
                 smooth: float = 1e-6):
        super().__init__()
        self.bce_w  = bce_weight
        self.iou_w  = iou_weight
        self.smooth = smooth
        self.bce    = nn.BCELoss()

    def iou_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred   = pred.view(pred.size(0), -1)
        target = target.view(target.size(0), -1)

        intersection = (pred * target).sum(dim=1)
        union = pred.sum(dim=1) + target.sum(dim=1) - intersection
        iou   = (intersection + self.smooth) / (union + self.smooth)
        return (1.0 - iou).mean()

    def forward(self, pred: torch.Tensor,
                target: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """
        Args:
            pred   : (B, 1, H, W) in [0, 1]  — model output (after sigmoid)
            target : (B, 1, H, W) in [0, 1]  — ground truth mask

        Returns:
            total_loss : scalar tensor (for .backward())
            components : dict with 'bce', 'iou', 'total' values (floats)
        """
        bce_l = self.bce(pred, target)
        iou_l = self.iou_loss(pred, target)
        total = self.bce_w * bce_l + self.iou_w * iou_l

        return total, {
            'bce':   bce_l.item(),
            'iou':   iou_l.item(),
            'total': total.item(),
        }


# ─────────────────────────────────────────────
# Quick architecture test
# ─────────────────────────────────────────────
if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")

    for name, model_fn in [('Baseline', build_baseline),
                            ('Improved', build_improved)]:
        model = model_fn().to(device)
        params = model.count_parameters()
        x = torch.randn(2, 3, 224, 224).to(device)

        with torch.no_grad():
            out = model(x)

        criterion = SODLoss()
        mask = torch.rand(2, 1, 224, 224).to(device)
        loss, components = criterion(out, mask)

        print(f"── {name} ──────────────────")
        print(f"  Parameters : {params:,}")
        print(f"  Input      : {tuple(x.shape)}")
        print(f"  Output     : {tuple(out.shape)}")
        print(f"  Loss       : {components['total']:.4f}  "
              f"(BCE={components['bce']:.4f}, IoU={components['iou']:.4f})")
        print()
