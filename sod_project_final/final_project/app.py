"""
app.py
======
Gradio demo app for Salient Object Detection inference.

Displays:
    • Input image (uploaded by user)
    • Predicted saliency mask (greyscale heat-map)
    • Overlay (mask contour on original)
    • Inference time

Run:
    pip install gradio
    python app.py

    # Use a specific checkpoint and model variant
    python app.py --checkpoint checkpoints/improved/best_model.pth \\
                  --model improved

    # Compare baseline vs improved side-by-side
    python app.py --compare \\
                  --baseline-ckpt checkpoints/baseline/best_model.pth \\
                  --improved-ckpt checkpoints/improved/best_model.pth
"""

import argparse
import time
import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from data_loader import IMAGE_SIZE, MEAN, STD, denormalise
from sod_model import build_baseline, build_improved
from train import load_checkpoint
from evaluate import make_overlay


# ─────────────────────────────────────────────
# Image preprocessing (mirrors data_loader, no augmentation)
# ─────────────────────────────────────────────
def preprocess(image_rgb: np.ndarray, size: int = IMAGE_SIZE) -> torch.Tensor:
    """
    Convert a (H, W, 3) uint8 RGB numpy array to a (1, 3, H, W) float tensor.
    Applies the same resize + normalise as the eval dataloader.
    """
    img = cv2.resize(image_rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    img = (img - np.array(MEAN)) / np.array(STD)
    tensor = torch.tensor(img).permute(2, 0, 1).unsqueeze(0).float()  # 1×3×H×W
    return tensor


def postprocess_mask(pred_tensor: torch.Tensor,
                     target_size: tuple) -> np.ndarray:
    """
    Convert (1, 1, H, W) sigmoid output → (H_orig, W_orig) uint8 heatmap.
    """
    mask = pred_tensor[0, 0].cpu().numpy()                    # H×W float
    mask = cv2.resize(mask, (target_size[1], target_size[0]),  # W, H
                      interpolation=cv2.INTER_LINEAR)
    mask_uint8 = (mask * 255).astype(np.uint8)
    return mask, mask_uint8


# ─────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────
def load_model(model_name: str, ckpt_path: str | None, device: str):
    model_fn = build_baseline if model_name == 'baseline' else build_improved
    model = model_fn().to(device)
    model.eval()

    if ckpt_path and Path(ckpt_path).exists():
        load_checkpoint(ckpt_path, model, device=device)
        print(f"[App] Loaded checkpoint: {ckpt_path}")
    else:
        print(f"[App] No checkpoint found at '{ckpt_path}' — running with random weights.")
        print("      Train the model first with:  python train.py")

    return model


# ─────────────────────────────────────────────
# Single-model inference function
# ─────────────────────────────────────────────
def build_predict_fn(model, device: str, threshold: float = 0.5):
    @torch.no_grad()
    def predict(image: np.ndarray):
        """
        Gradio expects numpy arrays (H, W, 3) uint8 RGB in, and the same out.
        Returns: (mask_heatmap, overlay, inference_time_str)
        """
        if image is None:
            return None, None, "No image uploaded."

        orig_h, orig_w = image.shape[:2]
        t0 = time.perf_counter()

        # Preprocess
        tensor = preprocess(image).to(device)

        # Inference
        pred = model(tensor)

        elapsed_ms = (time.perf_counter() - t0) * 1000

        # Postprocess
        mask_float, mask_uint8 = postprocess_mask(pred, (orig_h, orig_w))

        # Apply colour map for heatmap display
        heatmap = cv2.applyColorMap(mask_uint8, cv2.COLORMAP_HOT)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        # Overlay on original
        overlay = make_overlay(image, mask_float, threshold=threshold)

        info = (f"⏱ Inference: {elapsed_ms:.1f} ms\n"
                f"📐 Input size: {orig_w}×{orig_h}\n"
                f"🎯 Threshold: {threshold:.2f}")

        return heatmap, overlay, info

    return predict


# ─────────────────────────────────────────────
# Compare-mode inference function
# ─────────────────────────────────────────────
def build_compare_fn(baseline_model, improved_model, device: str,
                     threshold: float = 0.5):
    @torch.no_grad()
    def compare(image: np.ndarray):
        if image is None:
            return None, None, None, None, "No image uploaded."

        orig_h, orig_w = image.shape[:2]
        tensor = preprocess(image).to(device)

        t0 = time.perf_counter()
        pred_base = baseline_model(tensor)
        t_base = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        pred_impr = improved_model(tensor)
        t_impr = (time.perf_counter() - t0) * 1000

        def _proc(pred):
            mf, mu = postprocess_mask(pred, (orig_h, orig_w))
            hm = cv2.applyColorMap(mu, cv2.COLORMAP_HOT)
            hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
            ov = make_overlay(image, mf, threshold=threshold)
            return hm, ov

        hm_b, ov_b = _proc(pred_base)
        hm_i, ov_i = _proc(pred_impr)

        info = (f"Baseline  : {t_base:.1f} ms\n"
                f"Improved  : {t_impr:.1f} ms\n"
                f"Threshold : {threshold:.2f}")

        return hm_b, ov_b, hm_i, ov_i, info

    return compare


# ─────────────────────────────────────────────
# Gradio UI builders
# ─────────────────────────────────────────────
EXAMPLES = [
    # Add paths to sample images here if available
    # ['samples/dog.jpg'],
    # ['samples/bird.jpg'],
]

CSS = """
#title { text-align: center; margin-bottom: 0.5rem; }
#subtitle { text-align: center; color: #666; margin-bottom: 1rem; }
"""


def build_single_ui(predict_fn):
    with gr.Blocks(css=CSS, title="SOD Demo") as demo:
        gr.Markdown("# 🔍 Salient Object Detection", elem_id="title")
        gr.Markdown(
            "Upload any image — the model highlights the most visually "
            "dominant object.",
            elem_id="subtitle"
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_img = gr.Image(type='numpy', label='Input Image',
                                     height=300)
                threshold = gr.Slider(0.1, 0.9, value=0.5, step=0.05,
                                      label='Mask threshold')
                run_btn   = gr.Button("Detect Salient Object",
                                      variant='primary')

            with gr.Column(scale=2):
                with gr.Row():
                    out_mask    = gr.Image(label='Saliency Heat-Map', height=300)
                    out_overlay = gr.Image(label='Overlay',           height=300)
                out_info = gr.Textbox(label='Info', lines=3)

        if EXAMPLES:
            gr.Examples(examples=EXAMPLES, inputs=[input_img])

        def _run(img, thr):
            # Rebuild predict with updated threshold
            fn = build_predict_fn(predict_fn.__self__, predict_fn.__self__._device,
                                   threshold=thr)
            return fn(img)

        run_btn.click(
            fn=predict_fn,
            inputs=[input_img],
            outputs=[out_mask, out_overlay, out_info]
        )
        input_img.change(
            fn=predict_fn,
            inputs=[input_img],
            outputs=[out_mask, out_overlay, out_info]
        )

    return demo


def build_compare_ui(compare_fn):
    with gr.Blocks(css=CSS, title="SOD Compare") as demo:
        gr.Markdown("# 🔬 SOD Model Comparison: Baseline vs Improved",
                    elem_id="title")
        gr.Markdown(
            "See how adding BatchNorm + skip connections improves saliency detection.",
            elem_id="subtitle"
        )

        with gr.Row():
            input_img = gr.Image(type='numpy', label='Input Image', height=280)
            out_info  = gr.Textbox(label='Inference Times', lines=4)

        with gr.Row():
            gr.Markdown("### Baseline")
            gr.Markdown("### Improved")

        with gr.Row():
            hm_b  = gr.Image(label='Baseline — Heatmap',  height=250)
            hm_i  = gr.Image(label='Improved — Heatmap',  height=250)

        with gr.Row():
            ov_b  = gr.Image(label='Baseline — Overlay',  height=250)
            ov_i  = gr.Image(label='Improved — Overlay',  height=250)

        run_btn = gr.Button("Compare Models", variant='primary')

        run_btn.click(
            fn=compare_fn,
            inputs=[input_img],
            outputs=[hm_b, ov_b, hm_i, ov_i, out_info]
        )
        input_img.change(
            fn=compare_fn,
            inputs=[input_img],
            outputs=[hm_b, ov_b, hm_i, ov_i, out_info]
        )

    return demo


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description='SOD Gradio Demo')
    p.add_argument('--model',           default='improved',
                   choices=['baseline', 'improved'])
    p.add_argument('--checkpoint',      default=None,
                   help='Path to .pth checkpoint')
    p.add_argument('--compare',         action='store_true')
    p.add_argument('--baseline-ckpt',
                   default='checkpoints/baseline/best_model.pth')
    p.add_argument('--improved-ckpt',
                   default='checkpoints/improved/best_model.pth')
    p.add_argument('--threshold',       type=float, default=0.5)
    p.add_argument('--port',            type=int, default=7860)
    p.add_argument('--share',           action='store_true',
                   help='Create a public Gradio link')
    return p.parse_args()


if __name__ == '__main__':
    args   = parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[App] Device: {device}")

    if args.compare:
        baseline = load_model('baseline', args.baseline_ckpt, device)
        improved = load_model('improved', args.improved_ckpt, device)
        compare_fn = build_compare_fn(baseline, improved, device, args.threshold)
        demo = build_compare_ui(compare_fn)
    else:
        ckpt  = args.checkpoint or f'checkpoints/{args.model}/best_model.pth'
        model = load_model(args.model, ckpt, device)
        predict_fn = build_predict_fn(model, device, args.threshold)
        demo = build_single_ui(predict_fn)

    demo.launch(server_port=args.port, share=args.share)
