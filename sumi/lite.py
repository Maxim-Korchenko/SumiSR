"""Sumi Lite: tied single-channel 7x7 convolution, three 1x1 layers, x4 shuffle."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIMS = [49, 96, 64, 64, 16]


def features(image):
    patches = np.lib.stride_tricks.sliding_window_view(image, (7, 7))
    pixels = patches.reshape(-1, 49).astype(np.float32)
    center = pixels[:, 24:25].copy()
    return (pixels - center) * (2.5 / 255), center


def forward(x, params, tape=None):
    for i, (w, bias) in enumerate(params):
        if tape is not None:
            tape.append(x)
        x = x @ w + bias
        if i < len(params)-1:
            x = np.maximum(x, x * .08)
    return x


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return [(z[f'w{i}'].copy(), z[f'b{i}'].copy()) for i in range(len(DIMS)-1)]


def tile(patch, params):
    """Patch HWC with 3 pixels of context on each edge. Output RGB uint8."""
    h, w = patch.shape[:2]
    h, w = h-6, w-6
    result = np.empty((h*4, w*4, 3), np.uint8)
    for k in range(3):
        x, center = features(patch[:, :, k])
        pred = center + (255/2.5)*forward(x, params)
        # Limit extrapolation in flat regions without clipping legitimate ink.
        lo = center + np.min(x, axis=1, keepdims=True)*(255/2.5)
        hi = center + np.max(x, axis=1, keepdims=True)*(255/2.5)
        pred = np.clip(pred, lo-9, hi+9)
        result[:, :, k] = pred.reshape(h, w, 4, 4).transpose(0, 2, 1, 3).reshape(h*4, w*4).round().clip(0, 255)
    return result
