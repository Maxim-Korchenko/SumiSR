"""Edge-aware cleanup for illustrations. All distances are in output pixels."""
try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np


def _ramp(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def _luma(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _dering(rgb, nx, ny, sample):
    # A faint halo is a local extremum with a much stronger step on one
    # side. Pull it toward the flatter side, sparing symmetric ink strokes.
    a = sample(rgb, nx, ny, -2.35) - rgb
    b = sample(rgb, nx, ny, 2.35) - rgb
    u, v = _luma(a), _luma(b)
    small = np.minimum(np.abs(u), np.abs(v))
    big = np.maximum(np.abs(u), np.abs(v))
    weight = _ramp(big - 2 * small, 10, 40) * (1 - _ramp(small, 14, 30))
    delta = np.where((np.abs(u) < np.abs(v))[..., None], a, b)
    weight *= (u * v > 0) * (1 - _ramp(np.max(np.abs(delta), axis=2), 24, 48))
    return delta * weight[..., None]


def _geometry(y, unit):
    # Average the structure tensor, not the gradients. Opposite sides of
    # a thin dark line have opposite signs but the same normal direction.
    y = cv2.GaussianBlur(y, (0, 0), 0.53 * unit)
    gx = cv2.Scharr(y, cv2.CV_32F, 1, 0, scale=unit / 32)
    gy = cv2.Scharr(y, cv2.CV_32F, 0, 1, scale=unit / 32)
    def avg(a):
        return cv2.GaussianBlur(a, (0, 0), 1.05 * unit)
    xx, xy, yy = avg(gx * gx), avg(gx * gy), avg(gy * gy)
    angle = 0.5 * np.arctan2(2 * xy, xx - yy)
    energy = xx + yy
    coherence = cv2.magnitude(xx - yy, 2 * xy) / (energy + 0.5)
    # Reduce the effect at corners, textured patches and weak noise.
    confidence = _ramp(energy, 1.0, 15.0) * _ramp(coherence, 0.08, 0.85)
    return np.cos(angle) * unit, np.sin(angle) * unit, confidence


def _patch(src, unit, clean, sharp):
    if clean:
        # A small colour distance keeps the two sides of an edge separate.
        radius = round(1.7 * unit)
        soft = cv2.bilateralFilter(src, 2 * radius + 1, 12 + 25 * clean, 1.2 * unit)
        rgb = cv2.addWeighted(src, 1 - clean, soft, clean, 0, dtype=cv2.CV_32F)
    else:
        rgb = src.astype(np.float32)

    y = _luma(rgb)
    nx, ny, confidence = _geometry(y, unit)
    rows, cols = np.indices(y.shape, dtype=np.float32)

    def sample(image, dx, dy, distance):
        return cv2.remap(image, cols + dx * distance, rows + dy * distance,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    if clean:
        # Smooth along the stroke. Reject samples across a colour change.
        correction = np.zeros_like(rgb)
        for d in (-1.35, 1.35):
            delta = sample(rgb, -ny, nx, d) - rgb
            match = 1 - _ramp(np.max(np.abs(delta), axis=2), 9, 40)
            correction += delta * match[..., None]
        rgb += correction * (0.32 * clean * confidence)[..., None]
        rgb += _dering(rgb, nx, ny, sample) * (clean * confidence)[..., None]
        y = _luma(rgb)

    if sharp:
        # Steepen a transition only along its normal. Limit each channel
        # to colours already present nearby to avoid bright outlines.
        left = sample(rgb, nx, ny, -1.55)
        right = sample(rgb, nx, ny, 1.55)
        low = np.minimum(rgb, np.minimum(left, right))
        high = np.maximum(rgb, np.maximum(left, right))
        edge = np.clip(rgb + 1.65 * (rgb - 0.5 * (left + right)), low, high)

        # A stroke has lighter paper on BOTH sides. Deepen its centre
        # slightly and pull its blurred shoulders back towards the paper.
        yl, yr = _luma(left), _luma(right)
        outer = np.minimum(sample(y, nx, ny, -2.85), sample(y, nx, ny, 2.85))
        contrast = np.maximum(yl, yr) - np.minimum(np.minimum(yl, yr), y)
        ridge = _ramp(outer - y, 4, 16) * _ramp((outer - y) / (contrast + 4), 0.1, 0.6)
        depth = np.minimum(yl, yr) - y
        centre = np.clip(0.52 * depth, 0, 24)
        flank = _ramp(-depth / (contrast + 4), 0.02, 0.4)
        paper = np.where((yl > yr)[..., None], left, right)
        stroke = rgb - centre[..., None] + (paper - rgb) * (0.68 * flank)[..., None]
        edge += (stroke - edge) * ridge[..., None]
        rgb += (edge - rgb) * (sharp * confidence)[..., None]
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def finish(rgb, scale, clean, sharp):
    """Return a new RGB image for nonzero settings. Never change the model output."""
    if not (clean or sharp):
        return rgb
    if cv2 is None:
        raise ValueError('Отключите «Чистые линии» или установите OpenCV через setup.cmd lite.')
    unit = min(4.0, max(1.0, scale)) ** 0.85
    # Include the support of all filters and discard overlapping margins.
    # Float buffers remain bounded even for a 64 MP output.
    tile, pad = 640, int(np.ceil(16 * unit)) + 4
    out = np.empty_like(rgb)
    h, w = rgb.shape[:2]
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, x0 = max(0, y - pad), max(0, x - pad)
            y1, x1 = min(h, y + tile), min(w, x + tile)
            block = rgb[y0:y1 + pad, x0:x1 + pad]
            result = _patch(block, unit, clean / 100, sharp / 100)
            out[y:y1, x:x1] = result[y-y0:y1-y0, x-x0:x1-x0]
    return out
