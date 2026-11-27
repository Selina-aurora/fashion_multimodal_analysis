# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Frozen color and pattern classification, feature fusion and guard functions."""
import numpy as np
from PIL import Image
from common import need
COLOR = ['黑色', '白色', '灰色', '蓝色', '深蓝色', '浅蓝色', '红色', '粉色', '绿色', '黄色', '棕色', '米色', '紫色', '橙色', '多色']
FULL = ['纯色', '条纹', '格纹', '波点', '文字', '图案印花', '花卉', '几何', '动物图案', '破洞', '拼色']
LABELS = ['纯色', '条纹', '格纹', '波点', '文字', '花卉', '几何']
IDX = [FULL.index(x) for x in LABELS]
K = 7
WEIGHT = 0.5
MIN_SUPPORT = 4
SCALE = 0.5

def zscore(x):
    """Implement the zscore operation in this experiment.

    Args:
        x: Input to the operation; see its use in the implementation. Accesses: .mean, .std.

    Returns:
        computed result. See the branches below for exact values."""
    return (x - x.mean()) / max(float(x.std()), 1e-08)

def color_predict(f, text, heads, labs, counts):
    """Implement the color predict operation in this experiment.

    Args:
        f: Feature or field input, as used below.
        text: Input to the operation; see its use in the implementation. Accesses: .T.
        heads: Frozen classifier coefficients and accompanying metadata. Accesses: .items.
        labs: Input to the operation; see its use in the implementation.
        counts: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    sc = f @ text.T
    order = np.argsort(-sc, kind='stable')
    base = COLOR[order[0]]
    idx = [COLOR.index(l) for l in labs]
    sr = sc[idx]
    out = {'zero': base}
    for n, h in heads.items():
        z = f @ h[:-1] + h[-1]
        out[n + '_direct'] = labs[int(z.argmax())]
        out[n + '_fusion'] = labs[int((0.5 * zscore(sr) + 0.5 * zscore(z)).argmax())]
    c = out['balanced_fusion']
    out['guard'] = c if c != base and c in [COLOR[i] for i in order[:3]] and (counts[c] >= MIN_SUPPORT) and (out['balanced_direct'] == c) and (out['ordinary_fusion'] == c) else base
    return out

def preds(feat, head, text, oldlabs, oldhead):
    """Implement the preds operation in this experiment.

    Args:
        feat: Input to the operation; see its use in the implementation.
        head: Input to the operation; see its use in the implementation.
        text: Input to the operation; see its use in the implementation. Accesses: .T.
        oldlabs: Input to the operation; see its use in the implementation.
        oldhead: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""
    score = feat @ text.T
    zero = FULL[int(score.argmax())]
    zr = score[IDX]
    restricted = LABELS[int(zr.argmax())]
    old = zero
    if zero in oldlabs:
        oscore = score[[FULL.index(x) for x in oldlabs]]
        old = oldlabs[int(np.argmax(0.5 * zscore(oscore) + 0.5 * zscore(feat @ oldhead[:-1] + oldhead[-1])))]
    linear = feat @ head[:-1] + head[-1]
    new = LABELS[int(np.argmax(linear))]
    fused = LABELS[int(np.argmax((1 - WEIGHT) * zscore(zr) + WEIGHT * zscore(linear)))]
    shadow = fused if zero in LABELS else old
    return {'zero_full': zero, 'zero_7': restricted, 'v61': old, 'head_7': new, 'fused_7': fused, 'shadow': shadow}

def guard(b):
    """Apply the experiment’s guard rules before returning the candidate prediction.

    Args:
        b: Second operand or bounding-box input, as used below. Accesses: ['v61'], ['shadow'], ['zero_full'], ['head_7'].

    Returns:
        computed result. See the branches below for exact values."""
    old = b['v61']
    new = b['shadow']
    return new if old == '纯色' and new != '纯色' and (b['zero_full'] == new) and (b['head_7'] == new) else old

def color_descriptor(im):
    """Implement the color descriptor operation in this experiment.

    Args:
        im: Image input. Accesses: .convert.

    Returns:
        computed result. See the branches below for exact values."""
    im = im.convert('RGB').resize((64, 64), Image.Resampling.BILINEAR)
    rgb = np.asarray(im, dtype=np.float64) / 255.0
    hsv = np.asarray(im.convert('HSV'), dtype=np.float64) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = lin @ np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.072175], [0.0193339, 0.119192, 0.9503041]]).T / np.array([0.95047, 1.0, 1.08883])
    t = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    lab = np.stack(((116 * t[:, :, 1] - 16) / 100, (500 * (t[:, :, 0] - t[:, :, 1]) + 128) / 255, (200 * (t[:, :, 1] - t[:, :, 2]) + 128) / 255), axis=-1).clip(0, 1)
    h = hsv[:, :, 0].ravel()
    sat = hsv[:, :, 1].ravel()
    hue = np.histogram(h, bins=12, range=(0, 1), weights=sat)[0]
    hue = hue / max(float(hue.sum()), 1e-08)
    parts = [hue]
    for a in (hsv[:, :, 1], hsv[:, :, 2], lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]):
        hist = np.histogram(a, bins=8, range=(0, 1))[0] / a.size
        parts.extend([hist, np.quantile(a, [0.1, 0.5, 0.9])])
    z = np.concatenate(parts).astype(np.float32)
    need(z.shape == (67,) and np.isfinite(z).all(), 'COLOR_DESCRIPTOR')
    return z / max(float(np.linalg.norm(z)), 1e-08)

def fused(f, g):
    """Implement the fused operation in this experiment.

    Args:
        f: Feature or field input, as used below.
        g: Input to the operation; see its use in the implementation.

    Returns:
        result of np.concatenate([f, SCALE * g]).astype. See the branches below for exact values."""
    return np.concatenate([f, SCALE * g]).astype(np.float32)

def color_fused_predict(f, x, text, heads, labs, counts):
    """Implement the color fused predict operation in this experiment.

    Args:
        f: Feature or field input, as used below.
        x: Input to the operation; see its use in the implementation.
        text: Input to the operation; see its use in the implementation. Accesses: .T.
        heads: Frozen classifier coefficients and accompanying metadata. Accesses: .items.
        labs: Input to the operation; see its use in the implementation.
        counts: Input to the operation; see its use in the implementation.

    Returns:
        result of str. See the branches below for exact values."""
    sc = f @ text.T
    order = np.argsort(-sc, kind='stable')
    base = COLOR[order[0]]
    sr = sc[[COLOR.index(l) for l in labs]]
    out = {'zero': base}
    for n, h in heads.items():
        z = x @ h[:-1] + h[-1]
        out[n + '_direct'] = labs[int(z.argmax())]
        out[n + '_fusion'] = labs[int((0.5 * zscore(sr) + 0.5 * zscore(z)).argmax())]
    c = out['balanced_fusion']
    return str(c if c != base and c in [COLOR[i] for i in order[:3]] and (counts[c] >= MIN_SUPPORT) and (out['balanced_direct'] == c) and (out['ordinary_fusion'] == c) else base)

def texture_descriptor(im):
    """Implement the texture descriptor operation in this experiment.

    Args:
        im: Image input. Accesses: .convert.

    Returns:
        `d`. See the branches below for exact values."""
    g = np.asarray(im.convert('L').resize((96, 96), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    c = g[1:-1, 1:-1]
    nbr = [g[:-2, :-2], g[:-2, 1:-1], g[:-2, 2:], g[1:-1, 2:], g[2:, 2:], g[2:, 1:-1], g[2:, :-2], g[1:-1, :-2]]
    bits = np.stack([a >= c for a in nbr])
    changes = np.sum(bits != np.roll(bits, 1, axis=0), axis=0)
    codes = np.where(changes <= 2, bits.sum(0), 9)
    lbp = np.bincount(codes.ravel(), minlength=10).astype(float)
    lbp /= lbp.sum()
    gy, gx = np.gradient(g)
    mag = np.hypot(gx, gy)
    orient = np.mod(np.arctan2(gy, gx), np.pi)
    idx = np.minimum(7, (orient / np.pi * 8).astype(int))
    hist = np.bincount(idx.ravel(), weights=mag.ravel(), minlength=8)
    hist /= max(float(hist.sum()), 1e-08)
    contrast = np.quantile(np.abs(np.stack(nbr) - c), [0.25, 0.5, 0.75, 0.9])
    diff = np.array([np.mean(np.abs(g[:, k:] - g[:, :-k])) for k in (2, 8)] + [np.mean(np.abs(g[k:, :] - g[:-k, :])) for k in (2, 8)])
    d = np.concatenate([lbp, hist, contrast, diff]).astype(np.float32)
    need(d.shape == (26,) and np.isfinite(d).all(), 'TEXTURE_INVALID')
    return d

def augment(x, d):
    """Implement the augment operation in this experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        d: Input to the operation; see its use in the implementation.

    Returns:
        result of np.concatenate. See the branches below for exact values."""
    d = np.asarray(d, dtype=np.float32)
    return np.concatenate([x, 0.5 * d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-08)], axis=-1)

def pred_texture(x, d, h, text, labs, oldhead):
    """Implement the pred texture operation in this experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        d: Input to the operation; see its use in the implementation.
        h: Input to the operation; see its use in the implementation.
        text: Input to the operation; see its use in the implementation. Accesses: .T.
        labs: Input to the operation; see its use in the implementation.
        oldhead: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    out = preds(x, np.zeros((513, K), dtype=np.float32), text, labs, oldhead)
    score = x @ text.T
    linear = augment(x, d) @ h[:-1] + h[-1]
    out['head_7'] = LABELS[int(linear.argmax())]
    out['fused_7'] = LABELS[int(np.argmax((1 - WEIGHT) * zscore(score[IDX]) + WEIGHT * zscore(linear)))]
    out['shadow'] = out['fused_7'] if out['zero_full'] in LABELS else out['v61']
    return out

# Original comments (line numbers refer to the frozen source):
# Original L24: Bounded CPU cost; fixed descriptor, no learned statistics from eval sets.
# Original L38: The semantic zero-shot ranking is still computed from original CLIP only.
# Original L44: LBP (10), unsigned gradient orientation histogram (8), contrast quantiles (4), spatial difference (4).
