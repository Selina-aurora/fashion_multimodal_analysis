# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V91: training-only HSV/Lab descriptor + frozen CLIP, fixed color guard."""
import argparse, json, os, shutil, time, traceback, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import v88, v85, v74, v70_color as color, v69_color as source, v61_shadow as v61
H = Path(__file__).resolve().parent
O = H / 'output_v91'
NAME = 'PRD31_1126_V91_COLOR_HSV_LAB_FUSION_ABC_RESULTS.zip'
L = Path('/workspace/00_PRD_LATEST/by_name') / NAME
need = v61.need
fs = v61.fs
read = v61.read
write = v61.write
SCALE = 0.5

def descriptor(im):
    """Implement the descriptor operation in this experiment.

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

def predict(f, x, text, heads, labs, counts):
    """Obtain a prediction using the supplied inputs and configured model or rules.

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
    base = color.LABELS[order[0]]
    sr = sc[[color.LABELS.index(l) for l in labs]]
    out = {'zero': base}
    for n, h in heads.items():
        z = x @ h[:-1] + h[-1]
        out[n + '_direct'] = labs[int(z.argmax())]
        out[n + '_fusion'] = labs[int((0.5 * v61.zscore(sr) + 0.5 * v61.zscore(z)).argmax())]
    c = out['balanced_fusion']
    return str(c if c != base and c in [color.LABELS[i] for i in order[:3]] and (counts[c] >= color.MIN_SUPPORT) and (out['balanced_direct'] == c) and (out['ordinary_fusion'] == c) else base)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    v88.selftest()
    need(all((fs(H / k) == v for k, v in read(H / 'V91_LOCK.json').items())), 'V91_LOCK_DRIFT')
    a = descriptor(Image.new('RGB', (1, 1), (10, 25, 70)))
    b = descriptor(Image.new('RGB', (64, 64), (20, 60, 180)))
    need(a.shape == (67,) and (not np.allclose(a, b)), 'DESCRIPTOR_TEST')
    rng = np.random.default_rng(91)
    x = rng.normal(size=(12, 5))
    y = np.repeat(np.arange(3), 4)
    labs = color.LABELS[:3]
    cnt = dict(zip(labs, [4] * 3))
    text = rng.normal(size=(len(color.LABELS), 5))
    heads = {n: color.ridge(x, y, n == 'balanced', 3) for n in ('ordinary', 'balanced')}
    for f in x:
        need(predict(f, f, text, heads, labs, cnt) == color.predict(f, text, heads, labs, cnt)['guard'], 'GUARD_PARITY')
    print('V91_SELFTEST_PASS CPU descriptor, guard parity and upstream locks', flush=True)

def metric(rows):
    """Implement the metric operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    known = [r for r in rows if r['gt'] is not None]
    out = {}
    for k in 'ABC':
        correct = sum((r[k] == r['gt'] for r in known))
        out[k] = {'correct': correct, 'n': len(known), 'accuracy': correct / len(known), 'fixed': sum((r['A'] != r['gt'] and r[k] == r['gt'] for r in known)), 'regressed': sum((r['A'] == r['gt'] and r[k] != r['gt'] for r in known)), 'per_class': {g: {'n': sum((r['gt'] == g for r in known)), 'correct': sum((r['gt'] == r[k] == g for r in known))} for g in sorted({r['gt'] for r in known})}}
    return out

def live(a, tr, va, model):
    """Execute the experiment’s live inference path; do not interpret it as formal acceptance.

    Args:
        a: Parsed configuration or first operand, as used below.
        tr: Input to the operation; see its use in the implementation.
        va: Input to the operation; see its use in the implementation.
        model: Model object or model identifier used by the current operation."""
    p, refs, old, prior, e, labs, head, texts, b, c, co, pa, expect = v74.load()
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch, transformers
    from transformers import CLIPModel, CLIPProcessor
    need(torch.cuda.is_available() and torch.__version__ == e['torch'] and (transformers.__version__ == e['transformers']), 'ENV_DRIFT')
    need(torch.cuda.mem_get_info()[0] >= 3 * 1024 ** 3, 'GPU_FREE_LT_3GIB')
    proc = CLIPProcessor.from_pretrained(str(model), local_files_only=True)
    net = CLIPModel.from_pretrained(str(model), local_files_only=True).eval().to('cuda', dtype=torch.float16)
    net.requires_grad_(False)

    def enc(images):
        """Implement the enc operation in this experiment.

        Args:
            images: Input to the operation; see its use in the implementation.

        Returns:
            `f`. See the branches below for exact values."""
        with torch.inference_mode():
            v = proc(images=images, return_tensors='pt')['pixel_values'].to('cuda', dtype=torch.float16)
            f = torch.nn.functional.normalize(net.visual_projection(net.vision_model(pixel_values=v, return_dict=True).pooler_output).float(), dim=-1).cpu().numpy()
        need(f.shape == (len(images), 512) and np.isfinite(f).all(), 'FEATURE_INVALID')
        return f
    rows = tr + va
    features = {}
    arcs = {}
    try:
        for j in range(0, len(rows), 16):
            batch = rows[j:j + 16]
            ims = [source.getim(r, arcs)[1] for r in batch]
            f = enc(ims)
            features.update(((r['review_id'], (v, descriptor(im))) for r, v, im in zip(batch, f, ims)))
    finally:
        for z in arcs.values():
            z.close()
    labs = list(co['labels'])
    counts = dict(zip(labs, co['counts']))
    x = np.stack([features[r['review_id']][0] for r in tr])
    z = np.stack([fused(*features[r['review_id']]) for r in tr])
    y = np.array([labs.index(r['color_label']) for r in tr])
    need(np.array_equal(np.bincount(y, minlength=len(labs)), co['counts']), 'TRAIN_COUNT_DRIFT')
    A = {n: co[n] for n in ('ordinary', 'balanced')}
    B = {n: color.ridge(x, y, n == 'balanced', len(labs)) for n in A}
    C = {n: color.ridge(z, y, n == 'balanced', len(labs)) for n in A}
    np.savez_compressed(O / 'V91_CANDIDATE_HEADS.npz', **C, labels=co['labels'], counts=co['counts'], descriptor_scale=SCALE, reg=color.REG, min_support=color.MIN_SUPPORT)
    np.savez_compressed(O / 'V91_REFIT_CONTROL_HEADS.npz', **B, labels=co['labels'], counts=co['counts'])

    def preds(f, g):
        """Implement the preds operation in this experiment.

        Args:
            f: Feature or field input, as used below.
            g: Input to the operation; see its use in the implementation.

        Returns:
            mapping. See the branches below for exact values."""
        return {'A': predict(f, f, texts['primary_color'], A, labs, counts), 'B': predict(f, f, texts['primary_color'], B, labs, counts), 'C': predict(f, fused(f, g), texts['primary_color'], C, labs, counts)}
    internal = []
    hist = {r['id']: r['pred']['guard'] for r in read(H / 'V70_INTERNAL_FROZEN.json')}
    for r in va:
        o = preds(*features[r['review_id']])
        need(o['A'] == hist[r['review_id']], 'INTERNAL_BASELINE_DRIFT:' + r['review_id'])
        internal.append({'id': r['review_id'], 'gt': r['color_label'], **o})
    write(O / 'V91_INTERNAL.json', internal)
    dev = []
    for j, q in enumerate(p):
        i = q['id']
        roi = v61.crop(q, old[i])
        f = enc([roi])[0]
        t = time.perf_counter()
        g = descriptor(roi)
        ms = (time.perf_counter() - t) * 1000
        o = preds(f, g)
        need(o['A'] == expect[i]['primary_color'], 'DEV_BASELINE_DRIFT:' + i)
        r = refs[i]
        gt = v61.normalize('primary_color', r['gt_primary_color']) if r['target'] == 'determinate' else None
        dev.append({'id': i, 'gt': gt, **o, 'descriptor_ms': ms, 'source_sha256': q['image_sha256'], 'roi_rgb_sha256': old[i]['roi_rgb_sha256']})
        write(O / 'V91_DEV.json', dev)
        print('V91 DEV', j + 1, '/139', flush=True)
    im = metric(internal)
    dm = metric(dev)
    need(im['A']['correct'] == 32 and dm['A']['correct'] == 66 and (dm['A']['n'] == 90), 'BASELINE_SCORE')
    report = {'status': 'DEVELOPMENT_DIAGNOSTIC_NOT_ACCEPTANCE', 'train_count': 106, 'internal_val_count': 42, 'dev_roi_count': 139, 'encoder_images': 287, 'descriptor_dim': 67, 'descriptor_scale': SCALE, 'internal_val': im, 'dev': dm, 'mean_descriptor_ms': float(np.mean([r['descriptor_ms'] for r in dev])), 'exploratory_gate': dm['C']['correct'] > max(dm['A']['correct'], dm['B']['correct']) and dm['C']['regressed'] == 0 and (im['C']['correct'] >= max(im['A']['correct'], im['B']['correct'])), 'holdout_image_reads': 0, 'publish_allowed': False, 'limitations': ['A frozen V70, B same training data refit CLIP-only, C same data CLIP+HSV/Lab with fixed 0.5 descriptor scale.', '106 train examples, AI-assisted confirmed labels. Fixed guard can suppress descriptor gains. Descriptor includes background and illumination.', 'Descriptor CPU timing only, no full chain timing. No independent validation.']}
    write(O / 'V91_SUMMARY.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H / NAME
    need(not dest.exists() and (not L.exists()), 'PRESERVE_PRIOR_ZIP')
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.iterdir()):
            if f.is_file():
                z.write(f, f.name)
        for n in ('v91.py', 'V91_LOCK.json', 'README_V91_CN.md'):
            z.write(H / n, n)
    with zipfile.ZipFile(dest) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    L.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dest, L)
    print('UPLOAD:', L, flush=True)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', required=True, choices=['selftest', 'preflight', 'train'])
    ap.add_argument('--source-root')
    ap.add_argument('--clip-model')
    ap.add_argument('--confirm-data-authorization', action='store_true')
    ap.add_argument('--allow-live-gpu', action='store_true')
    a = ap.parse_args()
    selftest()
    if a.phase != 'selftest':
        need(a.confirm_data_authorization, 'AUTHORIZATION_REQUIRED')
        tr, va, m = v88.plan(a)
        if a.phase == 'train':
            need(a.allow_live_gpu, 'GPU_CONFIRMATION_REQUIRED')
            need(not O.exists() and (not (H / NAME).exists()) and (not L.exists()), 'PRESERVE_PRIOR_OUTPUT')
            O.mkdir()
            try:
                live(a, tr, va, m)
            except Exception as ex:
                write(O / 'V91_BLOCKER.json', {'error': str(ex), 'traceback': traceback.format_exc()})
                pack()
                raise
            pack()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L13: Bounded CPU cost; fixed descriptor, no learned statistics from eval sets.
# Original L29: The semantic zero-shot ranking is still computed from original CLIP only.
