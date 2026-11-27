# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Pattern texture fusion vs frozen and refit CLIP-only controls, DEV only."""
import argparse, collections as collections, hashlib, io, json, math, os, shutil, traceback, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import v89, v86, v74, v65, v67, v61_shadow as v61
import time
H = Path(__file__).resolve().parent
O = H / 'output_v92'
NAME = 'PRD31_1126_V92_PATTERN_TEXTURE_FUSION_ABC_RESULTS.zip'
need = v61.need
fs = v61.fs
read = v61.read
write = v61.write
K = len(v65.LABELS)

def fold(g):
    """Implement the fold operation in this experiment.

    Args:
        g: Input to the operation; see its use in the implementation.

    Returns:
        computed result. See the branches below for exact values."""
    return int(hashlib.sha256(('v92:' + g).encode()).hexdigest(), 16) % 5

def fit(x, y, hard=None):
    """Implement the fit operation in this experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        y: Input to the operation; see its use in the implementation.
        hard: Input to the operation; see its use in the implementation.

    Returns:
        `h`. See the branches below for exact values."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    n = len(y)
    counts = np.bincount(y, minlength=K)
    need((counts > 0).all(), 'MISSING_CLASS')
    w = np.ones(n) if hard is None else np.where(hard, 2.0, 1.0)
    mass = np.bincount(y, weights=w, minlength=K)
    w = w * n / (K * mass[y])
    a = np.column_stack([x, np.ones(n)])
    p = np.eye(a.shape[1]) * v65.REG * n
    p[-1, -1] = 0
    h = np.linalg.solve(a.T @ (w[:, None] * a) + p, a.T @ (w[:, None] * np.eye(K)[y])).astype(np.float32)
    need(np.isfinite(h).all(), 'HEAD_NONFINITE')
    return h

def descriptor(im):
    """Implement the descriptor operation in this experiment.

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
    out = v65.preds(x, np.zeros((513, K), dtype=np.float32), text, labs, oldhead)
    score = x @ text.T
    linear = augment(x, d) @ h[:-1] + h[-1]
    out['head_7'] = v65.LABELS[int(linear.argmax())]
    out['fused_7'] = v65.LABELS[int(np.argmax((1 - v65.WEIGHT) * v61.zscore(score[v65.IDX]) + v65.WEIGHT * v61.zscore(linear)))]
    out['shadow'] = out['fused_7'] if out['zero_full'] in v65.LABELS else out['v61']
    return out

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    v89.selftest()
    need(all((fs(H / k) == v for k, v in read(H / 'V92_LOCK.json').items())), 'V92_LOCK_DRIFT')
    a = Image.new('RGB', (1, 1), (128, 128, 128))
    b = Image.fromarray(np.tile((np.arange(96) % 8 < 4).astype(np.uint8) * 255, (96, 1)))
    da, db = (descriptor(a), descriptor(b))
    need(not np.allclose(da, db), 'TEXTURE_DISTINCTION')
    rng = np.random.default_rng(92)
    y = np.repeat(np.arange(K), 40)
    x = rng.normal(size=(len(y), 512))
    d = rng.normal(size=(len(y), 26))
    u = augment(x, d)
    need(u.shape == (len(y), 538) and fit(u, y).shape == (539, K), 'FIT_SHAPE')
    p, refs, old, prior, e, labs, head, texts, b, c, co, pa, expect = v74.load()
    f = x[0] / np.linalg.norm(x[0])
    h = np.vstack([pa['balanced'][:-1], np.zeros((26, K)), pa['balanced'][-1]])
    need(pred_texture(f, da, h, texts['pattern'], labs, head) == v65.preds(f, pa['balanced'], texts['pattern'], labs, head), 'ZERO_TEXTURE_EQUIVALENCE')
    print('V92_SELFTEST_PASS', flush=True)

def preflight(a):
    """Check prerequisites, frozen inputs and runtime conditions before execution.

    Args:
        a: Parsed configuration or first operand, as used below.

    Returns:
        2-element tuple. See the branches below for exact values."""
    rows, _ = v65.plan()
    p, *_ = v74.load()
    need(not {r['image_sha256'] for r in rows} & {q['image_sha256'] for q in p}, 'DEV_OVERLAP')
    for r in rows:
        need(Path(r['source']['archive']).is_file(), 'ARCHIVE_MISSING:' + r['source']['archive'])
    model = v86.preflight(a)
    print('V92_PREFLIGHT_PASS train=4919 val=877 dev=139', flush=True)
    return (rows, model)

def train(a, rows, model):
    """Run the declared training procedure and record its results.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .allow_live_gpu, .confirm_data_authorization.
        rows: Input to the operation; see its use in the implementation.
        model: Model object or model identifier used by the current operation."""
    need(a.allow_live_gpu and a.confirm_data_authorization, 'CONFIRMATIONS_REQUIRED')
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

    def encode(ims):
        """Encode the supplied input using this module’s representation or model.

        Args:
            ims: Input to the operation; see its use in the implementation.

        Returns:
            `f`. See the branches below for exact values."""
        with torch.inference_mode():
            t = proc(images=ims, return_tensors='pt')['pixel_values'].to('cuda', dtype=torch.float16)
            f = torch.nn.functional.normalize(net.visual_projection(net.vision_model(pixel_values=t, return_dict=True).pooler_output).float(), dim=-1).cpu().numpy()
        need(f.shape == (len(ims), 512) and np.isfinite(f).all(), 'FEATURE_INVALID')
        return f
    by = collections.defaultdict(list)
    for r in rows:
        by[str(r['image_id'])].append(r)
    arcs = {}
    ims = []
    ids = []
    feat = {}
    desc = {}
    dt = []

    def flush():
        """Implement the flush operation in this experiment."""
        if ims:
            feat.update(zip(ids, encode(ims)))
            ims.clear()
            ids.clear()
    try:
        for i, rr in enumerate(by.values(), 1):
            r = rr[0]
            s = r['source']
            ap = s['archive']
            if ap not in arcs:
                arcs[ap] = zipfile.ZipFile(ap)
            raw = arcs[ap].read(s['member'])
            need(hashlib.sha256(raw).hexdigest() == r['image_sha256'], 'IMAGE_DRIFT')
            with Image.open(io.BytesIO(raw)) as im:
                im = im.convert('RGB')
                need(im.size == tuple(r['size']), 'SIZE_DRIFT')
                for q in rr:
                    need(q['image_sha256'] == r['image_sha256'] and q['source'] == s, 'GROUP_DRIFT')
                    x1, y1, x2, y2 = q['bbox']
                    box = (max(0, math.floor(x1)), max(0, math.floor(y1)), min(im.width, math.ceil(x2)), min(im.height, math.ceil(y2)))
                    need(box[2] > box[0] and box[3] > box[1], 'ROI_EMPTY')
                    roi = im.crop(box)
                    key = str(q['annotation_id'])
                    t = time.perf_counter()
                    desc[key] = descriptor(roi)
                    dt.append((time.perf_counter() - t) * 1000)
                    ims.append(roi)
                    ids.append(key)
                    if len(ims) == 16:
                        flush()
            if i % 250 == 0:
                print('V92 encode', i, '/', len(by), 'ROI', len(feat), flush=True)
        flush()
    finally:
        for z in arcs.values():
            z.close()
    need(len(feat) == 5796, 'FEATURE_COUNT')
    tr = [r for r in rows if r['split'] == 'train']
    va = [r for r in rows if r['split'] == 'internal_val']
    x = np.stack([feat[str(r['annotation_id'])] for r in tr])
    y = np.array([v65.LABELS.index(r['label']) for r in tr])
    d = np.stack([desc[str(r['annotation_id'])] for r in tr])
    A = pa['balanced']
    B = fit(x, y)
    C = fit(augment(x, d), y)
    np.savez_compressed(O / 'V92_HEADS.npz', A=A, B=B, C=C, labels=np.asarray(v65.LABELS), descriptor_scale=0.5)

    def record(i, gt, x, d):
        """Implement the record operation in this experiment.

        Args:
            i: Input to the operation; see its use in the implementation.
            gt: Input to the operation; see its use in the implementation.
            x: Input to the operation; see its use in the implementation.
            d: Input to the operation; see its use in the implementation.

        Returns:
            mapping. See the branches below for exact values."""
        u = v65.preds(x, A, texts['pattern'], labs, head)
        v = v65.preds(x, B, texts['pattern'], labs, head)
        w = pred_texture(x, d, C, texts['pattern'], labs, head)
        return {'id': i, 'gt': gt, **{k: str(v67.guard(r)) for k, r in zip('ABC', [u, v, w])}, **{k + '_head': r['head_7'] for k, r in zip('ABC', [u, v, w])}}
    val = [record(str(r['annotation_id']), r['label'], feat[str(r['annotation_id'])], desc[str(r['annotation_id'])]) for r in va]
    write(O / 'V92_INTERNAL.json', val)
    dev = []
    dev_dt = []
    for q in p:
        i = q['id']
        roi = v61.crop(q, old[i])
        need(v61.sha(roi.tobytes()) == old[i]['roi_rgb_sha256'], 'ROI_DRIFT')
        gt = v61.normalize('pattern', refs[i]['gt_pattern']) if refs[i]['target'] == 'determinate' else None
        t = time.perf_counter()
        di = descriptor(roi)
        dev_dt.append((time.perf_counter() - t) * 1000)
        rec = record(i, gt, encode([roi])[0], di)
        rec.update(source_sha256=q['image_sha256'], roi_rgb_sha256=old[i]['roi_rgb_sha256'], historical_A=expect[i]['pattern'])
        dev.append(rec)
    write(O / 'V92_DEV.json', dev)

    def summary(rr, head=False):
        """Aggregate the experiment evidence without changing the underlying records.

        Args:
            rr: Evaluation or output records.
            head: Input to the operation; see its use in the implementation.

        Returns:
            `out`. See the branches below for exact values."""
        rr = [r for r in rr if r['gt'] is not None]
        suffix = '_head' if head else ''
        a = 'A' + suffix
        out = {'n': len(rr)}
        for k in 'ABC':
            b = k + suffix
            out[k] = v65.metrics([r['gt'] for r in rr], [r[b] for r in rr])
            out[k].update(fixed=sum((r[a] != r['gt'] == r[b] for r in rr)), regressed=sum((r[a] == r['gt'] != r[b] for r in rr)))
        return out
    ds = summary(dev)
    vs = summary(val)
    match = sum((r['A'] == r['historical_A'] for r in dev))
    report = {'status': 'DEVELOPMENT_DIAGNOSTIC_NOT_ACCEPTANCE', 'train': len(tr), 'internal_val': len(va), 'dev': len(dev), 'encoder_images': len(rows) + len(dev), 'descriptor_dim': 26, 'descriptor_scale': 0.5, 'dev_guard': ds, 'internal_guard': vs, 'internal_head': summary(val, True), 'baseline_match': match, 'mean_dev_descriptor_ms': float(np.mean(dev_dt)), 'exploratory_gate': match == 139 and ds['A']['correct'] == 49 and (ds['C']['correct'] > max(ds['A']['correct'], ds['B']['correct'])) and (ds['C']['regressed'] == 0) and (vs['C']['correct'] >= vs['A']['correct']), 'holdout_image_reads': 0, 'publish_allowed': False, 'limitations': ['Weak training annotations; no independent acceptance.', 'A frozen historical, B refit same CLIP-only, C CLIP+26 texture descriptors with fixed scale .5; original guard retained.', 'Grayscale resize 96x96 can distort texture and includes background; CPU descriptor timing only, not full chain.']}
    write(O / 'V92_SUMMARY.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    d = H / NAME
    l = Path('/workspace/00_PRD_LATEST/by_name') / NAME
    need(not d.exists() and (not l.exists()), 'PRESERVE_PRIOR_ZIP')
    with zipfile.ZipFile(d, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.iterdir()):
            if f.is_file():
                z.write(f, f.name)
        for n in ('v92.py', 'V92_LOCK.json', 'README_V92_CN.md'):
            z.write(H / n, n)
    with zipfile.ZipFile(d) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    l.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(d, l)
    print('UPLOAD:', l, flush=True)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', required=True, choices=['selftest', 'preflight', 'train'])
    ap.add_argument('--clip-model')
    ap.add_argument('--allow-live-gpu', action='store_true')
    ap.add_argument('--confirm-data-authorization', action='store_true')
    a = ap.parse_args()
    selftest()
    if a.phase != 'selftest':
        need(a.confirm_data_authorization, 'CONFIRM_DATA_AUTHORIZATION')
        rows, model = preflight(a)
        if a.phase == 'train':
            need(a.allow_live_gpu, 'ALLOW_GPU_REQUIRED')
            need(not O.exists() and (not (H / NAME).exists()) and (not (Path('/workspace/00_PRD_LATEST/by_name') / NAME).exists()), 'PRESERVE_PRIOR_OUTPUT')
            O.mkdir()
            try:
                train(a, rows, model)
            except Exception as ex:
                write(O / 'V92_BLOCKER.json', {'error': str(ex), 'traceback': traceback.format_exc()})
                pack()
                raise
            pack()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L24: LBP (10), unsigned gradient orientation histogram (8), contrast quantiles (4), spatial difference (4).
