# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Train-only out-of-fold hard-example weighting for frozen CLIP color heads."""
import argparse, collections as C, json, os, shutil, time, traceback, zipfile
from pathlib import Path
import numpy as np
import v85, v74, v70_color as color, v69_color as source, v61_shadow as v61
H = Path(__file__).resolve().parent
O = H / 'output_v88'
NAME = 'PRD31_1126_V88_COLOR_HARD_SAMPLE_AB_RESULTS.zip'
L = Path('/workspace/00_PRD_LATEST/by_name') / NAME
need = v61.need
fs = v61.fs
read = v61.read
write = v61.write

def fit(x, y, k, balanced, hard):
    """Implement the fit operation in this experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        y: Input to the operation; see its use in the implementation.
        k: Input to the operation; see its use in the implementation.
        balanced: Input to the operation; see its use in the implementation.
        hard: Input to the operation; see its use in the implementation.

    Returns:
        `h`. See the branches below for exact values."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    n = len(y)
    cnt = np.bincount(y, minlength=k)
    need((cnt > 0).all(), 'MISSING_CLASS')
    w = (n / (k * cnt[y]) if balanced else np.ones(n)) * np.asarray(hard, dtype=float)
    w *= n / w.sum()
    a = np.column_stack((x, np.ones(n)))
    b = np.eye(k)[y]
    pen = np.eye(a.shape[1]) * color.REG * n
    pen[-1, -1] = 0
    h = np.linalg.solve(a.T @ (w[:, None] * a) + pen, a.T @ (w[:, None] * b)).astype(np.float32)
    need(np.isfinite(h).all(), 'HEAD_INVALID')
    return h

def folds(y, k):
    """Implement the folds operation in this experiment.

    Args:
        y: Input to the operation; see its use in the implementation.
        k: Input to the operation; see its use in the implementation.

    Returns:
        `f`. See the branches below for exact values."""
    rng = np.random.default_rng(88)
    f = np.full(len(y), -1)
    offset = 0
    for c in range(k):
        ids = np.flatnonzero(y == c)
        need(len(ids) >= 2, 'CLASS_SUPPORT_LT2')
        rng.shuffle(ids)
        for j, i in enumerate(ids):
            f[i] = (offset + j) % 5
        offset = (offset + len(ids)) % 5
    need(set(f) == set(range(5)), 'EMPTY_FOLD')
    return f

def hard_weights(x, y, text, labs):
    """Implement the hard weights operation in this experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        y: Input to the operation; see its use in the implementation.
        text: Input to the operation; see its use in the implementation.
        labs: Input to the operation; see its use in the implementation.

    Returns:
        3-element tuple. See the branches below for exact values."""
    k = len(labs)
    f = folds(y, k)
    out = np.ones(len(y))
    preds = [None] * len(y)
    for j in range(5):
        tr = f != j
        va = f == j
        cnt = dict(zip(labs, np.bincount(y[tr], minlength=k)))
        heads = {n: color.ridge(x[tr], y[tr], n == 'balanced', k) for n in ('ordinary', 'balanced')}
        for i in np.flatnonzero(va):
            p = color.predict(x[i], text, heads, labs, cnt)['guard']
            preds[i] = p
            out[i] = 2.0 if p != labs[y[i]] else 1.0
    return (out, f, preds)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    v85.selftest()
    need(all((fs(H / k) == v for k, v in read(H / 'V88_LOCK.json').items())), 'V88_LOCK_DRIFT')
    color.R = H / 'reference_v70'
    color.reviews()
    y = np.repeat(np.arange(3), [9, 5, 2])
    x = np.eye(3)[y]
    text = np.zeros((len(color.LABELS), 3))
    text[:3] = np.eye(3)
    w, f, p = hard_weights(x, y, text, color.LABELS[:3])
    need(len(p) == len(y) and set(w) <= {1.0, 2.0}, 'OOF_TEST')
    for b in (False, True):
        need(np.allclose(fit(x, y, 3, b, np.ones(len(y))), color.ridge(x, y, b, 3), atol=1e-06), 'RIDGE_PARITY')
    need(fs(H / 'reference_v70/V69_CONFIRMED_COLOR.csv') == '8405617c8bf09a5247e44a63ad9346233a89a858258a53937b8cac0b57d5fbed', 'REVIEW_DRIFT')
    print('V88_SELFTEST_PASS CPU; reviewed labels and fold/fit logic verified', flush=True)

def plan(a):
    """Implement the plan operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .source_root.

    Returns:
        3-element tuple. See the branches below for exact values."""
    roots = [Path(a.source_root)] if a.source_root else sorted({p.parent.parent for p in Path('/workspace').glob('*/output_v69_color/V69_COLOR_PLAN.json') if fs(p) == color.PLAN})
    need(len(roots) == 1, 'SOURCE_ROOT_NOT_UNIQUE: use --source-root with original V69/V70 folder')
    color.H = roots[0]
    color.R = H / 'reference_v70'
    rows = color.plan()
    p, *_ = v74.load()
    train = [r for r in rows if r['split'] == 'train']
    val = [r for r in rows if r['split'] == 'internal_val']
    need(len(train) == 106 and len(val) == 42, 'SPLIT_COUNT')
    need(len({r['image_sha256'] for r in rows}) == 148 and (not {r['image_sha256'] for r in rows} & {r['image_sha256'] for r in p}), 'SPLIT_OR_DEV_OVERLAP')
    archives = {}
    try:
        for r in rows:
            source.getim(r, archives)
    finally:
        for z in archives.values():
            z.close()
    model = v85.preflight(a)
    print('V88_PREFLIGHT_PASS 106 train / 42 internal val /139 frozen DEV ROI; source:', roots[0], flush=True)
    return (train, val, model)

def metric(rows):
    """Implement the metric operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    known = [r for r in rows if r['gt'] is not None]
    out = {}
    for k in ('A', 'B'):
        out[k] = {'correct': sum((r[k] == r['gt'] for r in known)), 'n': len(known), 'accuracy': sum((r[k] == r['gt'] for r in known)) / len(known), 'fixed': sum((r['A'] != r['gt'] and r[k] == r['gt'] for r in known)), 'regressed': sum((r['A'] == r['gt'] and r[k] != r['gt'] for r in known))}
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
            f = enc([source.getim(r, arcs)[1] for r in batch])
            features.update(((r['review_id'], v) for r, v in zip(batch, f)))
    finally:
        for z in arcs.values():
            z.close()
    labs = list(co['labels'])
    counts = dict(zip(labs, co['counts']))
    x = np.stack([features[r['review_id']] for r in tr])
    y = np.array([labs.index(r['color_label']) for r in tr])
    need(np.array_equal(np.bincount(y, minlength=len(labs)), co['counts']), 'TRAIN_COUNT_DRIFT')
    w, f, op = hard_weights(x, y, texts['primary_color'], labs)
    A = {n: co[n] for n in ('ordinary', 'balanced')}
    B = {n: fit(x, y, len(labs), n == 'balanced', w) for n in A}
    np.savez_compressed(O / 'V88_CANDIDATE_HEADS.npz', **B, labels=co['labels'], counts=co['counts'], reg=color.REG, min_support=color.MIN_SUPPORT)
    write(O / 'V88_TRAIN_OOF.json', [{'id': r['review_id'], 'fold': int(f[i]), 'gt': r['color_label'], 'oof_prediction': op[i], 'weight': float(w[i])} for i, r in enumerate(tr)])

    def pred(f, h):
        """Implement the pred operation in this experiment.

        Args:
            f: Feature or field input, as used below.
            h: Input to the operation; see its use in the implementation.

        Returns:
            result of str. See the branches below for exact values."""
        return str(color.predict(f, texts['primary_color'], h, labs, counts)['guard'])
    internal = []
    hist = {r['id']: r['pred']['guard'] for r in read(H / 'V70_INTERNAL_FROZEN.json')}
    for r in va:
        f = features[r['review_id']]
        a0 = pred(f, A)
        need(a0 == hist[r['review_id']], 'INTERNAL_BASELINE_DRIFT:' + r['review_id'])
        internal.append({'id': r['review_id'], 'gt': r['color_label'], 'A': a0, 'B': pred(f, B)})
    write(O / 'V88_INTERNAL.json', internal)
    dev = []
    for j, q in enumerate(p):
        i = q['id']
        roi = v61.crop(q, old[i])
        f = enc([roi])[0]
        a0 = pred(f, A)
        need(a0 == expect[i]['primary_color'], 'DEV_BASELINE_DRIFT:' + i)
        r = refs[i]
        gt = v61.normalize('primary_color', r['gt_primary_color']) if r['target'] == 'determinate' else None
        dev.append({'id': i, 'gt': gt, 'A': a0, 'B': pred(f, B), 'source_sha256': q['image_sha256'], 'roi_rgb_sha256': old[i]['roi_rgb_sha256']})
        write(O / 'V88_DEV.json', dev)
        print('V88 DEV', j + 1, '/139', flush=True)
    im = metric(internal)
    dm = metric(dev)
    need(im['A']['correct'] == 32 and dm['A']['correct'] == 66 and (dm['A']['n'] == 90), 'BASELINE_SCORE')
    report = {'status': 'DEVELOPMENT_DIAGNOSTIC_NOT_ACCEPTANCE', 'train_count': 106, 'internal_val_count': 42, 'dev_roi_count': 139, 'encoder_images': 287, 'hard_count': int((w == 2).sum()), 'internal_val': im, 'dev': dm, 'exploratory_gate': dm['B']['fixed'] > 0 and dm['B']['regressed'] == 0 and (im['B']['correct'] >= im['A']['correct']), 'holdout_image_reads': 0, 'publish_allowed': False, 'limitations': ['Training only: out-of-fold guard errors weighted 2x, fixed rule; original frozen A vs retrained B, possible feature numerical variation.', '106 training images; confirmed AI-assisted labels; no independent evaluation; internal val and DEV labels never used for weighting.', 'No timing claim or full chain validation.']}
    write(O / 'V88_SUMMARY.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H / NAME
    need(not dest.exists() and (not L.exists()), 'PRESERVE_PRIOR_ZIP')
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.iterdir()):
            if f.is_file():
                z.write(f, f.name)
        for n in ('v88.py', 'V88_LOCK.json', 'README_V88_CN.md'):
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
        tr, va, m = plan(a)
        if a.phase == 'train':
            need(a.allow_live_gpu, 'GPU_CONFIRMATION_REQUIRED')
            need(not O.exists() and (not (H / NAME).exists()) and (not L.exists()), 'PRESERVE_PRIOR_OUTPUT')
            O.mkdir()
            try:
                live(a, tr, va, m)
            except Exception as ex:
                write(O / 'V88_BLOCKER.json', {'error': str(ex), 'traceback': traceback.format_exc()})
                pack()
                raise
            pack()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
