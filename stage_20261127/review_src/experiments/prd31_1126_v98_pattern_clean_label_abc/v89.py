# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Pattern balanced ridge reweighting using image-grouped OOF errors, DEV only."""
import argparse, collections as C, hashlib, io, json, math, os, shutil, traceback, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import v86, v74, v65, v67, v61_shadow as v61
H = Path(__file__).resolve().parent
O = H / 'output_v89'
NAME = 'PRD31_1126_V89_PATTERN_HARD_SAMPLE_AB_RESULTS.zip'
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
    return int(hashlib.sha256(('v89:' + g).encode()).hexdigest(), 16) % 5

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

def grouped_oof(x, y, groups):
    """Implement the grouped oof operation in this experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        y: Input to the operation; see its use in the implementation.
        groups: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values."""
    f = np.array([fold(g) for g in groups])
    pred = np.full(len(y), -1, dtype=int)
    for i in range(5):
        tr = f != i
        va = f == i
        need(va.any() and tr.any(), 'EMPTY_FOLD')
        h = fit(x[tr], y[tr])
        pred[va] = (x[va] @ h[:-1] + h[-1]).argmax(1)
    need((pred >= 0).all(), 'OOF_INCOMPLETE')
    return (f, pred)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    v86.selftest()
    need(all((fs(H / k) == v for k, v in read(H / 'V89_LOCK.json').items())), 'V89_LOCK_DRIFT')
    rng = np.random.default_rng(89)
    y = np.repeat(np.arange(K), 40)
    x = np.eye(K)[y] + rng.normal(0, 0.03, (len(y), K))
    groups = [str(i // 2) for i in range(len(y))]
    f, p = grouped_oof(x, y, groups)
    need(np.mean(p == y) > 0.95 and all((f[i] == f[i + 1] for i in range(0, len(f), 2))), 'OOF_TEST')
    need(np.allclose(fit(x, y), v65.ridge(x, y, True), atol=1e-06), 'BALANCED_EQUIVALENCE')
    need(fit(x, y, p != y).shape == (K + 1, K), 'FIT_SHAPE')
    print('V89_SELFTEST_PASS', flush=True)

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
    tr = [r for r in rows if r['split'] == 'train']
    for i in range(5):
        need(all((any((fold(r['image_sha256']) != i and r['label'] == k for r in tr)) for k in v65.LABELS)), 'FOLD_MISSING_CLASS')
    model = v86.preflight(a)
    print('V89_PREFLIGHT_PASS train=4919 val=877 dev=139', flush=True)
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
    by = C.defaultdict(list)
    for r in rows:
        by[str(r['image_id'])].append(r)
    arcs = {}
    ims = []
    ids = []
    feat = {}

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
                    ims.append(im.crop(box))
                    ids.append(str(q['annotation_id']))
                    if len(ims) == 16:
                        flush()
            if i % 250 == 0:
                print('V89 encode', i, '/', len(by), 'ROI', len(feat), flush=True)
        flush()
    finally:
        for z in arcs.values():
            z.close()
    need(len(feat) == 5796, 'FEATURE_COUNT')
    tr = [r for r in rows if r['split'] == 'train']
    va = [r for r in rows if r['split'] == 'internal_val']
    x = np.stack([feat[str(r['annotation_id'])] for r in tr])
    y = np.array([v65.LABELS.index(r['label']) for r in tr])
    f, op = grouped_oof(x, y, [r['image_sha256'] for r in tr])
    hard = op != y
    B = fit(x, y, hard)
    A = pa['balanced']
    np.savez_compressed(O / 'V89_HEADS.npz', A=A, B=B, labels=np.asarray(v65.LABELS))
    write(O / 'V89_TRAIN_OOF.json', [{'annotation_id': str(r['annotation_id']), 'fold': int(fi), 'gt': r['label'], 'pred': v65.LABELS[int(o)], 'hard': bool(h)} for r, fi, o, h in zip(tr, f, op, hard)])

    def pred(x, h):
        """Implement the pred operation in this experiment.

        Args:
            x: Input to the operation; see its use in the implementation.
            h: Input to the operation; see its use in the implementation.

        Returns:
            result of v65.preds. See the branches below for exact values."""
        return v65.preds(x, h, texts['pattern'], labs, head)

    def record(i, gt, x):
        """Implement the record operation in this experiment.

        Args:
            i: Input to the operation; see its use in the implementation.
            gt: Input to the operation; see its use in the implementation.
            x: Input to the operation; see its use in the implementation.

        Returns:
            mapping. See the branches below for exact values."""
        u = pred(x, A)
        v = pred(x, B)
        return {'id': i, 'gt': gt, 'A': str(v67.guard(u)), 'B': str(v67.guard(v)), 'A_head': u['head_7'], 'B_head': v['head_7']}
    val = [record(str(r['annotation_id']), r['label'], feat[str(r['annotation_id'])]) for r in va]
    write(O / 'V89_INTERNAL.json', val)
    dev = []
    for q in p:
        i = q['id']
        roi = v61.crop(q, old[i])
        need(v61.sha(roi.tobytes()) == old[i]['roi_rgb_sha256'], 'ROI_DRIFT')
        gt = v61.normalize('pattern', refs[i]['gt_pattern']) if refs[i]['target'] == 'determinate' else None
        rec = record(i, gt, encode([roi])[0])
        rec.update(source_sha256=q['image_sha256'], roi_rgb_sha256=old[i]['roi_rgb_sha256'], historical_A=expect[i]['pattern'])
        dev.append(rec)
    write(O / 'V89_DEV.json', dev)

    def summary(rr, head=False):
        """Aggregate the experiment evidence without changing the underlying records.

        Args:
            rr: Evaluation or output records.
            head: Input to the operation; see its use in the implementation.

        Returns:
            mapping. See the branches below for exact values."""
        rr = [r for r in rr if r['gt'] is not None]
        a = 'A_head' if head else 'A'
        b = 'B_head' if head else 'B'
        return {'n': len(rr), 'A': v65.metrics([r['gt'] for r in rr], [r[a] for r in rr]), 'B': v65.metrics([r['gt'] for r in rr], [r[b] for r in rr]), 'fixed': sum((r[a] != r['gt'] == r[b] for r in rr)), 'regressed': sum((r[a] == r['gt'] != r[b] for r in rr))}
    d = summary(dev)
    v = summary(val)
    match = sum((r['A'] == r['historical_A'] for r in dev))
    report = {'status': 'DEVELOPMENT_DIAGNOSTIC_NOT_ACCEPTANCE', 'train': len(tr), 'internal_val': len(va), 'dev': len(dev), 'encoder_images': len(rows) + len(dev), 'hard': int(hard.sum()), 'dev_guard': d, 'internal_guard': v, 'internal_head': summary(val, True), 'baseline_match': match, 'exploratory_gate': match == 139 and d['A']['correct'] == 49 and (d['fixed'] > 0) and (d['regressed'] == 0) and (v['B']['correct'] >= v['A']['correct']), 'holdout_image_reads': 0, 'publish_allowed': False, 'limitations': ['Weak training annotations, reviewed subset only; no independent acceptance.', 'OOF groups by image hash; hard defined by seven-class head error, not guard error.', 'Same class mass, twofold relative weighting of hard samples; A frozen historical head vs refit B.', 'No timing or full-chain claim.']}
    write(O / 'V89_SUMMARY.json', report)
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
        for n in ('v89.py', 'V89_LOCK.json', 'README_V89_CN.md'):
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
                write(O / 'V89_BLOCKER.json', {'error': str(ex), 'traceback': traceback.format_exc()})
                pack()
                raise
            pack()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
