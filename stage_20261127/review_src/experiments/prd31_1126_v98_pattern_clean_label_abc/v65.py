# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Frozen CLIP, two fixed ridge heads, internal-val and historical dev shadow only."""
import argparse, collections as C, csv, hashlib, io, json, math, os, time, traceback, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import v61_shadow as v61
H = Path(__file__).resolve().parent
R = H / 'reference'
O = H / 'output_v65'
G = H.parent / 'PRD32_1125_V64_PATTERN_QUALITY_GATE' / 'output'
PLAN = 'd9555ab781771135d39de3b01417fd187fc9f6cc44539e2d9eb2bebeda59b498'
LABELS = ['纯色', '条纹', '格纹', '波点', '文字', '花卉', '几何']
FULL = list(v61.LABELS['pattern'])
IDX = [FULL.index(x) for x in LABELS]
REG = 0.01
WEIGHT = 0.5
BATCH = 16
need = v61.need
fs = v61.fs
read = v61.read
write = v61.write

def reviews(p):
    """Implement the reviews operation in this experiment.

    Args:
        p: Local path or input record, as used below. Accesses: .open.

    Returns:
        result of list. See the branches below for exact values."""
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def review_gate():
    """Implement the review gate operation in this experiment.

    Returns:
        `rev`. See the branches below for exact values."""
    rev = reviews(R / 'V64_CONFIRMED_REVIEW.csv')
    need(len(rev) == 84 and len({r['annotation_id'] for r in rev}) == 84, 'REVIEW_COUNT')
    need(C.Counter(((r['split'], r['decision']) for r in rev)) == {('train', 'PASS'): 49, ('internal_val', 'PASS'): 23, ('train', 'UNCERTAIN'): 7, ('internal_val', 'UNCERTAIN'): 5}, 'REVIEW_DECISIONS')
    need(all((r['candidate_label'] in LABELS and (not r['corrected_label']) for r in rev)), 'REVIEW_LABEL')
    return rev

def plan():
    """Implement the plan operation in this experiment.

    Returns:
        2-element tuple. See the branches below for exact values."""
    rev = review_gate()
    orig = reviews(G / 'V64_LOCAL_REVIEW.csv')
    keys = ['review_id', 'annotation_id', 'image_id', 'split', 'candidate_label']
    need([tuple((r[k] for k in keys)) for r in rev] == [tuple((r[k] for k in keys)) for r in orig], 'REVIEW_ID_DRIFT')
    p = G / 'V64_SCREENED_PLAN.json'
    need(fs(p) == PLAN, 'V64_PLAN_DRIFT')
    rows = read(p)['records']
    need(len(rows) == 5808 and len({str(r['annotation_id']) for r in rows}) == 5808, 'PLAN_COUNT')
    by = {str(r['annotation_id']): r for r in rows}
    bad = {r['annotation_id'] for r in rev if r['decision'] != 'PASS'}
    for r in rev:
        q = by[r['annotation_id']]
        need(str(q['image_id']) == r['image_id'] and q['split'] == r['split'] and (q['label'] == r['candidate_label']), 'REVIEW_PLAN_DRIFT')
    rows = [r for r in rows if str(r['annotation_id']) not in bad]
    need(C.Counter((r['split'] for r in rows)) == {'train': 4919, 'internal_val': 877}, 'SPLIT_COUNT')
    need(not {r['image_sha256'] for r in rows if r['split'] == 'train'} & {r['image_sha256'] for r in rows if r['split'] == 'internal_val'}, 'CROSS_SPLIT')
    m = read(H.parent / 'PRD31_1125_V67_DATA_GATE/output/EXPANSION_MANIFEST.json')['images']
    train = {str(r['image_id']): r['image_sha256'] for r in m if r['split'] == 'new_train'}
    hold = {r['image_sha256'] for r in m if r['split'] == 'new_holdout'}
    need(len(hold) == 768 and all((train.get(str(r['image_id'])) == r['image_sha256'] and r['image_sha256'] not in hold for r in rows)), 'HOLDOUT_MEMBERSHIP')
    need(all((r['label'] in LABELS for r in rows)), 'LABEL')
    return (rows, rev)

def ridge(x, y, balanced):
    """Fit the ridge classification head used by the current experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        y: Input to the operation; see its use in the implementation.
        balanced: Input to the operation; see its use in the implementation.

    Returns:
        `h`. See the branches below for exact values."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    n = len(y)
    k = len(LABELS)
    cnt = np.bincount(y, minlength=k)
    need((cnt > 0).all(), 'MISSING_CLASS')
    w = n / (k * cnt[y]) if balanced else np.ones(n)
    a = np.column_stack([x, np.ones(n)])
    b = np.eye(k)[y]
    penalty = np.eye(a.shape[1]) * REG * n
    penalty[-1, -1] = 0
    h = np.linalg.solve(a.T @ (w[:, None] * a) + penalty, a.T @ (w[:, None] * b)).astype(np.float32)
    need(np.isfinite(h).all(), 'NONFINITE_HEAD')
    return h

def metrics(gt, pred):
    """Implement the metrics operation in this experiment.

    Args:
        gt: Input to the operation; see its use in the implementation. Accesses: .tolist.
        pred: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""
    gt = np.asarray(gt)
    pred = np.asarray(pred)
    labs = sorted(set(gt.tolist()))
    rows = {}
    for l in labs:
        tp = int(np.sum((gt == l) & (pred == l)))
        n = int(np.sum(gt == l))
        pn = int(np.sum(pred == l))
        rows[l] = {'n': n, 'correct': tp, 'predicted': pn, 'recall': tp / n, 'f1': 2 * tp / (n + pn)}
    return {'n': len(gt), 'correct': int(np.sum(gt == pred)), 'accuracy': float(np.mean(gt == pred)), 'macro_recall': float(np.mean([r['recall'] for r in rows.values()])), 'macro_f1': float(np.mean([r['f1'] for r in rows.values()])), 'per_class': rows}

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
        old = oldlabs[int(np.argmax(0.5 * v61.zscore(oscore) + 0.5 * v61.zscore(feat @ oldhead[:-1] + oldhead[-1])))]
    linear = feat @ head[:-1] + head[-1]
    new = LABELS[int(np.argmax(linear))]
    fused = LABELS[int(np.argmax((1 - WEIGHT) * v61.zscore(zr) + WEIGHT * v61.zscore(linear)))]
    shadow = fused if zero in LABELS else old
    return {'zero_full': zero, 'zero_7': restricted, 'v61': old, 'head_7': new, 'fused_7': fused, 'shadow': shadow}

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    review_gate()
    v61.selftest()
    rng = np.random.default_rng(65)
    y = np.repeat(np.arange(7), [20, 7, 6, 5, 4, 3, 2])
    x = np.eye(7)[y] + rng.normal(0, 0.01, (len(y), 7))
    for balanced in [False, True]:
        h = ridge(x, y, balanced)
        need(h.shape == (8, 7) and np.mean((x @ h[:-1] + h[-1]).argmax(1) == y) > 0.9, 'RIDGE_TEST')
    need(metrics(['a', 'b'], ['a', 'a'])['macro_recall'] == 0.5, 'METRIC_TEST')
    print('V65_SELFTEST_PASS (CPU, synthetic head and frozen V61)')

def train(args):
    """Run the declared training procedure and record its results.

    Args:
        args: Input to the operation; see its use in the implementation. Accesses: .allow_live_gpu, .confirm_data_authorization, .confirm_review, .clip_model."""
    need(args.allow_live_gpu and args.confirm_data_authorization and args.confirm_review, 'CONFIRMATIONS_REQUIRED')
    rows, rev = plan()
    p, refs, old, prior, e, oldlabs, oldhead, texts = v61.frozen()
    need(not {r['image_sha256'] for r in rows} & {r['image_sha256'] for r in p}, 'DEV60_EXACT_OVERLAP')
    model = v61.clip_path(args.clip_model or e['model_path'])
    for k, h in e['checkpoint_file_sha256'].items():
        need((model / k).is_file() and fs(model / k) == h, 'MODEL_DRIFT:' + k)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch, transformers
    from transformers import CLIPModel, CLIPProcessor
    need(torch.cuda.is_available() and torch.__version__ == e['torch'] and (transformers.__version__ == e['transformers']), 'ENV_DRIFT')
    free, total = torch.cuda.mem_get_info()
    need(free >= 3 * 1024 ** 3, 'GPU_FREE_LT_3GIB')
    proc = CLIPProcessor.from_pretrained(str(model), local_files_only=True)
    net = CLIPModel.from_pretrained(str(model), local_files_only=True).eval().to('cuda', dtype=torch.float16)
    net.requires_grad_(False)

    def encode(images):
        """Encode the supplied input using this module’s representation or model.

        Args:
            images: Input to the operation; see its use in the implementation.

        Returns:
            result of torch.nn.functional.normalize(net.visual_projection(net.vision_mo. See the branches below for exact values."""
        with torch.inference_mode():
            v = proc(images=images, return_tensors='pt')['pixel_values'].to('cuda', dtype=torch.float16)
            return torch.nn.functional.normalize(net.visual_projection(net.vision_model(pixel_values=v, return_dict=True).pooler_output).float(), dim=-1).cpu().numpy()
    by = C.defaultdict(list)
    for r in rows:
        by[str(r['image_id'])].append(r)
    arcs = {}
    ims = []
    pending = []
    features = {}
    t0 = time.perf_counter()

    def flush():
        """Implement the flush operation in this experiment.

        Returns:
            None. See the branches below for exact values."""
        if not ims:
            return
        f = encode(ims)
        need(f.shape == (len(ims), 512) and np.isfinite(f).all(), 'FEATURE_SHAPE')
        features.update(zip(pending, f))
        ims.clear()
        pending.clear()
    try:
        for i, rr in enumerate(by.values(), 1):
            r = rr[0]
            src = r['source']
            ap = src['archive']
            if ap not in arcs:
                arcs[ap] = zipfile.ZipFile(ap)
            raw = arcs[ap].read(src['member'])
            need(hashlib.sha256(raw).hexdigest() == r['image_sha256'], 'IMAGE_DRIFT')
            with Image.open(io.BytesIO(raw)) as im:
                im = im.convert('RGB')
                need(im.size == tuple(r['size']), 'SIZE_DRIFT')
                for q in rr:
                    need(q['image_sha256'] == r['image_sha256'] and q['source'] == src, 'IMAGE_GROUP_DRIFT')
                    x1, y1, x2, y2 = q['bbox']
                    box = (max(0, math.floor(x1)), max(0, math.floor(y1)), min(im.width, math.ceil(x2)), min(im.height, math.ceil(y2)))
                    need(box[2] > box[0] and box[3] > box[1], 'BAD_ROI')
                    ims.append(im.crop(box))
                    pending.append(str(q['annotation_id']))
                    if len(ims) == BATCH:
                        flush()
            if i % 250 == 0:
                print('V65 encode images', i, '/', len(by), 'features', len(features), flush=True)
        flush()
    finally:
        for a in arcs.values():
            a.close()
    need(len(features) == len(rows), 'FEATURE_COUNT')
    tr = [r for r in rows if r['split'] == 'train']
    va = [r for r in rows if r['split'] == 'internal_val']
    x = np.stack([features[str(r['annotation_id'])] for r in tr])
    y = [LABELS.index(r['label']) for r in tr]
    text = texts['pattern']
    heads = {a: ridge(x, y, a == 'balanced') for a in ('ordinary', 'balanced')}
    np.savez_compressed(O / 'V65_HEADS.npz', **heads, labels=np.asarray(LABELS), reg=REG, weight=WEIGHT)
    internal = []
    for r in va:
        f = features[str(r['annotation_id'])]
        internal.append({'annotation_id': str(r['annotation_id']), 'gt': r['label'], **{a: preds(f, h, text, oldlabs, oldhead) for a, h in heads.items()}})
    report = {'internal_val': {a: {m: metrics([r['gt'] for r in internal], [r[a][m] for r in internal]) for m in internal[0][a]} for a in heads}}
    dev = []
    for q in p:
        roi = v61.crop(q, old[q['id']])
        start = time.perf_counter()
        f = encode([roi])[0]
        out = {a: preds(f, h, text, oldlabs, oldhead) for a, h in heads.items()}
        elapsed = (time.perf_counter() - start) * 1000
        ref = refs[q['id']]
        gt = v61.normalize('pattern', ref['gt_pattern']) if ref['target'] == 'determinate' else None
        dev.append({'id': q['id'], 'gt': gt, 'roi_encode_and_both_heads_ms': elapsed, **out})
    known = [r for r in dev if r['gt'] is not None]
    need(len(known) == 59, 'DEV60_DENOMINATOR')
    report['dev60'] = {a: {m: metrics([r['gt'] for r in known], [r[a][m] for r in known]) for m in ('zero_full', 'v61', 'shadow')} for a in heads}
    report['v61_expected_correct'] = 46
    report['v61_reproduction_correct'] = report['dev60']['balanced']['v61']['correct']
    report['v61_baseline_reproduced'] = report['v61_reproduction_correct'] == 46
    report.update({'status': 'SHADOW_DIAGNOSTIC_NOT_ACCEPTANCE', 'n_train': len(tr), 'n_internal_val': len(va), 'holdout_image_reads': 0, 'review_excluded': 12, 'class_counts': {s: dict(C.Counter((r['label'] for r in rows if r['split'] == s))) for s in ('train', 'internal_val')}, 'reg': REG, 'fusion_weight': WEIGHT, 'batch': BATCH, 'encoder_sha256': e['checkpoint_file_sha256'], 'review_sha256': fs(R / 'V64_CONFIRMED_REVIEW.csv'), 'plan_sha256': PLAN, 'elapsed_seconds': time.perf_counter() - t0, 'gpu': torch.cuda.get_device_name(0), 'publish_allowed': False, 'limitations': ['Only seven supported labels; shadow preserves V61 output when full zero-shot prediction is outside seven.', 'Internal validation uses original weak annotations; only 84 sampled labels reviewed. Uncertain reviewed rows removed from both splits.', 'Historical DEV60 reused; not independent acceptance.', 'Timing for ROI encoder plus both heads, not full pipeline.', 'Single fixed regularization, no hyperparameter tuning.']})
    write(O / 'V65_INTERNAL_PREDICTIONS.json', internal)
    write(O / 'V65_DEV60_PREDICTIONS.json', dev)
    write(O / 'V65_SUMMARY.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    p = H.parent / 'PRD32_1125_V65_RESULTS.zip'
    O.mkdir(exist_ok=True)
    with zipfile.ZipFile(p, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.iterdir()):
            if f.is_file():
                z.write(f, f.name)
        z.write(R / 'V64_CONFIRMED_REVIEW.csv', 'V64_CONFIRMED_REVIEW.csv')
        z.write(H / 'v65.py', 'v65.py')
    with zipfile.ZipFile(p) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    print(p)
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--phase', choices=['selftest', 'train', 'pack'], required=True)
    a.add_argument('--allow-live-gpu', action='store_true')
    a.add_argument('--confirm-data-authorization', action='store_true')
    a.add_argument('--confirm-review', action='store_true')
    a.add_argument('--clip-model')
    args = a.parse_args()
    try:
        if args.phase == 'selftest':
            selftest()
        elif args.phase == 'train':
            O.mkdir(exist_ok=True)
            need(not (O / 'V65_SUMMARY.json').exists(), 'PRESERVE_PRIOR_RESULT')
            selftest()
            train(args)
            pack()
        else:
            pack()
    except Exception as e:
        O.mkdir(exist_ok=True)
        write(O / 'V65_BLOCKER.json', {'phase': args.phase, 'error': str(e), 'traceback': traceback.format_exc()})
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L35: Re-check membership against original V67 new_train manifest, never open holdout images.
# Original L117: Check actual fresh V61 reproduction, not assume unchanged from prior.
