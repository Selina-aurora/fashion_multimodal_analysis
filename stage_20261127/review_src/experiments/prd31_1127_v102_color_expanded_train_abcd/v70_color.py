# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V70: fixed small-sample color heads; diagnostic only; no holdout image reads."""
import argparse, collections as C, json, os, time, traceback, zipfile
from pathlib import Path
import numpy as np
import v61_shadow as v61
import v65, v67, v69_color as v69
H = Path(__file__).resolve().parent
O = H / 'output_v70_color'
R = H / 'reference_v70'
need = v61.need
fs = v61.fs
read = v61.read
write = v61.write
PLAN = '1a0ee2f515b8a83c1219bb58e88f876fb277aa368d7771d7f61cb2f2f421d2df'
LIVE = '9a66ea67c4f33f27e13d65a012339546ad2c798d48eb29c5128adb82895252bb'
LABELS = list(v61.LABELS['primary_color'])
REG = 0.01
MIN_SUPPORT = 4
KEYS = ('review_id', 'split', 'image_id', 'annotation_id')

def key(r):
    """Construct the record identity used for joins or paired comparisons.

    Args:
        r: Input to the operation; see its use in the implementation.

    Returns:
        result of tuple. See the branches below for exact values."""
    return tuple((str(r[k]) for k in KEYS))

def reviews():
    """Implement the reviews operation in this experiment.

    Returns:
        `rev`. See the branches below for exact values."""
    orig = v65.reviews(R / 'V69_ORIGINAL_COLOR.csv')
    rev = v65.reviews(R / 'V69_CONFIRMED_COLOR.csv')
    need(len(orig) == len(rev) == 168 and len({key(r) for r in rev}) == 168, 'REVIEW_COUNT')
    need([key(r) for r in orig] == [key(r) for r in rev], 'REVIEW_ID_DRIFT')
    need(all((r['color_label'] in LABELS + ['UNCERTAIN', 'INVALID_TARGET'] for r in rev)), 'LABEL')
    counts = C.Counter(((r['split'], r['color_label'] in LABELS) for r in rev))
    need(counts == {('train', True): 106, ('internal_val', True): 42, ('train', False): 14, ('internal_val', False): 6}, 'REVIEW_SPLIT')
    return rev

def plan():
    """Implement the plan operation in this experiment.

    Returns:
        list. See the branches below for exact values."""
    rev = reviews()
    root = H / 'output_v69_color'
    p = root / 'V69_COLOR_PLAN.json'
    need(fs(p) == PLAN, 'V69_PLAN_DRIFT')
    need([key(r) for r in v65.reviews(root / 'V69_COLOR_LOCAL_REVIEW.csv')] == [key(r) for r in rev], 'SERVER_REVIEW_DRIFT')
    obj = read(p)
    rows = obj['records']
    need(obj['source_plan_sha256'] == v69.PLAN and len(rows) == 168 and (len({r['image_sha256'] for r in rows}) == 168), 'PLAN_COUNT')
    need([key(r) for r in rows] == [key(r) for r in rev], 'PLAN_ID_DRIFT')
    vp = H.parent / 'PRD32_1125_V64_PATTERN_QUALITY_GATE/output/V64_SCREENED_PLAN.json'
    mp = H.parent / 'PRD31_1125_V67_DATA_GATE/output/EXPANSION_MANIFEST.json'
    need(fs(vp) == v69.PLAN and fs(mp) == v69.MANIFEST, 'UPSTREAM_DRIFT')
    by = {str(r['annotation_id']): r for r in read(vp)['records']}
    m = read(mp)['images']
    train = {str(r['image_id']): r['image_sha256'] for r in m if r['split'] == 'new_train'}
    hold = {r['image_sha256'] for r in m if r['split'] == 'new_holdout'}
    need(len(hold) == 768, 'HOLD_COUNT')
    for r in rows:
        q = by[str(r['annotation_id'])]
        need(all((q[k] == r[k] for k in ('image_id', 'annotation_id', 'split', 'source', 'bbox', 'size', 'image_sha256'))), 'UPSTREAM_ROW_DRIFT')
        need(train.get(str(r['image_id'])) == r['image_sha256'] and r['image_sha256'] not in hold, 'HOLDOUT_MEMBERSHIP')
    return [dict(r, color_label=a['color_label']) for r, a in zip(rows, rev) if a['color_label'] in LABELS]

def ridge(x, y, balanced, k):
    """Fit the ridge classification head used by the current experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        y: Input to the operation; see its use in the implementation.
        balanced: Input to the operation; see its use in the implementation.
        k: Input to the operation; see its use in the implementation.

    Returns:
        `h`. See the branches below for exact values."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    n = len(y)
    cnt = np.bincount(y, minlength=k)
    need((cnt > 0).all(), 'MISSING_CLASS')
    w = n / (k * cnt[y]) if balanced else np.ones(n)
    a = np.column_stack((x, np.ones(n)))
    b = np.eye(k)[y]
    pen = np.eye(a.shape[1]) * REG * n
    pen[-1, -1] = 0
    h = np.linalg.solve(a.T @ (w[:, None] * a) + pen, a.T @ (w[:, None] * b)).astype(np.float32)
    need(np.isfinite(h).all(), 'HEAD_NONFINITE')
    return h

def predict(f, text, heads, labs, counts):
    """Obtain a prediction using the supplied inputs and configured model or rules.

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
    base = LABELS[order[0]]
    idx = [LABELS.index(l) for l in labs]
    sr = sc[idx]
    out = {'zero': base}
    for n, h in heads.items():
        z = f @ h[:-1] + h[-1]
        out[n + '_direct'] = labs[int(z.argmax())]
        out[n + '_fusion'] = labs[int((0.5 * v61.zscore(sr) + 0.5 * v61.zscore(z)).argmax())]
    c = out['balanced_fusion']
    out['guard'] = c if c != base and c in [LABELS[i] for i in order[:3]] and (counts[c] >= MIN_SUPPORT) and (out['balanced_direct'] == c) and (out['ordinary_fusion'] == c) else base
    return out

def summarize(rows):
    """Aggregate per-record evidence using this experiment’s grouping rules.

    Args:
        rows: Input to the operation; see its use in the implementation. Accesses: [0].

    Returns:
        computed result. See the branches below for exact values."""
    gt = [r['gt'] for r in rows]
    return {n: {**v65.metrics(gt, [r['pred'][n] for r in rows]), 'fixed': sum((r['gt'] != r['pred']['zero'] and r['gt'] == r['pred'][n] for r in rows)), 'regressed': sum((r['gt'] == r['pred']['zero'] and r['gt'] != r['pred'][n] for r in rows))} for n in rows[0]['pred']}

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    reviews()
    v61.selftest()
    x = np.eye(3)[np.repeat(np.arange(3), [9, 5, 2])]
    y = np.repeat(np.arange(3), [9, 5, 2])
    heads = {n: ridge(x, y, n == 'balanced', 3) for n in ('ordinary', 'balanced')}
    need(all((h.shape == (4, 3) for h in heads.values())), 'SYNTHETIC_HEAD')
    text = np.zeros((len(LABELS), 3))
    text[:3] = np.eye(3)
    p = predict(x[0], text, heads, LABELS[:3], dict(zip(LABELS[:3], [9, 5, 2])))
    need(p['zero'] == p['guard'] == LABELS[0], 'SYNTHETIC_GUARD')
    print('V70_COLOR_SELFTEST_PASS CPU review and synthetic heads')

def train(a):
    """Run the declared training procedure and record its results.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .allow_live_gpu, .confirm_data_authorization, .confirm_review, .clip_model."""
    need(a.allow_live_gpu and a.confirm_data_authorization and a.confirm_review, 'CONFIRMATIONS_REQUIRED')
    rows = plan()
    p, refs, old, prior, e, labs, head, texts, new, hist = v67.locked()
    need(not {r['image_sha256'] for r in rows} & {r['image_sha256'] for r in p}, 'DEV60_EXACT_OVERLAP')
    vp = H / 'output_v67/V67_LIVE.json'
    need(fs(vp) == LIVE, 'V67_LIVE_DRIFT')
    previous = {r['id']: r for r in read(vp)}
    need(set(previous) == {q['id'] for q in p}, 'V67_IDS')
    model = v61.clip_path(a.clip_model or e['model_path'])
    need(all(((model / k).is_file() and fs(model / k) == h for k, h in e['checkpoint_file_sha256'].items())), 'MODEL_DRIFT')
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
            need(f.shape == (len(images), 512) and np.isfinite(f).all(), 'FEATURE_SHAPE')
            return f
    arcs = {}
    features = {}
    start = time.perf_counter()
    try:
        for j in range(0, len(rows), 16):
            batch = rows[j:j + 16]
            f = enc([v69.getim(r, arcs)[1] for r in batch])
            features.update(((r['review_id'], v) for r, v in zip(batch, f)))
    finally:
        for z in arcs.values():
            z.close()
    tr = [r for r in rows if r['split'] == 'train']
    va = [r for r in rows if r['split'] == 'internal_val']
    counts = C.Counter((r['color_label'] for r in tr))
    labs2 = [l for l in LABELS if counts[l]]
    need(len(labs2) == 15, 'TRAIN_VOCAB')
    x = np.stack([features[r['review_id']] for r in tr])
    y = [labs2.index(r['color_label']) for r in tr]
    heads = {n: ridge(x, y, n == 'balanced', len(labs2)) for n in ('ordinary', 'balanced')}
    np.savez_compressed(O / 'V70_COLOR_HEADS.npz', **heads, labels=np.asarray(labs2), counts=np.asarray([counts[l] for l in labs2]), reg=REG, min_support=MIN_SUPPORT)
    internal = [{'id': r['review_id'], 'gt': r['color_label'], 'pred': predict(features[r['review_id']], texts['primary_color'], heads, labs2, counts)} for r in va]
    dev = []
    allrows = []
    for q in p:
        i = q['id']
        roi = v61.crop(q, old[i])
        need(v61.sha(roi.tobytes()) == old[i]['roi_rgb_sha256'] == previous[i]['roi_rgb_sha256'], 'ROI_DRIFT')
        f = enc([roi])[0]
        t = time.perf_counter()
        pred = predict(f, texts['primary_color'], heads, labs2, counts)
        ms = (time.perf_counter() - t) * 1000
        need(pred['zero'] == previous[i]['candidate']['primary_color'], 'BASELINE_DRIFT:' + i)
        ref = refs[i]
        gt = v61.normalize('primary_color', ref['gt_primary_color']) if ref['target'] == 'determinate' else None
        r = {'id': i, 'gt': gt, 'pred': pred, 'head_and_fusion_ms': ms}
        allrows.append(r)
        if gt is not None:
            dev.append(r)
    need(len(dev) == 90 and sum((r['gt'] == r['pred']['zero'] for r in dev)) == 64, 'DEV_BASELINE')
    report = {'status': 'COLOR_SHADOW_DIAGNOSTIC_NOT_ACCEPTANCE', 'train_count': len(tr), 'internal_val_count': len(va), 'train_class_counts': dict(counts), 'val_class_counts': dict(C.Counter((r['color_label'] for r in va))), 'internal_val': summarize(internal), 'dev60': summarize(dev), 'review_sha256': fs(R / 'V69_CONFIRMED_COLOR.csv'), 'plan_sha256': PLAN, 'v67_live_sha256': LIVE, 'holdout_image_reads': 0, 'mean_head_and_fusion_ms': float(np.mean([r['head_and_fusion_ms'] for r in allrows])), 'elapsed_seconds': time.perf_counter() - start, 'publish_allowed': False, 'limitations': ['106 reviewed training examples; rare classes poorly supported; internal validation lacks brown and beige.', 'Both sets user-confirmed AI-assisted labels, no independent acceptance.', 'Only color heads trained; other fields untouched.', 'Timing covers CPU head and fusion, not encoder or full system.', 'Fixed rule requires both heads/fusion agreement, top3 and at least 4 train labels.']}
    write(O / 'V70_INTERNAL.json', internal)
    write(O / 'V70_DEV60.json', allrows)
    write(O / 'V70_SUMMARY.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / 'PRD32_1125_V70_COLOR_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.glob('*')):
            if f.is_file() and f.suffix in ('.json', '.npz'):
                z.write(f, f.name)
        z.write(H / 'v70_color.py', 'v70_color.py')
    with zipfile.ZipFile(dest) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    print(dest)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['selftest', 'train', 'pack'], required=True)
    ap.add_argument('--allow-live-gpu', action='store_true')
    ap.add_argument('--confirm-data-authorization', action='store_true')
    ap.add_argument('--confirm-review', action='store_true')
    ap.add_argument('--clip-model')
    a = ap.parse_args()
    if a.phase == 'selftest':
        selftest()
    elif a.phase == 'pack':
        pack()
    else:
        O.mkdir(exist_ok=True)
        need(not (O / 'V70_SUMMARY.json').exists(), 'PRESERVE_PRIOR_RESULT')
        try:
            selftest()
            train(a)
            pack()
        except Exception as e:
            write(O / 'V70_BLOCKER.json', {'error': str(e), 'traceback': traceback.format_exc()})
            pack()
            raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
