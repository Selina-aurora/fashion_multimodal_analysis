# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Live frozen V64.1A matching to historical ROI; offline CLIP scores, no publish."""
import argparse, collections, hashlib, io, json, math, statistics, sys, time, traceback, zipfile
from pathlib import Path
from PIL import Image
import numpy as np
H = Path(__file__).resolve().parent
R = H / 'reference'
O = H / 'output'
CATS = ['top', 'pants', 'skirt', 'outerwear', 'dress', 'shoe', 'bag', 'accessory']
MIN_IOU = 0.7
GAP = 0.1
MIN_SCORE = 0.7
CLIP_GAP = 0.01

def need(x, msg):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        msg: Input to the operation; see its use in the implementation.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not x:
        raise RuntimeError(msg)

def fs(p):
    """Implement the fs operation in this experiment.

    Args:
        p: Local path or input record, as used below.

    Returns:
        result of h.hexdigest. See the branches below for exact values."""
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def read(p):
    """Load the recorded JSON artifact from its specified path.

    Args:
        p: Local path or input record, as used below.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write(p, x):
    """Persist the supplied artifact according to this experiment’s output format.

    Args:
        p: Local path or input record, as used below.
        x: Input to the operation; see its use in the implementation."""
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')

def iou(a, b):
    """Compute overlap for the boxes or masks using this module’s convention.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: [2], [0], [3], [1].
        b: Second operand or bounding-box input, as used below. Accesses: [2], [0], [3], [1].

    Returns:
        computed result. See the branches below for exact values."""
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = x * y
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return float(i / u) if u > 0 else 0.0

def match(rr, boxes):
    """Implement the match operation in this experiment.

    Args:
        rr: Evaluation or output records.
        boxes: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    a = np.asarray([[iou(r['bbox'], b) for b in boxes] for r in rr], dtype=float).reshape(len(rr), len(boxes))
    out = []
    for i, r in enumerate(rr):
        if not len(boxes):
            out.append({'status': 'NO_DETECTION', 'best_iou': 0.0})
            continue
        j = int(a[i].argmax())
        v = float(a[i, j])
        row_gap = v - max((float(a[i, k]) for k in range(len(boxes)) if k != j), default=0.0)
        col_gap = v - max((float(a[k, j]) for k in range(len(rr)) if k != i), default=0.0)
        ok = v >= MIN_IOU and row_gap >= GAP and (col_gap >= GAP) and (int(a[:, j].argmax()) == i)
        out.append({'status': 'MATCH' if ok else 'AMBIGUOUS_OR_LOW_IOU', 'best_iou': v, 'row_gap': row_gap, 'col_gap': col_gap, 'index': j if ok else None})
    return out

def predict(r, m, labels, scores):
    """Obtain a prediction using the supplied inputs and configured model or rules.

    Args:
        r: Input to the operation; see its use in the implementation. Accesses: ['clip_category'], ['clip_ranks'].
        m: Failure message or metric input, as used below. Accesses: .get.
        labels: Input to the operation; see its use in the implementation.
        scores: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    base = r['clip_category']
    rank = r['clip_ranks']
    out = {'clip': base, 'matched_seg': None, 'seg_fallback': base, 'guard': base}
    j = m.get('index')
    if j is None:
        return out
    cat = CATS[int(labels[j]) - 1]
    score = float(scores[j])
    out['matched_seg'] = cat
    out['seg_fallback'] = cat
    out['seg_score'] = score
    if score >= MIN_SCORE and cat in [x['label'] for x in rank[:3]] and (rank[0]['cosine'] - rank[1]['cosine'] <= CLIP_GAP):
        out['guard'] = cat
    return out

def frozen():
    """Load or verify the frozen assets used as the comparison reference.

    Returns:
        2-element tuple. See the branches below for exact values."""
    for n, h in read(R / 'lock.json').items():
        need(fs(R / n) == h, 'REFERENCE_DRIFT:' + n)
    rr = read(R / 'rows.json')
    cfg = read(R / 'config.json')
    need(len(rr) == len({r['id'] for r in rr}) == 139 and len({r['image_sha256'] for r in rr}) == 58, 'COUNTS')
    for r in rr:
        ranks = r['clip_ranks']
        need(len(ranks) == 8 and {x['label'] for x in ranks} == set(CATS) and (ranks[0]['label'] == r['clip_category']) and all((math.isfinite(x['cosine']) for x in ranks)) and all((a['cosine'] >= b['cosine'] for a, b in zip(ranks, ranks[1:]))), 'RANK_DRIFT')
        need(len(r['bbox']) == 4 and all((math.isfinite(x) for x in r['bbox'])) and (r['bbox'][2] > r['bbox'][0]) and (r['bbox'][3] > r['bbox'][1]), 'BAD_BOX')
    gt = [r for r in rr if r['gt']['category'] is not None]
    need(len(gt) == 117 and sum((r['gt']['category'] == r['clip_category'] for r in gt)) == 78 and (sum((r['gt']['category'] == r['v5_category'] for r in gt)) == 79), 'BASELINE_DRIFT')
    return (rr, cfg)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    rr, cfg = frozen()
    a = [{'bbox': [0, 0, 10, 10]}, {'bbox': [20, 20, 30, 30]}]
    m = match(a, [[0, 0, 10, 10], [20, 20, 30, 30]])
    need([x['index'] for x in m] == [0, 1], 'MATCH_TEST')
    need(all((x['status'] != 'MATCH' for x in match([a[0], a[0]], [[0, 0, 10, 10]]))), 'DUPLICATE_TEST')
    need(match(a, [])[0]['status'] == 'NO_DETECTION', 'EMPTY_TEST')
    need(match(a, [[0, 0, 10, 10], [0, 0, 10, 10]])[0]['status'] != 'MATCH', 'PRED_TIE_TEST')
    r = {'clip_category': 'top', 'clip_ranks': [{'label': 'top', 'cosine': 0.3}, {'label': 'pants', 'cosine': 0.295}, {'label': 'skirt', 'cosine': 0.29}]}
    need(predict(r, m[0], [2, 1], [0.9, 0.9])['guard'] == 'pants', 'GUARD_TEST')
    need(predict(r, m[0], [2, 1], [0.6, 0.9])['guard'] == 'top', 'SCORE_GATE')
    print('V72_CATEGORY_SELFTEST_PASS 139 historical rows, 58 sources, CPU match tests')

def preflight(rr, cfg):
    """Check prerequisites, frozen inputs and runtime conditions before execution.

    Args:
        rr: Evaluation or output records.
        cfg: Input to the operation; see its use in the implementation. Accesses: ['checkpoint'], ['checkpoint_sha256'], ['source_dir'], ['factory'].

    Returns:
        `grouped`. See the branches below for exact values."""
    ck = Path(cfg['checkpoint'])
    need(ck.is_file(), 'CHECKPOINT_MISSING:' + str(ck))
    need(fs(ck) == cfg['checkpoint_sha256'], 'CHECKPOINT_DRIFT')
    cvp = Path(cfg['source_dir']) / 'common_v9.py'
    need(cvp.is_file() and fs(cvp) == cfg['factory']['common_v9_sha256'], 'FACTORY_DRIFT')
    grouped = collections.defaultdict(list)
    for r in rr:
        grouped[r['image_sha256']].append(r)
    for key, rs in grouped.items():
        for path in {r['image_path'] for r in rs}:
            need(Path(path).is_file(), 'SOURCE_MISSING:' + path)
            need(fs(path) == key, 'SOURCE_DRIFT:' + path)
        with Image.open(rs[0]['image_path']) as im:
            im = im.convert('RGB')
        w, h = im.size
        for r in rs:
            x1, y1, x2, y2 = r['bbox']
            need(0 <= x1 < x2 <= w + 0.001 and 0 <= y1 < y2 <= h + 0.001, 'BAD_BOX:' + r['id'])
            dx = 0.1 * (x2 - x1)
            dy = 0.1 * (y2 - y1)
            bb = (max(0, math.floor(x1 - dx)), max(0, math.floor(y1 - dy)), min(w, math.ceil(x2 + dx)), min(h, math.ceil(y2 + dy)))
            need(hashlib.sha256(im.crop(bb).tobytes()).hexdigest() == r['roi_rgb_sha256'], 'ROI_DRIFT:' + r['id'])
    print('V72_PREFLIGHT_PASS 58 sources, 139 ROI hashes and frozen checkpoint', flush=True)
    return grouped

def summarize(rows):
    """Aggregate per-record evidence using this experiment’s grouping rules.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""
    valid = [r for r in rows if r['gt']['category'] is not None]
    matched = [r for r in valid if r['match']['status'] == 'MATCH']
    report = {}
    for key in ('clip', 'seg_fallback', 'guard'):
        pred = lambda r: r['pred'][key]
        right = sum((pred(r) == r['gt']['category'] for r in valid))
        complete = [r for r in rows if all((r['gt'][f] is not None for f in ('category', 'primary_color', 'pattern')))]
        joint = sum((pred(r) == r['gt']['category'] and r['joint_color'] == r['gt']['primary_color'] and (r['joint_pattern'] == r['gt']['pattern']) for r in complete))
        report[key] = {'n': len(valid), 'correct': right, 'accuracy': right / len(valid), 'fixed': sum((r['pred']['clip'] != r['gt']['category'] and pred(r) == r['gt']['category'] for r in valid)), 'regressed': sum((r['pred']['clip'] == r['gt']['category'] and pred(r) != r['gt']['category'] for r in valid)), 'changes_all': sum((pred(r) != r['pred']['clip'] for r in rows)), 'joint_n': len(complete), 'joint_correct': joint, 'per_class': {c: {'n': sum((r['gt']['category'] == c for r in valid)), 'correct': sum((r['gt']['category'] == c and pred(r) == c for r in valid))} for c in CATS}}
    return {'methods': report, 'match_status': dict(collections.Counter((r['match']['status'] for r in rows))), 'scored_matched': len(matched), 'matched_clip_correct': sum((r['pred']['clip'] == r['gt']['category'] for r in matched)), 'matched_seg_correct': sum((r['pred']['matched_seg'] == r['gt']['category'] for r in matched))}

def live(a):
    """Execute the experiment’s live inference path; do not interpret it as formal acceptance.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .allow_live_gpu, .confirm_data_authorization."""
    need(a.allow_live_gpu and a.confirm_data_authorization, 'CONFIRMATIONS_REQUIRED')
    rr, cfg = frozen()
    groups = preflight(rr, cfg)
    import torch, torchvision
    need(torch.cuda.is_available() and torch.__version__ == cfg['torch'] and (torchvision.__version__ == cfg['torchvision']), 'SEG_ENV_DRIFT')
    need(torch.cuda.mem_get_info()[0] >= 4 * 1024 ** 3, 'GPU_FREE_LT_4GIB')
    sys.path.insert(0, cfg['source_dir'])
    import common_v9 as cv
    need(fs(cv.__file__) == cfg['factory']['common_v9_sha256'] and cv.MODEL_FACTORY_SHA == cfg['factory']['source_factory_sha256'], 'FACTORY_DRIFT')
    cv.check_v5()
    sys.path.insert(0, str(cv.SRC))
    from fashion_multimodal_analysis.segmentation.modeling import build_evaluation_model
    from fashion_multimodal_analysis.evaluation.runtime import predict_timed
    from fashion_multimodal_analysis.common.schema import ID_TO_CLASS
    need({int(k): v for k, v in ID_TO_CLASS.items()} == {i + 1: c for i, c in enumerate(CATS)}, 'CLASS_MAP_DRIFT')
    cp = torch.load(cfg['checkpoint'], map_location='cpu', weights_only=False)
    need([int(cp['args']['min_size']), int(cp['args']['max_size'])] == cfg['geometry'], 'GEOMETRY_DRIFT')
    model = build_evaluation_model(*cfg['geometry'])
    model.load_state_dict(cp['model_state_dict'], strict=True)
    del cp
    model = model.cuda().eval()
    device = torch.device('cuda')
    rows = []
    lat = []
    t = time.perf_counter()
    with torch.inference_mode():
        with Image.open(rr[0]['image_path']) as im:
            first = im.convert('RGB')
        for _ in range(10):
            predict_timed(first, model, device, 0.4, 0.5)
        for k, rs in groups.items():
            with Image.open(rs[0]['image_path']) as im:
                im = im.convert('RGB')
            boxes, labels, scores, masks, ms = predict_timed(im, model, device, 0.4, 0.5)
            boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
            labels = np.asarray(labels, dtype=int)
            scores = np.asarray(scores, dtype=float)
            need(len(boxes) == len(labels) == len(scores) and np.isfinite(boxes).all() and np.isfinite(scores).all() and all((1 <= int(x) <= 8 for x in labels)), 'PRED_INVALID')
            lat.append(float(ms))
            for r, m in zip(rs, match(rs, boxes)):
                p = predict(r, m, labels, scores)
                j = m.get('index')
                rows.append({'id': r['id'], 'source_sha256': k, 'gt': r['gt'], 'joint_color': r['joint_color'], 'joint_pattern': r['joint_pattern'], 'match': m, 'pred': p, 'matched_bbox': boxes[j].tolist() if j is not None else None, 'clip_ranks': r['clip_ranks'], 'v5_category': r['v5_category']})
            if len(lat) % 10 == 0:
                print('V72 images', len(lat), '/', len(groups), flush=True)
    need(len(rows) == 139 and len({r['id'] for r in rows}) == 139, 'RESULT_COUNT')
    s = summarize(rows)
    s.update({'status': 'LIVE_SEG_HISTORICAL_CLIP_SHADOW_NOT_ACCEPTANCE', 'checkpoint_sha256': cfg['checkpoint_sha256'], 'reference_sha256': fs(R / 'rows.json'), 'image_count': len(lat), 'roi_count': len(rows), 'seg_mean_ms': statistics.mean(lat), 'seg_p95_ms': sorted(lat)[math.ceil(0.95 * len(lat)) - 1], 'elapsed_s': time.perf_counter() - t, 'thresholds': {'iou': MIN_IOU, 'mutual_gap': GAP, 'seg_score': MIN_SCORE, 'clip_margin_max': CLIP_GAP, 'clip_topk': 3}, 'publish_allowed': False, 'limitations': ['Live segmentation, frozen historical CLIP scores and offline color/pattern outputs; not integrated live end-to-end.', 'Matching to historical predicted ROI, not to independently verified GT boxes; category-free conservative geometry only.', 'Historical DEV60, no independent holdout access.', 'No timing for joint CLIP + segmentation, only per-image segmentation.']})
    write(O / 'V72_ROWS.json', rows)
    write(O / 'V72_SUMMARY.json', s)
    print(json.dumps(s, ensure_ascii=False, indent=2))

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / 'PRD32_1125_V72_CATEGORY_BINDING_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.glob('*.json')):
            z.write(f, f.name)
        z.write(H / 'v72_category.py', 'v72_category.py')
        z.write(R / 'lock.json', 'reference_lock.json')
    with zipfile.ZipFile(dest) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    print(dest)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['selftest', 'preflight', 'live', 'pack'], required=True)
    ap.add_argument('--allow-live-gpu', action='store_true')
    ap.add_argument('--confirm-data-authorization', action='store_true')
    a = ap.parse_args()
    O.mkdir(exist_ok=True)
    if a.phase == 'selftest':
        selftest()
    elif a.phase == 'preflight':
        preflight(*frozen())
    elif a.phase == 'pack':
        pack()
    else:
        need(not (O / 'V72_SUMMARY.json').exists(), 'PRESERVE_PRIOR_RESULT')
        try:
            selftest()
            live(a)
            pack()
        except Exception as e:
            write(O / 'V72_BLOCKER.json', {'error': str(e), 'traceback': traceback.format_exc()})
            pack()
            raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L23: Unique mutual maximum and minimum separation on both sides; no category or GT used.
# Original L49: Verify source images and exact historical padded ROI bytes before model load.
