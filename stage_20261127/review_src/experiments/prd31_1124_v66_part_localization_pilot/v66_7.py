# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Read-only V66.7 component and parent-boundary diagnostic on frozen positive Dev."""
import argparse, collections, statistics, math, time, traceback, zipfile
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
O = H / 'output_v66_7'
PRE = H / 'output_v66_5'
REF = '62793d786eeea15a61bfff7274aa368c6541cba3e49650aea2b012a1bf23ec04'
PLAN = '0869135fc6b233e7cf24571a558f8b626cc5c2bff401b93a932847b743a561b5'
TH = 0.4
ARMS = ('baseline', 'component_area', 'component_peak', 'parent_dilate2', 'area_parent')

def need(ok, msg):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        ok: Input to the operation; see its use in the implementation.
        msg: Input to the operation; see its use in the implementation.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not ok:
        raise RuntimeError(msg)

def label_fallback(mask):
    """Implement the label fallback operation in this experiment.

    Args:
        mask: Input to the operation; see its use in the implementation. Accesses: .shape.

    Returns:
        2-element tuple. See the branches below for exact values."""
    lab = np.zeros(mask.shape, np.int32)
    n = 0
    h, w = mask.shape
    for y, x in zip(*np.where(mask)):
        if lab[y, x]:
            continue
        n += 1
        lab[y, x] = n
        q = [(int(y), int(x))]
        while q:
            yy, xx = q.pop()
            for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
                a, c = (yy + dy, xx + dx)
                if 0 <= a < h and 0 <= c < w and mask[a, c] and (not lab[a, c]):
                    lab[a, c] = n
                    q.append((a, c))
    return (lab, n)

def label(mask):
    """Implement the label operation in this experiment.

    Args:
        mask: Input to the operation; see its use in the implementation.

    Returns:
        result of label_fallback, result of fn. See the branches below for exact values."""
    try:
        from scipy.ndimage import label as fn
    except ImportError:
        return label_fallback(mask)
    return fn(mask, structure=np.ones((3, 3), dtype=np.uint8))

def dilate(mask, r=2):
    """Implement the dilate operation in this experiment.

    Args:
        mask: Input to the operation; see its use in the implementation. Accesses: .shape.
        r: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    h, w = mask.shape
    p = np.pad(mask, r, constant_values=False)
    out = np.zeros_like(mask, dtype=bool)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out |= p[dy:dy + h, dx:dx + w]
    return out

def apply(prob, parent, arm):
    """Implement the apply operation in this experiment.

    Args:
        prob: Input to the operation; see its use in the implementation.
        parent: Input to the operation; see its use in the implementation.
        arm: Declared comparison arm.

    Returns:
        `m`, computed result. See the branches below for exact values."""
    m = prob >= TH
    if arm == 'baseline':
        return m
    if arm == 'parent_dilate2':
        return m & dilate(parent)
    need(arm in ('component_area', 'component_peak', 'area_parent'), 'UNKNOWN_ARM')
    if arm == 'area_parent':
        m = m & dilate(parent)
    lab, n = label(m)
    if n == 0:
        return m
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    sizes[0] = 0
    if arm in ('component_area', 'area_parent'):
        keep = sizes >= max(3, math.ceil(0.05 * int(sizes.max())))
        keep[0] = False
        if not keep.any():
            keep[int(sizes.argmax())] = True
    else:
        peaks = np.full(n + 1, -np.inf)
        np.maximum.at(peaks, lab[m], prob[m])
        keep = peaks >= 0.65
        keep[0] = False
        if not keep.any():
            keep[int(peaks.argmax())] = True
    return keep[lab]

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    p = np.zeros((20, 20), np.float32)
    p[3:7, 3:7] = 0.9
    p[10:14, 10:14] = 0.8
    p[18, 18] = 0.5
    par = np.ones_like(p, bool)
    need(apply(p, par, 'baseline').sum() == 33, 'BASELINE')
    for a in ('component_area', 'component_peak', 'area_parent'):
        out = apply(p, par, a)
        need(out.sum() == 32 and out[3, 3] and out[10, 10] and (not out[18, 18]), 'MULTIPART_' + a)
    par[:] = False
    par[3:7, 3:7] = True
    need(apply(p, par, 'parent_dilate2').sum() == 16, 'PARENT_CLIP')
    p[:] = 0
    need(all((not apply(p, par, a).any() for a in ARMS)), 'EMPTY')
    p[19, 19] = 0.5
    need(apply(p, par, 'component_area').sum() == 1 and apply(p, par, 'component_peak').sum() == 1, 'TINY_FALLBACK')
    diagonal = np.eye(4, dtype=bool)
    need(label_fallback(diagonal)[1] == 1 and label(diagonal)[1] == 1, '8_CONNECTIVITY')
    print('V66.7_SELFTEST_PASS')

def metrics(b, m, box, gt, gt_bbox):
    """Implement the metrics operation in this experiment.

    Args:
        b: Second operand or bounding-box input, as used below. Accesses: .resize_mask, .bbox, .boxiou.
        m: Failure message or metric input, as used below. Accesses: .sum.
        box: Input to the operation; see its use in the implementation.
        gt: Input to the operation; see its use in the implementation. Accesses: .sum.
        gt_bbox: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""
    x, y, X, Y = box
    m = b.resize_mask(m, (X - x, Y - y))
    bb = b.bbox(m)
    pb = None if bb is None else [bb[0] + x, bb[1] + y, bb[2] + x, bb[3] + y]
    inter = int((m & gt[y:Y, x:X]).sum())
    union = int(m.sum()) + int(gt.sum()) - inter
    bi = b.boxiou(pb, gt_bbox)
    return {'pred_bbox': pb, 'bbox_iou': bi, 'mask_iou': inter / max(1, union), 'success': bi >= 0.5, 'pred_pixels': int(m.sum())}

def summarize(rows):
    """Aggregate per-record evidence using this experiment’s grouping rules.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    n = len(rows)
    out = {}
    for a in ARMS:
        r = [x['arms'][a] for x in rows]
        c = sum((x['success'] for x in r))
        vals = sorted((x['postprocess_ms'] for x in r if x['postprocess_ms'] is not None))
        out[a] = {'n': n, 'correct': c, 'bbox50_accuracy': c / n, 'empty': sum((x['pred_bbox'] is None for x in r)), 'mask_iou_mean': statistics.mean((x['mask_iou'] for x in r)), 'fixed_failures': sum((not x['arms']['baseline']['success'] and x['arms'][a]['success'] for x in rows)), 'new_failures': sum((x['arms']['baseline']['success'] and (not x['arms'][a]['success']) for x in rows)), 'postprocess_cpu_ms_mean': statistics.mean(vals) if vals else None, 'postprocess_cpu_ms_p95': vals[math.ceil(0.95 * len(vals)) - 1] if vals else None}
    return out

def run(args):
    """Execute the experiment procedure defined by this module.

    Args:
        args: Input to the operation; see its use in the implementation. Accesses: .allow_live_gpu, .confirm_data_authorization."""
    import torch
    import v66 as b
    import v66_1 as d
    import v66_4 as v
    need(args.allow_live_gpu and args.confirm_data_authorization and torch.cuda.is_available(), 'GPU_AND_DATA_AUTHORIZATION_REQUIRED')
    need(not (O / 'SUMMARY.json').exists(), 'OUTPUT_EXISTS: rename output_v66_7 before rerun')
    O.mkdir(exist_ok=True)
    b.S = 160
    p = b.frozen()
    pf = b.O / 'PLAN.json'
    plan = b.read(pf)
    old = b.read(b.O / 'SUMMARY.json')
    prev = b.read(PRE / 'SUMMARY.json')
    ckfile = PRE / 'epoch_7.pth'
    need(b.sha(pf) == PLAN == old['plan_sha256'] == prev['plan_sha256'], 'PLAN_HASH')
    need(old['authorization_user_attested'] and prev['status'] == 'DIAGNOSTIC_ONLY' and (prev['latency_replay_status'] == 'PASS'), 'REFERENCE_STATE')
    need(b.sha(ckfile) == REF == prev['checkpoints']['epoch_7']['checkpoint_sha256'], 'CK_HASH')
    need(b.sha(p['annotation_path']) == p['annotation_sha256'] == plan['annotation_sha256'], 'ANN_HASH')
    need(plan['source_plan_sha256'] == b.sha(b.R / 'V65_1_PLAN.json'), 'SOURCE_PLAN')
    need(not {r['image_sha256'] for r in plan['cases'] if r['split'] == 'train'} & {r['image_sha256'] for r in plan['cases'] if r['split'] == 'dev'}, 'SPLIT_LEAK')
    ck = torch.load(ckfile, map_location='cpu', weights_only=True)
    nums = ck['train_counts']
    need(ck['epochs'] == 7 and ck['plan_sha256'] == PLAN and (ck['size'] == 160) and (ck['classes'] == plan['names']) and (dict(zip(map(str, b.IDS), nums)) == old['train_counts']) and (sum(nums) == 2484), 'CK_META')
    refs = {d.key(x): x for x in b.read(PRE / 'epoch_7_RECORDS.json')}
    need(len(refs) == 908 and set(refs) == {d.key(x) for x in old['records']}, 'REF_KEYS')
    model = v.build(torch)
    model.load_state_dict(ck['model'], strict=True)
    model = model.cuda().eval()
    anns = {int(q['id']): q for q in b.read(p['annotation_path'])['annotations']}
    imgs = {x['image_id']: x for x in p['images']}
    rows = []
    mismatches = []
    label(np.eye(8, dtype=bool))
    print('V66.7 GPU replay', flush=True)
    with zipfile.ZipFile(p['source_archive']) as z, torch.inference_mode():
        dev = [r for r in plan['cases'] if r['split'] == 'dev']
        need(len(dev) == 441, 'DEV_SIZE')
        for i, r in enumerate(dev):
            src = imgs[r['image_id']]
            need(src['split'] == 'dev' and src['image_sha256'] == r['image_sha256'], 'SOURCE_DRIFT')
            im = b.input_image(src, z)
            w, h = im.size
            parent = b.decode(anns[r['parent_id']]['segmentation'], w, h) > 0
            box = r['box']
            need(b.crop_box(parent) == box, 'PARENT_DRIFT')
            x, y, X, Y = box
            inp = torch.from_numpy(b.tensor_input(im, parent, box)).cuda().float()[None] / 255.0
            probs = model(inp)[0].sigmoid().cpu().numpy()
            need(np.isfinite(probs).all(), 'NONFINITE')
            par = b.resize_mask(parent[y:Y, x:X], (160, 160))
            for q in r['queries']:
                c = q['category'] - 27
                supported = bool(nums[c])
                gt = np.logical_or.reduce([b.decode(anns[k]['segmentation'], w, h) > 0 for k in q['part_ids']])
                need(b.bbox(gt) == q['bbox'] and int(gt.sum()) == q['pixels'], 'GT_DRIFT')
                rec = {'image_sha256': r['image_sha256'], 'parent_id': r['parent_id'], 'category': q['category'], 'part_ids': q['part_ids'], 'supported': supported, 'area_bin': d.area_bin(int(gt[y:Y, x:X].sum()) / ((X - x) * (Y - y))), 'gt_bbox': q['bbox'], 'arms': {}}
                for a in ARMS:
                    start = time.perf_counter()
                    m = apply(probs[c], par, a) if supported else np.zeros((160, 160), bool)
                    ms = (time.perf_counter() - start) * 1000 if supported else None
                    rec['arms'][a] = dict(metrics(b, m, box, gt, q['bbox']), postprocess_ms=ms)
                k = d.key(rec)
                ref = refs[k]['sweep'][d.TH.index(TH)]
                obs = rec['arms']['baseline']
                if rec['supported'] != refs[k]['supported'] or obs['pred_bbox'] != ref['pred_bbox'] or abs(obs['bbox_iou'] - ref['bbox_iou']) > 1e-08 or (abs(obs['mask_iou'] - ref['mask_iou']) > 1e-08) or (obs['success'] != ref['success']):
                    mismatches.append({'key': list(k), 'observed': obs, 'reference': ref})
                rows.append(rec)
            if (i + 1) % 50 == 0:
                print('eval', i + 1, '/', len(dev), flush=True)
    need(len(rows) == 908 and len({d.key(r) for r in rows}) == 908 and ({d.key(r) for r in rows} == set(refs)), 'DEV_KEYS')
    overall = summarize(rows)
    correct = overall['baseline']['correct']
    b.write(O / 'REPLAY_CHECK.json', {'status': 'PASS' if not mismatches and correct == 429 else 'FAIL', 'mismatches': mismatches, 'correct': correct, 'expected': 429})
    need(not mismatches and correct == 429, 'REPLAY_MISMATCH')
    b.write(O / 'RECORDS.json', rows)
    b.write(O / 'SUMMARY.json', {'status': 'DIAGNOSTIC_ONLY', 'plan_sha256': PLAN, 'checkpoint_sha256': REF, 'threshold': TH, 'overall': overall, 'per_class': {plan['names'][str(c)]: summarize([r for r in rows if r['category'] == c]) for c in b.IDS}, 'per_area_bin': {a: summarize([r for r in rows if r['area_bin'] == a]) for a in sorted({r['area_bin'] for r in rows})}, 'by_part_count': {a: summarize([r for r in rows if (len(r['part_ids']) == 1) == (a == 'single')]) for a in ('single', 'multiple')}, 'limits': ['Positive fixed Dev only, not independent holdout', 'GT parent mask supplied; not end-to-end', 'CPU filter time excludes network and coordinate restoration; no full latency claim', 'Component rules chosen for exploratory diagnosis; no GT used in policy', 'Unsupported category remains empty']})
    print('V66.7_COMPLETE', flush=True)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / 'PRD31_1124_V66_7_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.glob('*.json')):
            z.write(f, f.relative_to(H))
    with zipfile.ZipFile(dest) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    print(dest)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=['selftest', 'eval', 'pack'])
    p.add_argument('--allow-live-gpu', action='store_true')
    p.add_argument('--confirm-data-authorization', action='store_true')
    args = p.parse_args()
    try:
        if args.phase == 'selftest':
            selftest()
        elif args.phase == 'eval':
            run(args)
        else:
            pack()
    except Exception as e:
        import json
        O.mkdir(exist_ok=True)
        (O / 'BLOCKER.json').write_text(json.dumps({'phase': args.phase, 'error': str(e), 'traceback': traceback.format_exc()}, ensure_ascii=False, indent=2))
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L96: Warm up component backend outside the measurements.
