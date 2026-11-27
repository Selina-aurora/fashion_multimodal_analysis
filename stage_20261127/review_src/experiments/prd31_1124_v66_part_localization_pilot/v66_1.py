# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Read-only V66 checkpoint replay and threshold diagnostic on frozen Dev."""
import argparse, collections, math, statistics, traceback, zipfile
from pathlib import Path
import numpy as np
import v66 as base
H = base.H
O = H / 'output_v66_1'
O.mkdir(exist_ok=True)
TH = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7]
EXPECTED_PLAN = '0869135fc6b233e7cf24571a558f8b626cc5c2bff401b93a932847b743a561b5'
EXPECTED_CK = 'aa08dd239e5fd5a5800f1ae782fca5335aa804b9cba147247f347d72debccc9b'

def key(r):
    """Construct the record identity used for joins or paired comparisons.

    Args:
        r: Input to the operation; see its use in the implementation. Accesses: ['image_sha256'], ['parent_id'], ['category'], ['part_ids'].

    Returns:
        4-element tuple. See the branches below for exact values."""
    return (r['image_sha256'], r['parent_id'], r['category'], tuple(r['part_ids']))

def evaluate(prob, box, gt, gt_bbox, supported):
    """Evaluate the specified candidate using the current experiment’s metric definitions.

    Args:
        prob: Input to the operation; see its use in the implementation.
        box: Input to the operation; see its use in the implementation.
        gt: Input to the operation; see its use in the implementation. Accesses: .sum.
        gt_bbox: Input to the operation; see its use in the implementation.
        supported: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    x, y, X, Y = box
    g = gt[y:Y, x:X]
    total = int(gt.sum())
    out = []
    for t in TH:
        m = prob >= t if supported else np.zeros_like(prob, dtype=bool)
        m = base.resize_mask(m, (X - x, Y - y))
        b = base.bbox(m)
        pb = None if b is None else [b[0] + x, b[1] + y, b[2] + x, b[3] + y]
        inter = int(np.logical_and(m, g).sum())
        union = int(m.sum()) + total - inter
        bi = base.boxiou(pb, gt_bbox)
        out.append({'threshold': t, 'pred_bbox': pb, 'bbox_iou': bi, 'mask_iou': inter / max(1, union), 'success': bi >= 0.5, 'pred_pixels': int(m.sum())})
    return out

def stats(rows):
    """Compute statistics for the supplied evaluation records.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        None, mapping. See the branches below for exact values."""
    n = len(rows)
    if not n:
        return None
    result = []
    for i, t in enumerate(TH):
        a = [r['sweep'][i] for r in rows]
        hits = sum((x['success'] for x in a))
        empty = sum((x['pred_bbox'] is None for x in a))
        result.append({'threshold': t, 'n': n, 'correct': hits, 'bbox50_accuracy': hits / n, 'empty': empty, 'empty_rate': empty / n, 'mask_iou_mean': statistics.mean((x['mask_iou'] for x in a)), 'bbox_iou_mean': statistics.mean((x['bbox_iou'] for x in a))})
    best = max(result, key=lambda x: (x['correct'], x['mask_iou_mean'], -abs(x['threshold'] - 0.5)))
    return {'n': n, 'sweep': result, 'best_dev_threshold': best, 'oracle_per_query_bbox50': sum((any((x['success'] for x in r['sweep'])) for r in rows)) / n, 'baseline_empty_recovered_at_best': sum((r['sweep'][TH.index(0.5)]['pred_bbox'] is None and r['sweep'][TH.index(best['threshold'])]['success'] for r in rows))}

def area_bin(a):
    """Implement the area bin operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below.

    Returns:
        computed result. See the branches below for exact values."""
    return 'lt_0.1pct' if a < 0.001 else '0.1_to_1pct' if a < 0.01 else '1_to_5pct' if a < 0.05 else 'ge_5pct'

def run(allow, auth):
    """Execute the experiment procedure defined by this module.

    Args:
        allow: Input to the operation; see its use in the implementation.
        auth: Input to the operation; see its use in the implementation."""
    base.need(allow and auth, 'GPU_AND_DATA_AUTHORIZATION_REQUIRED')
    p = base.frozen()
    planfile = base.O / 'PLAN.json'
    ckfile = base.O / 'checkpoint_v66.pth'
    oldfile = base.O / 'SUMMARY.json'
    for f in (planfile, ckfile, oldfile):
        base.need(f.is_file(), 'MISSING:' + str(f))
    plan = base.read(planfile)
    prep = base.read(base.O / 'PREP.json')
    old = base.read(oldfile)
    base.need(base.sha(planfile) == EXPECTED_PLAN == prep['plan_sha256'] == old['plan_sha256'], 'PLAN_HASH')
    base.need(base.sha(ckfile) == EXPECTED_CK == old['checkpoint_sha256'], 'CHECKPOINT_HASH')
    base.need(plan['source_plan_sha256'] == base.sha(base.R / 'V65_1_PLAN.json'), 'SOURCE_PLAN_HASH')
    base.need(old['authorization_user_attested'], 'PRIOR_AUTH_MISSING')
    import torch
    base.need(torch.cuda.is_available(), 'CUDA_REQUIRED')
    ck = torch.load(ckfile, map_location='cpu', weights_only=True)
    base.need(ck['plan_sha256'] == EXPECTED_PLAN and ck['size'] == base.S and (ck['classes'] == plan['names']), 'CHECKPOINT_METADATA')
    nums = ck['train_counts']
    base.need(len(nums) == base.K and dict(zip(map(str, base.IDS), nums)) == old['train_counts'], 'TRAIN_COUNTS')
    model = base.build(torch)
    model.load_state_dict(ck['model'], strict=True)
    model = model.cuda().eval()
    ap = Path(p['annotation_path'])
    base.need(base.sha(ap) == p['annotation_sha256'] == plan['annotation_sha256'], 'ANN_HASH')
    anns = {int(a['id']): a for a in base.read(ap)['annotations']}
    imgs = {x['image_id']: x for x in p['images']}
    dev = [r for r in plan['cases'] if r['split'] == 'dev']
    oldrows = {key(r): r for r in old['records']}
    base.need(len(dev) == 441 and len(oldrows) == len(old['records']) == 908, 'DEV_SIZE')
    base.need(not {r['image_sha256'] for r in dev} & {r['image_sha256'] for r in plan['cases'] if r['split'] == 'train'}, 'SPLIT_LEAK')
    rows = []
    mismatch = []
    with zipfile.ZipFile(p['source_archive']) as z, torch.inference_mode():
        for i, r in enumerate(dev):
            src = imgs[r['image_id']]
            base.need(src['split'] == 'dev' and src['image_sha256'] == r['image_sha256'], 'SOURCE_DRIFT')
            im = base.input_image(src, z)
            w, h = im.size
            parent = base.decode(anns[r['parent_id']]['segmentation'], w, h) > 0
            box = r['box']
            base.need(base.crop_box(parent) == box, 'PARENT_BOX_DRIFT')
            x, y, X, Y = box
            inp = torch.from_numpy(base.tensor_input(im, parent, box)).cuda().float()[None] / 255.0
            probs = model(inp)[0].sigmoid().cpu().numpy()
            base.need(np.isfinite(probs).all(), 'NONFINITE_PROBS')
            for q in r['queries']:
                c = q['category'] - 27
                supported = bool(nums[c])
                gt = np.logical_or.reduce([base.decode(anns[k]['segmentation'], w, h) > 0 for k in q['part_ids']])
                base.need(base.bbox(gt) == q['bbox'] and int(gt.sum()) == q['pixels'], 'GT_DRIFT')
                pr = probs[c]
                small = base.resize_mask(gt[y:Y, x:X], (base.S, base.S))
                fg = pr[small]
                bg = pr[~small]
                area = int(gt[y:Y, x:X].sum()) / ((X - x) * (Y - y))
                rec = {'image_sha256': r['image_sha256'], 'parent_id': r['parent_id'], 'category': q['category'], 'part_ids': q['part_ids'], 'supported': supported, 'area_fraction': area, 'area_bin': area_bin(area), 'resized_gt_pixels': int(small.sum()), 'prob_max': float(pr.max()) if supported else None, 'fg_mean': float(fg.mean()) if supported and fg.size else None, 'bg_mean': float(bg.mean()) if supported and bg.size else None, 'fg_p95': float(np.quantile(fg, 0.95)) if supported and fg.size else None, 'bg_p95': float(np.quantile(bg, 0.95)) if supported and bg.size else None, 'sweep': evaluate(pr, box, gt, q['bbox'], supported)}
                k = key(rec)
                base.need(k in oldrows, 'BASELINE_KEY_MISSING')
                b = oldrows[k]
                a = rec['sweep'][TH.index(0.5)]
                if a['pred_bbox'] != b['pred_bbox'] or abs(a['bbox_iou'] - b['bbox_iou']) > 1e-08 or abs(a['mask_iou'] - b['mask_iou']) > 1e-08 or (a['success'] != b['success']) or (supported != b['supported']):
                    mismatch.append({'key': list(k), 'original': {f: b[f] for f in ('pred_bbox', 'bbox_iou', 'mask_iou', 'success', 'supported')}, 'replay': a})
                rows.append(rec)
            if (i + 1) % 50 == 0:
                print('replay', i + 1, '/', len(dev), flush=True)
    base.need(len(rows) == 908 and len({key(r) for r in rows}) == 908 and ({key(r) for r in rows} == set(oldrows)), 'DEV_KEYS')
    base.write(O / 'REPLAY_CHECK.json', {'status': 'PASS' if not mismatch else 'FAIL', 'n': len(rows), 'mismatch_count': len(mismatch), 'mismatches': mismatch, 'expected_baseline_correct': 177, 'observed_baseline_correct': sum((r['sweep'][TH.index(0.5)]['success'] for r in rows))})
    base.need(not mismatch, 'BASELINE_REPLAY_MISMATCH: see REPLAY_CHECK.json')
    base.write(O / 'RECORDS.json', rows)
    base.write(O / 'SUMMARY.json', {'status': 'DIAGNOSTIC_ONLY', 'plan_sha256': EXPECTED_PLAN, 'checkpoint_sha256': EXPECTED_CK, 'device': torch.cuda.get_device_name(), 'thresholds': TH, 'overall': stats(rows), 'supported_only': stats([r for r in rows if r['supported']]), 'per_class': {plan['names'][str(c)]: stats([r for r in rows if r['category'] == c]) for c in base.IDS}, 'per_area_bin': {b: stats([r for r in rows if r['area_bin'] == b]) for b in sorted({r['area_bin'] for r in rows})}, 'limits': ['Dev threshold selection is exploratory; no holdout or formal acceptance', 'unsupported classes remain empty at every threshold', 'GT parent masks; positive queries only', 'no latency claim from shared forward and multi-threshold diagnostic', 'oracle per-query is an optimistic upper bound, not a deployable policy']})
    print('V66.1_COMPLETE', stats(rows)['best_dev_threshold'], flush=True)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    base.selftest()
    g = np.zeros((40, 50), bool)
    g[10:20, 12:22] = 1
    box = [2, 0, 42, 40]
    p = np.zeros((40, 40), np.float32)
    p[10:20, 10:20] = 0.3
    a = evaluate(p, box, g, base.bbox(g), True)
    base.need(a[TH.index(0.2)]['mask_iou'] == 1 and a[TH.index(0.5)]['pred_bbox'] is None, 'THRESHOLD_TEST')
    base.need(all((x['pred_bbox'] is None for x in evaluate(p, box, g, base.bbox(g), False))), 'UNSUPPORTED_TEST')
    print('V66.1_SELFTEST_PASS')

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / 'PRD31_1124_V66_1_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.glob('*.json')):
            z.write(f, f.relative_to(H))
    with zipfile.ZipFile(dest) as z:
        base.need(z.testzip() is None, 'ZIP_CRC')
    print(dest)
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--phase', required=True, choices=['selftest', 'eval', 'pack'])
    a.add_argument('--allow-live-gpu', action='store_true')
    a.add_argument('--confirm-data-authorization', action='store_true')
    args = a.parse_args()
    try:
        if args.phase == 'eval':
            for f in O.glob('*.json'):
                f.unlink()
            run(args.allow_live_gpu, args.confirm_data_authorization)
        elif args.phase == 'selftest':
            selftest()
        else:
            pack()
    except Exception as e:
        base.write(O / 'BLOCKER.json', {'phase': args.phase, 'error': str(e), 'traceback': traceback.format_exc()})
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
