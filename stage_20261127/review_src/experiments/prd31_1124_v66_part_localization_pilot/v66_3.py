# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V66.3 controlled 160->320 resolution diagnostic; original files remain read-only."""
import argparse, collections, math, statistics, time, traceback, zipfile
from pathlib import Path
import numpy as np
import v66 as b
import v66_1 as d
import v66_2 as a
H = b.H
O = H / 'output_v66_3'
O.mkdir(exist_ok=True)
SIZE = 320
ARM = 'focal_dice'
REF_CK = '770b69cf26274428653dc559400196980420993da274efca51cf5d16c6208c4b'
FIXED = 0.4

def resize_targets(anns, qs, box, w, h, size):
    """Implement the resize targets operation in this experiment.

    Args:
        anns: Input to the operation; see its use in the implementation.
        qs: Input to the operation; see its use in the implementation.
        box: Input to the operation; see its use in the implementation.
        w: Input to the operation; see its use in the implementation.
        h: Input to the operation; see its use in the implementation.
        size: Input to the operation; see its use in the implementation.

    Returns:
        result of np.stack. See the branches below for exact values."""
    x, y, X, Y = box
    targets = []
    ceilings = []
    for q in qs:
        gt = np.logical_or.reduce([b.decode(anns[k]['segmentation'], w, h) > 0 for k in q['part_ids']])
        b.need(b.bbox(gt) == q['bbox'] and int(gt.sum()) == q['pixels'], 'GT_DRIFT')
        g = gt[y:Y, x:X]
        b.need(int(g.sum()) == q['pixels'], 'CROP_LOSS')
        small = b.resize_mask(g, (size, size))
        targets.append(small.astype('uint8'))
        ceilings.append(small)
    return np.stack(targets)

def prepare_cache(p, plan, anns, imgs):
    """Prepare the derived cache required by the declared resolution experiment.

    Args:
        p: Local path or input record, as used below. Accesses: ['source_archive'].
        plan: Input to the operation; see its use in the implementation. Accesses: ['cases'].
        anns: Input to the operation; see its use in the implementation.
        imgs: Input to the operation; see its use in the implementation.

    Returns:
        3-element tuple. See the branches below for exact values."""
    b.S = SIZE
    cache = O / 'cache320'
    cache.mkdir(exist_ok=True)
    entries = []
    nums = np.zeros(b.K, int)
    manifest = []
    areas = []
    with zipfile.ZipFile(p['source_archive']) as z:
        for i, r in enumerate(plan['cases']):
            old = b.O / r['cache']
            b.need(b.sha(old) == r['cache_sha256'], 'ORIGINAL_CACHE_DRIFT')
            src = imgs[r['image_id']]
            b.need(src['split'] == r['split'] and src['image_sha256'] == r['image_sha256'], 'SOURCE_DRIFT')
            im = b.input_image(src, z)
            w, h = im.size
            parent = b.decode(anns[r['parent_id']]['segmentation'], w, h) > 0
            box = r['box']
            b.need(b.crop_box(parent) == box, 'PARENT_BOX_DRIFT')
            targets = resize_targets(anns, r['queries'], box, w, h, SIZE)
            if r['split'] == 'train':
                dest = cache / f"{r['image_id']}_{r['parent_id']}.npz"
                np.savez_compressed(dest, x=b.tensor_input(im, parent, box), y=targets)
                manifest.append({'file': str(dest.relative_to(O)), 'sha256': b.sha(dest)})
                for j, q in enumerate(r['queries']):
                    b.need(bool(q['resized_positive']) and targets[j].any(), 'TRAIN_TARGET_DRIFT')
                    c = q['category'] - 27
                    entries.append((dest, j, c))
                    nums[c] += 1
            else:
                x, y, X, Y = box
                for j, q in enumerate(r['queries']):
                    gt = np.logical_or.reduce([b.decode(anns[k]['segmentation'], w, h) > 0 for k in q['part_ids']])
                    g = gt[y:Y, x:X]
                    row = {'image_sha256': r['image_sha256'], 'parent_id': r['parent_id'], 'category': q['category'], 'part_ids': q['part_ids'], 'area_bin': d.area_bin(q['pixels'] / ((X - x) * (Y - y)))}
                    for size in (160, SIZE):
                        small = b.resize_mask(g, (size, size))
                        up = b.resize_mask(small, (X - x, Y - y))
                        pb = b.bbox(up)
                        pb = None if pb is None else [pb[0] + x, pb[1] + y, pb[2] + x, pb[3] + y]
                        row[str(size)] = {'resized_pixels': int(small.sum()), 'bbox_iou': b.boxiou(pb, q['bbox']), 'mask_iou': b.iou(up, g)}
                    areas.append(row)
            if (i + 1) % 100 == 0:
                print('cache/GT resize audit', i + 1, '/', len(plan['cases']), flush=True)
    b.need(len(entries) == 2484 and len(areas) == 908 and (len({d.key(r) for r in areas}) == 908), 'COUNTS')
    b.write(O / 'CACHE_MANIFEST.json', manifest)
    b.write(O / 'GT_RESIZE_RECORDS.json', areas)
    return (entries, nums, areas)

def geometry_summary(rows):
    """Implement the geometry summary operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        `result`. See the branches below for exact values."""
    result = {}
    for group in ['all'] + sorted({r['area_bin'] for r in rows}):
        rr = rows if group == 'all' else [r for r in rows if r['area_bin'] == group]
        result[group] = {str(sz): {'n': len(rr), 'empty': sum((r[str(sz)]['resized_pixels'] == 0 for r in rr)), 'bbox50': sum((r[str(sz)]['bbox_iou'] >= 0.5 for r in rr)) / len(rr), 'mask_iou_mean': statistics.mean((r[str(sz)]['mask_iou'] for r in rr))} for sz in (160, SIZE)}
    return result

def timed(torch, model, plan, p, nums, size, anns, imgs):
    """Implement the timed operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .inference_mode, .cuda, .from_numpy.
        model: Model object or model identifier used by the current operation.
        plan: Input to the operation; see its use in the implementation. Accesses: ['cases'].
        p: Local path or input record, as used below. Accesses: ['source_archive'].
        nums: Input to the operation; see its use in the implementation.
        size: Input to the operation; see its use in the implementation.
        anns: Input to the operation; see its use in the implementation.
        imgs: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""
    b.S = size
    rows = []
    warm = False
    with zipfile.ZipFile(p['source_archive']) as z, torch.inference_mode():
        for r in plan['cases']:
            if r['split'] != 'dev':
                continue
            im = b.input_image(imgs[r['image_id']], z)
            w, h = im.size
            parent = b.decode(anns[r['parent_id']]['segmentation'], w, h) > 0
            box = r['box']
            b.need(b.crop_box(parent) == box, 'TIMING_BOX_DRIFT')
            if not warm:
                t = torch.from_numpy(b.tensor_input(im, parent, box)).cuda().float()[None] / 255.0
                for _ in range(20):
                    model(t)
                torch.cuda.synchronize()
                warm = True
            for q in r['queries']:
                c = q['category'] - 27
                torch.cuda.synchronize()
                start = time.perf_counter()
                inp = torch.from_numpy(b.tensor_input(im, parent, box)).cuda().float()[None] / 255.0
                prob = model(inp)[0, c].sigmoid().cpu().numpy()
                mask = prob >= FIXED if nums[c] else np.zeros((size, size), bool)
                pb = b.bbox(b.paste(mask, box, (w, h)))
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                rows.append({'image_sha256': r['image_sha256'], 'parent_id': r['parent_id'], 'category': q['category'], 'part_ids': q['part_ids'], 'supported': bool(nums[c]), 'pred_bbox': pb, 'latency_ms': elapsed})
    b.need(len(rows) == 908 and len({d.key(r) for r in rows}) == 908, 'TIMING_KEYS')
    b.write(O / f'LATENCY_{size}_RECORDS.json', rows)
    vals = [r['latency_ms'] for r in rows if r['supported']]
    return {'n_supported': len(vals), 'mean_ms': statistics.mean(vals), 'p95_ms': sorted(vals)[math.ceil(0.95 * len(vals)) - 1]}

def run(allow, auth):
    """Execute the experiment procedure defined by this module.

    Args:
        allow: Input to the operation; see its use in the implementation.
        auth: Input to the operation; see its use in the implementation."""
    b.need(allow and auth, 'GPU_AND_DATA_AUTHORIZATION_REQUIRED')
    import torch
    b.need(torch.cuda.is_available(), 'CUDA_REQUIRED')
    b.need(not (O / f'{ARM}.pth').exists(), 'CHECKPOINT_EXISTS: preserve previous run')
    p = b.frozen()
    pf = b.O / 'PLAN.json'
    plan = b.read(pf)
    old = b.read(b.O / 'SUMMARY.json')
    prev = b.read(a.O / 'SUMMARY.json')
    ck160 = a.O / f'{ARM}.pth'
    b.need(b.sha(pf) == d.EXPECTED_PLAN == old['plan_sha256'] == prev['plan_sha256'], 'PLAN_HASH')
    b.need(b.sha(b.O / 'checkpoint_v66.pth') == d.EXPECTED_CK == old['checkpoint_sha256'], 'ORIGINAL_CHECKPOINT')
    b.need(old['authorization_user_attested'] and prev['status'] == 'DIAGNOSTIC_ONLY' and (prev['size'] == 160) and (prev['epochs'] == a.EPOCHS == 5), 'REFERENCE_STATE')
    b.need(b.sha(ck160) == REF_CK == prev['arms'][ARM]['checkpoint_sha256'], 'REFERENCE_CK_HASH')
    b.need(prev['comparison'][ARM]['fixed_0.4']['correct'] == 314, 'REFERENCE_METRIC')
    b.need(plan['source_plan_sha256'] == b.sha(b.R / 'V65_1_PLAN.json'), 'SOURCE_PLAN')
    b.need(b.sha(p['annotation_path']) == p['annotation_sha256'] == plan['annotation_sha256'], 'ANN_HASH')
    b.need(not {r['image_sha256'] for r in plan['cases'] if r['split'] == 'train'} & {r['image_sha256'] for r in plan['cases'] if r['split'] == 'dev'}, 'SPLIT_LEAK')
    keys = {d.key(r) for r in old['records']}
    b.need(len(keys) == 908, 'DEV_KEYS')
    anns = {int(x['id']): x for x in b.read(p['annotation_path'])['annotations']}
    imgs = {x['image_id']: x for x in p['images']}
    entries, nums, geometry = prepare_cache(p, plan, anns, imgs)
    b.need({d.key(r) for r in geometry} == keys, 'GEOMETRY_KEYS')
    b.need(dict(zip(map(str, b.IDS), map(int, nums))) == old['train_counts'], 'TRAIN_COUNTS')
    b.need(all((b.sha(O / r['file']) == r['sha256'] for r in b.read(O / 'CACHE_MANIFEST.json'))), 'NEW_CACHE_HASH')
    result = {'status': 'RUNNING', 'device': torch.cuda.get_device_name(), 'plan_sha256': d.EXPECTED_PLAN, 'train_queries': len(entries), 'dev_queries': len(keys), 'size': SIZE, 'epochs': a.EPOCHS, 'arm': ARM, 'reference_160': prev['arms'][ARM], 'reference_checkpoint_sha256': REF_CK, 'geometry_resize_diagnostic': geometry_summary(geometry), 'limits': ['One seed, same 5 epochs and sampler; 320 changes spatial resolution and compute', 'GT geometric parent, positive only; no independent holdout', 'Nearest-neighbor GT round-trip is a sampling diagnostic, not a theoretical ceiling on model accuracy', 'Timing uses supplied GT parent and in-memory original image; excludes disk, parent generation and language parsing; not end-to-end PRD timing', 'No production promotion']}
    b.write(O / 'SUMMARY.json', result)
    saved = a.O
    try:
        a.O = O
        b.S = SIZE
        m, ck = a.train_arm(torch, ARM, entries, nums, plan)
    finally:
        a.O = saved
    rows = a.evaluate(torch, m, plan, p, nums, keys)
    b.write(O / 'RECORDS.json', rows)
    ss = a.summarize(rows, plan)
    ss['checkpoint_sha256'] = b.sha(ck)
    result['model_320'] = ss
    result['fixed_0.4'] = {'160': prev['comparison'][ARM]['fixed_0.4'], '320': ss['overall']['sweep'][d.TH.index(FIXED)]}
    b.write(O / 'SUMMARY.json', result)
    timing320 = timed(torch, m, plan, p, nums, SIZE, anns, imgs)
    del m
    torch.cuda.empty_cache()
    b.S = 160
    state = torch.load(ck160, map_location='cpu', weights_only=True)
    b.need(state['plan_sha256'] == d.EXPECTED_PLAN and state['size'] == 160 and (state['classes'] == plan['names']) and (state['train_counts'] == nums.tolist()), 'REFERENCE_METADATA')
    m = b.build(torch)
    m.load_state_dict(state['model'], strict=True)
    m = m.cuda().eval()
    timing160 = timed(torch, m, plan, p, nums, 160, anns, imgs)
    result['latency'] = {'160': timing160, '320': timing320}
    for size, path in [(160, a.O / f'{ARM}_RECORDS.json'), (SIZE, O / 'RECORDS.json')]:
        ref = {d.key(r): r['sweep'][d.TH.index(FIXED)]['pred_bbox'] for r in b.read(path)}
        tr = b.read(O / f'LATENCY_{size}_RECORDS.json')
        b.need(set(ref) == {d.key(r) for r in tr} == keys, 'TIMING_REF_KEYS')
        mismatch = sum((r['pred_bbox'] != ref[d.key(r)] for r in tr))
        result.setdefault('latency_prediction_mismatches', {})[str(size)] = mismatch
    result['latency_replay_status'] = 'PASS' if not any(result['latency_prediction_mismatches'].values()) else 'MISMATCH_REVIEW_REQUIRED'
    result['status'] = 'DIAGNOSTIC_ONLY'
    b.write(O / 'SUMMARY.json', result)
    print('V66.3_COMPLETE', result['fixed_0.4'], result['latency'], flush=True)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    b.S = 160
    a.selftest()
    import torch
    from PIL import Image
    b.S = SIZE
    try:
        parent = np.zeros((57, 83), bool)
        parent[4:53, 6:77] = 1
        gt = np.zeros_like(parent)
        gt[21:24, 31:34] = 1
        box = b.crop_box(parent)
        x = b.tensor_input(Image.new('RGB', (83, 57)), parent, box)
        b.need(x.shape == (4, SIZE, SIZE), 'INPUT320')
        m = b.build(torch).eval()
        with torch.no_grad():
            z = m(torch.from_numpy(x[None]).float() / 255.0)
        b.need(tuple(z.shape) == (1, b.K, SIZE, SIZE), 'OUTPUT320')
        u, v, U, V = box
        small = b.resize_mask(gt[v:V, u:U], (SIZE, SIZE))
        b.need(b.iou(b.paste(small, box, (83, 57)), gt) > 0.8, 'ROUNDTRIP320')
    finally:
        b.S = 160
    print('V66.3_SELFTEST_PASS')

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / 'PRD31_1124_V66_3_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.glob('*.json')):
            z.write(f, f.relative_to(H))
    with zipfile.ZipFile(dest) as z:
        b.need(z.testzip() is None, 'ZIP_CRC')
    print(dest)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=['selftest', 'train', 'pack'])
    p.add_argument('--allow-live-gpu', action='store_true')
    p.add_argument('--confirm-data-authorization', action='store_true')
    args = p.parse_args()
    try:
        if args.phase == 'selftest':
            selftest()
        elif args.phase == 'train':
            run(args.allow_live_gpu, args.confirm_data_authorization)
        else:
            pack()
    except Exception as e:
        b.write(O / 'BLOCKER.json', {'phase': args.phase, 'error': str(e), 'traceback': traceback.format_exc()})
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L119: Timing both checkpoint variants in the same process, with identical scope.
# Original L127: Verify timing pass prediction parity with the actual threshold records.
