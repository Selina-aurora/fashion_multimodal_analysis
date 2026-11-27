# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""CPU-only audit of frozen development geometry; never trains or reads RGB/holdout images."""
import argparse, collections, csv, hashlib, json, math, statistics, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
H = Path(__file__).resolve().parent
O = H / 'output_v115'
DEST = H.parent / 'PRD31_1127_V115_GEOMETRY_ROOT_CAUSE_RESULTS.zip'
LATEST = H.parent / '00_PRD_LATEST/by_name' / DEST.name
LOCK = {'output/PLAN.json': '0869135fc6b233e7cf24571a558f8b626cc5c2bff401b93a932847b743a561b5', 'output_v69/class_area_RECORDS.json': '43dc0c71adc0af9a337114746305010e15b9f4fba13b5de249353eab7faa298b', '../PRD31_1125_V67_1_MASK_GATE/output/TRAIN_PLAN.json': '67670d5dea38219ac8f8ef32ce002c6a6cf0f5dbde98cceaa87f980a3a7eef48', '../PRD31_1125_V67_DATA_GATE/output/EXPANSION_MANIFEST.json': 'a32757171bd4231a272dd2d9053eb61c3a99862cc35819a32904d88c25078428'}

def need(x, m):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        m: Failure message or metric input, as used below.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not x:
        raise RuntimeError(m)

def sha(p):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        p: Local path or input record, as used below.

    Returns:
        result of hashlib.file_digest(f, 'sha256').hexdigest. See the branches below for exact values."""
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read(p):
    """Load the recorded JSON artifact from its specified path.

    Args:
        p: Local path or input record, as used below.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write(p, o):
    """Persist the supplied artifact according to this experiment’s output format.

    Args:
        p: Local path or input record, as used below. Accesses: .write_text.
        o: Input to the operation; see its use in the implementation."""
    p.write_text(json.dumps(o, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')

def bbox(m):
    """Derive or validate the bounding box using the local coordinate convention.

    Args:
        m: Failure message or metric input, as used below.

    Returns:
        computed result. See the branches below for exact values."""
    y, x = np.where(m)
    return [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)] if len(x) else None

def bi(a, b):
    """Implement the bi operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below.
        b: Second operand or bounding-box input, as used below.

    Returns:
        0.0, computed result. See the branches below for exact values."""
    if a is None or b is None:
        return 0.0
    x, y, X, Y = a
    u, v, U, V = b
    i = max(0, min(X, U) - max(x, u)) * max(0, min(Y, V) - max(y, v))
    return i / max(1, (X - x) * (Y - y) + (U - u) * (V - v) - i)

def resize(m, wh):
    """Implement the resize operation in this experiment.

    Args:
        m: Failure message or metric input, as used below. Accesses: .astype.
        wh: Input to the operation; see its use in the implementation.

    Returns:
        computed result. See the branches below for exact values."""
    return np.asarray(Image.fromarray(m.astype('uint8') * 255).resize(wh, Image.Resampling.NEAREST)) > 0

def geom(gt, box, size):
    """Implement the geom operation in this experiment.

    Args:
        gt: Input to the operation; see its use in the implementation.
        box: Input to the operation; see its use in the implementation.
        size: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""
    x, y, X, Y = box
    cut = gt[y:Y, x:X]
    small = resize(cut, (size, size))
    full = np.zeros_like(gt)
    full[y:Y, x:X] = resize(small, (X - x, Y - y))
    return {'pixels': int(small.sum()), 'bbox_iou': bi(bbox(full), bbox(gt)), 'mask_iou': float((full & gt).sum() / max(1, (full | gt).sum())), 'empty': not bool(small.any())}

def key(r):
    """Construct the record identity used for joins or paired comparisons.

    Args:
        r: Input to the operation; see its use in the implementation. Accesses: ['image_sha256'], ['parent_id'], ['category'], ['part_ids'].

    Returns:
        4-element tuple. See the branches below for exact values."""
    return (r['image_sha256'], int(r['parent_id']), int(r['category']), tuple(r['part_ids']))

def area_bin(a):
    """Implement the area bin operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below.

    Returns:
        computed result. See the branches below for exact values."""
    return 'lt_0.1pct' if a < 0.001 else '0.1_to_1pct' if a < 0.01 else '1_to_5pct' if a < 0.05 else 'ge_5pct'

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    a = np.zeros((320, 320), bool)
    a[20:60, 40:80] = 1
    g = geom(a, [0, 0, 320, 320], 160)
    need(g['pixels'] == 400 and g['bbox_iou'] == g['mask_iou'] == 1, 'ROUNDTRIP')
    a[:] = 0
    a[0, 0] = 1
    need(geom(a, [0, 0, 320, 320], 160)['empty'], 'TINY_VANISH')
    need(geom(a, [0, 0, 320, 320], 320)['bbox_iou'] == 1, 'NATIVE')
    print('V115_SELFTEST_PASS', flush=True)

def run():
    """Execute the experiment procedure defined by this module."""
    selftest()
    import v66 as b
    need(b.H.resolve() == H, 'PROJECT_DIR_MISMATCH')
    for f, h in LOCK.items():
        need(sha(H / f) == h, 'SOURCE_DRIFT:' + f)
    p = b.frozen()
    old = read(H / 'output/PLAN.json')
    new = read(H / '../PRD31_1125_V67_1_MASK_GATE/output/TRAIN_PLAN.json')
    man = read(H / '../PRD31_1125_V67_DATA_GATE/output/EXPANSION_MANIFEST.json')
    ref = read(H / 'output_v69/class_area_RECORDS.json')
    need(old['names'] == new['names'], 'ONTOLOGY')
    need(new['manifest_sha256'] == LOCK['../PRD31_1125_V67_DATA_GATE/output/EXPANSION_MANIFEST.json'], 'MANIFEST_DRIFT')
    need(sha(p['annotation_path']) == old['annotation_sha256'] == new['annotation_sha256'] == man['annotation_sha256'], 'ANN_DRIFT')
    refs = {key(r): r for r in ref}
    need(len(refs) == len(ref) == 908, 'REF_KEYS')
    need(sum((r['sweep'][7]['success'] for r in ref)) == 524 and all((r['sweep'][7]['threshold'] == 0.4 for r in ref)), 'REF_METRIC')
    tr = {r['image_id']: r for r in man['images'] if r['split'] == 'new_train'}
    hold = {r['image_id']: r for r in man['images'] if r['split'] == 'new_holdout'}
    need(len(tr) == 4351 and len(hold) == 768 and (not set(tr) & set(hold)), 'SPLIT')
    need(not set(tr) & {r['image_id'] for r in p['images']} and (not set(hold) & {r['image_id'] for r in p['images']}), 'ID_LEAK')
    need(not {r['image_sha256'] for r in tr.values()} & {r['image_sha256'] for r in list(hold.values()) + p['images']}, 'SHA_LEAK')
    need(len(new['cases']) == 5580 and all((r['split'] == 'new_train' and r['image_id'] in tr and (tr[r['image_id']]['image_sha256'] == r['image_sha256']) for r in new['cases'])), 'NEW_SPLIT')
    train = []
    for split, cases in [('legacy_train', [r for r in old['cases'] if r['split'] == 'train']), ('expanded_train', new['cases'])]:
        cc = collections.Counter()
        drop = collections.Counter()
        for r in cases:
            for q in r['queries']:
                (cc if q['resized_positive'] else drop)[int(q['category'])] += 1
        train.append({'split': split, 'positive': sum(cc.values()), 'vanished': sum(drop.values()), 'positive_by_class': dict(cc), 'vanished_by_class': dict(drop)})
    need([r['positive'] for r in train] == [2484, 9941], 'TRAIN_COUNT')
    ann = {int(a['id']): a for a in read(p['annotation_path'])['annotations']}
    imgs = {r['image_id']: r for r in p['images'] if r['split'] == 'dev'}
    rows = []
    seen = set()
    for i, r in enumerate((x for x in old['cases'] if x['split'] == 'dev')):
        src = imgs[r['image_id']]
        need(src['image_sha256'] == r['image_sha256'], 'SOURCE_ID')
        w, h = src['size']
        allowed = set(src['annotation_ids'])
        pid = r['parent_id']
        need(pid in allowed and ann[pid]['image_id'] == r['image_id'] and (ann[pid]['category_id'] <= 12), 'PARENT_BINDING')
        parent = b.decode(ann[pid]['segmentation'], w, h) > 0
        box = r['box']
        need(b.crop_box(parent) == box, 'PARENT_BOX_DRIFT')
        x, y, X, Y = box
        for q in r['queries']:
            c = q['category']
            ids = q['part_ids']
            need(all((a in allowed and ann[a]['image_id'] == r['image_id'] and (ann[a]['category_id'] == c) for a in ids)), 'PART_BINDING')
            gt = np.logical_or.reduce([b.decode(ann[a]['segmentation'], w, h) > 0 for a in ids])
            need(bbox(gt) == q['bbox'] and int(gt.sum()) == q['pixels'], 'GT_DRIFT')
            k = key({**r, **q})
            need(k in refs and k not in seen, 'KEY_DRIFT')
            seen.add(k)
            rr = refs[k]
            g160 = geom(gt, box, 160)
            g320 = geom(gt, box, 320)
            coverage = float(gt[y:Y, x:X].sum() / gt.sum())
            area = float(gt[y:Y, x:X].sum() / ((X - x) * (Y - y)))
            need(g160['pixels'] == rr['resized_gt_pixels'] and abs(area - rr['area_fraction']) < 1e-10 and (bool(g160['pixels']) == q['resized_positive']), 'RESIZE_DRIFT')
            need(abs(coverage - q['crop_coverage']) < 1e-10, 'CROP_COVERAGE_DRIFT')
            s = rr['sweep'][7]
            row = {'image_sha256': r['image_sha256'], 'parent_id': pid, 'category_id': c, 'category': old['names'][str(c)], 'part_ids': ';'.join(map(str, ids)), 'area_bin': area_bin(area), 'crop_coverage': coverage, 'parent_overlap': float((gt & parent).sum() / gt.sum()), 'v69_correct': int(s['success']), 'v69_bbox_iou': s['bbox_iou'], 'v69_mask_iou': s['mask_iou']}
            for n, g in [(160, g160), (320, g320)]:
                row.update({f'gt{n}_{a}': v for a, v in g.items()})
            rows.append(row)
        if (i + 1) % 100 == 0:
            print('V115 DEV parent groups', i + 1, flush=True)
    need(len(rows) == 908 and seen == set(refs), 'DEV_COMPLETENESS')

    def summarize(rs):
        """Aggregate per-record evidence using this experiment’s grouping rules.

        Args:
            rs: Input to the operation; see its use in the implementation.

        Returns:
            mapping. See the branches below for exact values."""
        n = len(rs)
        return {'n': n, 'v69_correct': sum((r['v69_correct'] for r in rs)), 'crop_incomplete': sum((r['crop_coverage'] < 0.999999 for r in rs)), 'crop_coverage_lt_95pct': sum((r['crop_coverage'] < 0.95 for r in rs)), 'gt160_empty': sum((r['gt160_empty'] for r in rs)), 'gt160_bbox50': sum((r['gt160_bbox_iou'] >= 0.5 for r in rs)), 'gt320_bbox50': sum((r['gt320_bbox_iou'] >= 0.5 for r in rs)), 'gt160_mask_iou_mean': statistics.mean((r['gt160_mask_iou'] for r in rs)), 'gt320_mask_iou_mean': statistics.mean((r['gt320_mask_iou'] for r in rs)), 'v69_failed_but_gt160_bbox50': sum((not r['v69_correct'] and r['gt160_bbox_iou'] >= 0.5 for r in rs))}
    summary = {'status': 'DEV_GEOMETRY_DIAGNOSTIC_ONLY', 'source_locks': LOCK, 'train_plan_counts': train, 'overall': summarize(rows), 'per_class': {c: summarize([r for r in rows if r['category'] == c]) for c in sorted({r['category'] for r in rows})}, 'per_area': {c: summarize([r for r in rows if r['area_bin'] == c]) for c in sorted({r['area_bin'] for r in rows})}, 'limits': ['GT-mask roundtrip is a diagnostic reference, not a mathematical upper bound or model score.', 'Only legacy positive queries with geometric GT parent; no predicted-parent, negative, semantic, or annotation correctness test.', 'Training counts are plan metadata, not new label validation.', 'No RGB image reads, training, inference, or holdout mask decoding.']}
    O.mkdir()
    write(O / 'SUMMARY.json', summary)
    with (O / 'DEV_GEOMETRY.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with zipfile.ZipFile(DEST, 'x', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.iterdir()):
            z.write(f, f.name)
    with zipfile.ZipFile(DEST) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    LATEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open('rb') as f, LATEST.open('xb') as out:
        import shutil
        shutil.copyfileobj(f, out)
    print(json.dumps(summary['overall'], ensure_ascii=False))
    print('UPLOAD:', LATEST, flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['selftest', 'audit'], required=True)
    p.add_argument('--confirm-data-authorization', action='store_true')
    a = p.parse_args()
    if a.phase == 'selftest':
        selftest()
    else:
        need(a.confirm_data_authorization, 'DATA_AUTHORIZATION_REQUIRED')
        need(not O.exists() and (not DEST.exists()) and (not LATEST.exists()), 'PRESERVE_PRIOR_OUTPUT')
        run()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L36: No source image is opened. Only plan metadata and authorized DEV annotations are decoded.
