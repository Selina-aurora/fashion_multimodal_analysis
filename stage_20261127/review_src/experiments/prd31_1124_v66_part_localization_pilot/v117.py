# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""CPU-only supervision audit. No image reads, model training, label edits or holdout decoding."""
import argparse, collections as C, csv, json, hashlib, statistics, zipfile, shutil
from pathlib import Path
import numpy as np
import v115 as g
H = Path(__file__).resolve().parent
O = H / 'output_v117'
DEST = H.parent / 'PRD31_1127_V117_SUPERVISION_CONSISTENCY_RESULTS.zip'
LATEST = H.parent / '00_PRD_LATEST/by_name' / DEST.name
need = g.need
REVIEW = H / 'V116_CONFIRMED_REVIEW.csv'

def rows(p):
    """Read tabular records from the specified CSV input.

    Args:
        p: Local path or input record, as used below.

    Returns:
        result of list. See the branches below for exact values."""
    with Path(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def put(p, rs):
    """Implement the put operation in this experiment.

    Args:
        p: Local path or input record, as used below. Accesses: .open.
        rs: Input to the operation; see its use in the implementation. Accesses: [0]."""
    need(bool(rs), 'EMPTY_TABLE:' + str(p))
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)

def key(r):
    """Construct the record identity used for joins or paired comparisons.

    Args:
        r: Input to the operation; see its use in the implementation. Accesses: ['part_ids'], ['image_sha256'], ['parent_id'], .get.

    Returns:
        4-element tuple. See the branches below for exact values."""
    ids = r['part_ids']
    ids = ids.split(';') if isinstance(ids, str) else ids
    return (r['image_sha256'], int(r['parent_id']), int(r.get('category_id', r.get('category'))), tuple(map(int, ids)))

def mask_stats(masks, parent, pred=None):
    """Implement the mask stats operation in this experiment.

    Args:
        masks: Input to the operation; see its use in the implementation.
        parent: Input to the operation; see its use in the implementation.
        pred: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""
    union = np.logical_or.reduce(masks)
    box = g.bbox(union)
    need(box is not None, 'EMPTY_UNION')
    x, y, X, Y = box
    individual = [int(m.sum()) for m in masks]
    need(min(individual) > 0, 'EMPTY_COMPONENT')
    own = [float((m & parent).sum() / m.sum()) for m in masks]
    cov = []
    if pred is not None:
        u, v, U, V = map(int, pred)
        h, w = union.shape
        u = max(0, min(w, u))
        U = max(u, min(w, U))
        v = max(0, min(h, v))
        V = max(v, min(h, V))
        cov = [float(m[v:V, u:U].sum() / m.sum()) for m in masks]
    return {'union_pixels': int(union.sum()), 'union_bbox': box, 'union_fill': float(union.sum() / ((X - x) * (Y - y))), 'min_component_parent_overlap': min(own), 'component_overlap_fraction': float((sum(individual) - union.sum()) / sum(individual)), 'min_component_fraction': float(min(individual) / union.sum()), 'min_component_bbox_coverage': min(cov) if cov else None, 'component_bbox_cover_lt50': sum((v < 0.5 for v in cov)) if cov else None}

def groups(rs, fields):
    """Implement the groups operation in this experiment.

    Args:
        rs: Input to the operation; see its use in the implementation.
        fields: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    d = C.defaultdict(list)
    for r in rs:
        d[tuple((r[k] for k in fields))].append(r)
    out = []
    for k, a in sorted(d.items()):
        n = len(a)
        ev = [r for r in a if r['v69_correct'] != '']
        multi = [r for r in a if r['union_fill'] != '']
        r = dict(zip(fields, k))
        r.update(n=n, unique_images=len({x['image_sha256'] for x in a}), v69_correct=sum((int(x['v69_correct']) for x in ev)) if ev else '', v69_rate=statistics.mean((int(x['v69_correct']) for x in ev)) if ev else '', mean_mask_iou=statistics.mean((float(x['v69_mask_iou']) for x in ev)) if ev else '', geometry_audited=len(multi), low_parent_overlap=sum((float(x['min_component_parent_overlap']) < 0.8 for x in multi)), low_union_fill=sum((float(x['union_fill']) < 0.25 for x in multi)), bbox_success_component_lt50=sum((int(x['v69_correct']) and x['min_component_bbox_coverage'] != '' and (float(x['min_component_bbox_coverage']) < 0.5) for x in ev)))
        out.append(r)
    return out

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    a = np.zeros((20, 30), bool)
    b = a.copy()
    a[2:6, 2:6] = 1
    b[2:6, 20:24] = 1
    p = np.ones_like(a)
    s = mask_stats([a, b], p, [2, 2, 6, 6])
    need(s['union_pixels'] == 32 and s['union_bbox'] == [2, 2, 24, 6] and (s['min_component_bbox_coverage'] == 0) and (s['component_bbox_cover_lt50'] == 1), 'GEOM')
    need(s['min_component_parent_overlap'] == 1 and s['component_overlap_fraction'] == 0, 'OVERLAP')
    print('V117_SELFTEST_PASS', flush=True)

def run():
    """Execute the experiment procedure defined by this module."""
    import v66 as b
    selftest()
    need(g.H == H and b.H.resolve() == H, 'PROJECT_DIR')
    for f, h in g.LOCK.items():
        need(g.sha(H / f) == h, 'SOURCE_DRIFT:' + f)
    p = b.frozen()
    old = g.read(H / 'output/PLAN.json')
    new = g.read(H / '../PRD31_1125_V67_1_MASK_GATE/output/TRAIN_PLAN.json')
    man = g.read(H / '../PRD31_1125_V67_DATA_GATE/output/EXPANSION_MANIFEST.json')
    need(old['names'] == new['names'], 'ONTOLOGY')
    need(new['manifest_sha256'] == g.LOCK['../PRD31_1125_V67_DATA_GATE/output/EXPANSION_MANIFEST.json'], 'MANIFEST_DRIFT')
    need(g.sha(p['annotation_path']) == old['annotation_sha256'] == new['annotation_sha256'] == man['annotation_sha256'], 'ANN_DRIFT')
    tr = {r['image_id']: r for r in man['images'] if r['split'] == 'new_train'}
    hold = {r['image_id']: r for r in man['images'] if r['split'] == 'new_holdout'}
    legacy = {r['image_id']: r for r in p['images'] if r['split'] == 'train'}
    dev = {r['image_id']: r for r in p['images'] if r['split'] == 'dev'}
    need(len(tr) == 4351 and len(hold) == 768 and (not set(tr) & set(hold)), 'SPLIT')
    need(not set(tr) & {r['image_id'] for r in p['images']} and (not set(hold) & {r['image_id'] for r in p['images']}), 'ID_LEAK')
    need(not {r['image_sha256'] for r in tr.values()} & {r['image_sha256'] for r in list(hold.values()) + p['images']}, 'SHA_LEAK')
    need(not {r['image_sha256'] for r in legacy.values()} & {r['image_sha256'] for r in dev.values()}, 'LEGACY_LEAK')
    need(len(new['cases']) == 5580 and all((r['split'] == 'new_train' and r['image_id'] in tr for r in new['cases'])), 'NEW_SPLIT')
    ref = g.read(H / 'output_v69/class_area_RECORDS.json')
    refs = {key(r): r for r in ref}
    need(len(refs) == len(ref) == 908 and all((r['sweep'][7]['threshold'] == 0.4 for r in ref)) and (sum((r['sweep'][7]['success'] for r in ref)) == 524), 'REF_DRIFT')
    review = rows(REVIEW)
    orig = rows(H / 'output_v116/REVIEW.csv')
    need(len(review) == len(orig) == 120, 'REVIEW_COUNT')
    fields = list(orig[0])[:-6]
    need(all((all((a[k] == b[k] for k in fields)) for a, b in zip(orig, review))), 'REVIEW_IDENTITY')
    need(C.Counter((r['review_decision'] for r in review)) == {'keep': 76, 'correct': 1, 'uncertain': 43}, 'REVIEW_STATUS')
    rev = {key(r): r for r in review}
    need(len(rev) == 120, 'REVIEW_KEYS')
    ann = {int(a['id']): a for a in g.read(p['annotation_path'])['annotations']}
    allrows = []
    seen = set()
    devseen = set()
    reviewseen = set()
    for split, cases, src in [('legacy_train', [r for r in old['cases'] if r['split'] == 'train'], legacy), ('expanded_train', new['cases'], tr), ('dev', [r for r in old['cases'] if r['split'] == 'dev'], dev)]:
        for i, r in enumerate(cases, 1):
            iid = r['image_id']
            need(iid in src and iid not in hold, 'SOURCE_SPLIT')
            im = src[iid]
            need(im['image_sha256'] == r['image_sha256'], 'IMAGE_ID')
            w, h = im['size']
            allow = set(im['annotation_ids'])
            pid = r['parent_id']
            need(pid in allow and ann[pid]['image_id'] == iid and (ann[pid]['category_id'] <= 12), 'PARENT')
            parent = None
            for q in r['queries']:
                if split != 'dev' and (not q['resized_positive']):
                    continue
                c = q['category']
                ids = q['part_ids']
                need(ids and len(set(ids)) == len(ids) and all((a in allow and ann[a]['image_id'] == iid and (ann[a]['category_id'] == c) for a in ids)), 'PART')
                k = key({**r, **q})
                need(k not in seen, 'DUPLICATE_QUERY')
                seen.add(k)
                x, y, X, Y = r['box']
                area = q['pixels'] * q['crop_coverage'] / ((X - x) * (Y - y))
                rr = refs[k] if split == 'dev' else None
                if rr is not None:
                    devseen.add(k)
                    need(abs(area - rr['area_fraction']) < 1e-10, 'AREA_DRIFT')
                s = rr['sweep'][7] if rr is not None else None
                row = {'split': split, 'image_sha256': r['image_sha256'], 'parent_id': pid, 'category_id': c, 'category': old['names'][str(c)], 'part_ids': ';'.join(map(str, ids)), 'part_count': len(ids), 'multiplicity': 'multi' if len(ids) > 1 else 'single', 'area_fraction': area, 'area_bin': g.area_bin(area), 'v69_correct': int(s['success']) if s else '', 'v69_mask_iou': s['mask_iou'] if s else '', 'v69_bbox_iou': s['bbox_iou'] if s else '', 'review_id': '', 'review_decision': '', 'union_fill': '', 'min_component_parent_overlap': '', 'component_overlap_fraction': '', 'min_component_fraction': '', 'min_component_bbox_coverage': '', 'component_bbox_cover_lt50': ''}
                if k in rev:
                    row.update(review_id=rev[k]['review_id'], review_decision=rev[k]['review_decision'])
                    reviewseen.add(k)
                if len(ids) > 1 or split == 'dev':
                    if parent is None:
                        parent = b.decode(ann[pid]['segmentation'], w, h) > 0
                        need(b.crop_box(parent) == r['box'], 'PARENT_BOX_DRIFT')
                    masks = [b.decode(ann[a]['segmentation'], w, h) > 0 for a in ids]
                    stats = mask_stats(masks, parent, s['pred_bbox'] if s else None)
                    need(stats.pop('union_pixels') == q['pixels'] and stats.pop('union_bbox') == q['bbox'], 'UNION_DRIFT')
                    row.update({a: '' if v is None else v for a, v in stats.items()})
                    del masks
                    if s and s['pred_bbox'] is None:
                        row.update(min_component_bbox_coverage=0.0, component_bbox_cover_lt50=len(ids))
                allrows.append(row)
            if i % 250 == 0:
                print('V117', split, i, '/', len(cases), flush=True)
        print('V117 completed', split, flush=True)
    need(devseen == set(refs) and reviewseen == set(rev), 'PAIR_COMPLETENESS')
    need(C.Counter((r['split'] for r in allrows)) == {'legacy_train': 2484, 'expanded_train': 9941, 'dev': 908}, 'COUNTS')
    need(sum((int(r['v69_correct']) for r in allrows if r['split'] == 'dev')) == 524, 'BASELINE')
    O.mkdir()
    put(O / 'QUERY_AUDIT.csv', allrows)
    put(O / 'BY_CLASS_AREA_MULTIPLICITY.csv', groups(allrows, ['split', 'category', 'area_bin', 'multiplicity']))
    put(O / 'BY_CLASS_MULTIPLICITY.csv', groups(allrows, ['split', 'category', 'multiplicity']))
    put(O / 'BY_SPLIT_MULTIPLICITY.csv', groups(allrows, ['split', 'multiplicity']))
    put(O / 'CONFIRMED_REVIEW.csv', review)
    flags = [r for r in allrows if r['review_decision'] == 'correct' or (r['union_fill'] != '' and (float(r['min_component_parent_overlap']) < 0.8 or (r['multiplicity'] == 'multi' and float(r['union_fill']) < 0.25))) or (r['split'] == 'dev' and r['v69_correct'] == 1 and (r['min_component_bbox_coverage'] != '') and (float(r['min_component_bbox_coverage']) < 0.5))]
    if flags:
        put(O / 'GEOMETRY_FLAGS.csv', flags)
    g.write(O / 'SUMMARY.json', {'status': 'SUPERVISION_DIAGNOSTIC_NOT_ACCEPTANCE', 'source_locks': g.LOCK, 'confirmed_review_sha256': g.sha(REVIEW), 'counts': dict(C.Counter((r['split'] for r in allrows))), 'review_counts': dict(C.Counter((r['review_decision'] for r in review))), 'groups': groups(allrows, ['split', 'multiplicity']), 'flagged_rows': len(flags), 'limits': ['Annotation IDs, not connected components; multiple same-class masks may be intentional.', 'Low union fill/parent overlap are review flags, not automatic label errors.', 'BBox component coverage is not predicted-mask component coverage; raw predicted masks unavailable.', 'Observational class/area stratification, not causality; no new model or accuracy gain.', 'No RGB image reads, holdout mask decoding, or label modifications.']})
    with zipfile.ZipFile(DEST, 'x', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.iterdir()):
            z.write(f, f.name)
    with zipfile.ZipFile(DEST) as z:
        need(z.testzip() is None, 'CRC')
    LATEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open('rb') as f, LATEST.open('xb') as out:
        shutil.copyfileobj(f, out)
    print('UPLOAD:', LATEST, flush=True)
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--phase', required=True, choices=['selftest', 'audit'])
    a.add_argument('--confirm-data-authorization', action='store_true')
    x = a.parse_args()
    if x.phase == 'selftest':
        selftest()
    else:
        need(x.confirm_data_authorization, 'DATA_AUTHORIZATION_REQUIRED')
        need(not O.exists() and (not DEST.exists()) and (not LATEST.exists()), 'PRESERVE_PRIOR_OUTPUT')
        run()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L57: Multi annotation queries and all DEV only; no RGB reads. BBox coverage is not predicted mask coverage.
