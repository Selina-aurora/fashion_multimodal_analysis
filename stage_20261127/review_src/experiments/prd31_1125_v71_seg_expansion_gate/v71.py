# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Segmentation-specific read-only gate; output local training manifest, not images."""
import argparse, collections as C, hashlib, io, json, traceback, zipfile
from pathlib import Path
from PIL import Image
import v64 as b
import v65_2 as prior
import v64_4 as historical
H = Path(__file__).resolve().parent
O = H / 'output'
O.mkdir(exist_ok=True)
G = H.parent / 'PRD31_1125_V67_DATA_GATE'
M = H.parent / 'PRD31_1125_V67_1_MASK_GATE'
EXPECTED = 'a32757171bd4231a272dd2d9053eb61c3a99862cc35819a32904d88c25078428'
ANN = 'f6af94fb8712bd8170a49c857e842e1227e6806c4f33f32340db0c849133e006'
MASKPLAN = '67670d5dea38219ac8f8ef32ce002c6a6cf0f5dbde98cceaa87f980a3a7eef48'
need, sha, read, write = (b.need, b.sha, b.read, b.write)

def targets(row, aa):
    """Implement the targets operation in this experiment.

    Args:
        row: One experiment record. Accesses: ['size'], ['image_id'].
        aa: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple, computed result. See the branches below for exact values."""
    w, h = row['size']
    ts = []
    for a in aa:
        need(int(a['image_id']) == row['image_id'], 'ANNOTATION_IDENTITY')
        c = int(a['category_id'])
        if c >= 27:
            continue
        if c not in prior.MAP:
            return (None, 'unsupported_main_category')
        mask = b.decode(a['segmentation'], w, h)
        box = b.maskbox(mask)
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            return (None, 'degenerate_box')
        ts.append({'id': str(a['id']), 'cat': prior.MAP[c], 'seg': a['segmentation'], 'bbox': box, 'pixels': int(mask.sum())})
    return (ts, None) if ts else (None, 'no_main_instance')

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    p, f, _ = prior.verify()
    row = {'size': [12, 12], 'image_id': 1}
    a = {'id': 2, 'image_id': 1, 'category_id': 23, 'segmentation': [[1, 1, 5, 1, 5, 5, 1, 5]]}
    part = dict(a, id=3, category_id=31)
    t, e = targets(row, [a, part])
    need(e is None and len(t) == 1 and (t[0]['cat'] == 'shoe'), 'MAP_TEST')
    need(targets(row, [a, dict(a, id=4, category_id=11)])[1] == 'unsupported_main_category', 'UNSUPPORTED_TEST')
    need(targets(row, [part])[1] == 'no_main_instance', 'EMPTY_TEST')
    need(len(p['train']) == 1559, 'OLD_COUNT')
    print('V71_SELFTEST_PASS')

def audit(ws, authorized):
    """Inspect the relevant evidence and produce diagnostics without claiming acceptance.

    Args:
        ws: Input to the operation; see its use in the implementation.
        authorized: Input to the operation; see its use in the implementation."""
    need(authorized, 'TRAINING_DATA_AUTHORIZATION_CONFIRMATION_REQUIRED')
    need(not (O / 'V71_PLAN.json').exists(), 'PLAN_EXISTS_PRESERVE')
    p, f, old = prior.verify()
    mf = G / 'output/EXPANSION_MANIFEST.json'
    need(sha(mf) == EXPECTED, 'V67_MANIFEST_DRIFT')
    m = read(mf)
    ms = read(M / 'output/SUMMARY.json')
    need(ms['manifest_sha256'] == EXPECTED and ms['plan_sha256'] == MASKPLAN and (sha(M / 'output/TRAIN_PLAN.json') == MASKPLAN) and (ms['invalid_mask_images'] == 0), 'V671_CHAIN')
    need(m['annotation_sha256'] == ANN, 'SOURCE_ANN_CHAIN')
    rows = m['images']
    train = [r for r in rows if r['split'] == 'new_train']
    hold = [r for r in rows if r['split'] == 'new_holdout']
    need(len(train) == 4351 and len(hold) == 768 and (len({r['image_id'] for r in rows}) == 5119), 'SPLIT_COUNT')
    need(len({r['image_sha256'] for r in rows}) == 5119, 'HASH_UNIQUE')
    ref = read(G / 'reference/frozen_reference.json')
    need(sha(G / 'reference/frozen_reference.json') == m['frozen_reference_sha256'], 'REFERENCE_DRIFT')
    ap = Path(ref['annotation_path'])
    need(sha(ap) == ANN, 'SOURCE_ANNOTATION_DRIFT')
    d = read(ap)
    ims = {int(x['id']): x for x in d['images']}
    cats = {int(x['id']): x['name'] for x in d['categories']}
    need(set(cats) == set(range(46)) and cats[23] == 'shoe' and (cats[24] == 'bag, wallet'), 'ONTOLOGY')
    paths, hashes, pairs, meta = historical.protected(ws, p, f)
    hashes.update((x['image_sha256'] for x in read(H / 'reference/V64_4_PLAN.json')['fresh']))
    hashes.update((x['image_sha256'] for x in read(H / 'reference/V65_PILOT_PLAN.json')['images']))
    hashes.update((x['image_sha256'] for x in old['images']))
    holdhash = {r['image_sha256'] for r in hold}
    need(not holdhash & {r['image_sha256'] for r in train}, 'V67_HOLDOUT_LEAK')
    by = C.defaultdict(list)
    ids = {r['image_id'] for r in train}
    for a in d['annotations']:
        if a['image_id'] in ids:
            by[a['image_id']].append(a)
    a = read(H / 'reference/V64_1_SUMMARY.json')['arms']['balanced']
    ck = Path(a['checkpoint'])
    need(sha(ck) == a['checkpoint_sha256'], 'PARENT_CHECKPOINT_DRIFT')
    out = []
    skips = C.Counter()
    counts = C.Counter()
    imagecounts = C.Counter()
    small = C.Counter()
    source_bytes = 0
    seen = set()
    with zipfile.ZipFile(ref['source_archive']) as z:
        for i, r in enumerate(train):
            if r['image_sha256'] in hashes:
                skips['known_history_exact_overlap'] += 1
                continue
            im = ims[r['image_id']]
            need(im['license'] == r['license'] and r['license'] in (0, 6), 'LICENSE_DRIFT')
            need(Path(im['file_name']).name == r['file_name'] and r['source']['archive'] == ref['source_archive'], 'SOURCE_DRIFT')
            aa = by[r['image_id']]
            need(len(aa) == len(r['annotation_ids']) and {x['id'] for x in aa} == set(r['annotation_ids']), 'ANNOTATION_SET_DRIFT')
            raw = z.read(r['source']['member'])
            need(hashlib.sha256(raw).hexdigest() == r['image_sha256'], 'IMAGE_HASH_DRIFT')
            with Image.open(io.BytesIO(raw)) as pic:
                need(pic.size == tuple(r['size']), 'SIZE_DRIFT')
                pic.verify()
            ts, reason = targets(r, aa)
            if reason:
                skips[reason] += 1
                continue
            need(r['image_sha256'] not in seen, 'DUPLICATE')
            seen.add(r['image_sha256'])
            counts.update((x['cat'] for x in ts))
            imagecounts.update({x['cat'] for x in ts})
            small.update((x['cat'] for x in ts if x['pixels'] / (r['size'][0] * r['size'][1]) < 0.01))
            source_bytes += len(raw)
            out.append({k: r[k] for k in ('image_id', 'image_sha256', 'file_name', 'source', 'size', 'license')} | {'targets': ts, 'annotation': str(ap), 'annotation_sha256': ANN, 'split': 'train'})
            if (i + 1) % 500 == 0:
                print('checked', i + 1, 'retained', len(out), flush=True)
    need(len(out) + sum(skips.values()) == len(train), 'COUNT_ACCOUNTING')
    need(out and all((counts[c] > 0 for c in b.CATS)), 'CLASS_COVERAGE')
    need(not seen & holdhash, 'HOLDOUT_LEAK')
    need(not seen & hashes, 'HISTORICAL_OVERLAP')
    plan = {'status': 'SEGMENTATION_EXPANSION_READY_DIAGNOSTIC', 'source_manifest_sha256': EXPECTED, 'mask_plan_sha256': MASKPLAN, 'parent_checkpoint': str(ck), 'parent_sha256': a['checkpoint_sha256'], 'old_plan_sha256': sha(H / 'reference/V64_PLAN.json'), 'train': out, 'authorization_user_attested': True, 'publish_allowed': False}
    pf = O / 'V71_PLAN.json'
    write(pf, plan)
    summary = {'status': plan['status'], 'plan_sha256': sha(pf), 'parent_sha256': a['checkpoint_sha256'], 'new_candidates': len(train), 'new_train_images': len(out), 'new_instances': sum(counts.values()), 'instances_by_class': dict(counts), 'images_by_class': dict(imagecounts), 'small_instances_by_class': dict(small), 'excluded': dict(skips), 'historical_protected_hashes': len(hashes), 'old_train_images': len(p['train']), 'old_dev_images': len(p['new_dev']) + len(p['legacy_dev']), 'new_holdout_images_sealed': len(hold), 'new_holdout_image_reads': 0, 'archive_bytes_if_cached': source_bytes, 'training_started': False, 'limitations': ['Eight-class mapping follows V65.2; whole images with unsupported main categories excluded.', 'Exact hash comparison across known historical segmentation sources only; historical near-duplicate disjointness not proved.', 'No new holdout image reads; legacy development sets are diagnostic.', 'Authorization user attested; no independent verification.', 'No training or image export.']}
    write(O / 'V71_SUMMARY.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    z = H.parent / 'PRD31_1125_V71_SEG_EXPANSION_GATE_RESULTS.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
        for n in ('V71_SUMMARY.json', 'V71_BLOCKER.json'):
            if (O / n).exists():
                f.write(O / n, n)
    with zipfile.ZipFile(z) as f:
        need(f.testzip() is None, 'CRC')
    print(z, flush=True)
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--phase', required=True, choices=['selftest', 'audit', 'pack'])
    a.add_argument('--workspace', default='/workspace')
    a.add_argument('--confirm-data-authorization', action='store_true')
    x = a.parse_args()
    try:
        if x.phase == 'selftest':
            selftest()
        elif x.phase == 'audit':
            audit(Path(x.workspace), x.confirm_data_authorization)
            pack()
        else:
            pack()
    except Exception as e:
        write(O / 'V71_BLOCKER.json', {'phase': x.phase, 'error': str(e), 'traceback': traceback.format_exc()})
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L35: Exact-byte overlap against known historical paths, Core and manifests. No held-out image reads from V67.
