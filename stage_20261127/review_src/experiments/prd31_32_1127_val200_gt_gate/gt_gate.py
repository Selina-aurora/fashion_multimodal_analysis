# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Read-only shared VAL200 GT and provenance diagnostics. No model calls."""
import argparse, collections as C, csv, hashlib, json, math, sys, zipfile, re
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
H = Path(__file__).resolve().parent
NAME = H.name

def need(ok, msg):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        ok: Input to the operation; see its use in the implementation.
        msg: Input to the operation; see its use in the implementation.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not ok:
        raise RuntimeError(msg)

def read(p):
    """Load the recorded JSON artifact from its specified path.

    Args:
        p: Local path or input record, as used below. Accesses: .read_text.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(p.read_text(encoding='utf-8-sig'))

def dump(p, obj):
    """Serialize the supplied record to the specified artifact path.

    Args:
        p: Local path or input record, as used below. Accesses: .write_text.
        obj: Input to the operation; see its use in the implementation."""
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def csvout(p, rr, fields):
    """Implement the csvout operation in this experiment.

    Args:
        p: Local path or input record, as used below. Accesses: .open.
        rr: Evaluation or output records.
        fields: Input to the operation; see its use in the implementation."""
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rr)

def decode(seg, w, h):
    """Decode the input using the experiment’s expected representation.

    Args:
        seg: Input to the operation; see its use in the implementation. Accesses: ['counts'], .get.
        w: Input to the operation; see its use in the implementation.
        h: Input to the operation; see its use in the implementation.

    Returns:
        `m`. See the branches below for exact values.

    Raises:
        ValueError: When its explicit validation branch is reached."""
    try:
        from pycocotools import mask as cm
    except ImportError:
        cm = None
    if cm is not None:
        if isinstance(seg, list):
            if not seg:
                raise ValueError('empty polygon')
            r = cm.merge(cm.frPyObjects(seg, h, w))
        elif isinstance(seg, dict) and seg.get('size') == [h, w]:
            r = cm.frPyObjects(seg, h, w) if isinstance(seg['counts'], list) else {**seg, 'counts': seg['counts'].encode('ascii') if isinstance(seg['counts'], str) else seg['counts']}
        else:
            raise ValueError('bad segmentation')
        m = cm.decode(r).astype(bool)
        if m.ndim == 3:
            m = m.any(axis=2)
    elif isinstance(seg, list):
        im = Image.new('1', (w, h))
        d = ImageDraw.Draw(im)
        if not seg:
            raise ValueError('empty polygon')
        for p in seg:
            if len(p) < 6 or len(p) % 2 or (not all((math.isfinite(v) for v in p))):
                raise ValueError('bad polygon')
            d.polygon(list(zip(p[::2], p[1::2])), fill=1)
        m = np.array(im, dtype=bool)
    elif isinstance(seg, dict) and seg.get('size') == [h, w]:
        c = seg['counts']
        if isinstance(c, str):
            s = c
            c = []
            i = 0
            while i < len(s):
                x = 0
                k = 0
                while True:
                    if i >= len(s) or k > 12:
                        raise ValueError('bad RLE')
                    b = ord(s[i]) - 48
                    i += 1
                    if not 0 <= b <= 63:
                        raise ValueError('bad RLE char')
                    x |= (b & 31) << 5 * k
                    k += 1
                    if not b & 32:
                        if b & 16:
                            x |= -1 << 5 * k
                        break
                if len(c) > 2:
                    x += c[-2]
                c.append(x)
        if not isinstance(c, list) or any((not isinstance(x, int) or x < 0 for x in c)) or sum(c) != w * h:
            raise ValueError('bad RLE lengths')
        a = np.zeros(w * h, bool)
        i = 0
        for j, n in enumerate(c):
            if j % 2:
                a[i:i + n] = True
            i += n
        m = a.reshape(h, w, order='F')
    else:
        raise ValueError('bad segmentation')
    if m.shape != (h, w) or not m.any():
        raise ValueError('empty or wrong shape')
    return m

def containment(p, g):
    """Implement the containment operation in this experiment.

    Args:
        p: Local path or input record, as used below. Accesses: [2], [0], [3], [1].
        g: Input to the operation; see its use in the implementation. Accesses: [2], [0], [3], [1].

    Returns:
        computed result. See the branches below for exact values."""
    a = max(0, p[2] - p[0]) * max(0, p[3] - p[1])
    return max(0, min(p[2], g[2]) - max(p[0], g[0])) * max(0, min(p[3], g[3]) - max(p[1], g[1])) / a if a else 0.0

def bind(pm, pb, parents):
    """Apply the local target-binding procedure to the supplied candidate evidence.

    Args:
        pm: Input to the operation; see its use in the implementation. Accesses: .sum.
        pb: Input to the operation; see its use in the implementation.
        parents: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values."""
    if pm is None or pb is None:
        return ('INVALID_PART', [])
    scores = []
    bad = False
    for tid, gb, gm in parents:
        b = containment(pb, gb)
        if b < 0.5:
            continue
        if gm is None:
            bad = True
            continue
        scores.append({'target_id': tid, 'overlap': float(np.count_nonzero(pm & gm) / pm.sum()), 'containment': b})
    scores.sort(key=lambda x: (-x['overlap'], -x['containment'], x['target_id']))
    if bad:
        return ('COMPETITOR_MASK_INVALID', scores)
    if not scores or scores[0]['overlap'] < 0.6 or scores[0]['containment'] < 0.9:
        return ('LOW_OVERLAP', scores)
    if len(scores) > 1 and scores[0]['overlap'] - scores[1]['overlap'] < 0.2:
        return ('AMBIGUOUS', scores)
    return ('GEOMETRY_CANDIDATE', scores)
PAT = re.compile('(manifest|split|train.*(?:plan|index|record|meta|list)|(?:eval|val|test|holdout).*(?:plan|index|record|meta|list)|screened_plan|dataset.*(?:index|meta|list))', re.I)
HEX = re.compile('(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])')

def provenance(workspace, selected, out):
    """Collect provenance evidence for data-separation checks; this is not independent certification.

    Args:
        workspace: Input to the operation; see its use in the implementation. Accesses: .iterdir.
        selected: Input to the operation; see its use in the implementation.
        out: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""
    hashes = {r['image_sha256']: r['review_image_id'] for r in selected}
    inv = []
    hits = []
    skipped = []
    for root in sorted(workspace.iterdir()):
        if not root.is_dir() or root.is_symlink() or (not root.name.startswith(('PRD31', 'PRD32'))):
            continue
        if root.name.startswith(('PRD32_1127_V142', 'PRD31_32_1127')):
            continue
        for p in root.rglob('*'):
            if not p.is_file() or p.is_symlink() or p.suffix.lower() not in ('.json', '.jsonl', '.csv', '.txt') or (not PAT.search(p.stem)):
                continue
            if p.stat().st_size > 64 * 1024 * 1024:
                skipped.append(str(p))
                continue
            try:
                txt = p.read_text(encoding='utf-8-sig', errors='strict')
            except (OSError, UnicodeError):
                skipped.append(str(p))
                continue
            found = set((m.group().lower() for m in HEX.finditer(txt))) & hashes.keys()
            inv.append({'path': str(p), 'selected_hash_hits': len(found)})
            for h in sorted(found):
                hits.append({'path': str(p), 'image_group': hashes[h], 'image_sha256': h, 'disposition': 'UNREVIEWED_SOURCE_CONTEXT'})
    csvout(out / 'LOCAL_ONLY_PROVENANCE_FILES.csv', inv, ['path', 'selected_hash_hits'])
    csvout(out / 'LOCAL_ONLY_PROVENANCE_HITS.csv', hits, ['path', 'image_group', 'image_sha256', 'disposition'])
    dump(out / 'LOCAL_ONLY_PROVENANCE_SKIPPED.json', skipped)
    return {'manifest_like_files_checked': len(inv), 'files_with_hash_hits': sum((x['selected_hash_hits'] > 0 for x in inv)), 'selected_images_with_hash_hits': len({x['image_group'] for x in hits}), 'skipped_files': len(skipped), 'status': 'MANUAL_PROVENANCE_REVIEW_REQUIRED', 'limitations': 'Exact hash screening in manifest-like JSON/CSV/TXT files under historical PRD31/PRD32 directories only; not a complete training membership or product-level audit. Holdout-list hits may be legitimate.'}

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase.

    Returns:
        None. See the branches below for exact values."""
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['selftest', 'audit'], required=True)
    p.add_argument('--workspace', type=Path, default=Path('/workspace'))
    p.add_argument('--v142-root', type=Path, default=Path('/workspace/PRD32_1127_V142_INDEPENDENT_EVAL'))
    p.add_argument('--annotations', type=Path, default=Path('/workspace/fashion_data/raw/fashionpedia/annotations/instances_attributes_train2020.json'))
    p.add_argument('--result-dir', type=Path, default=Path('/workspace/00_PRD_LATEST/by_name'))
    p.add_argument('--confirm-data-authorization', action='store_true')
    a = p.parse_args()
    m = decode({'size': [4, 4], 'counts': [0, 4, 12]}, 4, 4)
    need(m.sum() == 4, 'RLE_TEST')
    need(bind(m, [0, 0, 1, 4], [('t', [0, 0, 4, 4], np.ones((4, 4), bool))])[0] == 'GEOMETRY_CANDIDATE', 'BIND_TEST')
    need(bind(m, [0, 0, 1, 4], [('t', [0, 0, 4, 4], np.ones((4, 4), bool)), ('u', [0, 0, 4, 4], np.ones((4, 4), bool))])[0] == 'AMBIGUOUS', 'AMBIG_TEST')
    print('GT_GATE_SELFTEST_PASS', flush=True)
    if a.phase == 'selftest':
        return
    need(a.confirm_data_authorization, 'AUTH_REQUIRED')
    sys.path.insert(0, str(a.v142_root))
    import v142 as v
    out = H / 'output'
    sel = v.verified(argparse.Namespace(out=a.v142_root / 'output'))
    ref = v.locked_reference(argparse.Namespace(out=a.v142_root / 'output'))
    need(len(ref) == 611, 'REFERENCE_COUNT')
    need(set(ref) == {t['target_id'] for r in sel for t in r['targets']}, 'REFERENCE_SCOPE')
    need(not (out / 'SUMMARY.json').exists(), 'PRESERVE_OUTPUT')
    out.mkdir(exist_ok=True)
    d = v.checked(a.annotations, v.ANN)
    cats = {int(c['id']): c['name'] for c in d['categories']}
    by = C.defaultdict(list)
    ids = {str(r['image_id']) for r in sel}
    for q in d['annotations']:
        if str(q['image_id']) in ids:
            by[str(q['image_id'])].append(q)
    try:
        import pycocotools
        backend = 'pycocotools'
    except ImportError:
        backend = 'PIL_polygon_diagnostic_and_RLE'
    inst = C.Counter()
    part = C.Counter()
    status = C.defaultdict(C.Counter)
    rr = []
    err = []
    for r in sel:
        w, h = r['size']
        ann = v.unique(by[str(r['image_id'])], 'id')
        parents = []
        for t in r['targets']:
            q = ann[t['annotation_id']]
            need(v.MAP[int(q['category_id'])] == t['category'] and v.bbox(q['bbox'], (w, h)) == t['bbox'], 'GT_DRIFT')
            m = None
            try:
                m = decode(q['segmentation'], w, h)
                inst['valid'] += 1
            except Exception as e:
                inst['invalid'] += 1
                err.append({'image_group': r['review_image_id'], 'id': t['target_id'], 'type': 'instance', 'error': str(e)})
            parents.append((t['target_id'], t['bbox'], m))
        for q in ann.values():
            cid = int(q['category_id'])
            if not 27 <= cid <= 45:
                continue
            name = cats[cid]
            pb = v.bbox(q.get('bbox'), (w, h))
            pm = None
            try:
                pm = decode(q['segmentation'], w, h)
                part['valid'] += 1
            except Exception as e:
                part['invalid'] += 1
                err.append({'image_group': r['review_image_id'], 'id': str(q['id']), 'type': 'part', 'error': str(e)})
            st, ss = bind(pm, pb, parents)
            status[name][st] += 1
            rr.append({'image_group': r['review_image_id'], 'part_annotation_id': str(q['id']), 'part_name': name, 'part_bbox': json.dumps(pb), 'geometry_status': st, 'candidate_target': ss[0]['target_id'] if st == 'GEOMETRY_CANDIDATE' else '', 'candidate_scores': json.dumps(ss), 'confirmed_target': '', 'review_status': 'UNREVIEWED'})
        print('GT', r['review_image_id'], flush=True)
    need(sum(inst.values()) == 611 and sum(part.values()) == 674, 'GT_COUNT_DRIFT')
    csvout(out / 'LOCAL_ONLY_PART_BINDING_REVIEW.csv', rr, list(rr[0]))
    dump(out / 'LOCAL_ONLY_MASK_ERRORS.json', err)
    prov = provenance(a.workspace, sel, out)
    valid = {f: sum((r[f + '_reference'].strip().upper() != 'NA' for r in ref.values())) for f in v.F[1:]}
    n = len(ref) + sum(valid.values())
    need(n == 2345, 'REFERENCE_FIELD_DRIFT')
    su = {'status': 'GT_DIAGNOSTIC_COMPLETE_PROVENANCE_AND_BINDING_REVIEW_REQUIRED', 'reference_locked': True, 'reference_lock_sha256': v.sha((a.v142_root / 'output' / 'LOCAL_ONLY_REFERENCE_LOCK.json').read_bytes()), 'images': len(sel), 'reference_targets': len(ref), 'valid_tags_fields': n, 'mask_backend': backend, 'instance_mask_decode': dict(inst), 'part_mask_decode': dict(part), 'part_geometry_candidates_by_name': {k: dict(x) for k, x in status.items()}, 'part_geometry_candidate_total': sum((x['GEOMETRY_CANDIDATE'] for x in status.values())), 'human_confirmed_part_parents': 0, 'provenance': prov, 'model_calls': 0, 'limitations': ['Geometry candidates are not verified parent labels. Missing annotations are not negative queries.', 'PIL polygon fallback is not exact COCO rasterization and cannot be used as official mask IoU ground truth.', 'Part types and query denominator require PRD mapping and review.', 'No acceptance score. No full provenance certification.']}
    dump(out / 'SUMMARY.json', su)
    a.result_dir.mkdir(parents=True, exist_ok=True)
    dest = a.result_dir / (NAME + '_RESULTS.zip')
    need(not dest.exists(), 'PRESERVE_RESULT')
    with zipfile.ZipFile(dest, 'x', zipfile.ZIP_DEFLATED) as z:
        z.write(out / 'SUMMARY.json', 'SUMMARY.json')
    with zipfile.ZipFile(dest) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    print(json.dumps(su, ensure_ascii=False, indent=2))
    print('RESULT', dest)
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L19: Exact COCO rasterization where available; PIL polygon rasterization is diagnostic only.
# Original L81: Only inspect manifest-like metadata. A hit is evidence to examine, not automatic leakage:
# Original L82: historical holdout/exclusion manifests can legitimately include selected images.
