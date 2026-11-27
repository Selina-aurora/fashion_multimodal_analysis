# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Shared VAL200 annotation inventory and cluster-aware V142 wrapper. No model calls in audit."""
import argparse, collections as C, csv, hashlib, json, math, random, sys, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent
DEFAULT = Path('/workspace/PRD32_1127_V142_INDEPENDENT_EVAL')
F = ('primary_color', 'pattern', 'visible_design')
PAIR = {'E0116': 'E0049', 'E0142': 'E0139'}

def need(v, m):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        v: Input to the operation; see its use in the implementation.
        m: Failure message or metric input, as used below.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not v:
        raise RuntimeError(m)

def sha(p):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        p: Local path or input record, as used below. Accesses: .read_bytes.

    Returns:
        result of hashlib.sha256(p.read_bytes()).hexdigest. See the branches below for exact values."""
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    """Load the recorded JSON artifact from its specified path.

    Args:
        p: Local path or input record, as used below. Accesses: .read_text.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(p.read_text(encoding='utf-8-sig'))

def dump(p, x):
    """Serialize the supplied record to the specified artifact path.

    Args:
        p: Local path or input record, as used below. Accesses: .write_text.
        x: Input to the operation; see its use in the implementation."""
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def rows(p):
    """Read tabular records from the specified CSV input.

    Args:
        p: Local path or input record, as used below. Accesses: .open.

    Returns:
        result of list. See the branches below for exact values."""
    return list(csv.DictReader(p.open(encoding='utf-8-sig')))

def cluster(x):
    """Implement the cluster operation in this experiment.

    Args:
        x: Input to the operation; see its use in the implementation.

    Returns:
        result of PAIR.get. See the branches below for exact values."""
    return PAIR.get(x, x)

def mask_present(a, w, h):
    """Implement the mask present operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .get.
        w: Input to the operation; see its use in the implementation.
        h: Input to the operation; see its use in the implementation.

    Returns:
        result of any, computed result. See the branches below for exact values."""
    s = a.get('segmentation')
    if isinstance(s, list):
        return any((isinstance(p, list) and len(p) >= 6 and (len(p) % 2 == 0) and all((isinstance(v, (float, int)) and math.isfinite(v) for v in p)) for p in s))
    return isinstance(s, dict) and s.get('size') == [h, w] and bool(s.get('counts'))

def grouped_summary(original, rr):
    """Aggregate evaluation evidence by the declared statistical cluster.

    Args:
        original: Input to the operation; see its use in the implementation.
        rr: Evaluation or output records.

    Returns:
        `result`. See the branches below for exact values."""
    result = original([{**r, 'image_id': cluster(r['image_id'])} for r in rr])
    result['overall']['cluster_unit'] = 'image or visually linked outfit group'
    return result

def audit(root, ann_path, result_dir):
    """Inspect the relevant evidence and produce diagnostics without claiming acceptance.

    Args:
        root: Input to the operation; see its use in the implementation.
        ann_path: Input to the operation; see its use in the implementation.
        result_dir: Input to the operation; see its use in the implementation. Accesses: .mkdir."""
    sys.path.insert(0, str(root))
    import v142 as v
    out = root / 'output'
    a = argparse.Namespace(out=out)
    selected = v.verified(a)
    refs = rows(H / 'V142_REFERENCE_DRAFT_611.csv')
    template = rows(out / 'LOCAL_ONLY_REFERENCE_TEMPLATE.csv')
    rid = v.unique(refs, 'target')
    exp = v.unique(template, 'target')
    need(set(rid) == set(exp), 'REFERENCE_SCOPE')
    for k, r in rid.items():
        need(all((r[x] == exp[k][x] for x in ('target', 'image_file', 'reference_category'))), 'REFERENCE_DRIFT:' + k)
        need(all((r[f + '_reference'].strip() for f in F)), 'EMPTY_REFERENCE:' + k)
    ids = {r['review_image_id'] for r in selected}
    need(set(PAIR) | set(PAIR.values()) <= ids, 'CLUSTER_IDS')
    need(len(selected) == 200 and len(refs) == 611, 'SCOPE_DRIFT')
    d = v.checked(ann_path, v.ANN)
    cats = {int(c['id']): c for c in d['categories']}
    by = C.defaultdict(list)
    imids = {str(r['image_id']) for r in selected}
    for q in d['annotations']:
        if str(q['image_id']) in imids:
            by[str(q['image_id'])].append(q)
    instances = C.Counter()
    masks = C.Counter()
    crowd = C.Counter()
    parts = C.Counter()
    part_masks = C.Counter()
    part_boxes = C.Counter()
    gt = []
    for r in selected:
        W, Hh = r['size']
        aa = by[str(r['image_id'])]
        ix = v.unique(aa, 'id')
        targets = []
        pp = []
        for t in r['targets']:
            q = ix[t['annotation_id']]
            c = t['category']
            need(v.MAP[int(q['category_id'])] == c and v.bbox(q['bbox'], (W, Hh)) == t['bbox'], 'GT_DRIFT')
            instances[c] += 1
            m = mask_present(q, W, Hh)
            masks[c] += int(m)
            crowd[c] += int(bool(q.get('iscrowd', 0)))
            targets.append({**t, 'mask_metadata_present': m, 'iscrowd': bool(q.get('iscrowd', 0))})
        for q in aa:
            cid = int(q['category_id'])
            if cid not in range(27, 46):
                continue
            name = cats[cid]['name']
            parts[name] += 1
            b = v.bbox(q.get('bbox'), (W, Hh))
            m = mask_present(q, W, Hh)
            part_boxes[name] += int(b is not None)
            part_masks[name] += int(m)
            pp.append({'annotation_id': str(q['id']), 'part_category_id': cid, 'part_name': name, 'bbox': b, 'mask_metadata_present': m, 'parent_status': 'UNREVIEWED'})
        gt.append({'image_group': r['review_image_id'], 'statistical_cluster': cluster(r['review_image_id']), 'image_id': r['image_id'], 'image_sha256': r['image_sha256'], 'targets': targets, 'parts': pp})
    valid = {f: sum((r[f + '_reference'].strip().upper() != 'NA' for r in refs)) for f in F}
    n = len(refs) + sum(valid.values())
    summary = {'status': 'SHARED_GT_INVENTORY_COMPLETE_PROVENANCE_PENDING', 'images': len(selected), 'statistical_clusters': len({cluster(x) for x in ids}), 'targets': len(refs), 'tags_valid_fields': {'category': len(refs), **valid}, 'tags_total_fields': n, 'tags_correct_target_90pct': math.ceil(0.9 * n), 'instance_counts': dict(instances), 'mask_metadata_present_by_category': dict(masks), 'crowd_by_category': dict(crowd), 'part_annotation_counts': dict(parts), 'part_valid_bbox_counts': dict(part_boxes), 'part_mask_metadata_present_counts': dict(part_masks), 'part_raw_category_ids': {str(k): cats[k]['name'] for k in sorted(cats) if 27 <= k <= 45}, 'reference_csv_sha256': sha(H / 'V142_REFERENCE_DRAFT_611.csv'), 'cluster_csv_sha256': sha(H / 'V142_DUPLICATE_RECHECK_VISUAL.csv'), 'limitations': ['Mask metadata presence is not decoded-mask quality.', 'Part parent assignment and PRD query mapping not yet verified; missing part labels are not negatives.', 'VQA and copy labels not available.', 'Original V142 audit covers known sources only; product and historical exposure require confirmation.', 'No model calls or accuracy measurements in this audit.']}
    local = H / 'output'
    local.mkdir(exist_ok=True)
    dump(local / 'LOCAL_ONLY_SHARED_GT.json', gt)
    dump(local / 'SUMMARY.json', summary)
    result_dir.mkdir(parents=True, exist_ok=True)
    dest = result_dir / 'PRD31_32_1127_SHARED_VAL200_AUDIT_RESULTS.zip'
    need(not dest.exists(), 'PRESERVE_EXISTING_RESULT')
    with zipfile.ZipFile(dest, 'x', zipfile.ZIP_DEFLATED) as z:
        z.write(local / 'SUMMARY.json', 'SUMMARY.json')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('RESULT', dest)

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase.

    Returns:
        None. See the branches below for exact values."""
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['selftest', 'audit', 'lock-reference', 'live', 'score'], required=True)
    p.add_argument('--v142-root', type=Path, default=DEFAULT)
    p.add_argument('--annotations', type=Path, default=Path('/workspace/fashion_data/raw/fashionpedia/annotations/instances_attributes_train2020.json'))
    p.add_argument('--result-dir', type=Path, default=Path('/workspace/00_PRD_LATEST/by_name'))
    p.add_argument('--review', type=Path)
    p.add_argument('--confirm-data-authorization', action='store_true')
    p.add_argument('--confirm-blind-review', action='store_true')
    p.add_argument('--confirm-holdout-unexposed', action='store_true')
    p.add_argument('--confirm-local-model', action='store_true')
    a = p.parse_args()
    need(cluster('E0116') == 'E0049' and cluster('E0142') == 'E0139' and (cluster('E0001') == 'E0001'), 'CLUSTER_TEST')
    need(mask_present({'segmentation': [[1, 1, 4, 1, 4, 4]]}, 10, 10) and (not mask_present({'segmentation': []}, 10, 10)), 'MASK_TEST')
    print('SHARED_VAL_SELFTEST_PASS')
    if a.phase == 'selftest':
        return
    need(a.confirm_data_authorization, 'AUTH_REQUIRED')
    if a.phase == 'audit':
        audit(a.v142_root, a.annotations, a.result_dir)
        return
    sys.path.insert(0, str(a.v142_root))
    import v142 as v
    original = v.summarize
    v.summarize = lambda rr: grouped_summary(original, rr)
    args = ['v142.py', '--phase', a.phase, '--annotations', str(a.annotations), '--result-dir', str(a.result_dir), '--confirm-data-authorization']
    if a.phase == 'lock-reference':
        args += ['--review', str(a.review or H / 'V142_REFERENCE_DRAFT_611.csv')]
        need(a.confirm_blind_review, 'CONFIRM_REFERENCE_REVIEW_REQUIRED')
    elif a.phase == 'score':
        need(a.review is not None, 'SCORE_CSV_REQUIRED')
        args += ['--review', str(a.review)]
    for flag in ('confirm_blind_review', 'confirm_holdout_unexposed', 'confirm_local_model'):
        if getattr(a, flag):
            args.append('--' + flag.replace('_', '-'))
    sys.argv = args
    v.main()
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L21: Preserve per-category/field counts, group correlated outfits for bootstrap.
# Original L43: Only enumerate metadata; do not infer negative queries or true parent assignment.
