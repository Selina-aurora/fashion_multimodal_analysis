# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Prepare parent-binding review, inspect exact-hit manifest role. Never certify provenance automatically."""
import argparse, collections, csv, hashlib, io, json, sys, zipfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
import numpy as np
H = Path(__file__).resolve().parent

def require(x, msg):
    """Enforce the specified prerequisite; fail rather than proceed with invalid evidence.

    Args:
        x: Input to the operation; see its use in the implementation.
        msg: Input to the operation; see its use in the implementation.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not x:
        raise RuntimeError(msg)

def rows(p):
    """Read tabular records from the specified CSV input.

    Args:
        p: Local path or input record, as used below. Accesses: .open.

    Returns:
        result of list. See the branches below for exact values."""
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write_csv(p, rr):
    """Implement the write csv operation in this experiment.

    Args:
        p: Local path or input record, as used below. Accesses: .open.
        rr: Evaluation or output records. Accesses: [0]."""
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rr[0]))
        w.writeheader()
        w.writerows(rr)

def write_json(p, x):
    """Implement the write json operation in this experiment.

    Args:
        p: Local path or input record, as used below. Accesses: .write_text.
        x: Input to the operation; see its use in the implementation."""
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def sha(b):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        b: Second operand or bounding-box input, as used below.

    Returns:
        result of hashlib.sha256(b).hexdigest. See the branches below for exact values."""
    return hashlib.sha256(b).hexdigest()

def render(im, pm, pb, parents, candidate, title):
    """Implement the render operation in this experiment.

    Args:
        im: Image input. Accesses: .copy, .width, .height, .crop, .size.
        pm: Input to the operation; see its use in the implementation.
        pb: Input to the operation; see its use in the implementation. Accesses: [0], [1], [2], [3].
        parents: Input to the operation; see its use in the implementation.
        candidate: Input to the operation; see its use in the implementation.
        title: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    view = im.copy()
    arr = np.array(view)
    arr[pm] = (arr[pm] * 0.52 + np.array([20, 230, 80]) * 0.48).astype('uint8')
    view = Image.fromarray(arr)
    d = ImageDraw.Draw(view)
    lw = max(2, min(im.size) // 250)
    for t in parents:
        b = t['bbox']
        c = (30, 160, 255) if t['target_id'] == candidate else (255, 190, 45)
        d.rectangle((b[0], b[1], b[2] - 1, b[3] - 1), outline=c, width=lw)
    d.rectangle((pb[0], pb[1], pb[2] - 1, pb[3] - 1), outline=(20, 255, 70), width=lw)
    thumb = ImageOps.contain(view, (650, 530))
    out = Image.new('RGB', (1040, 585), 'white')
    out.paste(thumb, (0, 40))
    d = ImageDraw.Draw(out)
    sx = thumb.width / im.width
    sy = thumb.height / im.height
    for t in parents:
        b = t['bbox']
        label = t['target_id'] + ' ' + t['category']
        xy = (min(thumb.width - 100, max(0, int(b[0] * sx))), max(40, int(b[1] * sy) + 40))
        c = (0, 80, 190) if t['target_id'] == candidate else (130, 85, 0)
        d.text(xy, label, fill=c, stroke_width=1, stroke_fill='white')
    x, y, X, Y = pb
    dx = max(8, int(0.4 * (X - x)))
    dy = max(8, int(0.4 * (Y - y)))
    crop = im.crop((max(0, x - dx), max(0, y - dy), min(im.width, X + dx), min(im.height, Y + dy)))
    crop = ImageOps.contain(crop, (380, 490))
    out.paste(crop, (655, 60))
    d.text((655, 42), 'Original part crop', fill='black')
    d.text((5, 5), title, fill='black')
    d.text((5, 20), 'Green = part; blue = suggested parent; orange = other instances', fill='black')
    return out

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase.

    Returns:
        None. See the branches below for exact values."""
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['selftest', 'prepare'], required=True)
    p.add_argument('--workspace', type=Path, default=Path('/workspace'))
    p.add_argument('--confirm-data-authorization', action='store_true')
    a = p.parse_args()
    im = Image.new('RGB', (40, 30), 'white')
    m = np.zeros((30, 40), bool)
    m[5:10, 5:12] = True
    require(render(im, m, [5, 5, 12, 10], [{'bbox': [0, 0, 30, 25], 'target_id': 'E0001_01', 'category': 'top'}], 'E0001_01', 'TEST').size == (1040, 585), 'render_test')
    print('SELFTEST_PASS', flush=True)
    if a.phase == 'selftest':
        return
    require(a.confirm_data_authorization, 'AUTH_REQUIRED')
    w = a.workspace
    vr = w / 'PRD32_1127_V142_INDEPENDENT_EVAL'
    gr = w / 'PRD31_32_1127_VAL200_GT_GATE'
    sys.path[:0] = [str(vr), str(gr)]
    import v142 as v
    import gt_gate as g
    vo = vr / 'output'
    go = gr / 'output'
    sel = v.verified(argparse.Namespace(out=vo))
    ref = v.locked_reference(argparse.Namespace(out=vo))
    su = g.read(go / 'SUMMARY.json')
    require(su['reference_lock_sha256'] == sha((vo / 'LOCAL_ONLY_REFERENCE_LOCK.json').read_bytes()), 'REFERENCE_DRIFT')
    require(len(sel) == 200 and len(ref) == 611, 'SCOPE')
    by_group = {r['review_image_id']: r for r in sel}
    rr = rows(go / 'LOCAL_ONLY_PART_BINDING_REVIEW.csv')
    require(len(rr) == 674 and len({(r['image_group'], r['part_annotation_id']) for r in rr}) == 674, 'PART_SCOPE')
    hits = rows(go / 'LOCAL_ONLY_PROVENANCE_HITS.csv')
    require(len({r['image_group'] for r in hits}) == 200, 'HIT_SCOPE_DRIFT')
    sources = []
    expected = w / 'PRD31_1125_V67_DATA_GATE/output/EXPANSION_MANIFEST.json'
    grouped = collections.defaultdict(list)
    for r in hits:
        grouped[r['path']].append(r)
    for name, hit in grouped.items():
        src = Path(name)
        entry = {'path': str(src.relative_to(w)) if src.is_relative_to(w) else src.name, 'hits': len(hit), 'role': 'UNRESOLVED', 'split_counts': {}}
        if src.is_file() and src.resolve() == expected.resolve() and (sha(src.read_bytes()) == v.MAN):
            data = v.checked(src, v.MAN)['images']
            lookup = collections.defaultdict(set)
            for x in data:
                lookup[x['image_sha256']].add(x['split'])
            counts = collections.Counter(('+'.join(sorted(lookup.get(x['image_sha256'], {'UNKNOWN'}))) for x in hit))
            entry['split_counts'] = dict(counts)
            if set(counts) == {'new_holdout'}:
                entry['role'] = 'KNOWN_V67_HOLDOUT_LIST_MATCH_NOT_EVIDENCE_OF_TRAINING'
        sources.append(entry)
    out = H / 'output'
    require(not out.exists(), 'PRESERVE_OUTPUT')
    out.mkdir()
    pics = out / 'LOCAL_ONLY_PART_IMAGES'
    pics.mkdir()
    ann_path = w / 'fashion_data/raw/fashionpedia/annotations/instances_attributes_train2020.json'
    ann = v.checked(ann_path, v.ANN)
    ids = {str(r['image_id']) for r in sel}
    index = {(str(q['image_id']), str(q['id'])): q for q in ann['annotations'] if str(q['image_id']) in ids}
    del ann
    for r in rr:
        r['review_image_file'] = ''
        r['allowed_parent_ids'] = ''
        r['review_note'] = ''
        r['confirmed_target'] = ''
        r['review_status'] = 'UNREVIEWED'
    archive = w / 'fashion_data/raw/fashionpedia/train2020.zip'
    by = collections.defaultdict(list)
    for r in rr:
        by[r['image_group']].append(r)
    with zipfile.ZipFile(archive) as z:
        for group, rs in by.items():
            row = by_group[group]
            raw = z.read(row['member'])
            require(sha(raw) == row['image_sha256'], 'IMAGE_DRIFT')
            im = Image.open(io.BytesIO(raw)).convert('RGB')
            require(list(im.size) == row['size'], 'SIZE_DRIFT')
            for r in rs:
                q = index[str(row['image_id']), r['part_annotation_id']]
                pb = json.loads(r['part_bbox'])
                require(pb == v.bbox(q['bbox'], im.size), 'BBOX_DRIFT')
                pm = g.decode(q['segmentation'], *im.size)
                fn = f"{group}_{r['part_annotation_id']}.jpg"
                require(Path(fn).name == fn, 'FILENAME')
                r['review_image_file'] = fn
                r['allowed_parent_ids'] = ';'.join((t['target_id'] for t in row['targets']))
                render(im, pm, pb, row['targets'], r['candidate_target'], f"{group} part {r['part_annotation_id']} {r['part_name']} | {r['geometry_status']} | {r['candidate_target'] or 'no candidate'}").save(pics / fn, quality=87)
            print('REVIEW', group, len(rs), flush=True)
    write_csv(out / 'LOCAL_ONLY_PART_REVIEW.csv', rr)
    summary = {'status': 'REVIEW_REQUIRED', 'images': len(by), 'part_rows': len(rr), 'parent_confirmed': 0, 'provenance_sources': sources, 'limitations': ['A holdout-list match is not proof of no historical exposure. Inspect all training/evaluation logs and product identity overlap.', 'Review each positive part independently; no negative labels inferred from missing annotations.', 'Part mapping to PRD query vocabulary still requires review.', 'No model inference or acceptance score.']}
    write_json(out / 'SUMMARY.json', summary)
    dest = w / '00_PRD_LATEST/by_name/PRD31_32_1127_VAL200_REVIEW_PREP_RESULTS.zip'
    dest.parent.mkdir(parents=True, exist_ok=True)
    require(not dest.exists(), 'PRESERVE_RESULT')
    with zipfile.ZipFile(dest, 'x', zipfile.ZIP_DEFLATED) as z:
        z.write(out / 'SUMMARY.json', 'SUMMARY.json')
    with zipfile.ZipFile(dest) as z:
        require(z.testzip() is None, 'ZIP_CRC')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('RESULT', dest, flush=True)
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L19: Full context with candidate highlighted; second panel is zoom of actual part.
