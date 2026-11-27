# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Train-only manual label audit, CPU. Never decode DEV or holdout images."""
import argparse, collections, csv, random, zipfile, shutil, hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import v115 as g
H = g.H
O = H / 'output_v116'
DEST = H.parent / 'PRD31_1127_V116_TRAIN_LABEL_AUDIT_RESULTS.zip'
LATEST = H.parent / '00_PRD_LATEST/by_name' / DEST.name
need = g.need
SEED = 20261127

def sample(pool):
    """Implement the sample operation in this experiment.

    Args:
        pool: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    rng = random.Random(SEED)
    base = rng.sample(pool, 60)
    used = {r['key'] for r in base}
    usedimg = {r['image_id'] for r in base}
    out = [('random_query', r) for r in base]
    counts = collections.Counter((r['category'] for r in pool))
    groups = [('pocket', lambda r: r['name'] == 'pocket'), ('neckline', lambda r: r['name'] == 'neckline'), ('rivet', lambda r: r['name'] == 'rivet'), ('zipper', lambda r: r['name'] == 'zipper'), ('rare_other', lambda r: counts[r['category']] < 100 and r['name'] not in ('rivet', 'zipper'))]
    for name, pred in groups:
        cand = [r for r in pool if r['key'] not in used and pred(r)]
        rng.shuffle(cand)
        n = 0
        for r in cand:
            if r['image_id'] in usedimg:
                continue
            used.add(r['key'])
            usedimg.add(r['image_id'])
            out.append(('target_' + name, r))
            n += 1
            if n == 12:
                break
        need(n == 12, 'STRATUM_TOO_SMALL:' + name)
    need(len(out) == 120 and len(used) == 120, 'SAMPLE_COUNT')
    return out

def tint(im, mask, color):
    """Implement the tint operation in this experiment.

    Args:
        im: Image input. Accesses: .size.
        mask: Input to the operation; see its use in the implementation. Accesses: .astype.
        color: Input to the operation; see its use in the implementation.

    Returns:
        result of Image.composite. See the branches below for exact values."""
    overlay = Image.new('RGB', im.size, color)
    alpha = Image.fromarray(mask.astype('uint8') * 105)
    return Image.composite(overlay, im, alpha)

def fit(im, size):
    """Implement the fit operation in this experiment.

    Args:
        im: Image input. Accesses: .copy.
        size: Input to the operation; see its use in the implementation.

    Returns:
        `a`. See the branches below for exact values."""
    a = im.copy()
    a.thumbnail(size, Image.Resampling.LANCZOS)
    return a

def panel(im, parent, part, box, code, name):
    """Implement the panel operation in this experiment.

    Args:
        im: Image input. Accesses: .size, .crop.
        parent: Input to the operation; see its use in the implementation. Accesses: .shape.
        part: Input to the operation; see its use in the implementation. Accesses: .shape.
        box: Input to the operation; see its use in the implementation.
        code: Input to the operation; see its use in the implementation.
        name: Input to the operation; see its use in the implementation.

    Returns:
        `canvas`. See the branches below for exact values."""
    w, h = im.size
    need(parent.shape == part.shape == (h, w), 'IMAGE_MASK_SHAPE')
    overlay = tint(tint(im, parent, (35, 130, 240)), part, (255, 165, 0))
    d = ImageDraw.Draw(overlay)
    x, y, X, Y = g.bbox(part)
    d.rectangle((x, y, X - 1, Y - 1), outline=(255, 80, 0), width=max(1, round(min(w, h) / 300)))
    crop = im.crop(tuple(box))
    mark = overlay.crop(tuple(box))
    canvas = Image.new('RGB', (960, 450), 'white')
    d = ImageDraw.Draw(canvas)
    d.text((12, 8), f'{code} | expected part: {name}', fill='black')
    for i, (label, view) in enumerate([('Full image / parent blue, part orange', overlay), ('Parent crop / original', crop), ('Parent crop / mask overlay', mark)]):
        d.text((i * 320 + 8, 30), label, fill='black')
        small = fit(view, (310, 405))
        canvas.paste(small, (i * 320 + (320 - small.width) // 2, 45 + (405 - small.height) // 2))
    return canvas

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    p = []
    names = ['pocket', 'neckline', 'rivet', 'zipper', 'bow', 'bead']
    for i, n in enumerate(names):
        for j in range(90):
            p.append({'key': (i, j), 'image_id': i * 1000 + j, 'name': n, 'category': i})
    a = sample(p)
    need(a == sample(p), 'NONDETERMINISTIC')
    m = np.zeros((40, 60), bool)
    m[5:30, 10:50] = 1
    q = np.zeros_like(m)
    q[10:20, 15:25] = 1
    need(panel(Image.new('RGB', (60, 40)), m, q, [5, 0, 55, 35], 'T001', 'pocket').size == (960, 450), 'PANEL')
    print('V116_SELFTEST_PASS', flush=True)

def run():
    """Execute the experiment procedure defined by this module."""
    import v66 as b
    selftest()
    need(b.H.resolve() == H, 'PROJECT_DIR_MISMATCH')
    for f, h in g.LOCK.items():
        need(g.sha(H / f) == h, 'SOURCE_DRIFT:' + f)
    p = b.frozen()
    old = g.read(H / 'output/PLAN.json')
    new = g.read(H / '../PRD31_1125_V67_1_MASK_GATE/output/TRAIN_PLAN.json')
    man = g.read(H / '../PRD31_1125_V67_DATA_GATE/output/EXPANSION_MANIFEST.json')
    need(old['names'] == new['names'], 'ONTOLOGY')
    need(new['manifest_sha256'] == g.LOCK['../PRD31_1125_V67_DATA_GATE/output/EXPANSION_MANIFEST.json'], 'MANIFEST_DRIFT')
    need(g.sha(p['annotation_path']) == old['annotation_sha256'] == new['annotation_sha256'] == man['annotation_sha256'], 'ANN_DRIFT')
    legacy = {r['image_id']: r for r in p['images'] if r['split'] == 'train'}
    dev = {r['image_id']: r for r in p['images'] if r['split'] == 'dev'}
    tr = {r['image_id']: r for r in man['images'] if r['split'] == 'new_train'}
    hold = {r['image_id']: r for r in man['images'] if r['split'] == 'new_holdout'}
    need(len(tr) == 4351 and len(hold) == 768 and (not set(tr) & set(hold)), 'SPLIT')
    need(not set(tr) & {r['image_id'] for r in p['images']} and (not set(hold) & {r['image_id'] for r in p['images']}), 'ID_LEAK')
    need(not {r['image_sha256'] for r in tr.values()} & {r['image_sha256'] for r in list(hold.values()) + p['images']}, 'SHA_LEAK')
    need(not {r['image_sha256'] for r in legacy.values()} & {r['image_sha256'] for r in dev.values()}, 'OLD_SHA_LEAK')
    need(len(new['cases']) == 5580 and all((r['split'] == 'new_train' and r['image_id'] in tr and (tr[r['image_id']]['image_sha256'] == r['image_sha256']) for r in new['cases'])), 'NEW_SPLIT')
    pool = []
    for split, cases, src in [('legacy_train', [r for r in old['cases'] if r['split'] == 'train'], legacy), ('expanded_train', new['cases'], tr)]:
        for r in cases:
            im = src[r['image_id']]
            need(im['image_sha256'] == r['image_sha256'], 'SOURCE_ID')
            for q in r['queries']:
                if not q['resized_positive']:
                    continue
                c = int(q['category'])
                pool.append({'key': g.key({**r, **q}), 'image_id': r['image_id'], 'category': c, 'name': old['names'][str(c)], 'split': split, 'case': r, 'q': q, 'src': im})
    need(len(pool) == 12425 and len({r['key'] for r in pool}) == 12425, 'POOL_DRIFT')
    selection = sample(pool)
    ann = {int(a['id']): a for a in g.read(p['annotation_path'])['annotations']}
    O.mkdir()
    (O / 'review').mkdir()
    rows = []
    with zipfile.ZipFile(p['source_archive']) as z:
        for i, (cohort, r) in enumerate(selection, 1):
            code = f'T{i:03d}'
            src = r['src']
            case = r['case']
            q = r['q']
            iid = r['image_id']
            pid = case['parent_id']
            ids = q['part_ids']
            allowed = set(src['annotation_ids'])
            need(iid not in dev and iid not in hold, 'FORBIDDEN_SPLIT')
            need(pid in allowed and ann[pid]['image_id'] == iid and (ann[pid]['category_id'] <= 12), 'PARENT_BINDING')
            need(all((a in allowed and ann[a]['image_id'] == iid and (ann[a]['category_id'] == r['category']) for a in ids)), 'PART_BINDING')
            im = b.input_image(src, z)
            w, h = im.size
            parent = b.decode(ann[pid]['segmentation'], w, h) > 0
            box = case['box']
            need(b.crop_box(parent) == box, 'CROP_DRIFT')
            part = np.logical_or.reduce([b.decode(ann[a]['segmentation'], w, h) > 0 for a in ids])
            need(b.bbox(part) == q['bbox'] and int(part.sum()) == q['pixels'], 'PART_DRIFT')
            x, y, X, Y = box
            need(bool(b.resize_mask(part[y:Y, x:X], (160, 160)).any()), 'RESIZE_DRIFT')
            overlaps = []
            for a in allowed:
                if ann[a]['category_id'] <= 12:
                    need(ann[a]['image_id'] == iid, 'OTHER_PARENT_BINDING')
                    mask = parent if a == pid else b.decode(ann[a]['segmentation'], w, h) > 0
                    overlaps.append((a, float((mask & part).sum() / part.sum())))
            own = next((v for a, v in overlaps if a == pid))
            other = max((v for a, v in overlaps if a != pid), default=0.0)
            f = O / 'review' / f'{code}.jpg'
            panel(im, parent, part, box, code, r['name']).save(f, quality=91)
            rows.append({'review_id': code, 'cohort': cohort, 'split': r['split'], 'image_sha256': src['image_sha256'], 'parent_id': pid, 'category_id': r['category'], 'expected_part': r['name'], 'part_ids': ';'.join(map(str, ids)), 'area_fraction': float(part[y:Y, x:X].sum() / ((X - x) * (Y - y))), 'parent_overlap': own, 'max_other_parent_overlap': other, 'image': f'review/{code}.jpg', 'review_sha256': g.sha(f), 'category_review': '', 'parent_review': '', 'boundary_review': '', 'visibility_review': '', 'review_decision': '', 'notes': ''})
            if i % 20 == 0:
                print('V116 audit', i, '/120', flush=True)
    with (O / 'REVIEW.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    g.write(O / 'SUMMARY.json', {'status': 'TRAIN_LABEL_REVIEW_PENDING', 'seed': SEED, 'source_locks': g.LOCK, 'pool_queries': len(pool), 'sample_queries': len(rows), 'random_queries': 60, 'targeted_queries': 60, 'cohort_counts': dict(collections.Counter((r['cohort'] for r in rows))), 'category_counts': dict(collections.Counter((r['expected_part'] for r in rows))), 'unique_images': len({r['image_sha256'] for r in rows}), 'review_csv_sha256': g.sha(O / 'REVIEW.csv'), 'dev_image_reads': 0, 'holdout_image_reads': 0, 'limits': ['No labels changed; no model inference or training.', 'Random cohort is query-level; targeted cohort is intentionally biased and must be analyzed separately.', 'Source annotation may be incomplete; ambiguous cases require manual adjudication.', 'Export contains authorized training RGB images; share only through approved channels.']})
    with zipfile.ZipFile(DEST, 'x', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.rglob('*')):
            if f.is_file():
                z.write(f, f.relative_to(O))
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
    a.add_argument('--confirm-review-export', action='store_true')
    x = a.parse_args()
    if x.phase == 'selftest':
        selftest()
    else:
        need(x.confirm_data_authorization and x.confirm_review_export, 'AUTHORIZED_TRAIN_IMAGE_REVIEW_EXPORT_REQUIRED')
        need(not O.exists() and (not DEST.exists()) and (not LATEST.exists()), 'PRESERVE_PRIOR_OUTPUT')
        run()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
