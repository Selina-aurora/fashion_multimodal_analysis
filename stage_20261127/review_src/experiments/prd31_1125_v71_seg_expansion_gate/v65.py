# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Fashionpedia official train intake. Read-only sources, no model training or network calls."""
import argparse, collections as C, hashlib, io, json, random, math, sys, traceback, zipfile
from pathlib import Path
from PIL import Image
import v64 as base
import v64_4 as prev
import v64_2 as ab
H = Path(__file__).resolve().parent
R = H / 'reference'
O = H / 'output'
O.mkdir(exist_ok=True)
need, sha, read, write = (base.need, base.sha, base.read, base.write)
SEED = 20261128
QUOTAS = {'train': 30, 'dev': 10}
ACC = {13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 25}

def verify():
    """Validate the inputs or run evidence against the experiment’s declared constraints.

    Returns:
        4-element tuple. See the branches below for exact values."""
    for n, v in read(R / 'v65_lock.json').items():
        need(sha(R / n) == v, 'REFERENCE_DRIFT:' + n)
    p, f, v, s = prev.verify()
    q = read(R / 'V64_4_PLAN.json')
    res = read(R / 'V64_4_SUMMARY.json')
    prev.validate_plan(p, q)
    need(res['status'] == 'COMPLETE_DIAGNOSTIC_NOT_ACCEPTED' and res['publish_allowed'] is False and (res['plan_sha256'] == sha(R / 'V64_4_PLAN.json') == read(R / 'V64_4_PREP.json')['plan_sha256']), 'V644_CHAIN')
    for k in prev.SETS:
        ab.validate_records(res['baseline'][k], p[k])
        for a in res['arms'].values():
            ab.validate_records(a['evaluation'][k], p[k])
    return (p, f, q, res)

def index_unique(items, key):
    """Implement the index unique operation in this experiment.

    Args:
        items: Input to the operation; see its use in the implementation.
        key: Input to the operation; see its use in the implementation.

    Returns:
        `d`. See the branches below for exact values."""
    d = {int(x[key]): x for x in items}
    need(len(d) == len(items), 'DUPLICATE_ID:' + key)
    return d

def taxonomy(d):
    """Implement the taxonomy operation in this experiment.

    Args:
        d: Input to the operation; see its use in the implementation. Accesses: ['categories'], ['attributes'].

    Returns:
        2-element tuple. See the branches below for exact values."""
    c = index_unique(d['categories'], 'id')
    a = index_unique(d['attributes'], 'id')
    return (c, a)

def anchors(cid, cat):
    """Implement the anchors operation in this experiment.

    Args:
        cid: Input to the operation; see its use in the implementation.
        cat: Input to the operation; see its use in the implementation. Accesses: ['name'].

    Returns:
        'shoe', 'bag', 'accessory', computed result, None. See the branches below for exact values."""
    if cid == 23:
        return 'shoe'
    if cid == 24:
        return 'bag'
    if cid in ACC:
        return 'accessory'
    if cid >= 27 and cid <= 45:
        return 'part:' + cat['name']
    return None

def inspect_ann(d, val):
    """Implement the inspect ann operation in this experiment.

    Args:
        d: Input to the operation; see its use in the implementation. Accesses: ['images'], ['annotations'], .get.
        val: Input to the operation; see its use in the implementation. Accesses: ['images'].

    Returns:
        5-element tuple. See the branches below for exact values."""
    cats, attrs = taxonomy(d)
    vc, va = taxonomy(val)
    need(len(cats) == 46 and len(attrs) == 294, 'ONTOLOGY_SIZE')
    need({k: x['name'] for k, x in cats.items()} == {k: x['name'] for k, x in vc.items()}, 'CATEGORY_ONTOLOGY_DRIFT')
    need({k: x['name'] for k, x in attrs.items()} == {k: x['name'] for k, x in va.items()}, 'ATTRIBUTE_ONTOLOGY_DRIFT')
    need(cats[23]['name'] == 'shoe' and cats[24]['name'] == 'bag, wallet', 'RARE_CLASS_MAPPING')
    images = index_unique(d['images'], 'id')
    annotations = index_unique(d['annotations'], 'id')
    valnames = {Path(x['file_name']).name for x in val['images']}
    names = [Path(x['file_name']).name for x in images.values()]
    need(len(names) == len(set(names)), 'DUPLICATE_IMAGE_FILENAME')
    need(not set(names) & valnames, 'TRAIN_VAL_FILENAME_OVERLAP')
    per = C.Counter()
    apos = C.Counter()
    with_attr = C.Counter()
    groups = C.defaultdict(list)
    image_anchors = C.defaultdict(set)
    invalid = C.Counter()
    for aid, x in annotations.items():
        iid = int(x['image_id'])
        cid = int(x['category_id'])
        need(iid in images and cid in cats, 'ANNOTATION_FOREIGN_KEY')
        ids = x.get('attribute_ids') or []
        need(all((int(y) in attrs for y in ids)), 'ATTRIBUTE_FOREIGN_KEY')
        b = x.get('bbox')
        seg = x.get('segmentation')
        im = images[iid]
        w, h = (int(im['width']), int(im['height']))
        valid = not x.get('iscrowd', 0) and isinstance(b, list) and (len(b) == 4) and all((math.isfinite(float(z)) for z in b)) and (b[2] > 0) and (b[3] > 0) and (w > 0) and (h > 0) and bool(seg)
        if not valid:
            invalid[cid] += 1
            continue
        per[cid] += 1
        apos.update(set(map(int, ids)))
        with_attr[cid] += bool(ids)
        groups[iid].append(aid)
        k = anchors(cid, cats[cid])
        if k and min(b[2], b[3]) >= 12 and (float(x.get('area', 0)) >= 64):
            image_anchors[iid].add(k)
    summary = {'images': len(images), 'annotations': len(annotations), 'valid_non_crowd_annotations': sum(per.values()), 'invalid_or_crowd': sum(invalid.values()), 'category_counts': [{'id': k, 'name': v['name'], 'supercategory': v.get('supercategory'), 'valid_instances': per[k], 'attribute_bearing_instances': with_attr[k], 'invalid_or_crowd': invalid[k]} for k, v in sorted(cats.items())], 'attributes': [{'id': k, 'name': v['name'], 'supercategory': v.get('supercategory'), 'positive_instances': apos[k]} for k, v in sorted(attrs.items())], 'attribute_labels_with_positive_examples': len(apos), 'anchor_image_counts': dict(C.Counter((k for ss in image_anchors.values() for k in ss))), 'image_licenses': dict(C.Counter((str(x.get('license')) for x in images.values()))), 'license_definitions': d.get('licenses', [])}
    return (images, annotations, groups, image_anchors, summary)

def local_index(root):
    """Implement the local index operation in this experiment.

    Args:
        root: Input to the operation; see its use in the implementation. Accesses: .rglob.

    Returns:
        2-element tuple. See the branches below for exact values."""
    idx = {}
    dupes = set()
    for x in sorted(root.rglob('*')):
        if x.is_file() and x.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp'):
            if x.name in idx:
                dupes.add(x.name)
            else:
                idx[x.name] = x
    for n in dupes:
        idx.pop(n, None)
    return (idx, dupes)

def archive_index(z):
    """Implement the archive index operation in this experiment.

    Args:
        z: Input to the operation; see its use in the implementation. Accesses: .infolist.

    Returns:
        2-element tuple. See the branches below for exact values."""
    idx = {}
    dupes = set()
    for x in z.infolist():
        n = Path(x.filename).name
        if x.is_dir() or Path(n).suffix.lower() not in ('.jpg', '.jpeg', '.png', '.webp'):
            continue
        if n in idx:
            dupes.add(n)
        else:
            idx[n] = x
    for n in dupes:
        idx.pop(n, None)
    return (idx, dupes)

def choose(images, groups, image_anchors, anns, loc, arc, z, protected_hashes, protected_names):
    """Implement the choose operation in this experiment.

    Args:
        images: Input to the operation; see its use in the implementation.
        groups: Input to the operation; see its use in the implementation.
        image_anchors: Input to the operation; see its use in the implementation. Accesses: .items.
        anns: Input to the operation; see its use in the implementation.
        loc: Input to the operation; see its use in the implementation.
        arc: Input to the operation; see its use in the implementation.
        z: Input to the operation; see its use in the implementation. Accesses: .read, .filename.
        protected_hashes: Input to the operation; see its use in the implementation.
        protected_names: Input to the operation; see its use in the implementation.

    Returns:
        3-element tuple. See the branches below for exact values."""
    used = set()
    hashes = set(protected_hashes)
    plans = []
    skips = C.Counter()
    quotas = C.Counter()
    by = C.defaultdict(list)
    for iid, ks in image_anchors.items():
        n = Path(images[iid]['file_name']).name
        if n in protected_names:
            continue
        if n in loc or n in arc:
            for k in ks:
                by[k].append(iid)
    rng = random.Random(SEED)
    for k in sorted(by):
        rng.shuffle(by[k])
    for split in ('dev', 'train'):
        for k in sorted(by, key=lambda x: (len(by[x]), x)):
            for iid in by[k]:
                if quotas[split, k] >= QUOTAS[split]:
                    break
                if iid in used:
                    continue
                im = images[iid]
                n = Path(im['file_name']).name
                try:
                    if n in loc:
                        p = loc[n]
                        need(p.stat().st_size <= 40 * 1024 * 1024, 'IMAGE_TOO_LARGE')
                        data = p.read_bytes()
                        src = {'path': str(p)}
                    else:
                        member = arc[n]
                        need(member.file_size <= 40 * 1024 * 1024, 'IMAGE_TOO_LARGE')
                        data = z.read(member)
                        src = {'archive': str(z.filename), 'member': member.filename}
                    digest = hashlib.sha256(data).hexdigest()
                    if digest in hashes:
                        skips['duplicate_or_protected_hash'] += 1
                        continue
                    with Image.open(io.BytesIO(data)) as image:
                        need(image.size == (int(im['width']), int(im['height'])), 'IMAGE_DIMENSION_MISMATCH')
                        image.verify()
                    ids = []
                    w, h = (int(im['width']), int(im['height']))
                    for aid in groups[iid]:
                        a = anns[aid]
                        m = base.decode(a['segmentation'], w, h)
                        need(m.shape == (h, w) and m.any(), 'EMPTY_OR_INVALID_MASK')
                        ids.append(aid)
                    plans.append({'split': split, 'anchor': k, 'image_id': iid, 'file_name': n, 'image_sha256': digest, 'size': [w, h], 'annotation_ids': ids, 'source': src, 'license': im.get('license')})
                    used.add(iid)
                    hashes.add(digest)
                    quotas[split, k] += 1
                except Exception as e:
                    skips[str(e)[:120]] += 1
    return (plans, dict(skips), {s: {k: quotas[s, k] for k in sorted(by)} for s in QUOTAS})

def audit(ws, annotation, image_root, image_zip):
    """Inspect the relevant evidence and produce diagnostics without claiming acceptance.

    Args:
        ws: Input to the operation; see its use in the implementation.
        annotation: Input to the operation; see its use in the implementation. Accesses: .is_file, .name.
        image_root: Input to the operation; see its use in the implementation. Accesses: .is_dir.
        image_zip: Input to the operation; see its use in the implementation. Accesses: .is_file.

    Returns:
        None. See the branches below for exact values."""
    need(not (O / 'V65_PILOT_PLAN.json').exists(), 'EXISTING_PILOT_PLAN_PRESERVE_USE_NEW_DIRECTORY')
    p, f, q, res = verify()
    fp = ws / 'fashion_data/raw/fashionpedia'
    valp = fp / 'annotations/instances_attributes_val2020.json'
    need(sha(valp) == f['fp_annotation_sha256'], 'FP_VALIDATION_DRIFT')
    val = read(valp)
    cats, attrs = taxonomy(val)
    report = {'status': 'TRAIN_ANNOTATION_MISSING', 'publish_allowed': False, 'training_authorized': False, 'validation_annotation_sha256': sha(valp), 'validation_images': len(val['images']), 'validation_only_not_training': True, 'expected_train_annotation': str(annotation), 'official_train_annotation_url': 'https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_train2020.json', 'official_train_images_url': 'https://s3.amazonaws.com/ifashionist-dataset/images/train2020.zip', 'candidate_parent': res['parent_sha256'], 'category_ontology': [{'id': k, 'name': v['name'], 'anchor': anchors(k, v)} for k, v in sorted(cats.items())]}
    if not annotation.is_file():
        write(O / 'V65_REPORT.json', report)
        print(report['status'])
        return
    need(annotation.name == 'instances_attributes_train2020.json', 'EXPECTED_OFFICIAL_TRAIN_FILENAME')
    need(sha(annotation) != sha(valp), 'TRAIN_EQUALS_VAL')
    d = read(annotation)
    images, anns, groups, ia, summary = inspect_ann(d, val)
    report.update(train_annotation_sha256=sha(annotation), annotation_inventory=summary)
    loc, dup = local_index(image_root) if image_root.is_dir() else ({}, set())
    z = None
    arc = {}
    adup = set()
    try:
        if image_zip and image_zip.is_file():
            z = zipfile.ZipFile(image_zip)
            arc, adup = archive_index(z)
        available = {iid for iid, x in images.items() if Path(x['file_name']).name in loc or Path(x['file_name']).name in arc}
        report.update(local_image_root=str(image_root), archive=str(image_zip) if image_zip else None, archive_present=z is not None, official_train_images_available=len(available), ambiguous_local_names=len(dup), ambiguous_archive_names=len(adup), available_anchor_counts=dict(C.Counter((k for i in available for k in ia.get(i, [])))))
        if not available:
            report['status'] = 'TRAIN_IMAGES_MISSING'
            write(O / 'V65_REPORT.json', report)
            print(report['status'])
            return
        paths, hashes, pairs, meta = prev.protected(ws, p, f)
        hashes.update((x['image_sha256'] for x in q['fresh']))
        names = {Path(x).name for x in paths}
        names.update((Path(x['file_name']).name for x in val['images']))
        names.update((Path(x['image']).name for x in q['fresh']))
        report['exclusion_policy'] = {'known_paths': len(paths), 'known_hashes': len(hashes), 'protected_names': len(names), 'official_val_names': len(val['images']), 'near_duplicate_check': False, 'all_historical_data_disjoint_proven': False, **meta}
        plan, skips, quotas = choose(images, groups, ia, anns, loc, arc, z, hashes, names)
        need(len({x['image_id'] for x in plan}) == len(plan) == len({x['image_sha256'] for x in plan}), 'PLAN_DUPLICATE')
        need(not {x['image_sha256'] for x in plan} & hashes, 'PLAN_LEAKAGE')
        want = {anchors(k, v) for k, v in cats.items()} - {None}
        ready = {k for k in want if quotas['train'].get(k, 0) == QUOTAS['train'] and quotas['dev'].get(k, 0) == QUOTAS['dev']}
        report.update(status='PILOT_PLAN_READY_REVIEW_REQUIRED' if ready else 'PILOT_QUOTAS_UNMET', pilot_images=len(plan), pilot_quotas=quotas, full_quota_anchors=sorted(ready), incomplete_anchors=sorted(want - ready), skips=skips, note='Native part masks are not garment-instance binding GT. Attribute ontology is not PRD coverage. Confirm image usage rights and split before any training. No GPU evaluation or acceptance.')
        write(O / 'V65_PILOT_PLAN.json', {'annotation_path': str(annotation), 'annotation_sha256': report['train_annotation_sha256'], 'images': plan, 'seed': SEED, 'training_authorized': False, 'publish_allowed': False})
        report['pilot_plan_sha256'] = sha(O / 'V65_PILOT_PLAN.json')
        write(O / 'V65_REPORT.json', report)
        print(report['status'], len(plan))
    finally:
        if z:
            z.close()

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    verify()
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        path = Path(t)
        Image.new('RGB', (40, 40), 'blue').save(path / 'a.png')
        Image.new('RGB', (40, 40), 'red').save(path / 'b.png')
        loc, _ = local_index(path)
        ims = {1: {'file_name': 'a.png', 'width': 40, 'height': 40}, 2: {'file_name': 'b.png', 'width': 40, 'height': 40}}
        anns = {1: {'segmentation': [[2, 2, 30, 2, 30, 30, 2, 30]]}, 2: {'segmentation': [[2, 2, 30, 2, 30, 30, 2, 30]]}}
        groups = {1: [1], 2: [2]}
        ia = {1: {'shoe', 'part:sleeve'}, 2: {'shoe'}}
        plan, _, _ = choose(ims, groups, ia, anns, loc, {}, None, {sha(path / 'a.png')}, set())
        need(len(plan) == 1 and plan[0]['image_id'] == 2, 'EXCLUSION_SELFTEST')
        plan, _, _ = choose(ims, groups, ia, anns, loc, {}, None, set(), set())
        need(len(plan) == 2 and len({x['image_id'] for x in plan}) == 2, 'SPLIT_SELFTEST')
    print('V65_SELFTEST_PASS')

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    z = H.parent / 'PRD31_1124_V65_RESULTS.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
        for x in sorted(O.glob('*.json')):
            f.write(x, x.relative_to(H))
        f.write(R / 'v65_lock.json', 'reference/v65_lock.json')
    with zipfile.ZipFile(z) as f:
        need(f.testzip() is None, 'ZIP_CRC')
    print(z)
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--phase', choices=['selftest', 'audit', 'pack'], required=True)
    a.add_argument('--workspace', default='/workspace')
    a.add_argument('--annotation')
    a.add_argument('--image-root')
    a.add_argument('--image-zip')
    x = a.parse_args()
    ws = Path(x.workspace)
    fp = ws / 'fashion_data/raw/fashionpedia'
    try:
        if x.phase == 'selftest':
            selftest()
        elif x.phase == 'pack':
            pack()
        else:
            audit(ws, Path(x.annotation) if x.annotation else fp / 'annotations/instances_attributes_train2020.json', Path(x.image_root) if x.image_root else fp / 'images', Path(x.image_zip) if x.image_zip else fp / 'train2020.zip')
    except Exception as e:
        write(O / 'V65_BLOCKER.json', {'phase': x.phase, 'error': str(e), 'traceback': traceback.format_exc()})
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L78: Choose rare anchors first; dev then train. All image memberships are exclusive.
# Original L94: Verify native mask decode for the anchor and every included noncrowd annotation.
# Original L112: Reuse historical exclusions, then exclude fresh V64.4 training images and entire official val filename set.
