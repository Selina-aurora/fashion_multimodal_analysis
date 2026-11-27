# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""License metadata screening only; no training authorization, no image export."""
import argparse, collections as C, json, traceback, zipfile
from pathlib import Path
import v65 as v
H = Path(__file__).resolve().parent
R = H / 'reference'
O = H / 'output'
O.mkdir(exist_ok=True)
need, sha, read, write = (v.need, v.sha, v.read, v.write)
ALLOWED = {0, 6}
RARE = {'shoe', 'bag', 'accessory'}

def verify():
    """Validate the inputs or run evidence against the experiment’s declared constraints.

    Returns:
        5-element tuple. See the branches below for exact values."""
    for n, h in read(R / 'v651_lock.json').items():
        need(sha(R / n) == h, 'REFERENCE_DRIFT:' + n)
    p, f, q, res = v.verify()
    r = read(R / 'V65_REPORT.json')
    old = read(R / 'V65_PILOT_PLAN.json')
    need(r['status'] == 'PILOT_PLAN_READY_REVIEW_REQUIRED' and r['training_authorized'] is False and (sha(R / 'V65_PILOT_PLAN.json') == r['pilot_plan_sha256']), 'V65_CHAIN')
    need(old['annotation_sha256'] == r['train_annotation_sha256'], 'ANNOTATION_CHAIN')
    need(len(old['images']) == 880 and len({x['image_sha256'] for x in old['images']}) == 880, 'OLD_PLAN_ID')
    return (p, f, q, r, old)

def filter_anchors(images, ia):
    """Implement the filter anchors operation in this experiment.

    Args:
        images: Input to the operation; see its use in the implementation.
        ia: Input to the operation; see its use in the implementation. Accesses: .items.

    Returns:
        computed result. See the branches below for exact values."""
    return {i: set(ks) for i, ks in ia.items() if images[i].get('license') in ALLOWED}

def select(images, groups, ia, anns, loc, arc, z, hashes, names):
    """Implement the select operation in this experiment.

    Args:
        images: Input to the operation; see its use in the implementation.
        groups: Input to the operation; see its use in the implementation.
        ia: Input to the operation; see its use in the implementation. Accesses: .values.
        anns: Input to the operation; see its use in the implementation.
        loc: Input to the operation; see its use in the implementation.
        arc: Input to the operation; see its use in the implementation.
        z: Input to the operation; see its use in the implementation.
        hashes: Input to the operation; see its use in the implementation. Accesses: .add.
        names: Input to the operation; see its use in the implementation. Accesses: .add.

    Returns:
        3-element tuple. See the branches below for exact values."""
    allowed = filter_anchors(images, ia)
    plan = []
    skips = C.Counter()
    quota = {}
    for split in ('dev', 'train'):
        for task, keys, n in [('rare', RARE, 40 if split == 'dev' else 150), ('parts', {k for ks in ia.values() for k in ks if k.startswith('part:')}, 10 if split == 'dev' else 30)]:
            subset = {i: ks & keys for i, ks in allowed.items() if ks & keys}
            before = v.QUOTAS
            v.QUOTAS = {'dev': n if split == 'dev' else 0, 'train': n if split == 'train' else 0}
            try:
                a, b, c = v.choose(images, groups, subset, anns, loc, arc, z, hashes, names)
            finally:
                v.QUOTAS = before
            for x in a:
                need(x['split'] == split and x['license'] in ALLOWED, 'SELECTION_DRIFT')
                x['task'] = task
                im = images[x['image_id']]
                x['license_metadata'] = {k: im[k] for k in ('license', 'flickr_url', 'coco_url', 'url', 'original_url', 'author', 'date_captured', 'file_name') if k in im}
                names.add(x['file_name'])
                hashes.add(x['image_sha256'])
            plan.extend(a)
            skips.update(b)
            quota[split + '/' + task] = {k: {'selected': c[split].get(k, 0), 'target': n} for k in sorted(keys)}
    return (plan, dict(skips), quota)

def audit(ws):
    """Inspect the relevant evidence and produce diagnostics without claiming acceptance.

    Args:
        ws: Input to the operation; see its use in the implementation."""
    p, f, q, r, old = verify()
    need(not (O / 'V65_1_PLAN.json').exists(), 'EXISTING_PLAN_PRESERVE')
    fp = ws / 'fashion_data/raw/fashionpedia'
    ann = fp / 'annotations/instances_attributes_train2020.json'
    val = fp / 'annotations/instances_attributes_val2020.json'
    archive = fp / 'train2020.zip'
    need(sha(ann) == r['train_annotation_sha256'] and sha(val) == r['validation_annotation_sha256'], 'SOURCE_ANNOTATION_DRIFT')
    d = read(ann)
    valdata = read(val)
    images, anns, groups, ia, inv = v.inspect_ann(d, valdata)
    cats, attrs = v.taxonomy(d)
    need(len(images) == 45623 and len(anns) == 333401, 'SOURCE_COUNT_DRIFT')
    defs = {x['id']: x for x in d['licenses']}
    need(defs[0]['url'] == 'https://creativecommons.org/licenses/by/2.0/' and defs[6]['url'] == 'https://creativecommons.org/publicdomain/mark/1.0/', 'LICENSE_MAPPING_DRIFT')
    paths, hashes, pairs, meta = v.prev.protected(ws, p, f)
    hashes.update((x['image_sha256'] for x in q['fresh']))
    names = {Path(x).name for x in paths}
    names.update((Path(x['file_name']).name for x in valdata['images']))
    names.update((Path(x['image']).name for x in q['fresh']))
    hashes.update((x['image_sha256'] for x in old['images']))
    names.update((x['file_name'] for x in old['images']))
    protected = set(hashes)
    loc, dup = v.local_index(fp / 'images')
    with zipfile.ZipFile(archive) as z:
        arc, adup = v.archive_index(z)
        need(not adup, 'AMBIGUOUS_ARCHIVE_NAMES')
        plan, skips, quota = select(images, groups, ia, anns, loc, arc, z, hashes, names)
    need(len(plan) == len({x['image_id'] for x in plan}) == len({x['image_sha256'] for x in plan}) == len({x['file_name'] for x in plan}), 'DUPLICATE_IDENTITY')
    need(not protected & {x['image_sha256'] for x in plan}, 'PROTECTED_OVERLAP')
    counts = {}
    attr_counts = {}
    for split in ('train', 'dev'):
        sel = [x for x in plan if x['split'] == split]
        cc = C.Counter()
        ac = C.Counter()
        for x in sel:
            for i in x['annotation_ids']:
                a = anns[i]
                need(int(a['image_id']) == x['image_id'], 'ANNOTATION_BINDING')
                cc[cats[int(a['category_id'])]['name']] += 1
                ac.update((str(k) for k in set(a.get('attribute_ids', []))))
        counts[split] = dict(cc)
        attr_counts[split] = {'positive_labels': len(ac), 'counts_by_id': dict(ac)}
    result = {'annotation_path': str(ann), 'annotation_sha256': sha(ann), 'source_archive': str(archive), 'license_filter_ids': sorted(ALLOWED), 'license_definitions': [defs[i] for i in sorted(ALLOWED)], 'images': plan, 'training_authorized': False, 'publish_allowed': False}
    write(O / 'V65_1_PLAN.json', result)
    write(O / 'V65_1_REPORT.json', {'status': 'LICENSE_SCREENED_PLAN_REVIEW_REQUIRED', 'training_authorized': False, 'publish_allowed': False, 'plan_sha256': sha(O / 'V65_1_PLAN.json'), 'train_images': sum((x['split'] == 'train' for x in plan)), 'dev_images': sum((x['split'] == 'dev' for x in plan)), 'eligible_metadata_images': sum((x.get('license') in ALLOWED for x in images.values())), 'license_counts': dict(C.Counter((str(x['license']) for x in plan))), 'quotas': quota, 'skips': skips, 'category_counts': counts, 'attribute_counts': attr_counts, 'protected_hashes': len(protected), 'prior_pilot_excluded': 880, 'near_duplicate_check': False, 'all_historical_disjoint_proven': False, 'notes': 'License tags are screening hints, not verified rights or authorization. Confirm source rights, attribution requirements and company data policy before training. Native part masks do not encode garment parent binding. No GPU.'})
    print('LICENSE_SCREENED_PLAN_REVIEW_REQUIRED', len(plan), flush=True)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    verify()
    need(filter_anchors({1: {'license': 0}, 2: {'license': 4}, 3: {'license': 6}, 4: {'license': 11}}, {i: {'shoe'} for i in range(1, 5)}) == {1: {'shoe'}, 3: {'shoe'}}, 'LICENSE_TEST')
    import tempfile
    from PIL import Image
    with tempfile.TemporaryDirectory() as t:
        p = Path(t)
        images = {}
        anns = {}
        groups = {}
        ia = {}
        for i, lic in [(1, 0), (2, 4), (3, 6), (4, 11), (5, 0)]:
            fn = f'{i}.png'
            Image.new('RGB', (40, 40), (i * 30, 0, 0)).save(p / fn)
            images[i] = {'file_name': fn, 'width': 40, 'height': 40, 'license': lic}
            anns[i] = {'segmentation': [[2, 2, 30, 2, 30, 30, 2, 30]]}
            groups[i] = [i]
            ia[i] = {'shoe', 'part:sleeve'}
        loc, _ = v.local_index(p)
        plan, _, _ = select(images, groups, ia, anns, loc, {}, None, {sha(p / '1.png')}, set())
        need({x['image_id'] for x in plan} == {3, 5}, 'SELECTION_TEST')
        need(len(plan) == 2, 'DUP_TEST')
    print('V65_1_SELFTEST_PASS')

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    z = H.parent / 'PRD31_1124_V65_1_RESULTS.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
        for p in sorted(O.glob('*.json')):
            f.write(p, p.relative_to(H))
        f.write(R / 'v651_lock.json', 'reference/v651_lock.json')
    with zipfile.ZipFile(z) as f:
        need(f.testzip() is None, 'ZIP_CRC')
    print(z)
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--phase', required=True, choices=['selftest', 'audit', 'pack'])
    a.add_argument('--workspace', default='/workspace')
    x = a.parse_args()
    try:
        {'selftest': selftest, 'audit': lambda: audit(Path(x.workspace)), 'pack': pack}[x.phase]()
    except Exception as e:
        write(O / 'V65_1_BLOCKER.json', {'phase': x.phase, 'error': str(e), 'traceback': traceback.format_exc()})
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L22: Dev selected before any train, with all selected identities shared across modules.
# Original L28: v65.choose loops fixed dev/train. Supply zero quotas for unused split.
# Original L43: Preserve all V65 pilot identities, including previous dev, from new selection.
