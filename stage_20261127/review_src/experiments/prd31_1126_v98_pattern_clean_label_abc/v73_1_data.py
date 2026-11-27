# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V71 category-specific dataset gate. No reads from the sealed holdout."""
import collections as C, hashlib, io, math, zipfile
from pathlib import Path
from PIL import Image
from v47_clip_regression import need, fs, read, write
V71 = '4d3cb65f1fc14f46ec3911ccdf4422c79871e55f7aecded52d6c1c39e733acdb'
V67 = 'a32757171bd4231a272dd2d9053eb61c3a99862cc35819a32904d88c25078428'
HIST = 'cb37764425b7607a1225f08441a821d24ad13602275c62635e5e63f732ce1e17'
V64 = 'd9555ab781771135d39de3b01417fd187fc9f6cc44539e2d9eb2bebeda59b498'

def dh(im):
    """Implement the dh operation in this experiment.

    Args:
        im: Image input. Accesses: .convert.

    Returns:
        result of sum. See the branches below for exact values."""
    p = list(im.convert('L').resize((9, 8), Image.Resampling.LANCZOS).getdata())
    return sum(((p[y * 9 + x] > p[y * 9 + x + 1]) << y * 8 + x for y in range(8) for x in range(8)))

def near(v, vs):
    """Implement the near operation in this experiment.

    Args:
        v: Input to the operation; see its use in the implementation.
        vs: Input to the operation; see its use in the implementation.

    Returns:
        result of any. See the branches below for exact values."""
    return any(((v ^ x).bit_count() <= 4 for x in vs))

def choose_split(r, old):
    """Implement the choose split operation in this experiment.

    Args:
        r: Input to the operation; see its use in the implementation. Accesses: ['image_id'], ['image_sha256'].
        old: Input to the operation; see its use in the implementation. Accesses: .get.

    Returns:
        result of old.get. See the branches below for exact values."""
    return old.get(str(r['image_id']), 'internal_val' if int(hashlib.sha256(('V73.1:' + r['image_sha256']).encode()).hexdigest(), 16) % 100 < 15 else 'train')

def validate(rows, cats, train, hold, history):
    """Implement the validate operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.
        cats: Input to the operation; see its use in the implementation.
        train: Input to the operation; see its use in the implementation. Accesses: .get.
        hold: Input to the operation; see its use in the implementation.
        history: Input to the operation; see its use in the implementation.

    Returns:
        `cnt`. See the branches below for exact values."""
    need(rows and len({str(r['annotation_id']) for r in rows}) == len(rows), 'DUPLICATE_ANN')
    need(all((r['category'] in cats and r['split'] in ('train', 'internal_val') and (train.get(str(r['image_id'])) == r['image_sha256']) and (r['image_sha256'] not in hold) and (r['image_sha256'] not in history) for r in rows)), 'MEMBERSHIP')
    for key in ('image_id', 'image_sha256'):
        need(not {r[key] for r in rows if r['split'] == 'train'} & {r[key] for r in rows if r['split'] == 'internal_val'}, 'CROSS_SPLIT:' + key)
    cnt = {s: dict(C.Counter((r['category'] for r in rows if r['split'] == s))) for s in ('train', 'internal_val')}
    need(all((cnt[s].get(c, 0) > 0 for s in cnt for c in cats)), 'MISSING_CLASS_AFTER_SCREEN:' + str(cnt))
    return cnt

def prepare(p, cats, H, O):
    """Prepare the experiment inputs and output artifacts before the requested phase.

    Args:
        p: Local path or input record, as used below.
        cats: Input to the operation; see its use in the implementation.
        H: Input to the operation; see its use in the implementation. Accesses: .parent.
        O: Input to the operation; see its use in the implementation. Accesses: .mkdir.

    Returns:
        `rows`. See the branches below for exact values."""
    O.mkdir(exist_ok=True)
    f = H.parent / 'PRD31_1125_V71_SEG_EXPANSION_GATE/output/V71_PLAN.json'
    m = H.parent / 'PRD31_1125_V67_DATA_GATE/output/EXPANSION_MANIFEST.json'
    h = H / 'reference/historical_sources.json'
    v = H.parent / 'PRD32_1125_V64_PATTERN_QUALITY_GATE/output/V64_SCREENED_PLAN.json'
    for a, b in [(f, V71), (m, V67), (h, HIST), (v, V64)]:
        need(a.is_file() and fs(a) == b, 'MISSING_OR_DRIFT:' + str(a))
    source = read(f)
    images = source['train']
    need(source['authorization_user_attested'] and source['source_manifest_sha256'] == V67 and (len(images) == 4185) and (sum((len(r['targets']) for r in images)) == 13032), 'V71_COUNT_OR_AUTH')
    ms = read(m)['images']
    train = {str(r['image_id']): r['image_sha256'] for r in ms if r['split'] == 'new_train'}
    hold = {r['image_sha256'] for r in ms if r['split'] == 'new_holdout'}
    need(len(train) == 4351 and len(hold) == 768 and (not set(train.values()) & hold), 'MANIFEST_SPLIT')
    need(len({r['image_sha256'] for r in images}) == len(images) and all((train.get(str(r['image_id'])) == r['image_sha256'] for r in images)), 'V71_MEMBERSHIP')
    hist = read(h)
    history = set(hist.values()) | {r['image_sha256'] for r in p}
    need(not history & hold, 'HIST_HOLDOUT_CONFLICT')
    old = {}
    for r in read(v)['records']:
        k = str(r['image_id'])
        need(old.get(k, r['split']) == r['split'], 'V64_SPLIT_DRIFT')
        old[k] = r['split']
    pf = O / 'V73_1_PLAN.json'
    sf = O / 'V73_1_DATA_SUMMARY.json'
    if pf.exists() or sf.exists():
        need(pf.is_file() and sf.is_file(), 'INCOMPLETE_PLAN_PRESERVE')
        su = read(sf)
        need(fs(pf) == su['plan_sha256'] and su['source_hashes'] == [V71, V67, HIST, V64], 'PLAN_DRIFT')
        rows = read(pf)['records']
        need(validate(rows, cats, train, hold, history) == su['class_counts'], 'COUNT_DRIFT')
        return rows
    hv = []
    for path, expected in hist.items():
        a = Path(path)
        need(a.is_file() and fs(a) == expected, 'HISTORICAL_SOURCE_MISSING_OR_DRIFT:' + path)
        with Image.open(a) as im:
            hv.append(dh(im))
    ars = {}
    groups = []
    skips = C.Counter()
    try:
        for i, r in enumerate(images, 1):
            if r['image_sha256'] in history:
                skips['historical_exact_images'] += 1
                continue
            src = r['source']
            ap = src['archive']
            if ap not in ars:
                ars[ap] = zipfile.ZipFile(ap)
            raw = ars[ap].read(src['member'])
            need(hashlib.sha256(raw).hexdigest() == r['image_sha256'], 'IMAGE_DRIFT')
            with Image.open(io.BytesIO(raw)) as im:
                need(im.size == tuple(r['size']), 'SIZE_DRIFT')
                vhash = dh(im)
                if near(vhash, hv):
                    skips['historical_near_images'] += 1
                    continue
                sp = choose_split(r, old)
                rr = []
                for t in r['targets']:
                    x1, y1, x2, y2 = t['bbox']
                    need(t['cat'] in cats and all((math.isfinite(x) for x in t['bbox'])) and (min(im.width, math.ceil(x2)) > max(0, math.floor(x1))) and (min(im.height, math.ceil(y2)) > max(0, math.floor(y1))), 'INVALID_ROI')
                    rr.append({k: r[k] for k in ('image_id', 'image_sha256', 'source', 'size')} | {'annotation_id': str(t['id']), 'category': t['cat'], 'bbox': t['bbox'], 'split': sp})
                groups.append((sp, vhash, rr))
            if i % 500 == 0:
                print('V73.1 audit', i, '/', len(images), flush=True)
    finally:
        for a in ars.values():
            a.close()
    vv = [v for sp, v, rr in groups if sp == 'internal_val']
    rows = []
    for sp, v, rr in groups:
        if sp == 'train' and near(v, vv):
            skips['cross_split_near_train_images'] += 1
            continue
        rows.extend(rr)
    cnt = validate(rows, cats, train, hold, history)
    write(pf, {'records': rows, 'status': 'CATEGORY_GATE_DIAGNOSTIC'})
    su = {'source_hashes': [V71, V67, HIST, V64], 'plan_sha256': fs(pf), 'n_images': len({r['image_id'] for r in rows}), 'n_instances': len(rows), 'class_counts': cnt, 'excluded_images': dict(skips), 'historical_paths_checked': len(hv), 'sealed_holdout_images': len(hold), 'holdout_image_reads': 0, 'limitations': ['dHash is heuristic; history coverage limited to known sources and exact DEV60 hashes.', 'V64 existing image split retained; remaining images deterministic 85/15 by hash.', 'Internal validation is head-specific, not independent of prior segmentation development.', 'Category annotations not newly human-audited.']}
    write(sf, su)
    print(su, flush=True)
    return rows
