# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V69: local-only blind color labeling pool. Pixel votes are sampling proxies, never labels."""
import argparse, collections as C, hashlib, json, io, csv, html, base64, zipfile, math, traceback
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
H = Path(__file__).resolve().parent
O = H / 'output_v69_color'
PLAN = 'd9555ab781771135d39de3b01417fd187fc9f6cc44539e2d9eb2bebeda59b498'
MANIFEST = 'a32757171bd4231a272dd2d9053eb61c3a99862cc35819a32904d88c25078428'

def need(x, m):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        m: Failure message or metric input, as used below.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not x:
        raise RuntimeError(m)

def sha(x):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        x: Input to the operation; see its use in the implementation.

    Returns:
        result of hashlib.sha256(x).hexdigest. See the branches below for exact values."""
    return hashlib.sha256(x).hexdigest()

def read(p):
    """Load the recorded JSON artifact from its specified path.

    Args:
        p: Local path or input record, as used below. Accesses: .read_text.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(p.read_text(encoding='utf8'))

def write(p, d):
    """Persist the supplied artifact according to this experiment’s output format.

    Args:
        p: Local path or input record, as used below. Accesses: .write_text.
        d: Input to the operation; see its use in the implementation."""
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
PALETTE = {'黑色': ['101010', '252525'], '白色': ['ffffff', 'eeeeee'], '灰色': ['777777', 'aaaaaa', '505050'], '蓝色': ['2867ad', '3264d0', '397dac'], '深蓝色': ['112747', '172e63', '14203a'], '浅蓝色': ['add8e6', '87bce5', 'c0d5f0'], '红色': ['c62936', '8e1e2d', 'ed3333'], '粉色': ['f3b0c9', 'e87fa3', 'd45385'], '绿色': ['37794a', '708b43', '18a46b'], '黄色': ['f4d338', 'e3b949', 'f5eb87'], '棕色': ['70452b', '936740', '533524'], '米色': ['e1d0ab', 'd2bd9b', 'eee1cc'], '紫色': ['8350a0', '63378b', 'ac8bc3'], '橙色': ['e9852a', 'ef6a24', 'f4a34c']}

def lab(rgb):
    """Implement the lab operation in this experiment.

    Args:
        rgb: Input to the operation; see its use in the implementation.

    Returns:
        result of np.stack. See the branches below for exact values."""
    x = np.asarray(rgb, dtype=np.float64) / 255.0
    x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    xyz = x @ np.array([[0.4124564, 0.2126729, 0.0193339], [0.3575761, 0.7151522, 0.119192], [0.1804375, 0.072175, 0.9503041]])
    xyz /= np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)
NAMES = list(PALETTE)
SWATCHES = np.array([list(bytes.fromhex(h)) for hs in PALETTE.values() for h in hs])
SWATCH_CLASS = np.array([i for i, hs in enumerate(PALETTE.values()) for _ in hs])
LAB = lab(SWATCHES)

def vote(im):
    """Implement the vote operation in this experiment.

    Args:
        im: Image input. Accesses: .copy.

    Returns:
        mapping. See the branches below for exact values."""
    a = im.copy()
    a.thumbnail((96, 96), Image.Resampling.BILINEAR)
    x = lab(np.asarray(a.convert('RGB')).reshape(-1, 3))
    near = np.argmin(np.sum((x[:, None, :] - LAB[None, :, :]) ** 2, axis=2), axis=1)
    fr = np.bincount(SWATCH_CLASS[near], minlength=len(NAMES)) / len(x)
    order = np.argsort(-fr, kind='stable')
    return {'label': NAMES[int(order[0])], 'share': float(fr[order[0]]), 'gap': float(fr[order[0]] - fr[order[1]]), 'votes': {k: float(v) for k, v in zip(NAMES, fr)}}
LABELS = NAMES + ['多色', 'UNCERTAIN', 'INVALID_TARGET']

def key(r, seed):
    """Construct the record identity used for joins or paired comparisons.

    Args:
        r: Input to the operation; see its use in the implementation. Accesses: ['annotation_id'].
        seed: Input to the operation; see its use in the implementation.

    Returns:
        result of sha. See the branches below for exact values."""
    return sha((seed + ':' + str(r['annotation_id'])).encode())

def unique_pool(rows, split, cap):
    """Implement the unique pool operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.
        split: Input to the operation; see its use in the implementation.
        cap: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    out = []
    seen = set()
    for r in sorted((r for r in rows if r['split'] == split), key=lambda r: key(r, 'V69_POOL')):
        if r['image_sha256'] in seen:
            continue
        seen.add(r['image_sha256'])
        out.append(r)
        if len(out) == cap:
            break
    return out

def select(rows, n, quota):
    """Implement the select operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.
        n: Input to the operation; see its use in the implementation.
        quota: Input to the operation; see its use in the implementation.

    Returns:
        result of sorted. See the branches below for exact values."""
    by = C.defaultdict(list)
    for r in sorted(rows, key=lambda r: key(r, 'V69_PICK')):
        by[r['proxy']].append(r)
    selected = []
    for k in NAMES:
        selected.extend(by[k][:quota])
    need(len(selected) <= n, 'QUOTA')
    seen = {r['annotation_id'] for r in selected}
    rest = sorted((r for r in rows if r['annotation_id'] not in seen), key=lambda r: key(r, 'V69_FILL'))
    selected += rest[:n - len(selected)]
    need(len(selected) == n and len({r['image_sha256'] for r in selected}) == n, 'SAMPLE_COUNT')
    return sorted(selected, key=lambda r: key(r, 'V69_BLIND'))

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    rows = [{'annotation_id': i, 'image_sha256': str(i), 'split': 'train', 'proxy': NAMES[i % len(NAMES)]} for i in range(100)]
    need(len(unique_pool(rows + [rows[0]], 'train', 50)) == 50, 'POOL')
    need(select(rows, 42, 2) == select(list(reversed(rows)), 42, 2), 'DETERMINISM')
    need(vote(Image.new('RGB', (12, 12), 'white'))['label'] == '白色', 'PROXY')
    print('V69_COLOR_SELFTEST_PASS')

def getim(r, archives):
    """Implement the getim operation in this experiment.

    Args:
        r: Input to the operation; see its use in the implementation. Accesses: ['source'], ['bbox'], ['image_sha256'], ['size'].
        archives: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values."""
    src = r['source']
    ap = src['archive']
    if ap not in archives:
        archives[ap] = zipfile.ZipFile(ap)
    raw = archives[ap].read(src['member'])
    need(sha(raw) == r['image_sha256'], 'IMAGE_DRIFT')
    with Image.open(io.BytesIO(raw)) as srcim:
        need(srcim.size == tuple(r['size']), 'SIZE_DRIFT')
        im = srcim.convert('RGB')
    x1, y1, x2, y2 = r['bbox']
    box = (max(0, math.floor(x1)), max(0, math.floor(y1)), min(im.width, math.ceil(x2)), min(im.height, math.ceil(y2)))
    need(box[2] > box[0] and box[3] > box[1], 'ROI_INVALID')
    return (im, im.crop(box))

def thumb(im):
    """Implement the thumb operation in this experiment.

    Args:
        im: Image input. Accesses: .copy, .thumbnail, .save.

    Returns:
        result of base64.b64encode(b.getvalue()).decode. See the branches below for exact values."""
    im = im.copy()
    im.thumbnail((390, 300))
    b = io.BytesIO()
    im.save(b, format='JPEG', quality=87)
    return base64.b64encode(b.getvalue()).decode()

def audit():
    """Inspect the relevant evidence and produce diagnostics without claiming acceptance."""
    pp = H.parent / 'PRD32_1125_V64_PATTERN_QUALITY_GATE/output/V64_SCREENED_PLAN.json'
    mp = H.parent / 'PRD31_1125_V67_DATA_GATE/output/EXPANSION_MANIFEST.json'
    need(sha(pp.read_bytes()) == PLAN and sha(mp.read_bytes()) == MANIFEST, 'PLAN_DRIFT')
    rows = read(pp)['records']
    m = read(mp)['images']
    train = {x['image_id']: x['image_sha256'] for x in m if x['split'] == 'new_train'}
    hold = {x['image_sha256'] for x in m if x['split'] == 'new_holdout'}
    need(len(hold) == 768 and len(rows) == 5808 and (len({x['annotation_id'] for x in rows}) == 5808), 'COUNTS')
    need(all((train.get(x['image_id']) == x['image_sha256'] and x['image_sha256'] not in hold and (x['split'] in ('train', 'internal_val')) for x in rows)), 'MEMBERSHIP')
    sp = {s: {r['image_sha256'] for r in rows if r['split'] == s} for s in ('train', 'internal_val')}
    need(not sp['train'] & sp['internal_val'], 'SPLIT_LEAK')
    archives = {}
    chosen = []
    pool_counts = {}
    proxy_counts = {}
    try:
        for split, cap, n, quota in [('train', 700, 120, 8), ('internal_val', 250, 48, 3)]:
            pool = unique_pool(rows, split, cap)
            need(len(pool) >= n, 'POOL_SHORT')
            for i, r in enumerate(pool):
                _, roi = getim(r, archives)
                w, h = roi.size
                core = roi.crop((int(0.2 * w), int(0.2 * h), max(int(0.2 * w) + 1, math.ceil(0.8 * w)), max(int(0.2 * h) + 1, math.ceil(0.8 * h))))
                r = dict(r)
                r['proxy'] = vote(core)['label']
                pool[i] = r
                if (i + 1) % 100 == 0:
                    print(split, 'proxy screened', i + 1, flush=True)
            selected = select(pool, n, quota)
            chosen += selected
            pool_counts[split] = len(pool)
            proxy_counts[split] = dict(C.Counter((r['proxy'] for r in selected)))
        need(len({r['image_sha256'] for r in chosen}) == 168, 'DUPLICATE_SELECTED')
        review = []
        cards = []
        manifest = []
        for i, r in enumerate(chosen, 1):
            rid = f'V69C_{i:03d}'
            im, roi = getim(r, archives)
            ImageDraw.Draw(im).rectangle(r['bbox'], outline='red', width=max(2, min(im.size) // 200))
            review.append({'review_id': rid, 'split': r['split'], 'image_id': r['image_id'], 'annotation_id': r['annotation_id'], 'color_label': '', 'notes': ''})
            manifest.append({'review_id': rid, **{k: v for k, v in r.items() if k not in ('proxy', 'label')}})
            cards.append(f"""<section><h3>{rid} | {html.escape(r['split'])}</h3><img src="data:image/jpeg;base64,{thumb(im)}"><img src="data:image/jpeg;base64,{thumb(roi)}"></section>""")
        with (O / 'V69_COLOR_LOCAL_REVIEW.csv').open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(review[0]))
            w.writeheader()
            w.writerows(review)
        text = '只判断红框目标本身的主色，不判断背景、皮肤或其他衣物。深蓝/蓝/浅蓝按可见主体色区分；光照或阴影导致无法确定时填 UNCERTAIN；多个颜色无明显主色填多色；目标错误填 INVALID_TARGET。可选：' + ' / '.join(LABELS)
        (O / 'V69_COLOR_LOCAL_REVIEW.html').write_text('<!doctype html><meta charset="utf-8"><title>V69 颜色盲审</title><style>body{font:16px sans-serif;background:#eee}section{background:white;padding:12px;margin:12px}img{max-width:45%;vertical-align:middle;margin:6px}</style><h1>V69 颜色标注（原图红框 / ROI）</h1><p>' + html.escape(text) + '</p>' + ''.join(cards), encoding='utf8')
        p = O / 'V69_COLOR_PLAN.json'
        write(p, {'status': 'PENDING_HUMAN_COLOR_LABELS', 'records': manifest, 'source_plan_sha256': PLAN, 'labels': LABELS})
        report = {'status': 'COLOR_REVIEW_PENDING_NOT_TRAINED', 'train_review': 120, 'internal_val_review': 48, 'pool_counts': pool_counts, 'sampling_proxy_counts_not_gt': proxy_counts, 'review_plan_sha256': sha(p.read_bytes()), 'holdout_image_reads': 0, 'holdout_images_sealed': len(hold), 'limitations': ['Only V64 screened pattern-labeled subset sampled; not representative of all fashion images.', 'Proxy used only for sampling, hidden in review; not a ground truth label.', 'Internal validation is not independent acceptance.', 'Historical near-duplicate protection inherited from V64, not exhaustive.', 'No images or review plan included in result ZIP.']}
        write(O / 'V69_COLOR_SUMMARY.json', report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        for a in archives.values():
            a.close()

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / 'PRD32_1125_V69_COLOR_REVIEW_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as zz:
        for n in ('V69_COLOR_SUMMARY.json', 'V69_COLOR_BLOCKER.json'):
            if (O / n).exists():
                zz.write(O / n, n)
        zz.write(H / 'v69_color.py', 'v69_color.py')
    with zipfile.ZipFile(dest) as zz:
        need(zz.testzip() is None, 'CRC')
    print(dest)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['selftest', 'audit', 'pack'], required=True)
    p.add_argument('--confirm-data-authorization', action='store_true')
    a = p.parse_args()
    if a.phase == 'selftest':
        selftest()
    elif a.phase == 'pack':
        pack()
    else:
        need(a.confirm_data_authorization, 'AUTHORIZATION_REQUIRED')
        O.mkdir(exist_ok=True)
        need(not (O / 'V69_COLOR_PLAN.json').exists(), 'PRESERVE_PRIOR_PLAN')
        try:
            selftest()
            audit()
            pack()
        except Exception as e:
            write(O / 'V69_COLOR_BLOCKER.json', {'error': str(e), 'traceback': traceback.format_exc()})
            pack()
            raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
