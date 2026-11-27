# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Train-only parent geometry / low-resolution visual box regression; locked DEV908."""
import argparse, collections, csv, hashlib, json, math, shutil, time, zipfile
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
H = Path(__file__).resolve().parent
NAME = 'PRD31_1127_V124_PARENT_GEOMETRY_AB'
O = H / 'output_v124'
DEST = H.parent / (NAME + '_RESULTS.zip')
LATEST = H.parent / '00_PRD_LATEST/by_name' / DEST.name
SEED = 20261127
K = 19

def need(x, msg):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        msg: Input to the operation; see its use in the implementation.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not x:
        raise RuntimeError(msg)

def key(q):
    """Construct the record identity used for joins or paired comparisons.

    Args:
        q: Input to the operation; see its use in the implementation. Accesses: ['image_sha256'], ['parent_id'], ['category'], ['part_ids'].

    Returns:
        4-element tuple. See the branches below for exact values."""
    return (q['image_sha256'], int(q['parent_id']), int(q['category']), tuple(map(int, q['part_ids'])))

def iou(a, b):
    """Compute overlap for the boxes or masks using this module’s convention.

    Args:
        a: Parsed configuration or first operand, as used below.
        b: Second operand or bounding-box input, as used below.

    Returns:
        0.0, computed result. See the branches below for exact values."""
    if a is None or b is None:
        return 0.0
    a = np.asarray(a)
    b = np.asarray(b)
    v = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    i = float(np.prod(v))
    u = float(np.prod(np.maximum(0, a[2:] - a[:2])) + np.prod(np.maximum(0, b[2:] - b[:2])) - i)
    return i / u if u > 0 else 0.0

def bounds(y):
    """Implement the bounds operation in this experiment.

    Args:
        y: Input to the operation; see its use in the implementation. Accesses: .min, .max.

    Returns:
        computed result. See the branches below for exact values."""
    y, x = np.where(y > 0)
    need(len(x) > 0, 'EMPTY_MASK')
    return np.array([x.min(), y.min(), x.max() + 1, y.max() + 1], np.float32) / 160

def features(x):
    """Construct the feature representation used by the current comparison.

    Args:
        x: Input to the operation; see its use in the implementation. Accesses: .shape, [3].

    Returns:
        2-element tuple. See the branches below for exact values."""
    need(x.shape == (4, 160, 160), 'INPUT_SHAPE')
    rgb = x[:3].astype(np.float32) / 255.0
    m = (x[3] > 0).astype(np.float32)
    need(m.any(), 'EMPTY_PARENT')

    def pool(a):
        """Implement the pool operation in this experiment.

        Args:
            a: Parsed configuration or first operand, as used below. Accesses: .reshape, .shape.

        Returns:
            result of a.reshape(*a.shape[:-2], 10, 16, 10, 16).mean(axis=(-3, -1)).rave. See the branches below for exact values."""
        return a.reshape(*a.shape[:-2], 10, 16, 10, 16).mean(axis=(-3, -1)).ravel()
    g = np.concatenate([pool(m), m.reshape(20, 8, 160).mean(axis=(1, 2)), m.reshape(160, 20, 8).mean(axis=(0, 2)), bounds(m), [m.mean()]]).astype(np.float32)
    v = np.concatenate([g, pool(rgb * m), pool(rgb), pool(np.abs(np.diff(rgb, axis=-1, append=rgb[:, :, -1:])) * m), pool(np.abs(np.diff(rgb, axis=-2, append=rgb[:, -1:, :])) * m)]).astype(np.float32)
    need(np.isfinite(v).all(), 'FEATURE_NONFINITE')
    return (g, v)

def safe_box(p):
    """Implement the safe box operation in this experiment.

    Args:
        p: Local path or input record, as used below. Accesses: .shape.

    Returns:
        None, `p`. See the branches below for exact values."""
    p = np.clip(np.asarray(p, dtype=float), 0, 1)
    if p.shape != (4,) or not np.isfinite(p).all() or np.any(p[2:] <= p[:2]):
        return None
    return p

def absolute(p, box):
    """Implement the absolute operation in this experiment.

    Args:
        p: Local path or input record, as used below.
        box: Input to the operation; see its use in the implementation.

    Returns:
        None, result of (p * np.array([X - x, Y - y, X - x, Y - y]) + [x, y, x, y]).tolis. See the branches below for exact values."""
    if p is None:
        return None
    x, y, X, Y = map(float, box)
    return (p * np.array([X - x, Y - y, X - x, Y - y]) + [x, y, x, y]).tolist()

def fit_models(train):
    """Implement the fit models operation in this experiment.

    Args:
        train: Input to the operation; see its use in the implementation. Accesses: .items.

    Returns:
        `models`. See the branches below for exact values."""
    models = {}
    for c, rows in sorted(train.items()):
        if len(rows) < 30 or len({r[0] for r in rows}) < 20:
            continue
        g = np.stack([r[1] for r in rows])
        v = np.stack([r[2] for r in rows])
        y = np.stack([r[3] for r in rows])
        opts = dict(n_estimators=48, min_samples_leaf=5, max_features=0.7, max_depth=20, random_state=SEED, n_jobs=4)
        models[c] = (np.median(y, axis=0), ExtraTreesRegressor(**opts).fit(g, y), ExtraTreesRegressor(**opts).fit(v, y))
        print('TRAIN_CLASS', c + 27, len(rows), flush=True)
    return models

def predict(models, c, g, v, box, base):
    """Obtain a prediction using the supplied inputs and configured model or rules.

    Args:
        models: Input to the operation; see its use in the implementation.
        c: Input to the operation; see its use in the implementation.
        g: Input to the operation; see its use in the implementation.
        v: Input to the operation; see its use in the implementation.
        box: Input to the operation; see its use in the implementation.
        base: Input to the operation; see its use in the implementation.

    Returns:
        mapping, `out`. See the branches below for exact values."""
    out = {'V69': base}
    if c not in models:
        return {**out, **{k: None for k in ('median', 'shape', 'visual')}, 'blend': base}
    med, shape, visual = models[c]
    pp = [safe_box(med), safe_box(shape.predict(g[None])[0]), safe_box(visual.predict(v[None])[0])]
    out.update({k: absolute(p, box) for k, p in zip(('median', 'shape', 'visual'), pp)})
    q = out['visual']
    out['blend'] = ((np.asarray(base) + np.asarray(q)) / 2).tolist() if base is not None and q is not None else base
    return out

def summary(rows):
    """Aggregate the experiment evidence without changing the underlying records.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    names = ('V69', 'median', 'shape', 'visual', 'blend')
    out = []
    groups = {'all': rows}
    for k in ('category', 'area_bin'):
        for c in sorted({str(r[k]) for r in rows}):
            groups[k + ':' + c] = [r for r in rows if str(r[k]) == c]
    for group, rr in groups.items():
        for name in names:
            a = [r['iou'][name] >= 0.5 for r in rr]
            b = [r['iou']['V69'] >= 0.5 for r in rr]
            out.append(dict(group=group, arm=name, n=len(rr), correct=sum(a), accuracy=sum(a) / len(rr), mean_iou=float(np.mean([r['iou'][name] for r in rr])), coverage=sum((r['boxes'][name] is not None for r in rr)), fixes=sum((x and (not y) for x, y in zip(a, b))), regressions=sum((y and (not x) for x, y in zip(a, b)))))
    return out

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    x = np.zeros((4, 160, 160), np.uint8)
    x[3, 20:140, 30:130] = 255
    x[0, 20:50, 30:130] = 200
    g, v = features(x)
    need(len(g) == 145 and len(v) == 1345, 'FEAT_DIM')
    y = np.zeros((160, 160))
    y[20:50, 40:100] = 1
    bb = bounds(y)
    need(np.allclose(bb, [0.25, 0.125, 0.625, 0.3125]), 'BBOX')
    need(iou(absolute(bb, [0, 0, 160, 160]), [40, 20, 100, 50]) > 0.999, 'COORD')
    train = {0: [(str(i), g, v, bb) for i in range(30)]}
    m = fit_models(train)
    p = predict(m, 0, g, v, [0, 0, 160, 160], [40, 20, 100, 50])
    need(all((iou(z, [40, 20, 100, 50]) > 0.999 for z in p.values())), 'SYNTHETIC_FIT')
    print('V124_SELFTEST_PASS')

def sources():
    """Implement the sources operation in this experiment.

    Returns:
        7-element tuple. See the branches below for exact values."""
    import v83
    torch, u, t, b, d, a, v, p, old, entries, nums, state, ref = v83.sources()
    need(b.S == 160 and b.K == K, 'SHAPE')
    need(len(ref) == len({key(q) for q in ref}) == 908, 'DEV_KEYS')
    return (b, d, p, old, entries, nums, ref)

def run(preflight=False):
    """Execute the experiment procedure defined by this module.

    Args:
        preflight: Input to the operation; see its use in the implementation.

    Returns:
        None. See the branches below for exact values."""
    selftest()
    b, d, p, old, entries, nums, ref = sources()
    dev = [r for r in old['cases'] if r['split'] == 'dev']
    lookup = {key(q): q for q in ref}
    idx = d.TH.index(0.4)
    need(sum((q['sweep'][idx]['success'] for q in ref)) == 524, 'V69_BASELINE')
    need(len(entries) > 0, 'TRAIN_EMPTY')
    if preflight:
        f, k, c = entries[0]
        with np.load(f, allow_pickle=False) as z:
            features(z['x'])
            bounds(z['y'][k])
            need(0 <= c < K, 'CLASS')
        print('V124_PREFLIGHT_PASS', len(entries), len(dev), flush=True)
        return
    need(not any((t.exists() for t in (O, DEST, LATEST))), 'PRESERVE_PRIOR_OUTPUT')
    O.mkdir()
    start = time.perf_counter()
    train = collections.defaultdict(list)
    cache = {}
    counts = collections.Counter()
    grouped = collections.defaultdict(list)
    for f, k, c in entries:
        grouped[Path(f)].append((k, int(c)))
    for i, (f, qs) in enumerate(sorted(grouped.items())):
        with np.load(f, allow_pickle=False) as z:
            g, v = features(z['x'])
            seen = set()
            for k, c in qs:
                if (k, c) in seen:
                    continue
                seen.add((k, c))
                train[c].append((str(f), g, v, bounds(z['y'][k])))
                counts[c] += 1
        if (i + 1) % 500 == 0:
            print('CACHE', i + 1, len(grouped), flush=True)
    models = fit_models(train)
    need(models, 'NO_SUPPORTED_CLASS')
    anns = {int(a['id']): a for a in b.read(p['annotation_path'])['annotations']}
    imgs = {x['image_id']: x for x in p['images']}
    rows = []
    with zipfile.ZipFile(p['source_archive']) as z:
        for i, r in enumerate(dev):
            src = imgs[r['image_id']]
            need(src['split'] == 'dev' and src['image_sha256'] == r['image_sha256'], 'DEV_SOURCE_DRIFT')
            im = b.input_image(src, z)
            w, h = im.size
            parent = b.decode(anns[r['parent_id']]['segmentation'], w, h) > 0
            box = r['box']
            need(b.crop_box(parent) == box, 'PARENT_BOX_DRIFT')
            g, v = features(b.tensor_input(im, parent, box))
            for q in r['queries']:
                k = key(dict(image_sha256=r['image_sha256'], parent_id=r['parent_id'], category=q['category'], part_ids=q['part_ids']))
                refq = lookup[k]
                s = refq['sweep'][idx]
                base = s['pred_bbox']
                gt = q['bbox']
                pred = predict(models, q['category'] - 27, g, v, box, base)
                ious = {n: iou(vv, gt) for n, vv in pred.items()}
                need((ious['V69'] >= 0.5) == bool(s['success']), 'V69_ROW_DRIFT')
                rows.append(dict(category=q['category'], area_bin=refq['area_bin'], image_sha256=r['image_sha256'], parent_id=r['parent_id'], part_ids=q['part_ids'], boxes=pred, iou=ious))
            if (i + 1) % 100 == 0:
                print('DEV', i + 1, len(dev), flush=True)
    need(len(rows) == len({key(q) for q in rows}) == 908 and {key(q) for q in rows} == set(lookup), 'DEV_PAIR')
    stats = summary(rows)
    overall = {r['arm']: r for r in stats if r['group'] == 'all'}
    need(overall['V69']['correct'] == 524, 'REPLAY')
    with (O / 'METRICS.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)
    (O / 'SUMMARY.json').write_text(json.dumps(dict(status='DEV_DIAGNOSTIC_ONLY', train_queries=sum(counts.values()), train_parent_files=len(grouped), trained_classes=[c + 27 for c in models], train_counts={c + 27: n for c, n in counts.items()}, overall=overall, wall_seconds=time.perf_counter() - start, holdout_image_reads=0, acceptance_pass=False, limits=['GT parent; positive-only DEV908; boxes not masks.', 'V69 predictions reused, not re-inferred.', 'Fixed 50:50 blend, no DEV fitting.', 'Training split contract inherited from v83.sources; cached parent IDs are not unique images.', 'No deployment latency or negative queries.']), indent=2))
    with zipfile.ZipFile(DEST, 'x', zipfile.ZIP_DEFLATED) as z:
        for f in O.iterdir():
            z.write(f, f.name)
    with zipfile.ZipFile(DEST) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    LATEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open('rb') as src, LATEST.open('xb') as dst:
        shutil.copyfileobj(src, dst)
    print('UPLOAD', LATEST, flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['selftest', 'preflight', 'train'], required=True)
    p.add_argument('--confirm-data-authorization', action='store_true')
    a = p.parse_args()
    if a.phase == 'selftest':
        selftest()
    else:
        need(a.confirm_data_authorization, 'AUTH_REQUIRED')
        run(a.phase == 'preflight')

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L40: fixed hyperparameters; no DEV or holdout model selection
# Original L73: v83.sources validates cached training corpus and split; the package does not access holdout images.
# Original L79: Group by cached parent file, not by query. No fitting against DEV rows.
