# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Geometry-based assignment and candidate clustering for the binding diagnostic."""
import json, csv, collections, functools, hashlib, pathlib, sys
P = pathlib.Path(__file__).resolve().parent
IOU = 0.7
DUP = 0.9

def iou(a, b):
    """Compute overlap for the boxes or masks using this module’s convention.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: [2], [0], [3], [1].
        b: Second operand or bounding-box input, as used below. Accesses: [2], [0], [3], [1].

    Returns:
        computed result. See the branches below for exact values."""
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = x * y
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0

def clusters(boxes, order):
    """Implement the clusters operation in this experiment.

    Args:
        boxes: Input to the operation; see its use in the implementation.
        order: Input to the operation; see its use in the implementation.

    Returns:
        `groups`. See the branches below for exact values."""
    groups = []
    for j in order:
        for g in groups:
            if all((iou(boxes[j], boxes[k]) >= DUP for k in g)):
                g.append(j)
                break
        else:
            groups.append([j])
    return groups

def assign(mat):
    """Implement the assign operation in this experiment.

    Args:
        mat: Input to the operation; see its use in the implementation.

    Returns:
        computed result. See the branches below for exact values."""

    @functools.lru_cache(None)
    def dp(i, used):
        """Implement the dp operation in this experiment.

        Args:
            i: Input to the operation; see its use in the implementation.
            used: Input to the operation; see its use in the implementation.

        Returns:
            3-element tuple, `best`. See the branches below for exact values."""
        if i == len(mat):
            return (0, 0.0, ())
        n, s, a = dp(i + 1, used)
        best = (n, s, (-1,) + a)
        for j, v in enumerate(mat[i]):
            if v < IOU or used & 1 << j:
                continue
            n, s, a = dp(i + 1, used | 1 << j)
            cand = (n + 1, s + v, (j,) + a)
            if cand[:2] > best[:2]:
                best = cand
        return best
    return dp(0, 0)[2]

def predict(rr, dd):
    """Obtain a prediction using the supplied inputs and configured model or rules.

    Args:
        rr: Evaluation or output records.
        dd: Input to the operation; see its use in the implementation. Accesses: ['boxes'], ['scores'].

    Returns:
        3-element tuple. See the branches below for exact values."""
    a = [r['bbox'] for r in rr]
    b = dd['boxes']
    mat = [[iou(x, y) for y in b] for x in a]
    base = []
    for i, row in enumerate(mat):
        if not row:
            base.append(-1)
            continue
        j = max(range(len(row)), key=row.__getitem__)
        v = row[j]
        rg = v - max((x for k, x in enumerate(row) if k != j), default=0)
        cg = v - max((r[j] for k, r in enumerate(mat) if k != i), default=0)
        base.append(j if v >= IOU and rg >= 0.1 and (cg >= 0.1) and (max(range(len(mat)), key=lambda k: mat[k][j]) == i) else -1)
    ag = clusters(a, range(len(a)))
    dg = clusters(b, sorted(range(len(b)), key=lambda j: (-dd['scores'][j], j)))
    reps = [g[0] for g in dg]

    def solve(ags, ds):
        """Implement the solve operation in this experiment.

        Args:
            ags: Input to the operation; see its use in the implementation.
            ds: Input to the operation; see its use in the implementation.

        Returns:
            result of assign. See the branches below for exact values."""
        x = [[min((mat[i][j] for i in g)) for j in ds] for g in ags]
        return assign(x)
    dedup = [-1] * len(a)
    for g, j in zip(ag, solve(ag, reps)):
        if j >= 0:
            for i in g:
                dedup[i] = reps[j]
    protected = base.copy()
    used = {j for j in base if j >= 0}
    used_clusters = {k for k, g in enumerate(dg) if used.intersection(g)}
    free = []
    for g in ag:
        locked = {base[i] for i in g if base[i] >= 0}
        if len(locked) == 1:
            j = next(iter(locked))
            for i in g:
                if protected[i] < 0 and mat[i][j] >= IOU:
                    protected[i] = j
        elif not locked:
            free.append(g)
    ds = [j for k, j in enumerate(reps) if k not in used_clusters]
    for g, j in zip(free, solve(free, ds)):
        if j >= 0:
            for i in g:
                protected[i] = ds[j]
    return ({'baseline': base, 'global': list(assign(mat)), 'dedup_global': dedup, 'protected': protected}, ag, dg)

def load(n):
    """Implement the load operation in this experiment.

    Args:
        n: Input to the operation; see its use in the implementation.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads((P / n).read_text())

def run():
    """Execute the experiment procedure defined by this module."""
    rr = load('anchors.json')
    dd = load('detections.json')
    old = load('baseline.json')
    rv = list(csv.DictReader((P / 'review.csv').open(encoding='utf-8-sig')))
    assert len(rr) == len(old) == 139 and len(dd) == 58 and (sum((len(x['boxes']) for x in dd)) == 175) and (len(rv) == 68)
    refs = {r['id']: r for r in rr}
    review = {r['id']: r for r in rv}
    assert len(refs) == 139 and len(review) == 68 and (set(review) <= set(refs))
    ds = {d['source_sha256']: d for d in dd}
    groups = collections.defaultdict(list)
    for r in rr:
        groups[r['image_sha256']].append(r)
    assert set(ds) == set(groups)
    pred = {}
    cluster_counts = [0, 0]
    for key, rs in groups.items():
        d = ds[key]
        out, ag, dg = predict(rs, d)
        cluster_counts[0] += sum((len(g) - 1 for g in ag))
        cluster_counts[1] += sum((len(g) - 1 for g in dg))
        for i, r in enumerate(rs):
            pred[r['id']] = {k: v[i] for k, v in out.items()}
    assert all((pred[x['id']]['baseline'] == (-1 if x['match']['index'] is None else x['match']['index']) for x in old))
    assert sum((v['baseline'] >= 0 for v in pred.values())) == 83
    rows = []
    stats = {k: collections.Counter() for k in next(iter(pred.values()))}
    for id, r in refs.items():
        v = pred[id]
        d = ds[r['image_sha256']]
        reviewrow = review.get(id)
        lab = reviewrow['review'] if reviewrow else 'UNREVIEWED'
        g = reviewrow['group'] if reviewrow else 'unreviewed'
        gt = int(reviewrow['candidate_index']) if lab == 'SAME' else -1
        if gt >= 0:
            assert gt < len(d['boxes']) and str(gt) in reviewrow['shown_candidates'].split(';')
        row = {'id': id, 'group': g, 'review': lab, 'review_index': gt}
        for k, j in v.items():
            s = stats[k]
            s['matched'] += j >= 0
            s['new_vs_base'] += j >= 0 and v['baseline'] < 0
            s['lost_vs_base'] += j < 0 and v['baseline'] >= 0
            s['changed_existing'] += j >= 0 and v['baseline'] >= 0 and (j != v['baseline'])
            if j < 0:
                verdict = 'unmatched'
            elif lab == 'SAME':
                verdict = 'exact' if j == gt else 'alternate_near_duplicate' if iou(d['boxes'][j], d['boxes'][gt]) >= DUP else 'alternate_unverified'
            elif lab in ('NO_VALID_DETECTION', 'WRONG_INSTANCE'):
                verdict = 'review_negative_assigned'
            elif lab == 'ANCHOR_INVALID':
                verdict = 'invalid_anchor_assigned'
            else:
                verdict = 'unverified_assigned'
            s[g + '_' + verdict] += 1
            row[k + '_index'] = j
            row[k + '_iou'] = iou(r['bbox'], d['boxes'][j]) if j >= 0 else None
            row[k + '_verdict'] = verdict
        rows.append(row)
    assert all((pred[id]['protected'] == v['baseline'] for id, v in pred.items() if v['baseline'] >= 0))
    summary = {'status': 'OFFLINE_DEV_DIAGNOSTIC_AI_REVIEW_NOT_ACCEPTANCE', 'thresholds': {'min_iou': IOU, 'duplicate_iou': DUP, 'baseline_gap': 0.1}, 'anchor_duplicates_grouped': cluster_counts[0], 'detection_duplicates_grouped': cluster_counts[1], 'counts': {k: dict(v) for k, v in stats.items()}, 'holdout_reads': 0, 'gpu_reads': 0}
    (P / 'V77_SUMMARY.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (P / 'V77_PAIRED.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary, indent=2))
if __name__ == '__main__':
    run()

# Original comments (line numbers refer to the frozen source):
# Original L17: maximize number of eligible pairs, then summed IoU, deterministic ties
