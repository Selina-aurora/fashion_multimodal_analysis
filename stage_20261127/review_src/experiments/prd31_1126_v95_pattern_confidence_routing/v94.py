# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Frozen-prediction conflict routing; no GPU, no confidence scores, no holdout."""
import argparse, collections as C, csv, hashlib, json, pathlib, zipfile, shutil
H = pathlib.Path(__file__).resolve().parent
NAME = 'PRD31_1126_V94_PATTERN_CONFLICT_ROUTING_RESULTS.zip'
PLAN_SHA = 'd9555ab781771135d39de3b01417fd187fc9f6cc44539e2d9eb2bebeda59b498'
LABELS = {'纯色', '条纹', '格纹', '波点', '文字', '花卉', '几何'}
MIN_N = 12
MIN_GROUPS = 5
MIN_GAIN = 3
MIN_RATE = 0.15

def sha(p):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        p: Local path or input record, as used below. Accesses: .read_bytes.

    Returns:
        result of hashlib.sha256(p.read_bytes()).hexdigest. See the branches below for exact values."""
    return hashlib.sha256(p.read_bytes()).hexdigest()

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
    return json.loads(p.read_text(encoding='utf-8'))

def write(p, o):
    """Persist the supplied artifact according to this experiment’s output format.

    Args:
        p: Local path or input record, as used below. Accesses: .write_text.
        o: Input to the operation; see its use in the implementation."""
    p.write_text(json.dumps(o, ensure_ascii=False, indent=2), encoding='utf-8')

def fold(g):
    """Implement the fold operation in this experiment.

    Args:
        g: Input to the operation; see its use in the implementation.

    Returns:
        computed result. See the branches below for exact values."""
    return int(hashlib.sha256(('V94:' + g).encode()).hexdigest(), 16) % 5

def pair(r):
    """Implement the pair operation in this experiment.

    Args:
        r: Input to the operation; see its use in the implementation. Accesses: ['C'], ['C_head'].

    Returns:
        2-element tuple. See the branches below for exact values."""
    return (r['C'], r['C_head'])

def learn(rows):
    """Implement the learn operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values."""
    pairs = C.defaultdict(list)
    for r in rows:
        a, b = pair(r)
        if a != b and a in LABELS and (b in LABELS):
            pairs[a, b].append(r)
    rules = {}
    audit = []
    for (a, b), rr in sorted(pairs.items()):
        n = len(rr)
        groups = len({r['group'] for r in rr})
        fix = sum((r['gt'] == b for r in rr))
        loss = sum((r['gt'] == a for r in rr))
        gain = fix - loss
        enabled = n >= MIN_N and groups >= MIN_GROUPS and (gain >= MIN_GAIN) and (gain / n >= MIN_RATE)
        if enabled:
            rules[a, b] = b
        audit.append(dict(guard=a, head=b, n=n, groups=groups, fix=fix, loss=loss, net=gain, enabled=enabled))
    return (rules, audit)

def route(r, rules):
    """Choose a candidate or route using the current target-binding rules.

    Args:
        r: Input to the operation; see its use in the implementation. Accesses: ['C'].
        rules: Input to the operation; see its use in the implementation. Accesses: .get.

    Returns:
        result of rules.get. See the branches below for exact values."""
    return rules.get(pair(r), r['C'])

def metrics(rows, key):
    """Implement the metrics operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.
        key: Input to the operation; see its use in the implementation.

    Returns:
        result of dict. See the branches below for exact values."""
    rr = [r for r in rows if r['gt'] is not None]
    labels = sorted({r['gt'] for r in rr})
    per = {}
    for l in labels:
        n = sum((r['gt'] == l for r in rr))
        pred = sum((r[key] == l for r in rr))
        tp = sum((r['gt'] == l == r[key] for r in rr))
        per[l] = {'n': n, 'correct': tp, 'recall': tp / n, 'f1': 2 * tp / (n + pred)}
    n = len(rr)
    correct = sum((r['gt'] == r[key] for r in rr))
    return dict(n=n, correct=correct, accuracy=correct / n, macro_f1=sum((v['f1'] for v in per.values())) / len(per), macro_recall=sum((v['recall'] for v in per.values())) / len(per), fixed_vs_A=sum((r['A'] != r['gt'] == r[key] for r in rr)), lost_vs_A=sum((r['A'] == r['gt'] != r[key] for r in rr)), per_class=per)

def cv(rows):
    """Implement the cv operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values."""
    out = []
    folds = []
    for f in range(5):
        tr = [r for r in rows if fold(r['group']) != f]
        te = [r for r in rows if fold(r['group']) == f]
        need(tr and te and (not {r['group'] for r in tr} & {r['group'] for r in te}), 'FOLD_GROUP_OVERLAP_OR_EMPTY')
        rules, audit = learn(tr)
        out.extend((dict(r, route=route(r, rules), fold=f) for r in te))
        folds.append(dict(fold=f, train=len(tr), test=len(te), rules=audit))
    need(len(out) == len(rows) and len({r['id'] for r in out}) == len(rows), 'OOF_COUNT')
    return (out, folds)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    tr = [dict(id=str(i), group=str(i), gt='条纹', C='纯色', C_head='条纹', A='纯色') for i in range(100)]
    rules, _ = learn(tr)
    need(route(tr[0], rules) == '条纹', 'ROUTE')
    need(route(dict(C='破洞', C_head='纯色'), rules) == '破洞', 'OOV_PROTECT')
    need(not learn(tr[:2])[0], 'MIN_SUPPORT')
    o, _ = cv(tr)
    need(metrics(o, 'route')['correct'] == 100, 'OOF')
    print('V94_SELFTEST_PASS')

def sources():
    """Implement the sources operation in this experiment.

    Returns:
        2-element tuple. See the branches below for exact values."""
    lock = read(H / 'LOCK.json')
    for name, digest in lock.items():
        need(sha(H / name) == digest, 'SOURCE_DRIFT:' + name)
    with zipfile.ZipFile(H / 'V92_SOURCE_RESULTS.zip') as z:
        need(z.testzip() is None, 'CRC')
        internal = json.loads(z.read('V92_INTERNAL.json'))
        dev = json.loads(z.read('V92_DEV.json'))
    need(len(internal) == 877 and len(dev) == 139, 'COUNT')
    need(len({r['id'] for r in internal}) == 877 and len({r['id'] for r in dev}) == 139, 'IDS')
    need(metrics(internal, 'C_head')['correct'] == 627 and metrics(internal, 'C')['correct'] == 588 and (metrics(internal, 'A')['correct'] == 587), 'INTERNAL_BASELINE')
    need(metrics(dev, 'A')['n'] == 59 and metrics(dev, 'A')['correct'] == 49 and (metrics(dev, 'C')['correct'] == 49), 'DEV_BASELINE')
    need(all((r['A'] == r['historical_A'] for r in dev)), 'HISTORICAL_DRIFT')
    return (internal, dev)

def group_rows(internal, plan):
    """Implement the group rows operation in this experiment.

    Args:
        internal: Input to the operation; see its use in the implementation.
        plan: Input to the operation; see its use in the implementation. Accesses: .is_file.

    Returns:
        `out`. See the branches below for exact values."""
    need(plan.is_file(), 'PLAN_MISSING:' + str(plan))
    need(sha(plan) == PLAN_SHA, 'PLAN_DRIFT')
    with (H / 'V64_CONFIRMED_REVIEW.csv').open(encoding='utf-8-sig', newline='') as f:
        rev = list(csv.DictReader(f))
    need(len(rev) == 84 and len({r['annotation_id'] for r in rev}) == 84, 'REVIEW_COUNT')
    bad = {r['annotation_id'] for r in rev if r['decision'] != 'PASS'}
    records = read(plan)['records']
    need(len(records) == 5808, 'PLAN_COUNT')
    val = {str(r['annotation_id']): r for r in records if r['split'] == 'internal_val' and str(r['annotation_id']) not in bad}
    need(len(val) == 877 and set(val) == {r['id'] for r in internal}, 'VAL_MEMBERSHIP')
    out = []
    for r in internal:
        p = val[r['id']]
        need(p['label'] == r['gt'] and r['gt'] in LABELS, 'LABEL_DRIFT')
        g = p['image_sha256']
        need(isinstance(g, str) and len(g) == 64, 'GROUP_INVALID')
        out.append(dict(r, group=g))
    return out

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase.

    Returns:
        None. See the branches below for exact values."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['selftest', 'preflight', 'replay'], required=True)
    ap.add_argument('--plan', type=pathlib.Path, default=pathlib.Path('/workspace/PRD32_1125_V64_PATTERN_QUALITY_GATE/output/V64_SCREENED_PLAN.json'))
    ap.add_argument('--confirm-data-authorization', action='store_true')
    a = ap.parse_args()
    selftest()
    internal, dev = sources()
    if a.phase == 'selftest':
        return
    need(a.confirm_data_authorization, 'CONFIRM_DATA_AUTHORIZATION')
    rows = group_rows(internal, a.plan)
    need(not {r['group'] for r in rows} & {r['source_sha256'] for r in dev}, 'INTERNAL_DEV_IMAGE_OVERLAP')
    print('V94_PREFLIGHT_PASS', len(rows), 'rows', len({r['group'] for r in rows}), 'image groups', flush=True)
    if a.phase == 'preflight':
        return
    out = H / 'output'
    local = H / NAME
    latest = pathlib.Path('/workspace/00_PRD_LATEST/by_name') / NAME
    need(not any((p.exists() for p in [out, local, latest])), 'PRESERVE_PRIOR_OUTPUT')
    out.mkdir()
    oof, folds = cv(rows)
    rules, audit = learn(rows)
    frozen = dict(rule_type='C_guard_vs_C_head_pair', support=MIN_N, min_groups=MIN_GROUPS, min_gain=MIN_GAIN, min_rate=MIN_RATE, rules=[{'guard': a, 'head': b, 'output': v} for (a, b), v in sorted(rules.items())], fit_scope='internal_val_only', source_sha256=sha(H / 'V92_SOURCE_RESULTS.zip'), plan_sha256=PLAN_SHA)
    write(out / 'V94_FROZEN_RULES.json', frozen)
    d = [dict(r, route=route(r, rules)) for r in dev]
    need(all((r['route'] == r['C'] for r in d if r['C'] not in LABELS)), 'OOV_DRIFT')
    im = {k: metrics(oof, k) for k in ['A', 'C', 'C_head', 'route']}
    dm = {k: metrics(d, k) for k in ['A', 'C', 'C_head', 'route']}
    gate = im['route']['correct'] > im['C']['correct'] and im['route']['macro_f1'] >= im['C']['macro_f1'] and (dm['route']['correct'] > dm['A']['correct']) and (dm['route']['lost_vs_A'] == 0) and (dm['route']['macro_f1'] >= dm['A']['macro_f1'])
    report = dict(status='DEVELOPMENT_DIAGNOSTIC_NOT_ACCEPTANCE', internal_oof=im, development=dm, rule_count=len(rules), candidate_gate=gate, holdout_image_reads=0, new_gpu_calls=0, limitations=['Weak, highly imbalanced internal labels; seven-class head; routes cannot override out-of-vocabulary guarded classes.', 'No confidence scores in source; categorical routing only.', 'Historical predictions, not fresh inference or independent acceptance.', 'OOF controls grouping, but internal set already used for prior evaluation; no deployment authorization.'])
    for name, obj in [('V94_OOF.json', oof), ('V94_DEV.json', d), ('V94_FOLDS.json', folds), ('V94_RULE_AUDIT.json', audit), ('V94_SUMMARY.json', report)]:
        write(out / name, obj)
    with zipfile.ZipFile(local, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            z.write(p, p.name)
        for n in ['v94.py', 'LOCK.json', 'README_CN.md']:
            z.write(H / n, n)
    with zipfile.ZipFile(local) as z:
        need(z.testzip() is None, 'RESULT_CRC')
    latest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(local, latest)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print('UPLOAD:', latest)
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
