# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Frozen V92 head confidence routing; group cross-fit on internal validation, no train or holdout encoding."""
import argparse, collections, hashlib, io, json, math, os, shutil, traceback, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import v92, v94, v65, v67, v74, v86, v61_shadow as v61
H = Path(__file__).resolve().parent
O = H / 'output_v95'
NAME = 'PRD31_1126_V95_PATTERN_CONFIDENCE_ROUTING_RESULTS.zip'
need = v61.need
fs = v61.fs
read = v61.read
write = v61.write
GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
LABELS = set(v65.LABELS)

def learn(rows):
    """Implement the learn operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values."""
    pairs = collections.defaultdict(list)
    for r in rows:
        a, b = (r['C'], r['C_head'])
        if a != b and a in LABELS and (b in LABELS):
            pairs[a, b].append(r)
    rules = {}
    audit = []
    for (a, b), rr in sorted(pairs.items()):
        options = []
        for t in GRID:
            sel = [r for r in rr if r['gap'] >= t]
            n = len(sel)
            g = len({r['group'] for r in sel})
            f = sum((r['gt'] == b for r in sel))
            l = sum((r['gt'] == a for r in sel))
            ok = n >= 12 and g >= 5 and (f >= 3) and (l == 0) and (f / n >= 0.15)
            options.append(dict(threshold=t, n=n, groups=g, fix=f, loss=l, eligible=ok))
        good = [q for q in options if q['eligible']]
        if good:
            rules[a, b] = max(good, key=lambda q: (q['fix'], q['threshold']))['threshold']
        audit.append(dict(guard=a, head=b, threshold=rules.get((a, b)), options=options))
    return (rules, audit)

def route(r, rules):
    """Choose a candidate or route using the current target-binding rules.

    Args:
        r: Input to the operation; see its use in the implementation. Accesses: ['C'], ['C_head'], ['gap'].
        rules: Input to the operation; see its use in the implementation. Accesses: .get.

    Returns:
        computed result. See the branches below for exact values."""
    a, b = (r['C'], r['C_head'])
    t = rules.get((a, b))
    return b if a in LABELS and b in LABELS and (t is not None) and (r['gap'] >= t) else a

def cv(rows):
    """Implement the cv operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values."""
    out = []
    folds = []
    for f in range(5):
        tr = [r for r in rows if v94.fold(r['group']) != f]
        te = [r for r in rows if v94.fold(r['group']) == f]
        need(tr and te and (not {r['group'] for r in tr} & {r['group'] for r in te}), 'GROUP_OVERLAP')
        rules, audit = learn(tr)
        out.extend((dict(r, route=route(r, rules), fold=f) for r in te))
        folds.append(dict(fold=f, fit=len(tr), test=len(te), rules=audit))
    need(len(out) == len(rows) and len({r['id'] for r in out}) == len(rows), 'OOF_COUNT')
    return (out, folds)

def sources():
    """Implement the sources operation in this experiment.

    Returns:
        5-element tuple. See the branches below for exact values."""
    for n, h in read(H / 'V95_LOCK.json').items():
        need(fs(H / n) == h, 'LOCK_DRIFT:' + n)
    with zipfile.ZipFile(H / 'V92_SOURCE_RESULTS.zip') as z:
        need(z.testzip() is None, 'V92_CRC')
        old = json.loads(z.read('V92_INTERNAL.json'))
        dev = json.loads(z.read('V92_DEV.json'))
        with np.load(io.BytesIO(z.read('V92_HEADS.npz')), allow_pickle=False) as x:
            need(list(x['labels']) == v65.LABELS and float(x['descriptor_scale']) == 0.5, 'HEAD_METADATA')
            A = x['A'].copy()
            C = x['C'].copy()
    need(A.shape == (513, 7) and C.shape == (539, 7) and np.isfinite(A).all() and np.isfinite(C).all(), 'HEAD_INVALID')
    with zipfile.ZipFile(H / 'V94_SOURCE_RESULTS.zip') as z:
        need(z.testzip() is None, 'V94_CRC')
        oo = json.loads(z.read('V94_OOF.json'))
        dd = json.loads(z.read('V94_DEV.json'))
        rules = json.loads(z.read('V94_FROZEN_RULES.json'))
    need(len(old) == len(oo) == 877 and len(dev) == len(dd) == 139, 'COUNTS')
    om = {r['id']: r for r in old}
    dm = {r['id']: r for r in dev}
    for r in oo + dd:
        ref = (om if 'group' in r else dm)[r['id']]
        need(all((r[k] == ref[k] for k in ('gt', 'A', 'C', 'C_head'))), 'HISTORICAL_DRIFT')
    need(v94.metrics(oo, 'route')['correct'] == 613 and v94.metrics(dd, 'route')['correct'] == 49, 'V94_BASELINE')
    return (A, C, oo, dd, rules)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    v92.selftest()
    sources()
    rr = [dict(id=str(i), group=str(i), gt='纯色', A='格纹', C='格纹', C_head='纯色', gap=1.5) for i in range(100)]
    rr += [dict(id='bad', group='bad', gt='格纹', A='格纹', C='格纹', C_head='纯色', gap=0.1)]
    rules, _ = learn(rr)
    need(route(rr[0], rules) == '纯色' and route(rr[-1], rules) == '格纹', 'THRESHOLD_TEST')
    need(route(dict(C='破洞', C_head='纯色', gap=10), rules) == '破洞', 'OOV_TEST')
    out, _ = cv(rr)
    need(len(out) == 101, 'CV_TEST')
    print('V95_SELFTEST_PASS', flush=True)

def preflight(a):
    """Check prerequisites, frozen inputs and runtime conditions before execution.

    Args:
        a: Parsed configuration or first operand, as used below.

    Returns:
        2-element tuple. See the branches below for exact values."""
    rows, _ = v65.plan()
    va = [r for r in rows if r['split'] == 'internal_val']
    A, C, oo, dd, rules = sources()
    mp = {r['id']: r for r in oo}
    need(len(va) == 877 and set(mp) == {str(r['annotation_id']) for r in va}, 'VAL_MEMBERSHIP')
    for r in va:
        q = mp[str(r['annotation_id'])]
        need(r['label'] == q['gt'] and r['image_sha256'] == q['group'], 'VAL_DRIFT')
        need(Path(r['source']['archive']).is_file(), 'ARCHIVE_MISSING')
    p, *_ = v74.load()
    need(not {r['image_sha256'] for r in rows} & {q['image_sha256'] for q in p}, 'DEV_OVERLAP')
    model = v86.preflight(a)
    print('V95_PREFLIGHT_PASS val=877 dev=139', flush=True)
    return (va, model)

def live(a, va, model):
    """Execute the experiment’s live inference path; do not interpret it as formal acceptance.

    Args:
        a: Parsed configuration or first operand, as used below.
        va: Input to the operation; see its use in the implementation.
        model: Model object or model identifier used by the current operation."""
    A, C, oo, dd, oldrules = sources()
    p, refs, old, prior, e, labs, head, texts, b, c, co, pa, expect = v74.load()
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch, transformers
    from transformers import CLIPModel, CLIPProcessor
    need(torch.cuda.is_available() and torch.__version__ == e['torch'] and (transformers.__version__ == e['transformers']), 'ENV_DRIFT')
    need(torch.cuda.mem_get_info()[0] >= 3 * 1024 ** 3, 'GPU_FREE_LT_3GIB')
    proc = CLIPProcessor.from_pretrained(str(model), local_files_only=True)
    net = CLIPModel.from_pretrained(str(model), local_files_only=True).eval().to('cuda', dtype=torch.float16)
    net.requires_grad_(False)

    def encode(ims):
        """Encode the supplied input using this module’s representation or model.

        Args:
            ims: Input to the operation; see its use in the implementation.

        Returns:
            `f`. See the branches below for exact values."""
        with torch.inference_mode():
            t = proc(images=ims, return_tensors='pt')['pixel_values'].to('cuda', dtype=torch.float16)
            f = torch.nn.functional.normalize(net.visual_projection(net.vision_model(pixel_values=t, return_dict=True).pooler_output).float(), dim=-1).cpu().numpy()
        need(f.shape == (len(ims), 512) and np.isfinite(f).all(), 'FEATURE_INVALID')
        return f

    def record(i, gt, x, d):
        """Implement the record operation in this experiment.

        Args:
            i: Input to the operation; see its use in the implementation.
            gt: Input to the operation; see its use in the implementation.
            x: Input to the operation; see its use in the implementation.
            d: Input to the operation; see its use in the implementation.

        Returns:
            result of dict. See the branches below for exact values."""
        u = v65.preds(x, A, texts['pattern'], labs, head)
        w = v92.pred_texture(x, d, C, texts['pattern'], labs, head)
        linear = v92.augment(x, d) @ C[:-1] + C[-1]
        std = float(np.std(linear))
        order = np.sort(linear)
        gap = float((order[-1] - order[-2]) / max(std, 1e-08))
        need(np.isfinite(gap), 'GAP_INVALID')
        return dict(id=i, gt=gt, A=v67.guard(u), C=v67.guard(w), C_head=w['head_7'], gap=gap, head_scores=linear.tolist())
    by = collections.defaultdict(list)
    for r in va:
        by[str(r['image_id'])].append(r)
    arcs = {}
    batch = []
    meta = []
    iv = []

    def flush():
        """Implement the flush operation in this experiment.

        Returns:
            None. See the branches below for exact values."""
        if not batch:
            return
        for q, im, f in zip(meta, batch, encode(batch)):
            r = record(str(q['annotation_id']), q['label'], f, v92.descriptor(im))
            r['group'] = q['image_sha256']
            iv.append(r)
        batch.clear()
        meta.clear()
    try:
        for i, rr in enumerate(by.values(), 1):
            r = rr[0]
            s = r['source']
            ap = s['archive']
            if ap not in arcs:
                arcs[ap] = zipfile.ZipFile(ap)
            raw = arcs[ap].read(s['member'])
            need(hashlib.sha256(raw).hexdigest() == r['image_sha256'], 'IMAGE_DRIFT')
            with Image.open(io.BytesIO(raw)) as im:
                im = im.convert('RGB')
                need(im.size == tuple(r['size']), 'SIZE_DRIFT')
                for q in rr:
                    need(q['image_sha256'] == r['image_sha256'] and q['source'] == s, 'GROUP_DRIFT')
                    x1, y1, x2, y2 = q['bbox']
                    box = (max(0, math.floor(x1)), max(0, math.floor(y1)), min(im.width, math.ceil(x2)), min(im.height, math.ceil(y2)))
                    need(box[2] > box[0] and box[3] > box[1], 'ROI_EMPTY')
                    batch.append(im.crop(box))
                    meta.append(q)
                    if len(batch) == 16:
                        flush()
            if i % 100 == 0:
                print('V95 val images', i, 'ROI', len(iv), flush=True)
        flush()
    finally:
        for z in arcs.values():
            z.close()
    dv = []
    for q in p:
        i = q['id']
        roi = v61.crop(q, old[i])
        need(v61.sha(roi.tobytes()) == old[i]['roi_rgb_sha256'], 'ROI_DRIFT')
        gt = v61.normalize('pattern', refs[i]['gt_pattern']) if refs[i]['target'] == 'determinate' else None
        r = record(i, gt, encode([roi])[0], v92.descriptor(roi))
        r.update(source_sha256=q['image_sha256'], roi_rgb_sha256=old[i]['roi_rgb_sha256'])
        dv.append(r)
    write(O / 'V95_INTERNAL_SCORES.json', iv)
    write(O / 'V95_DEV_SCORES.json', dv)
    need(len(iv) == 877 and len(dv) == 139, 'ENCODE_COUNT')
    diffs = []
    for scope, new, oldrows in [('internal', iv, oo), ('dev', dv, dd)]:
        m = {r['id']: r for r in oldrows}
        need(len(m) == len(new) and set(m) == {r['id'] for r in new}, 'ID_DRIFT')
        for r in new:
            q = m[r['id']]
            need(r['gt'] == q['gt'], 'GT_DRIFT')
            if any((r[k] != q[k] for k in ('A', 'C', 'C_head'))):
                diffs.append(dict(scope=scope, id=r['id'], old={k: q[k] for k in ('A', 'C', 'C_head')}, new={k: r[k] for k in ('A', 'C', 'C_head')}))
    write(O / 'V95_REPRODUCTION_DIFFS.json', diffs)
    need(not diffs, 'HISTORICAL_PREDICTION_DRIFT; scores saved, no route fitting')
    oo2, folds = cv(iv)
    rules, audit = learn(iv)
    dv2 = [dict(r, route=route(r, rules)) for r in dv]
    need(all((r['route'] == r['C'] for r in dv2 if r['C'] not in LABELS)), 'OOV_DRIFT')
    im = {k: v94.metrics(oo2, k) for k in ['A', 'C', 'C_head', 'route']}
    dm = {k: v94.metrics(dv2, k) for k in ['A', 'C', 'C_head', 'route']}
    gate = im['route']['correct'] > 613 and im['route']['macro_f1'] >= v94.metrics(oo, 'route')['macro_f1'] and (im['route']['lost_vs_A'] == 0) and (dm['route']['correct'] > 49) and (dm['route']['lost_vs_A'] == 0) and (dm['route']['macro_f1'] >= dm['A']['macro_f1'])
    summary = dict(status='DEVELOPMENT_DIAGNOSTIC_NOT_ACCEPTANCE', internal_oof=im, development=dm, v94_internal_correct=613, v94_dev_correct=49, rule_count=len(rules), candidate_gate=gate, encoder_images=1016, holdout_image_reads=0, training_steps=0, limitations=['Weak labels and severe imbalance; internal data reused from prior evaluations.', 'Within-example standardized Ridge gap is not calibrated probability.', 'Thresholds fit on internal folds only; fixed grid and support heuristics.', 'Strict historical reproduction required; no independent acceptance.'])
    for n, obj in [('V95_OOF.json', oo2), ('V95_DEV.json', dv2), ('V95_FOLDS.json', folds), ('V95_RULE_AUDIT.json', audit), ('V95_RULES.json', [dict(guard=a, head=b, threshold=t) for (a, b), t in sorted(rules.items())]), ('V95_SUMMARY.json', summary)]:
        write(O / n, obj)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    local = H / NAME
    latest = Path('/workspace/00_PRD_LATEST/by_name') / NAME
    need(not local.exists() and (not latest.exists()), 'PRESERVE_PRIOR_ZIP')
    with zipfile.ZipFile(local, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.iterdir()):
            if f.is_file():
                z.write(f, f.name)
        for n in ('v95.py', 'V95_LOCK.json', 'README_V95_CN.md'):
            z.write(H / n, n)
    with zipfile.ZipFile(local) as z:
        need(z.testzip() is None, 'CRC')
    latest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(local, latest)
    print('UPLOAD:', latest, flush=True)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', required=True, choices=['selftest', 'preflight', 'live'])
    ap.add_argument('--clip-model')
    ap.add_argument('--allow-live-gpu', action='store_true')
    ap.add_argument('--confirm-data-authorization', action='store_true')
    a = ap.parse_args()
    selftest()
    if a.phase != 'selftest':
        need(a.confirm_data_authorization, 'CONFIRM_DATA_AUTHORIZATION')
        va, model = preflight(a)
        if a.phase == 'live':
            need(a.allow_live_gpu, 'ALLOW_GPU_REQUIRED')
            need(not O.exists() and (not (H / NAME).exists()) and (not (Path('/workspace/00_PRD_LATEST/by_name') / NAME).exists()), 'PRESERVE_PRIOR_OUTPUT')
            O.mkdir()
            try:
                live(a, va, model)
            except Exception as ex:
                write(O / 'V95_BLOCKER.json', {'error': str(ex), 'traceback': traceback.format_exc()})
                pack()
                raise
            pack()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L9: Within-example standardized Ridge-score gap, not a calibrated probability.
