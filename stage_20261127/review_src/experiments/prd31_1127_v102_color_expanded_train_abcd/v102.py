# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V102 controlled color training expansion and descriptor fusion; no holdout image access."""
import argparse, collections as C, json, os, shutil, time, traceback, zipfile
from pathlib import Path
import numpy as np
import v91, v88, v85, v74, v65, v70_color as color, v69_color as source, v61_shadow as v61
H = Path(__file__).resolve().parent
O = H / 'output_v102'
NAME = H.name + '_RESULTS.zip'
L = Path('/workspace/00_PRD_LATEST/by_name') / NAME
need = v61.need
fs = v61.fs
read = v61.read
write = v61.write
ARMS = 'ABCD'

def confirmed():
    """Implement the confirmed operation in this experiment.

    Returns:
        `new`. See the branches below for exact values."""
    rows = read(H / 'V101_CONFIRMED.json')
    need(len(rows) == 200 and len({r['review_id'] for r in rows}) == len({r['image_sha256'] for r in rows}) == 200, 'REVIEW_DUP_OR_COUNT')
    need(C.Counter((r['decision'] for r in rows)) == {'PASS': 155, 'UNCERTAIN': 45}, 'REVIEW_COUNT')
    new = [r for r in rows if r['decision'] == 'PASS']
    need(all((r['split'] == 'train' and r['color_label'] in color.LABELS for r in new)), 'REVIEW_LABEL_OR_SPLIT')
    return new

def heads_fit(x, y, k):
    """Implement the heads fit operation in this experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        y: Input to the operation; see its use in the implementation.
        k: Input to the operation; see its use in the implementation.

    Returns:
        computed result. See the branches below for exact values."""
    return {n: color.ridge(x, y, n == 'balanced', k) for n in ('ordinary', 'balanced')}

def metric(rows):
    """Implement the metric operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        computed result. See the branches below for exact values."""
    known = [r for r in rows if r['gt'] is not None]
    return {k: {'n': len(known), 'correct': sum((r[k] == r['gt'] for r in known)), 'accuracy': sum((r[k] == r['gt'] for r in known)) / len(known), 'fixed': sum((r['A'] != r['gt'] and r[k] == r['gt'] for r in known)), 'regressed': sum((r['A'] == r['gt'] and r[k] != r['gt'] for r in known)), 'per_class': {g: {'n': sum((r['gt'] == g for r in known)), 'correct': sum((r['gt'] == r[k] == g for r in known))} for g in sorted({r['gt'] for r in known})}} for k in ARMS}

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    v91.selftest()
    need(all((fs(H / k) == v for k, v in read(H / 'V102_LOCK.json').items())), 'V102_LOCK_DRIFT')
    new = confirmed()
    need(len(new) == 155, 'NEW_COUNT')
    rr = [dict(gt='a', A='a', B='b', C='a', D='a'), dict(gt='b', A='a', B='a', C='b', D='b')]
    need(metric(rr)['C']['correct'] == 2 and metric(rr)['B']['regressed'] == 1, 'METRIC_TEST')
    x = np.eye(3)[np.repeat(np.arange(3), 4)]
    y = np.repeat(np.arange(3), 4)
    need(heads_fit(x, y, 3)['balanced'].shape == (4, 3), 'FIT_TEST')
    print('V102_SELFTEST_PASS: confirmed labels, locked files, metrics, fits', flush=True)

def plan(a):
    """Implement the plan operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below.

    Returns:
        4-element tuple. See the branches below for exact values."""
    tr, va, model = v88.plan(a)
    new = confirmed()
    rows, _ = v65.plan()
    by = {str(r['annotation_id']): r for r in rows}
    dev, *_ = v74.load()
    old_all = read(color.H / 'output_v69_color/V69_COLOR_PLAN.json')['records']
    manifest = H.parent / 'PRD31_1125_V67_DATA_GATE/output/EXPANSION_MANIFEST.json'
    need(fs(manifest) == source.MANIFEST, 'MANIFEST_DRIFT')
    hold = {r['image_sha256'] for r in read(manifest)['images'] if r['split'] == 'new_holdout'}
    excluded = {r['image_sha256'] for r in old_all + dev} | {r['image_sha256'] for r in rows if r['split'] == 'internal_val'} | hold | {r['source_sha256'] for r in read(H / 'reference/confirmed_labels.json')}
    arcs = {}
    try:
        for r in new:
            q = by[r['annotation_id']]
            need(q['split'] == 'train' and str(q['image_id']) == r['image_id'] and all((q[k] == r[k] for k in ('source', 'bbox', 'size', 'image_sha256'))), 'SOURCE_ROW_DRIFT:' + r['review_id'])
            need(r['image_sha256'] not in excluded, 'TRAIN_OVERLAP:' + r['review_id'])
            _, roi = source.getim(r, arcs)
            need(v61.sha(roi.tobytes()) == r['roi_rgb_sha256'], 'ROI_HASH_DRIFT:' + r['review_id'])
    finally:
        for z in arcs.values():
            z.close()
    need(len(tr + new) == 261 and len({r['review_id'] for r in tr + new + va}) == 303, 'TRAIN_COUNT')
    print('V102_PREFLIGHT_PASS 106 old +155 new train; 42 internal val; 139 DEV; exact hashes and split membership verified', flush=True)
    return (tr, new, va, model)

def live(a, tr, new, va, model):
    """Execute the experiment’s live inference path; do not interpret it as formal acceptance.

    Args:
        a: Parsed configuration or first operand, as used below.
        tr: Input to the operation; see its use in the implementation.
        new: Input to the operation; see its use in the implementation.
        va: Input to the operation; see its use in the implementation.
        model: Model object or model identifier used by the current operation."""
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

    def enc(images):
        """Implement the enc operation in this experiment.

        Args:
            images: Input to the operation; see its use in the implementation.

        Returns:
            `f`. See the branches below for exact values."""
        with torch.inference_mode():
            v = proc(images=images, return_tensors='pt')['pixel_values'].to('cuda', dtype=torch.float16)
            f = torch.nn.functional.normalize(net.visual_projection(net.vision_model(pixel_values=v, return_dict=True).pooler_output).float(), dim=-1).cpu().numpy()
        need(f.shape == (len(images), 512) and np.isfinite(f).all(), 'FEATURE_INVALID')
        return f
    rows = tr + new + va
    features = {}
    arcs = {}
    try:
        for j in range(0, len(rows), 16):
            batch = rows[j:j + 16]
            ims = [source.getim(r, arcs)[1] for r in batch]
            f = enc(ims)
            features.update(((r['review_id'], (v, v91.descriptor(im))) for r, v, im in zip(batch, f, ims)))
            print('V102 train/val encode', min(j + 16, len(rows)), '/', len(rows), flush=True)
    finally:
        for z in arcs.values():
            z.close()
    labs = list(co['labels'])
    need(all((r['color_label'] in labs for r in tr + new)), 'VOCAB_DRIFT')

    def arrays(rr):
        """Load NumPy arrays without enabling pickle deserialization.

        Args:
            rr: Evaluation or output records.

        Returns:
            3-element tuple. See the branches below for exact values."""
        x = np.stack([features[r['review_id']][0] for r in rr])
        z = np.stack([v91.fused(*features[r['review_id']]) for r in rr])
        y = np.array([labs.index(r['color_label']) for r in rr])
        return (x, z, y)
    x, z, y = arrays(tr)
    xx, zz, yy = arrays(tr + new)
    cnt0 = np.bincount(y, minlength=len(labs))
    cnt1 = np.bincount(yy, minlength=len(labs))
    need(np.array_equal(cnt0, co['counts']), 'OLD_COUNT_DRIFT')
    counts0 = dict(zip(labs, cnt0))
    counts1 = dict(zip(labs, cnt1))
    A = {n: co[n] for n in ('ordinary', 'balanced')}
    B = heads_fit(x, y, len(labs))
    C1 = heads_fit(xx, yy, len(labs))
    D = heads_fit(zz, yy, len(labs))
    heads = {'A': A, 'B': B, 'C': C1, 'D': D}
    for k, h in heads.items():
        np.savez_compressed(O / f'V102_{k}_HEADS.npz', **h, labels=co['labels'], counts=cnt0 if k in 'AB' else cnt1, reg=color.REG, min_support=color.MIN_SUPPORT, descriptor_scale=v91.SCALE if k == 'D' else 0.0)

    def preds(f, g):
        """Implement the preds operation in this experiment.

        Args:
            f: Feature or field input, as used below.
            g: Input to the operation; see its use in the implementation.

        Returns:
            computed result. See the branches below for exact values."""
        return {k: v91.predict(f, v91.fused(f, g) if k == 'D' else f, texts['primary_color'], h, labs, counts0 if k in 'AB' else counts1) for k, h in heads.items()}
    internal = []
    hist = {r['id']: r['pred']['guard'] for r in read(H / 'V70_INTERNAL_FROZEN.json')}
    for r in va:
        o = preds(*features[r['review_id']])
        need(o['A'] == hist[r['review_id']], 'INTERNAL_BASELINE_DRIFT:' + r['review_id'])
        internal.append({'id': r['review_id'], 'gt': r['color_label'], **o})
    write(O / 'V102_INTERNAL.json', internal)
    dev = []
    for j, q in enumerate(p):
        i = q['id']
        roi = v61.crop(q, old[i])
        f = enc([roi])[0]
        t = time.perf_counter()
        g = v91.descriptor(roi)
        ms = (time.perf_counter() - t) * 1000
        o = preds(f, g)
        need(o['A'] == expect[i]['primary_color'], 'DEV_BASELINE_DRIFT:' + i)
        r = refs[i]
        gt = v61.normalize('primary_color', r['gt_primary_color']) if r['target'] == 'determinate' else None
        dev.append({'id': i, 'gt': gt, **o, 'descriptor_ms': ms, 'source_sha256': q['image_sha256'], 'roi_rgb_sha256': old[i]['roi_rgb_sha256']})
        write(O / 'V102_DEV.json', dev)
        print('V102 DEV', j + 1, '/139', flush=True)
    im = metric(internal)
    dm = metric(dev)
    need(im['A']['correct'] == 32 and dm['A']['correct'] == 66 and (dm['A']['n'] == 90), 'BASELINE_SCORE')
    report = {'status': 'DEVELOPMENT_DIAGNOSTIC_NOT_ACCEPTANCE', 'train_old': 106, 'train_new': 155, 'train_expanded': 261, 'internal_val_count': 42, 'dev_roi_count': 139, 'encoder_images': 442, 'train_counts_old': {k: int(v) for k, v in counts0.items()}, 'train_counts_expanded': {k: int(v) for k, v in counts1.items()}, 'internal_val': im, 'dev': dm, 'mean_descriptor_ms': float(np.mean([r['descriptor_ms'] for r in dev])), 'candidate_gate': {k: dm[k]['correct'] > max(dm['A']['correct'], dm['B']['correct']) and dm[k]['regressed'] == 0 and (im[k]['correct'] >= im['A']['correct']) for k in 'CD'}, 'holdout_image_reads': 0, 'publish_allowed': False, 'limitations': ['A frozen original; B refit original 106; C expanded CLIP; D expanded CLIP+HSV/Lab; fixed guard; class support counts update with expansion.', 'User-confirmed AI-assisted labels; exact image dedup only, not exhaustive near-duplicate check.', 'No new independent test; CPU descriptor timing only.']}
    write(O / 'V102_SUMMARY.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H / NAME
    need(not dest.exists() and (not L.exists()), 'PRESERVE_PRIOR_ZIP')
    with zipfile.ZipFile(dest, 'x', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.iterdir()):
            if f.is_file():
                z.write(f, f.name)
        for n in ('v102.py', 'V102_LOCK.json', 'V101_SUMMARY.json', 'README_V102_CN.md'):
            z.write(H / n, n)
    with zipfile.ZipFile(dest) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    L.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dest, L)
    print('UPLOAD:', L, flush=True)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', required=True, choices=['selftest', 'preflight', 'train'])
    ap.add_argument('--source-root')
    ap.add_argument('--clip-model')
    ap.add_argument('--confirm-data-authorization', action='store_true')
    ap.add_argument('--allow-live-gpu', action='store_true')
    a = ap.parse_args()
    selftest()
    if a.phase != 'selftest':
        need(a.confirm_data_authorization, 'AUTHORIZATION_REQUIRED')
        tr, new, va, m = plan(a)
        if a.phase == 'train':
            need(a.allow_live_gpu, 'GPU_CONFIRMATION_REQUIRED')
            need(not O.exists() and (not (H / NAME).exists()) and (not L.exists()), 'PRESERVE_PRIOR_OUTPUT')
            O.mkdir()
            try:
                live(a, tr, new, va, m)
            except Exception as ex:
                write(O / 'V102_BLOCKER.json', {'error': str(ex), 'traceback': traceback.format_exc()})
                pack()
                raise
            pack()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
