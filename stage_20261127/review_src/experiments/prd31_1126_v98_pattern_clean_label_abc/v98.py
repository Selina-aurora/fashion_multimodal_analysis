# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""prd31_1126_v98_pattern_clean_label_abc: archived experiment script v98.py."""
import argparse, collections, hashlib, io, json, math, os, shutil, traceback, zipfile, time
from pathlib import Path
import numpy as np
from PIL import Image
import v92, v74, v65, v67, v61_shadow as v61
from v92 import descriptor, augment, fit, pred_texture
H = Path(__file__).resolve().parent
O = H / 'output_v98'
NAME = 'PRD31_1126_V98_PATTERN_CLEAN_LABEL_ABC_RESULTS.zip'
need = v61.need
read = v61.read
write = v61.write
fs = v61.fs

def apply_overlay(rows):
    """Implement the apply overlay operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values."""
    overlay = read(H / 'V97_OVERLAY.json')
    by = {str(r['annotation_id']): r for r in rows}
    need(len(by) == len(rows) == 5796, 'PLAN_COUNT')
    need(len(overlay) == 152 and len({r['annotation_id'] for r in overlay}) == 152, 'OVERLAY_COUNT')
    need(collections.Counter((r['action'] for r in overlay)) == {'KEEP': 110, 'RELABEL': 9, 'EXCLUDE_OUTSIDE7': 11, 'EXCLUDE_UNCERTAIN': 22}, 'OVERLAY_ACTIONS')
    removed = set()
    corrected = {}
    for r in overlay:
        i = r['annotation_id']
        q = by[i]
        need(q['split'] == r['split'] == 'train' and q['image_sha256'] == r['image_sha256'] and (str(q['image_id']) == r['image_id']) and (q['label'] == r['weak_label']) and (q['bbox'] == r['bbox']), 'OVERLAY_DRIFT:' + i)
        if r['action'].startswith('EXCLUDE'):
            removed.add(i)
        elif r['action'] == 'RELABEL':
            need(r['new_label'] in v65.LABELS and r['new_label'] != q['label'], 'LABEL_DRIFT')
            corrected[i] = r['new_label']
        else:
            need(r['new_label'] == q['label'], 'KEEP_DRIFT')
    tr = [r for r in rows if r['split'] == 'train' and str(r['annotation_id']) not in removed]
    need(len(tr) == 4886 and len(corrected) == 9, 'MATCHED_COUNT')
    return (tr, corrected)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    v92.selftest()
    need(all((fs(H / k) == v for k, v in read(H / 'V98_LOCK.json').items())), 'V98_LOCK_DRIFT')
    ov = read(H / 'V97_OVERLAY.json')
    rows = [dict(annotation_id=r['annotation_id'], image_id=r['image_id'], image_sha256=r['image_sha256'], split='train', label=r['weak_label'], bbox=r['bbox']) for r in ov]
    rows += [dict(annotation_id='synthetic_train_' + str(i), split='train') for i in range(4919 - 152)]
    rows += [dict(annotation_id='synthetic_val_' + str(i), split='internal_val') for i in range(877)]
    tr, c = apply_overlay(rows)
    need(len(tr) == 4886 and len(c) == 9, 'SELFTEST_OVERLAY')
    print('V98_SELFTEST_PASS', flush=True)

def preflight(a):
    """Check prerequisites, frozen inputs and runtime conditions before execution.

    Args:
        a: Parsed configuration or first operand, as used below.

    Returns:
        2-element tuple. See the branches below for exact values."""
    rows, model = v92.preflight(a)
    apply_overlay(rows)
    print('V98_PREFLIGHT_PASS train=4886 relabel=9 excluded=33', flush=True)
    return (rows, model)

def train(a, rows, model):
    """Run the declared training procedure and record its results.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .allow_live_gpu, .confirm_data_authorization.
        rows: Input to the operation; see its use in the implementation.
        model: Model object or model identifier used by the current operation."""
    need(a.allow_live_gpu and a.confirm_data_authorization, 'CONFIRMATIONS_REQUIRED')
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
    by = collections.defaultdict(list)
    for r in rows:
        by[str(r['image_id'])].append(r)
    arcs = {}
    ims = []
    ids = []
    feat = {}
    desc = {}
    dt = []

    def flush():
        """Implement the flush operation in this experiment."""
        if ims:
            feat.update(zip(ids, encode(ims)))
            ims.clear()
            ids.clear()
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
                    roi = im.crop(box)
                    key = str(q['annotation_id'])
                    t = time.perf_counter()
                    desc[key] = descriptor(roi)
                    dt.append((time.perf_counter() - t) * 1000)
                    ims.append(roi)
                    ids.append(key)
                    if len(ims) == 16:
                        flush()
            if i % 250 == 0:
                print('V98 encode', i, '/', len(by), 'ROI', len(feat), flush=True)
        flush()
    finally:
        for z in arcs.values():
            z.close()
    need(len(feat) == 5796, 'FEATURE_COUNT')
    tr = [r for r in rows if r['split'] == 'train']
    va = [r for r in rows if r['split'] == 'internal_val']
    tr, corrected = apply_overlay(rows)
    x = np.stack([feat[str(r['annotation_id'])] for r in tr])
    y = np.array([v65.LABELS.index(r['label']) for r in tr])
    yc = np.array([v65.LABELS.index(corrected.get(str(r['annotation_id']), r['label'])) for r in tr])
    d = np.stack([desc[str(r['annotation_id'])] for r in tr])
    A = np.load(H / 'V92_HEADS.npz', allow_pickle=False)['C']
    B = fit(augment(x, d), y)
    C = fit(augment(x, d), yc)
    np.savez_compressed(O / 'V98_HEADS.npz', A=A, B=B, C=C, labels=np.asarray(v65.LABELS), descriptor_scale=0.5)

    def record(i, gt, x, d):
        """Implement the record operation in this experiment.

        Args:
            i: Input to the operation; see its use in the implementation.
            gt: Input to the operation; see its use in the implementation.
            x: Input to the operation; see its use in the implementation.
            d: Input to the operation; see its use in the implementation.

        Returns:
            mapping. See the branches below for exact values."""
        u, v, w = [pred_texture(x, d, h, texts['pattern'], labs, head) for h in (A, B, C)]
        return {'id': i, 'gt': gt, **{k: str(v67.guard(r)) for k, r in zip('ABC', [u, v, w])}, **{k + '_head': r['head_7'] for k, r in zip('ABC', [u, v, w])}}
    val = [record(str(r['annotation_id']), r['label'], feat[str(r['annotation_id'])], desc[str(r['annotation_id'])]) for r in va]
    write(O / 'V98_INTERNAL.json', val)
    dev = []
    dev_dt = []
    for q in p:
        i = q['id']
        roi = v61.crop(q, old[i])
        need(v61.sha(roi.tobytes()) == old[i]['roi_rgb_sha256'], 'ROI_DRIFT')
        gt = v61.normalize('pattern', refs[i]['gt_pattern']) if refs[i]['target'] == 'determinate' else None
        t = time.perf_counter()
        di = descriptor(roi)
        dev_dt.append((time.perf_counter() - t) * 1000)
        rec = record(i, gt, encode([roi])[0], di)
        rec.update(source_sha256=q['image_sha256'], roi_rgb_sha256=old[i]['roi_rgb_sha256'], historical_A=expect[i]['pattern'])
        dev.append(rec)
    write(O / 'V98_DEV.json', dev)

    def summary(rr, head=False):
        """Aggregate the experiment evidence without changing the underlying records.

        Args:
            rr: Evaluation or output records.
            head: Input to the operation; see its use in the implementation.

        Returns:
            `out`. See the branches below for exact values."""
        rr = [r for r in rr if r['gt'] is not None]
        suffix = '_head' if head else ''
        a = 'A' + suffix
        out = {'n': len(rr)}
        for k in 'ABC':
            b = k + suffix
            out[k] = v65.metrics([r['gt'] for r in rr], [r[b] for r in rr])
            out[k].update(fixed=sum((r[a] != r['gt'] == r[b] for r in rr)), regressed=sum((r[a] == r['gt'] != r[b] for r in rr)))
        return out
    ds = summary(dev)
    vs = summary(val)
    oldv = {r['id']: r for r in read(H / 'V92_INTERNAL.json')}
    oldd = {r['id']: r for r in read(H / 'V92_DEV.json')}

    def match(rr, old):
        """Implement the match operation in this experiment.

        Args:
            rr: Evaluation or output records.
            old: Input to the operation; see its use in the implementation.

        Returns:
            result of sum. See the branches below for exact values."""
        need(len(rr) == len(old) and set((r['id'] for r in rr)) == set(old), 'V92_IDS_DRIFT')
        return sum((r['gt'] == old[r['id']]['gt'] and r['A'] == old[r['id']]['C'] and (r['A_head'] == old[r['id']]['C_head']) for r in rr))
    mv, md = (match(val, oldv), match(dev, oldd))
    known = [r for r in dev if r['gt'] is not None]
    need(len(known) == 59, 'DEV_COUNT')
    pair = {'fixed_vs_B': sum((r['B'] != r['gt'] == r['C'] for r in known)), 'lost_vs_B': sum((r['B'] == r['gt'] != r['C'] for r in known))}
    report = {'status': 'TRAIN_LABEL_DIAGNOSTIC_NOT_ACCEPTANCE', 'train_matched': len(tr), 'relabels': len(corrected), 'excluded': 33, 'internal_val': len(va), 'dev': len(dev), 'encoder_images': len(rows) + len(dev), 'dev_guard': ds, 'internal_guard': vs, 'internal_head': summary(val, True), 'dev_head': summary(dev, True), 'V92_A_match_internal': mv, 'V92_A_match_dev': md, 'C_vs_B_dev': pair, 'gate': mv == 877 and md == 139 and (ds['C']['correct'] > max(ds['A']['correct'], ds['B']['correct'])) and (ds['C']['regressed'] == 0) and (pair['lost_vs_B'] == 0) and (vs['C']['correct'] >= max(vs['A']['correct'], vs['B']['correct'])), 'holdout_image_reads': 0, 'publish_allowed': False, 'limitations': ['A frozen V92 texture head trained on 4919 weak labels. B and C both exclude 33; C additionally relabels nine. B/C isolates label corrections.', 'User-confirmed AI-assisted subset, not independent GT. Remaining training and internal validation labels may be weak.', 'No new structural head or external data; fixed guard, no hyperparameter tuning.']}
    write(O / 'V98_SUMMARY.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H / NAME
    latest = Path('/workspace/00_PRD_LATEST/by_name') / NAME
    need(not dest.exists() and (not latest.exists()), 'PRESERVE_PRIOR_ZIP')
    with zipfile.ZipFile(dest, 'x', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.iterdir()):
            if f.is_file():
                z.write(f, f.name)
        for n in ('v98.py', 'V98_LOCK.json', 'V97_OVERLAY.json', 'V97_SUMMARY.json', 'README_V98_CN.md'):
            z.write(H / n, n)
    with zipfile.ZipFile(dest) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    latest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dest, latest)
    print('UPLOAD:', latest, flush=True)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', required=True, choices=['selftest', 'preflight', 'train'])
    ap.add_argument('--clip-model')
    ap.add_argument('--allow-live-gpu', action='store_true')
    ap.add_argument('--confirm-data-authorization', action='store_true')
    a = ap.parse_args()
    selftest()
    if a.phase != 'selftest':
        need(a.confirm_data_authorization, 'DATA_AUTHORIZATION_REQUIRED')
        rows, model = preflight(a)
        if a.phase == 'train':
            need(a.allow_live_gpu, 'ALLOW_GPU_REQUIRED')
            need(not O.exists() and (not (H / NAME).exists()) and (not (Path('/workspace/00_PRD_LATEST/by_name') / NAME).exists()), 'PRESERVE_PRIOR_OUTPUT')
            O.mkdir()
            try:
                train(a, rows, model)
            except Exception as ex:
                write(O / 'V98_BLOCKER.json', {'error': str(ex), 'traceback': traceback.format_exc()})
                pack()
                raise
            pack()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
