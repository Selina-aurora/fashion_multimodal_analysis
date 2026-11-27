# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V73 frozen CLIP category head; historical ROI diagnostic, not acceptance."""
import argparse, collections as C, hashlib, io, json, math, os, time, traceback, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import v61_shadow as v61
import v65
H = Path(__file__).resolve().parent
R = H / 'reference'
O = H / 'output'
CATS = list(v61.LABELS['category'])
REG = 0.01
BATCH = 16
need = v61.need
fs = v61.fs
read = v61.read
write = v61.write
V72_SHA = '708578a33ac3702774792d10a2f168839c06d9532f8adaed6fdbbf2ab189ae56'

def refs():
    """Implement the refs operation in this experiment.

    Returns:
        5-element tuple. See the branches below for exact values."""
    p, ref, old, prior, e, labs, head, texts = v61.frozen()
    f = R / 'V72_ROWS.json'
    need(fs(f) == V72_SHA, 'V72_DRIFT')
    a = read(f)
    d = {x['id']: x for x in a}
    need(len(a) == len(d) == 139 and set(d) == {x['id'] for x in p}, 'V72_IDS')
    for x in p:
        k = x['id']
        y = d[k]
        gt = v61.normalize('category', ref[k]['gt_category']) if ref[k]['target'] == 'determinate' else None
        need(y['source_sha256'] == x['image_sha256'] and y['gt']['category'] == gt and (y['pred']['clip'] == prior[k]['prediction']['category']), 'V72_REFERENCE:' + k)
    g = [x for x in a if x['gt']['category'] is not None]
    need(len(g) == 117 and sum((x['pred']['clip'] == x['gt']['category'] for x in g)) == 78 and (sum((x['pred']['guard'] == x['gt']['category'] for x in g)) == 83), 'V72_BASELINE')
    return (p, ref, old, e, d)

def plan(p):
    """Implement the plan operation in this experiment.

    Args:
        p: Local path or input record, as used below.

    Returns:
        result of prepare. See the branches below for exact values."""
    from v73_1_data import prepare
    return prepare(p, CATS, H, O)

def ridge(x, y, balanced):
    """Fit the ridge classification head used by the current experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        y: Input to the operation; see its use in the implementation.
        balanced: Input to the operation; see its use in the implementation.

    Returns:
        `h`. See the branches below for exact values."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    n = len(y)
    k = len(CATS)
    cnt = np.bincount(y, minlength=k)
    need((cnt > 0).all(), 'MISSING_CLASS')
    w = n / (k * cnt[y]) if balanced else np.ones(n)
    a = np.column_stack([x, np.ones(n)])
    b = np.eye(k)[y]
    pen = np.eye(a.shape[1]) * REG * n
    pen[-1, -1] = 0
    h = np.linalg.solve(a.T @ (w[:, None] * a) + pen, a.T @ (w[:, None] * b)).astype(np.float32)
    need(np.isfinite(h).all(), 'HEAD_INVALID')
    return h

def predict(f, text, heads, base=None, guard=None, counts=None):
    """Obtain a prediction using the supplied inputs and configured model or rules.

    Args:
        f: Feature or field input, as used below.
        text: Input to the operation; see its use in the implementation. Accesses: .T.
        heads: Frozen classifier coefficients and accompanying metadata. Accesses: .items.
        base: Input to the operation; see its use in the implementation.
        guard: Input to the operation; see its use in the implementation.
        counts: Input to the operation; see its use in the implementation.

    Returns:
        `d`. See the branches below for exact values."""
    s = f @ text.T
    rank = np.argsort(-s, kind='stable')
    zero = CATS[int(rank[0])]
    d = {'zero': zero}
    for a, h in heads.items():
        v = f @ h[:-1] + h[-1]
        d[a + '_head'] = CATS[int(v.argmax())]
        d[a + '_fusion'] = CATS[int((0.5 * v61.zscore(s) + 0.5 * v61.zscore(v)).argmax())]
    b = zero if base is None else base
    g = b if guard is None else guard
    d['reference'] = g
    cand = d['balanced_fusion']
    d['conservative'] = cand if g == b == zero and cand != b and (cand == d['ordinary_fusion'] == d['balanced_head']) and (cand in [CATS[int(i)] for i in rank[:3]]) and (s[rank[0]] - s[rank[1]] <= 0.01) and (counts[CATS.index(cand)] >= 20) else g
    return d

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    p, ref, old, e, d = refs()
    v61.selftest()
    rng = np.random.default_rng(73)
    y = np.repeat(np.arange(8), [30, 10, 9, 8, 7, 6, 5, 4])
    x = np.eye(8)[y] + rng.normal(0, 0.01, (len(y), 8))
    heads = {a: ridge(x, y, a == 'balanced') for a in ('ordinary', 'balanced')}
    for h in heads.values():
        need(h.shape == (9, 8) and ((x @ h[:-1] + h[-1]).argmax(1) == y).mean() > 0.9, 'RIDGE_TEST')
    pred = predict(x[0], np.eye(8), heads, CATS[0], CATS[1], np.bincount(y))
    need(pred['conservative'] == CATS[1], 'PRESERVE_GUARD')
    print('V73_CATEGORY_SELFTEST_PASS', flush=True)

def train(args):
    """Run the declared training procedure and record its results.

    Args:
        args: Input to the operation; see its use in the implementation. Accesses: .allow_live_gpu, .confirm_data_authorization, .clip_model."""
    need(args.allow_live_gpu and args.confirm_data_authorization, 'CONFIRMATIONS_REQUIRED')
    p, ref, old, e, hist = refs()
    rows = plan(p)
    tr = [x for x in rows if x['split'] == 'train']
    va = [x for x in rows if x['split'] == 'internal_val']
    counts = np.bincount([CATS.index(x['category']) for x in tr], minlength=8)
    need((counts > 0).all(), 'MISSING_TRAIN_CLASS')
    print('V73_CLASS_COUNTS', dict(zip(CATS, counts.tolist())), flush=True)
    model = v61.clip_path(args.clip_model or e['model_path'])
    for k, h in e['checkpoint_file_sha256'].items():
        need((model / k).is_file() and fs(model / k) == h, 'MODEL_DRIFT:' + k)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch, transformers
    from transformers import CLIPModel, CLIPProcessor
    need(torch.cuda.is_available() and torch.__version__ == e['torch'] and (transformers.__version__ == e['transformers']), 'ENV_DRIFT')
    need(torch.cuda.mem_get_info()[0] >= 3 * 1024 ** 3, 'GPU_FREE_LT_3GIB')
    proc = CLIPProcessor.from_pretrained(str(model), local_files_only=True)
    net = CLIPModel.from_pretrained(str(model), local_files_only=True).eval().to('cuda', dtype=torch.float16)
    net.requires_grad_(False)
    norm = lambda z: torch.nn.functional.normalize(z.float(), dim=-1)
    with torch.inference_mode():
        prompts = [tpl.format(v) for v in v61.LABELS['category'].values() for tpl in v61.TEMPLATES['category']]
        enc = proc(text=prompts, return_tensors='pt', padding=True, truncation=True)
        enc = {k: v.to('cuda') for k, v in enc.items() if k in ('input_ids', 'attention_mask', 'position_ids')}
        t = norm(net.text_projection(net.text_model(**enc, return_dict=True).pooler_output))
        text = norm(t.reshape(len(CATS), len(v61.TEMPLATES['category']), -1).mean(1)).cpu().numpy()

    def encode(images):
        """Encode the supplied input using this module’s representation or model.

        Args:
            images: Input to the operation; see its use in the implementation.

        Returns:
            result of norm(net.visual_projection(net.vision_model(pixel_values=v, retur. See the branches below for exact values."""
        with torch.inference_mode():
            v = proc(images=images, return_tensors='pt')['pixel_values'].to('cuda', dtype=torch.float16)
            return norm(net.visual_projection(net.vision_model(pixel_values=v, return_dict=True).pooler_output)).cpu().numpy()
    by = C.defaultdict(list)
    for x in rows:
        by[str(x['image_id'])].append(x)
    arcs = {}
    ims = []
    pending = []
    feat = {}
    t0 = time.perf_counter()

    def flush():
        """Implement the flush operation in this experiment.

        Returns:
            None. See the branches below for exact values."""
        if not ims:
            return
        f = encode(ims)
        need(f.shape == (len(ims), 512) and np.isfinite(f).all(), 'FEATURE_SHAPE')
        feat.update(zip(pending, f))
        ims.clear()
        pending.clear()
    try:
        for i, rr in enumerate(by.values(), 1):
            r = rr[0]
            src = r['source']
            ap = src['archive']
            if ap not in arcs:
                arcs[ap] = zipfile.ZipFile(ap)
            raw = arcs[ap].read(src['member'])
            need(hashlib.sha256(raw).hexdigest() == r['image_sha256'], 'IMAGE_DRIFT')
            with Image.open(io.BytesIO(raw)) as im:
                im = im.convert('RGB')
                need(im.size == tuple(r['size']), 'SIZE_DRIFT')
                for q in rr:
                    need(q['image_sha256'] == r['image_sha256'] and q['source'] == src, 'IMAGE_GROUP_DRIFT')
                    x1, y1, x2, y2 = q['bbox']
                    box = (max(0, math.floor(x1)), max(0, math.floor(y1)), min(im.width, math.ceil(x2)), min(im.height, math.ceil(y2)))
                    need(box[2] > box[0] and box[3] > box[1], 'BAD_ROI')
                    ims.append(im.crop(box))
                    pending.append(str(q['annotation_id']))
                    if len(ims) == BATCH:
                        flush()
            if i % 250 == 0:
                print('V73 encode', i, '/', len(by), flush=True)
        flush()
    finally:
        for a in arcs.values():
            a.close()
    need(len(feat) == len(rows), 'FEATURE_COUNT')
    x = np.stack([feat[str(q['annotation_id'])] for q in tr])
    y = [CATS.index(q['category']) for q in tr]
    heads = {a: ridge(x, y, a == 'balanced') for a in ('ordinary', 'balanced')}
    np.savez_compressed(O / 'V73_HEADS.npz', **heads, labels=np.asarray(CATS), text=text, counts=counts, reg=REG)
    internal = [{'annotation_id': str(q['annotation_id']), 'gt': q['category'], 'pred': predict(feat[str(q['annotation_id'])], text, heads, counts=counts)} for q in va]
    dev = []
    for q in p:
        k = q['id']
        h = hist[k]
        roi = v61.crop(q, old[k])
        f = encode([roi])[0]
        pred = predict(f, text, heads, h['pred']['clip'], h['pred']['guard'], counts)
        dev.append({'id': k, 'gt': h['gt']['category'], 'joint_color': h['joint_color'], 'joint_pattern': h['joint_pattern'], 'gt_all': h['gt'], 'pred': pred})
    need(len(dev) == 139, 'DEV_COUNT')
    agreement = sum((q['pred']['zero'] == hist[q['id']]['pred']['clip'] for q in dev))

    def evaluate(rows):
        """Evaluate the specified candidate using the current experiment’s metric definitions.

        Args:
            rows: Input to the operation; see its use in the implementation.

        Returns:
            computed result. See the branches below for exact values."""
        known = [q for q in rows if q['gt'] is not None]
        return {m: v65.metrics([q['gt'] for q in known], [q['pred'][m] for q in known]) for m in known[0]['pred']}
    known = [q for q in dev if q['gt'] is not None]
    complete = [q for q in dev if all((v is not None for v in q['gt_all'].values()))]
    need(len(known) == 117 and len(complete) == 45, 'DEV_DENOMINATOR')
    summary = {'status': 'CATEGORY_HEAD_SHADOW_NOT_ACCEPTANCE', 'class_counts': {s: dict(C.Counter((q['category'] for q in rows if q['split'] == s))) for s in ('train', 'internal_val')}, 'n_train': len(tr), 'n_internal_val': len(va), 'internal_val': evaluate(internal), 'dev60': evaluate(dev), 'zero_agreement': agreement, 'zero_reproduced': agreement == 139, 'joint': {m: sum((q['pred'][m] == q['gt'] and q['joint_color'] == q['gt_all']['primary_color'] and (q['joint_pattern'] == q['gt_all']['pattern']) for q in complete)) for m in ('reference', 'conservative')}, 'paired': {m: {'fixed': sum((q['pred']['reference'] != q['gt'] and q['pred'][m] == q['gt'] for q in known)), 'regressed': sum((q['pred']['reference'] == q['gt'] and q['pred'][m] != q['gt'] for q in known))} for m in ('ordinary_fusion', 'balanced_fusion', 'conservative')}, 'data_gate': read(O / 'V73_1_DATA_SUMMARY.json'), 'holdout_image_reads': 0, 'elapsed_s': time.perf_counter() - t0, 'publish_allowed': False, 'limitations': ['V71 eight-class category annotations; not newly human-audited; internal val weak labels and may overlap prior segmentation training.', 'Historical padded predicted ROIs vs annotation boxes; domain gap.', 'V72 reference and color/pattern frozen, not full live integration.', 'If zero_agreement <139, environment/numerical regression requires review; do not promote.', 'Single fixed configuration, historical DEV60 not independent.']}
    write(O / 'V73_INTERNAL.json', internal)
    write(O / 'V73_DEV.json', dev)
    write(O / 'V73_SUMMARY.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    O.mkdir(exist_ok=True)
    p = H.parent / 'PRD32_1125_V73_1_CATEGORY_RESULTS.zip'
    with zipfile.ZipFile(p, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.iterdir()):
            if f.is_file() and f.name != 'V73_1_PLAN.json':
                z.write(f, f.name)
        z.write(H / 'v73_category.py', 'v73_category.py')
        z.write(H / 'v73_1_data.py', 'v73_1_data.py')
    with zipfile.ZipFile(p) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    print(p, flush=True)
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--phase', choices=['selftest', 'preflight', 'train', 'pack'], required=True)
    a.add_argument('--allow-live-gpu', action='store_true')
    a.add_argument('--confirm-data-authorization', action='store_true')
    a.add_argument('--clip-model')
    args = a.parse_args()
    try:
        if args.phase == 'selftest':
            selftest()
        elif args.phase == 'preflight':
            selftest()
            rows = plan(refs()[0])
            print('V73_1_PREFLIGHT_PASS', len(rows), {s: dict(C.Counter((x['category'] for x in rows if x['split'] == s))) for s in ('train', 'internal_val')}, flush=True)
        elif args.phase == 'train':
            O.mkdir(exist_ok=True)
            need(not (O / 'V73_SUMMARY.json').exists(), 'PRESERVE_PRIOR_RESULT')
            selftest()
            train(args)
            pack()
        else:
            pack()
    except Exception as e:
        O.mkdir(exist_ok=True)
        write(O / 'V73_BLOCKER.json', {'phase': args.phase, 'error': str(e), 'traceback': traceback.format_exc()})
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L43: On historical rows preserve existing V72 changes. On internal val only use zero as base.
