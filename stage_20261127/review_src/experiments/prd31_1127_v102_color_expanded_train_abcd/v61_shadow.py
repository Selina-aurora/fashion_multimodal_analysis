# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Frozen pattern candidate, DEV60 regression only; no deployment."""
import argparse, os, time, statistics, math, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from v47_clip_regression import LABELS, TEMPLATES, read, write, fs, need, crop, normalize, clip_path, sha, csvwrite
H = Path(__file__).resolve().parent
R = H / 'reference'
O = H / 'output'
FIELDS = tuple(LABELS)
N = 139

def frozen():
    """Load or verify the frozen assets used as the comparison reference.

    Returns:
        8-element tuple. See the branches below for exact values."""
    lock = read(R / 'lock.json')
    need(all((fs(R / n) == h for n, h in lock.items())), 'LOCK_DRIFT')
    p = read(R / 'plan.json')
    ref = read(R / 'scoring_reference.json')
    pre = read(R / 'prior_preflight.json')
    hist = read(R / 'prior_live.json')
    env = read(R / 'prior_env.json')
    e = read(R / 'encoder_env.json')
    a = read(R / 'attribute_plan.json')
    s = read(R / 'V58_SUMMARY.json')
    need(len(p) == len(ref) == len(pre['rows']) == len(hist['records']) == N, 'COUNT')
    ids = {x['id'] for x in p}
    need(len(ids) == N and all(({x['id'] for x in arr} == ids for arr in [ref, pre['rows'], hist['records']])), 'IDS')
    need(hist['env_sha256'] == fs(R / 'prior_env.json') and pre['plan_sha256'] == env['plan_sha256'] == fs(R / 'plan.json'), 'PRIOR_ENV')
    need(env['labels'] == LABELS and env['templates'] == TEMPLATES and (s['plan_sha256'] == fs(R / 'attribute_plan.json')) and (s['heads_sha256'] == fs(R / 'V58_HEADS.npz')) and (s['environment']['zero_scores_sha256'] == fs(R / 'V58_ZERO_SCORES.npz')), 'WEIGHTS')
    need(e['checkpoint_file_sha256'] == s['environment']['checkpoint_file_sha256'], 'ENCODER_DRIFT')
    need(not {x['image_sha256'] for x in p} & {x['source_sha256'] for x in read(R / 'confirmed_labels.json')}, 'TRAIN_OVERLAP')
    old = {x['id']: x for x in pre['rows']}
    prior = {x['id']: x for x in hist['records']}
    refs = {x['id']: x for x in ref}
    need(all((prior[x['id']]['roi_rgb_sha256'] == old[x['id']]['roi_rgb_sha256'] and prior[x['id']]['image_sha256'] == x['image_sha256'] for x in p)), 'ROI_DRIFT')
    labels = a['fields']['pattern']['labels']
    need(a['fields']['pattern']['vocab'] == list(LABELS['pattern']) and a['fields']['primary_color']['vocab'] == list(LABELS['primary_color']) and (s['fields']['pattern']['selected_head_weight'] == 0.5), 'VOCAB_WEIGHT')
    with np.load(R / 'V58_HEADS.npz', allow_pickle=False) as b:
        head = b['pattern'].copy()
    with np.load(R / 'V58_ZERO_SCORES.npz', allow_pickle=False) as t:
        texts = {f: t['text_' + f].copy() for f in ('primary_color', 'pattern')}
    need(head.shape == (513, len(labels)) and all((texts[f].shape == (len(LABELS[f]), 512) for f in texts)), 'SHAPE')
    return (p, refs, old, prior, e, labels, head, texts)

def zscore(x):
    """Implement the zscore operation in this experiment.

    Args:
        x: Input to the operation; see its use in the implementation. Accesses: .mean, .std.

    Returns:
        computed result. See the branches below for exact values."""
    return (x - x.mean()) / max(float(x.std()), 1e-08)

def predict(scores, feat, labels, head):
    """Obtain a prediction using the supplied inputs and configured model or rules.

    Args:
        scores: Input to the operation; see its use in the implementation. Accesses: ['pattern'].
        feat: Input to the operation; see its use in the implementation.
        labels: Input to the operation; see its use in the implementation.
        head: Input to the operation; see its use in the implementation.

    Returns:
        3-element tuple. See the branches below for exact values."""
    base = {f: list(LABELS[f])[int(np.argmax(scores[f]))] for f in FIELDS}
    zr = scores['pattern'][[list(LABELS['pattern']).index(x) for x in labels]]
    hr = feat @ head[:-1] + head[-1]
    fused = 0.5 * zscore(zr) + 0.5 * zscore(hr)
    candidate = dict(base)
    if base['pattern'] in labels:
        candidate['pattern'] = labels[int(np.argmax(fused))]
    return (base, candidate, fused)

def score(p, refs, prior, rows):
    """Apply the experiment’s scoring procedure to the recorded predictions or review evidence.

    Args:
        p: Local path or input record, as used below.
        refs: Input to the operation; see its use in the implementation.
        prior: Input to the operation; see its use in the implementation.
        rows: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""
    d = {r['id']: r for r in rows}
    need(len(d) == len(rows) == N and set(d) == {r['id'] for r in p}, 'RESULT_IDS')
    out = {}
    for f in FIELDS:
        known = [x for x in p if refs[x['id']]['target'] == 'determinate' and normalize(f, refs[x['id']]['gt_' + f]) is not None]

        def gt(x):
            """Implement the gt operation in this experiment.

            Args:
                x: Input to the operation; see its use in the implementation. Accesses: ['id'].

            Returns:
                result of normalize. See the branches below for exact values."""
            return normalize(f, refs[x['id']]['gt_' + f])

        def pred(x, m):
            """Implement the pred operation in this experiment.

            Args:
                x: Input to the operation; see its use in the implementation. Accesses: ['id'].
                m: Failure message or metric input, as used below.

            Returns:
                computed result. See the branches below for exact values."""
            return prior[x['id']]['prediction'][f] if m == 'historical' else d[x['id']][m][f]
        out[f] = {'known': len(known), 'all': N, 'methods': {m: {'correct': sum((gt(x) == pred(x, m) for x in known)), 'accuracy': sum((gt(x) == pred(x, m) for x in known)) / len(known)} for m in ('historical', 'zero', 'candidate')}, 'paired': {n: sum(((gt(x) == pred(x, 'zero')) == a and (gt(x) == pred(x, 'candidate')) == b for x in known)) for n, a, b in [('fixed', False, True), ('regressed', True, False), ('both_correct', True, True), ('both_wrong', False, False)]}, 'per_class': {lab: {'n': sum((gt(x) == lab for x in known)), 'zero_correct': sum((gt(x) == lab == pred(x, 'zero') for x in known)), 'candidate_correct': sum((gt(x) == lab == pred(x, 'candidate') for x in known))} for lab in sorted({gt(x) for x in known})}, 'historical_agreement': sum((prior[x['id']]['prediction'][f] == d[x['id']]['zero'][f] for x in p))}
    known = [x for x in p if refs[x['id']]['target'] == 'determinate' and all((normalize(f, refs[x['id']]['gt_' + f]) is not None for f in FIELDS))]
    out['joint_three'] = {'known': len(known), 'correct': {m: sum((all((normalize(f, refs[x['id']]['gt_' + f]) == (prior[x['id']]['prediction'] if m == 'historical' else d[x['id']][m])[f] for f in FIELDS)) for x in known)) for m in ('historical', 'zero', 'candidate')}}
    times = sorted((x['roi_to_scores_ms'] for x in rows))
    need(all((math.isfinite(x) and x >= 0 for x in times)), 'TIMING')
    return {'status': 'DEV60_SHADOW_REGRESSION_NOT_ACCEPTANCE', 'n': N, 'metrics': out, 'timing': {'mean_ms': statistics.mean(times), 'p50_ms': statistics.median(times), 'p95_ms': times[math.ceil(0.95 * N) - 1], 'max_ms': max(times), 'le_100ms': sum((t <= 100 for t in times))}, 'production_allowed': False, 'limitations': ['Historical DEV60 139 targets, not new blind holdout; zero exact source hash overlap with V58 confirmed labels', 'GT is user-confirmed AI-assisted reference; NA excluded per field', 'Frozen V58 0.5 pattern head with predicted-label fallback; no new fitting', 'Timing excludes detection, source decode, crop, design and Copy', 'Three attributes only; no full Tags or Copy accuracy claims']}

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    p, refs, old, prior, e, labs, head, texts = frozen()
    rows = []
    for x in p:
        scores = {f: np.zeros(len(LABELS[f])) for f in FIELDS}
        b, c, fu = predict(scores, np.zeros(512), labs, head)
        need(b['category'] == c['category'] and b['primary_color'] == c['primary_color'], 'UNRELATED_FIELD_CHANGED')
        rows.append({'id': x['id'], 'zero': b, 'candidate': c, 'roi_to_scores_ms': 1.0})
    s = score(p, refs, prior, rows)
    need([s['metrics'][f]['known'] for f in FIELDS] == [117, 90, 59] and s['metrics']['joint_three']['known'] == 45, 'DENOMINATOR')
    print('V61_SELFTEST_PASS 139 frozen records; scoring and fallback; NO_GPU')

def gpu(explicit):
    """Implement the gpu operation in this experiment.

    Args:
        explicit: Input to the operation; see its use in the implementation."""
    p, refs, old, prior, e, labs, head, texts = frozen()
    model = clip_path(explicit)
    for k, h in e['checkpoint_file_sha256'].items():
        need((model / k).is_file() and fs(model / k) == h, 'MODEL_DRIFT:' + k)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch, transformers
    from transformers import CLIPModel, CLIPProcessor
    need(torch.cuda.is_available() and torch.__version__ == e['torch'] and (transformers.__version__ == e['transformers']), 'ENV_DRIFT')
    proc = CLIPProcessor.from_pretrained(str(model), local_files_only=True)
    net = CLIPModel.from_pretrained(str(model), local_files_only=True).eval().to('cuda', dtype=torch.float16)
    net.requires_grad_(False)
    sync = torch.cuda.synchronize
    norm = lambda z: torch.nn.functional.normalize(z.float(), dim=-1)
    with torch.inference_mode():
        text = {f: torch.as_tensor(t, device='cuda') for f, t in texts.items()}
        prompts = [tpl.format(v) for v in LABELS['category'].values() for tpl in TEMPLATES['category']]
        enc = proc(text=prompts, return_tensors='pt', padding=True, truncation=True)
        enc = {k: v.to('cuda') for k, v in enc.items() if k in ('input_ids', 'attention_mask', 'position_ids')}
        z = norm(net.text_projection(net.text_model(**enc, return_dict=True).pooler_output))
        text['category'] = norm(z.reshape(len(LABELS['category']), len(TEMPLATES['category']), -1).mean(1))

        def encode(im):
            """Encode the supplied input using this module’s representation or model.

            Args:
                im: Image input.

            Returns:
                result of norm. See the branches below for exact values."""
            return norm(net.visual_projection(net.vision_model(pixel_values=proc(images=im, return_tensors='pt')['pixel_values'].to('cuda', dtype=torch.float16), return_dict=True).pooler_output))
        for _ in range(3):
            encode(Image.new('RGB', (224, 224), (125, 125, 125)))
            sync()
        rows = []
        for x in p:
            roi = crop(x, old[x['id']])
            sync()
            start = time.perf_counter()
            feat = encode(roi)
            scores = {f: (feat @ text[f].T).cpu().numpy()[0] for f in FIELDS}
            b, c, fu = predict(scores, feat.cpu().numpy()[0], labs, head)
            sync()
            elapsed = (time.perf_counter() - start) * 1000
            need(all((np.isfinite(v).all() for v in [*scores.values(), fu])), 'NONFINITE')
            rows.append({'id': x['id'], 'source_sha256': x['image_sha256'], 'roi_rgb_sha256': sha(roi.tobytes()), 'zero': b, 'candidate': c, 'scores': {**{f: v.tolist() for f, v in scores.items()}, 'pattern_fused': fu.tolist()}, 'roi_to_scores_ms': elapsed, 'publish_allowed': False})
            print('V61', x['id'], b['pattern'], '->', c['pattern'], flush=True)
    write(O / 'V61_LIVE.json', rows)
    write(O / 'V61_SUMMARY.json', score(p, refs, prior, rows))
    write(O / 'V61_ENV.json', {'lock_sha256': fs(R / 'lock.json'), 'checkpoint_file_sha256': e['checkpoint_file_sha256'], 'torch': torch.__version__, 'transformers': transformers.__version__, 'gpu': torch.cuda.get_device_name(0), 'publish_allowed': False})
    print('V61_GPU_PASS', len(rows))

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    p, refs, old, prior, e, labs, head, texts = frozen()
    rows = read(O / 'V61_LIVE.json')
    d = {x['id']: x for x in rows}
    env = read(O / 'V61_ENV.json')
    need(env['lock_sha256'] == fs(R / 'lock.json') and env['checkpoint_file_sha256'] == e['checkpoint_file_sha256'], 'ENV')
    need(score(p, refs, prior, rows) == read(O / 'V61_SUMMARY.json'), 'SCORE_DRIFT')
    need(all((d[x['id']]['roi_rgb_sha256'] == old[x['id']]['roi_rgb_sha256'] and d[x['id']]['source_sha256'] == x['image_sha256'] and (not d[x['id']]['publish_allowed']) for x in p)), 'ROI_DRIFT')
    dest = H / 'PRD32_1124_V61_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in [*R.glob('*'), *O.glob('*'), *H.glob('*.py'), H / 'README_CN.md']:
            if f.is_file():
                z.write(f, f.relative_to(H))
    print('RESULT_ZIP', dest)
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--phase', required=True, choices=['selftest', 'gpu', 'pack'])
    a.add_argument('--clip-model')
    a.add_argument('--allow-live-gpu', action='store_true')
    x = a.parse_args()
    need(x.phase != 'gpu' or x.allow_live_gpu, 'EXPLICIT_GPU_REQUIRED')
    {'selftest': selftest, 'gpu': lambda: gpu(x.clip_model), 'pack': pack}[x.phase]()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
