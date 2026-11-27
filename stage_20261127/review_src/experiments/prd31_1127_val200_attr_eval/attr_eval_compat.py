# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""VAL200 four-arm attribute diagnostic with explicit runtime-drift allowance."""
from common import *
import os
import frozen_algorithms as fa
W = H / 'frozen'
FIELDS = {'color': 'primary_color_reference', 'pattern': 'pattern_reference'}
ARMS = ('GT_BASE', 'GT_CAND', 'PRED_BASE', 'PRED_CAND')

def arrays(p):
    """Load NumPy arrays without enabling pickle deserialization.

    Args:
        p: Local path or input record, as used below.

    Returns:
        computed result. See the branches below for exact values."""
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}

def frozen():
    """Verify frozen head digests, vocabularies, dimensions, rules and finite coefficients.

    Returns:
        8-element tuple. See the branches below for exact values."""
    need(all((sha(W / k) == v for k, v in read(W / 'LOCK.json').items())), 'FROZEN_HEAD_DRIFT')
    co = arrays(W / 'V70_COLOR_HEADS.npz')
    pa = arrays(W / 'V65_HEADS.npz')
    cd = arrays(W / 'V102_D_HEADS.npz')
    pt = arrays(W / 'V92_HEADS.npz')
    old = arrays(W / 'V58_HEADS.npz')['pattern']
    txt = arrays(W / 'V58_ZERO_SCORES.npz')
    labs = read(W / 'attribute_plan.json')['fields']['pattern']['labels']
    ct = txt['text_primary_color']
    pat = txt['text_pattern']
    need(list(co['labels']) == list(cd['labels']) == fa.COLOR and list(pa['labels']) == list(pt['labels']) == fa.LABELS, 'VOCAB_DRIFT')
    need(ct.shape == (15, 512) and pat.shape == (11, 512) and (old.shape == (513, len(labs))), 'TEXT_SHAPE')
    need(co['ordinary'].shape == co['balanced'].shape == (513, 15) and pa['balanced'].shape == (513, 7) and (cd['ordinary'].shape == cd['balanced'].shape == (580, 15)) and (pt['C'].shape == (539, 7)), 'HEAD_SHAPE')
    need(int(co['min_support']) == int(cd['min_support']) == fa.MIN_SUPPORT and float(cd['descriptor_scale']) == 0.5 and (float(pt['descriptor_scale']) == 0.5) and (float(pa['weight']) == 0.5), 'RULE_DRIFT')
    need(all((np.isfinite(x).all() for x in [ct, pat, old, co['ordinary'], co['balanced'], pa['balanced'], cd['ordinary'], cd['balanced'], pt['C']])), 'NONFINITE_HEAD')
    return (co, pa, cd, pt, old, labs, ct, pat)

def classify(f, roi, heads):
    """Compare baseline and enhanced color/pattern heads on the same CLIP feature and ROI.

    Args:
        f: Feature or field input, as used below.
        roi: Target region of interest.
        heads: Frozen classifier coefficients and accompanying metadata.

    Returns:
        mapping. See the branches below for exact values."""
    co, pa, cd, pt, old, labs, ct, pat = heads
    color = fa.color_predict(f, ct, {n: co[n] for n in ('ordinary', 'balanced')}, list(co['labels']), dict(zip(co['labels'], co['counts'])))['guard']
    pattern = fa.guard(fa.preds(f, pa['balanced'], pat, labs, old))
    color_d = fa.color_fused_predict(f, fa.fused(f, fa.color_descriptor(roi)), ct, {n: cd[n] for n in ('ordinary', 'balanced')}, list(cd['labels']), dict(zip(cd['labels'], cd['counts'])))
    pattern_c = fa.guard(fa.pred_texture(f, fa.texture_descriptor(roi), pt['C'], pat, labs, old))
    return {'BASE': {'color': str(color), 'pattern': str(pattern)}, 'CAND': {'color': str(color_d), 'pattern': str(pattern_c)}}

def crop(im, b):
    """Create a bounded image region; invalid coordinates are handled by the local checks.

    Args:
        im: Image input. Accesses: .width, .height, .crop.
        b: Second operand or bounding-box input, as used below.

    Returns:
        None, computed result. See the branches below for exact values."""
    if b is None or len(b) != 4 or (not all((math.isfinite(x) for x in b))):
        return None
    x, y, X, Y = b
    x = max(0, math.floor(x))
    y = max(0, math.floor(y))
    X = min(im.width, math.ceil(X))
    Y = min(im.height, math.ceil(Y))
    return im.crop((x, y, X, Y)) if X > x and Y > y else None

def valid_ref(s):
    """Check whether a reference value is eligible for evaluation.

    Args:
        s: Input to the operation; see its use in the implementation. Accesses: .strip.

    Returns:
        computed result. See the branches below for exact values."""
    return bool(s.strip()) and s.strip().upper() != 'NA'

def normalize(f, s):
    """Normalize only declared pattern aliases; keep other reference text unchanged.

    Args:
        f: Feature or field input, as used below.
        s: Input to the operation; see its use in the implementation. Accesses: .strip.

    Returns:
        `s`. See the branches below for exact values."""
    s = s.strip()
    if f == 'pattern':
        s = {'白色文字': '文字', '横纵条纹': '条纹', '横条纹': '条纹', '竖条纹': '条纹', '破洞/磨损': '破洞'}.get(s, s)
    return s

def stat(rr, manual=False):
    """Compute per-field accuracy, coverage and target gaps for each evaluation arm.

    Args:
        rr: Evaluation or output records.
        manual: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    out = {}
    for field in FIELDS:
        q = [x for x in rr if x['field'] == field]
        n = len(q)
        goal = math.ceil(0.88 * n)
        out[field] = {'n': n, 'target_88pct': goal, 'out_of_vocabulary_reference': sum((x['reference_oov'] for x in q)), 'arms': {}}
        for arm in ARMS:
            k = sum((x[arm + '_score'] for x in q))
            out[field]['arms'][arm] = {'correct': k, 'accuracy': k / n if n else None, 'gap_to_88pct': max(0, goal - k), 'prediction_coverage': sum((bool(x[arm + '_prediction']) for x in q)) / n if n else None, 'class_correct_and_attr_correct': sum((x[arm + '_score'] and x['parent_category_correct'] for x in q)) if arm.startswith('PRED') else None}
    return out

def summary(rr):
    """Aggregate the experiment evidence without changing the underlying records.

    Args:
        rr: Evaluation or output records.

    Returns:
        mapping. See the branches below for exact values."""
    return {'overall': stat(rr), 'by_category': {c: stat([x for x in rr if x['category'] == c]) for c in sorted({x['category'] for x in rr})}}

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    heads = frozen()
    f = np.ones(512, np.float32) / np.sqrt(512)
    im = Image.new('RGB', (80, 60), (180, 40, 50))
    r = classify(f, im, heads)
    need(all((q['color'] in fa.COLOR and q['pattern'] in fa.FULL for q in r.values())), 'PRED_VOCAB')
    need(crop(im, [-1, 0, 20, 20]).size == (20, 20) and crop(im, [100, 0, 120, 20]) is None, 'CROP_TEST')
    need(not valid_ref('NA') and normalize('pattern', '横条纹') == '条纹', 'REFERENCE_TEST')
    print('ATTR_SELFTEST_PASS', flush=True)

def run(a):
    """Execute the experiment procedure defined by this module.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .clip_model, .device, .allow_env_drift_diagnostic, .workspace."""
    torch = configure(a)
    v, g, r, refs, ix, seg, pred, ledger = setup(a)
    heads = frozen()
    e = read(W / 'encoder_env.json')
    model = a.clip_model or Path(e['model_path'])
    need(model.is_dir(), 'LOCAL_CLIP_MISSING:' + str(model))
    need(all(((model / k).is_file() and sha(model / k) == h for k, h in e['checkpoint_file_sha256'].items())), 'CLIP_MODEL_HASH_DRIFT')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import transformers
    from transformers import CLIPModel, CLIPProcessor
    expected_env = {k: e[k] for k in ('torch', 'transformers', 'numpy')}
    actual_env = {'torch': str(torch.__version__), 'transformers': str(transformers.__version__), 'numpy': str(np.__version__), 'python': sys.version.split()[0]}
    env_drift = {k: {'expected': v, 'actual': actual_env[k]} for k, v in expected_env.items() if actual_env[k] != v}
    print('ENCODER_ENV', json.dumps({'expected': expected_env, 'actual': actual_env, 'drift': env_drift}, ensure_ascii=False), flush=True)
    need(not env_drift or a.allow_env_drift_diagnostic, 'ENV_DRIFT: strict mode; use matching environment or explicitly authorize diagnostic-only evaluation')
    dtype = torch.float32 if a.device == 'cpu' else torch.float16
    proc = CLIPProcessor.from_pretrained(str(model), local_files_only=True)
    net = CLIPModel.from_pretrained(str(model), local_files_only=True).eval().to(a.device, dtype=dtype)
    net.requires_grad_(False)

    def encode(im):
        """Encode the supplied input using this module’s representation or model.

        Args:
            im: Image input.

        Returns:
            `f`. See the branches below for exact values."""
        with torch.inference_mode():
            x = proc(images=im, return_tensors='pt')['pixel_values'].to(a.device, dtype=dtype)
            f = torch.nn.functional.normalize(net.visual_projection(net.vision_model(pixel_values=x, return_dict=True).pooler_output).float(), dim=-1).cpu().numpy()[0]
        need(f.shape == (512,) and np.isfinite(f).all(), 'FEATURE_INVALID')
        return f
    out = H / 'output'
    need(not out.exists(), 'PRESERVE_OUTPUT')
    out.mkdir()
    results = []
    rev = []
    times = {'GT': [], 'PRED': []}
    call_counts = C.Counter()
    by = C.Counter()
    with zipfile.ZipFile(a.workspace / 'fashion_data/raw/fashionpedia/train2020.zip') as z:
        for i, row in enumerate(r, 1):
            im = image(z, row)
            pp = predictions(row, pred, seg, ledger)
            for t in row['targets']:
                tid = t['target_id']
                ref = refs[tid]
                rec = {}
                parent_ok = tid in pp and pp[tid][0]['category'] == t['category']
                for cond, b in [('GT', t['bbox']), ('PRED', pp[tid][0]['bbox'] if tid in pp else None)]:
                    roi = crop(im, b)
                    res = {x: {f: '' for f in FIELDS} for x in ('BASE', 'CAND')}
                    if roi is not None:
                        start = time.perf_counter()
                        f = encode(roi)
                        res = classify(f, roi, heads)
                        times[cond].append((time.perf_counter() - start) * 1000)
                        call_counts[cond] += 1
                    for typ, q in res.items():
                        rec[cond + '_' + typ] = q
                for f, col in FIELDS.items():
                    gt = ref[col]
                    need(bool(gt.strip()), 'BLANK_REFERENCE')
                    if not valid_ref(gt):
                        continue
                    norm = normalize(f, gt)
                    known = norm in (fa.COLOR if f == 'color' else fa.FULL)
                    x = {'target': tid, 'image_group': PAIR.get(row['review_image_id'], row['review_image_id']), 'category': t['category'], 'field': f, 'reference': gt, 'reference_oov': not known, 'parent_matched': tid in pp, 'parent_category_correct': parent_ok}
                    for arm in ARMS:
                        q = rec[arm][f]
                        x[arm + '_prediction'] = q
                        x[arm + '_score'] = int(bool(q) and normalize(f, q) == norm)
                    results.append(x)
                    by[f] += 1
                    order = sorted(ARMS, key=lambda k: hashlib.sha256((tid + ':' + f + ':' + k + ':20261127').encode()).hexdigest())
                    rv = {'target': tid, 'field': f, 'reference': gt, 'image_file': ref['image_file'], 'category': t['category']}
                    for label, arm in zip('WXYZ', order):
                        rv[label + '_prediction'] = x[arm + '_prediction']
                        rv[label + '_score'] = '0' if not x[arm + '_prediction'] else ''
                    rv['notes'] = ''
                    rev.append(rv)
            if results:
                table(out / 'LOCAL_ONLY_ATTR_LEDGER.csv', results)
                table(out / 'LOCAL_ONLY_ATTR_BLIND_REVIEW.csv', rev)
            print('ATTR', i, '/200', 'fields', len(results), flush=True)
    need(by == {'color': 598, 'pattern': 574}, 'FIELD_SCOPE')
    s = {'status': 'STRICT_MATCH_PROXY_REVIEW_REQUIRED', 'models': {'BASE': 'V70 guarded color + V65/V67 guarded pattern', 'CAND': 'V102-D HSV/Lab + V92-C texture head with historical guards'}, 'device': a.device, 'precision': str(dtype), 'encoder_environment': {'expected': expected_env, 'actual': actual_env, 'drift': env_drift, 'diagnostic_override': bool(env_drift and a.allow_env_drift_diagnostic)}, 'encoder_checkpoint_sha256': e['checkpoint_file_sha256'], 'heads_sha256': read(W / 'LOCK.json'), 'fields': dict(by), 'target_count': 611, 'encoder_calls': dict(call_counts), 'mean_roi_encoder_head_ms': {k: statistics.mean(x) if x else None for k, x in times.items()}, 'p95_roi_encoder_head_ms': {k: sorted(x)[math.ceil(0.95 * len(x)) - 1] if x else None for k, x in times.items()}, 'stats': summary(results), 'limits': common_limits() + ['Unmasked box crop as historical classifiers expect. GT and predicted boxes separately; missing predictions count wrong.', 'Free-text reference labels may not match classifier vocabulary (reported OOV); exact score is proxy, human semantic review pending.', 'Candidates are frozen diagnostic versions, not confirmed final production models. CPU FP32 differs from historical CUDA FP16. No training.', 'Runtime dependency versions are recorded; any version drift is diagnostic-only and cannot establish exact historical reproducibility.']}
    pack(a, out, 'PRD31_1127_VAL200_ATTR_RESULTS.zip', s)

def score(a):
    """Apply the experiment’s scoring procedure to the recorded predictions or review evidence.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .confirm_review, .review."""
    need(a.confirm_review and a.review, 'REVIEW_CONFIRM_REQUIRED')
    out = H / 'output'
    src = out / 'LOCAL_ONLY_ATTR_BLIND_REVIEW.csv'
    old = unique(rows(src), lambda x: (x['target'], x['field']))
    new = unique(rows(a.review), lambda x: (x['target'], x['field']))
    ledger = unique(rows(out / 'LOCAL_ONLY_ATTR_LEDGER.csv'), lambda x: (x['target'], x['field']))
    need(len(old) == len(new) == len(ledger) == 1172 and set(old) == set(new) == set(ledger), 'REVIEW_SCOPE')
    results = []
    for key, x in new.items():
        e = old[key]
        need(all((x.get(f) == v for f, v in e.items() if not f.endswith('_score') and f != 'notes')), 'IMMUTABLE_REVIEW_DRIFT')
        q = ledger[key]
        order = sorted(ARMS, key=lambda k: hashlib.sha256((key[0] + ':' + key[1] + ':' + k + ':20261127').encode()).hexdigest())
        for label, arm in zip('WXYZ', order):
            s = x[label + '_score'].strip()
            need(s in ('0', '1') and (x[label + '_prediction'] or s == '0'), 'INVALID_SCORE')
            q[arm + '_score'] = int(s)
        q['reference_oov'] = q['reference_oov'] == 'True'
        q['parent_category_correct'] = q['parent_category_correct'] == 'True'
        results.append(q)
    d = H / 'scored'
    need(not d.exists(), 'PRESERVE_SCORE')
    d.mkdir()
    table(d / 'LOCAL_ONLY_ATTR_SCORED.csv', results)
    pack(a, d, 'PRD31_1127_VAL200_ATTR_SCORED_RESULTS.zip', {'status': 'REVIEWED_DIAGNOSTIC_NOT_ACCEPTANCE', 'stats': summary(results), 'review_sha256': sha(a.review), 'limits': common_limits() + ['Semantic scores are reviewer judgements on fixed reference fields. No changes to model or denominator.']})
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['selftest', 'run', 'score'], required=True)
    p.add_argument('--workspace', type=Path, default=Path('/workspace'))
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--clip-model', type=Path)
    p.add_argument('--review', type=Path)
    p.add_argument('--confirm-review', action='store_true')
    p.add_argument('--confirm-data-authorization', action='store_true')
    p.add_argument('--allow-env-drift-diagnostic', action='store_true', help='Explicitly permit runtime version mismatch for diagnostic-only scoring; checkpoint and head hashes remain mandatory')
    a = p.parse_args()
    selftest()
    if a.phase != 'selftest':
        need(a.confirm_data_authorization, 'AUTH_REQUIRED')
        (run if a.phase == 'run' else score)(a)

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L28: Exact label match is a deliberately strict proxy. Do not silently coerce free text/multicolor.
# Original L79: Prediction choices blinded per row; mapping retained on the server.
