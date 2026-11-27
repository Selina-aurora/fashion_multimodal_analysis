# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""DEV60 expansion, 139 remaining instances. No production release."""
import argparse, csv, hashlib, io, json, math, os, statistics, time, zipfile
from pathlib import Path
from PIL import Image
H = Path(__file__).resolve().parent
R = H / 'reference'
O = H / 'output'
LABELS = {'category': {'top': 'a shirt or top', 'dress': 'a one-piece dress', 'pants': 'trousers or shorts', 'skirt': 'a separate skirt', 'shoe': 'footwear or a shoe', 'outerwear': 'a jacket or coat', 'bag': 'a handbag or bag', 'accessory': 'a fashion accessory such as jewelry or sunglasses'}, 'primary_color': {'黑色': 'black', '白色': 'white', '灰色': 'gray', '蓝色': 'blue', '深蓝色': 'navy blue', '浅蓝色': 'light blue', '红色': 'red', '粉色': 'pink', '绿色': 'green', '黄色': 'yellow', '棕色': 'brown', '米色': 'beige', '紫色': 'purple', '橙色': 'orange', '多色': 'multicolored'}, 'pattern': {'纯色': 'plain solid color without a visible pattern', '条纹': 'striped', '格纹': 'checkered or plaid', '波点': 'polka dots', '文字': 'visible printed text or lettering', '图案印花': 'a graphic print', '花卉': 'a floral print', '几何': 'geometric patterns', '动物图案': 'animal print', '破洞': 'ripped or distressed holes', '拼色': 'color blocking'}}
TEMPLATES = {'category': ['a photo of {}.', 'a close-up photo of {}.'], 'primary_color': ['a photo of a mainly {} fashion item.', 'a close-up of a fashion item whose main visible color is {}.'], 'pattern': ['a photo of a fashion item with {}.', 'a close-up of clothing or an accessory showing {}.']}
FIELDS = tuple(LABELS)

def need(x, msg):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        msg: Input to the operation; see its use in the implementation.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not x:
        raise RuntimeError(msg)

def sha(b):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        b: Second operand or bounding-box input, as used below.

    Returns:
        result of hashlib.sha256(b).hexdigest. See the branches below for exact values."""
    return hashlib.sha256(b).hexdigest()

def fs(p):
    """Implement the fs operation in this experiment.

    Args:
        p: Local path or input record, as used below.

    Returns:
        result of sha. See the branches below for exact values."""
    return sha(Path(p).read_bytes())

def read(p):
    """Load the recorded JSON artifact from its specified path.

    Args:
        p: Local path or input record, as used below.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(Path(p).read_text(encoding='utf8'))

def write(p, obj):
    """Persist the supplied artifact according to this experiment’s output format.

    Args:
        p: Local path or input record, as used below. Accesses: .write_text, .parent.
        obj: Input to the operation; see its use in the implementation."""
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')

def csvwrite(p, rows):
    """Write the rows to the specified CSV artifact.

    Args:
        p: Local path or input record, as used below. Accesses: .parent, .open.
        rows: Input to the operation; see its use in the implementation. Accesses: [0]."""
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def clip_path(explicit):
    """Implement the clip path operation in this experiment.

    Args:
        explicit: Input to the operation; see its use in the implementation.

    Returns:
        `p`, computed result. See the branches below for exact values."""

    def valid(p):
        """Implement the valid operation in this experiment.

        Args:
            p: Local path or input record, as used below.

        Returns:
            computed result, False. See the branches below for exact values."""
        try:
            return read(p / 'config.json').get('model_type') == 'clip' and ((p / 'model.safetensors').exists() or (p / 'pytorch_model.bin').exists() or (p / 'model.safetensors.index.json').exists() or (p / 'pytorch_model.bin.index.json').exists())
        except (OSError, ValueError):
            return False
    if explicit:
        p = Path(explicit).expanduser().resolve()
        need(valid(p), 'CLIP_MODEL_REQUIRED: local Hugging Face CLIP checkpoint directory, not an OpenAI .pt file')
        return p
    root = Path('/workspace/models')
    candidates = [root / 'clip-vit-base-patch32', root / 'openai' / 'clip-vit-base-patch32', root / 'CLIP' / 'clip-vit-base-patch32']
    for env in ('HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE'):
        if os.environ.get(env):
            candidates.extend((Path(os.environ[env]) / 'models--openai--clip-vit-base-patch32' / 'snapshots').glob('*'))
    caches = [Path('/workspace/fashion_multimodal_analysis/hf_cache/hub'), Path(os.environ.get('HF_HOME', str(Path.home() / '.cache/huggingface'))) / 'hub', Path('/workspace/.cache/huggingface/hub')]
    for cache in caches:
        candidates.extend((cache / 'models--openai--clip-vit-base-patch32' / 'snapshots').glob('*'))
    if root.exists():
        for config in root.glob('*clip*/config.json'):
            candidates.append(config.parent)
        for config in root.glob('*/*clip*/config.json'):
            candidates.append(config.parent)
    found = sorted({p.resolve() for p in candidates if valid(p)}, key=str)
    need(len(found) == 1, 'CLIP_MODEL_REQUIRED: found ' + str([str(x) for x in found]) + '; pass --clip-model /actual/local/HF_CLIP_directory. No automatic download.')
    return found[0]

def infer(explicit):
    """Run the configured inference operation and collect its output.

    Args:
        explicit: Input to the operation; see its use in the implementation."""
    p, old = verify()
    pre = read(O / 'PREFLIGHT.json')
    model_path = clip_path(explicit or pre['model_path'])
    need(fs(model_path / 'config.json') == read(R / 'pilot_env.json')['model_config_sha256'], 'PILOT_MODEL_CONFIG_DRIFT')
    need(pre['plan_sha256'] == fs(R / 'plan.json') and str(model_path) == pre['model_path'] and (fs(model_path / 'config.json') == pre['model_config_sha256']), 'STALE_PREFLIGHT')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch, transformers
    from transformers import CLIPModel, CLIPProcessor
    need(torch.cuda.is_available(), 'CUDA_REQUIRED')
    torch.manual_seed(20261124)
    device = 'cuda'
    dtype = torch.float16
    proc = CLIPProcessor.from_pretrained(str(model_path), local_files_only=True)
    m = CLIPModel.from_pretrained(str(model_path), local_files_only=True).eval().to(device=device, dtype=dtype)
    need(hasattr(m, 'text_model') and hasattr(m, 'vision_model'), 'UNSUPPORTED_CLIP_ARCH')

    def sync():
        """Implement the sync operation in this experiment."""
        torch.cuda.synchronize()

    def norm(t):
        """Implement the norm operation in this experiment.

        Args:
            t: Input to the operation; see its use in the implementation. Accesses: .float.

        Returns:
            result of torch.nn.functional.normalize. See the branches below for exact values."""
        return torch.nn.functional.normalize(t.float(), dim=-1)
    with torch.inference_mode():
        text_features = {}
        for f, labels in LABELS.items():
            prompts = [tpl.format(v) for v in labels.values() for tpl in TEMPLATES[f]]
            enc = proc(text=prompts, return_tensors='pt', padding=True, truncation=True)
            enc = {k: v.to(device) for k, v in enc.items() if k in ('input_ids', 'attention_mask', 'position_ids')}
            z = m.text_model(**enc, return_dict=True).pooler_output
            z = norm(m.text_projection(z))
            text_features[f] = norm(z.reshape(len(labels), len(TEMPLATES[f]), -1).mean(1))

        def predict(im):
            """Obtain a prediction using the supplied inputs and configured model or rules.

            Args:
                im: Image input.

            Returns:
                6-element tuple. See the branches below for exact values."""
            sync()
            t0 = time.perf_counter()
            pix = proc(images=im, return_tensors='pt')['pixel_values'].to(device=device, dtype=dtype)
            sync()
            t1 = time.perf_counter()
            z = m.vision_model(pixel_values=pix, return_dict=True).pooler_output
            z = norm(m.visual_projection(z))
            sync()
            t2 = time.perf_counter()
            out = {}
            scores = {}
            for f, features in text_features.items():
                vals = (z @ features.T)[0].detach().cpu().tolist()
                need(all((math.isfinite(v) for v in vals)), 'NONFINITE_SCORE')
                rank = sorted(range(len(vals)), key=lambda i: (-vals[i], i))
                names = list(LABELS[f])
                out[f] = names[rank[0]]
                scores[f] = [{'label': names[i], 'cosine': vals[i]} for i in rank]
            sync()
            t3 = time.perf_counter()
            return (out, scores, (t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000, (t3 - t0) * 1000)
        for _ in range(3):
            predict(Image.new('RGB', (224, 224), (125, 125, 125)))
        env = {'model_path': str(model_path), 'model_config_sha256': fs(model_path / 'config.json'), 'plan_sha256': fs(R / 'plan.json'), 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'transformers': transformers.__version__, 'dtype': 'float16', 'batch_size': 1, 'text_features_precomputed': True, 'warmups': 3, 'labels': LABELS, 'templates': TEMPLATES, 'publish_allowed': False}
        write(O / 'ENV.json', env)
        records = []
        for x in p:
            sync()
            start = time.perf_counter()
            roi = crop(x, old[x['id']])
            crop_ms = (time.perf_counter() - start) * 1000
            out, scores, prep, vision, rank, model_ms = predict(roi)
            wall_ms = (time.perf_counter() - start) * 1000
            rec = {'id': x['id'], 'image_sha256': x['image_sha256'], 'roi_rgb_sha256': sha(roi.tobytes()), 'prediction': out, 'ranked_cosine_scores': scores, 'crop_ms': crop_ms, 'preprocess_ms': prep, 'vision_ms': vision, 'ranking_ms': rank, 'request_model_ms': model_ms, 'wall_ms': wall_ms, 'publish_allowed': False}
            records.append(rec)
            print('V47', x['id'], out, round(wall_ms, 3), flush=True)
        write(O / 'LIVE.json', {'env_sha256': fs(O / 'ENV.json'), 'records': records})
        print('V47_GPU_PASS', len(records))

def normalize(field, v):
    """Normalize the input to the representation required by the current task.

    Args:
        field: Input to the operation; see its use in the implementation.
        v: Input to the operation; see its use in the implementation. Accesses: .strip.

    Returns:
        None, computed result. See the branches below for exact values."""
    if not isinstance(v, str):
        return None
    v = v.strip()
    if field == 'pattern':
        v = {'白色文字': '文字', '横纵条纹': '条纹', '横条纹': '条纹', '竖条纹': '条纹', '破洞/磨损': '破洞'}.get(v, v)
    return v if v in LABELS[field] else None

def frozen():
    """Load or verify the frozen assets used as the comparison reference.

    Returns:
        2-element tuple. See the branches below for exact values."""
    lock = read(R / 'lock.json')
    need(all((fs(R / n) == v for n, v in lock.items())), 'REFERENCE_DRIFT')
    p = read(R / 'plan.json')
    refs = read(R / 'scoring_reference.json')
    need(len(p) == len(refs) == 139 and len({x['id'] for x in p}) == 139 and ({x['id'] for x in p} == {x['id'] for x in refs}), 'KEYS')
    env = read(R / 'pilot_env.json')
    need(env['labels'] == LABELS and env['templates'] == TEMPLATES, 'PILOT_PROMPT_DRIFT')
    return (p, refs)

def roi_raw(x):
    """Implement the roi raw operation in this experiment.

    Args:
        x: Input to the operation; see its use in the implementation. Accesses: ['bbox'], ['image_sha256'], ['id'], ['image_path'].

    Returns:
        2-element tuple. See the branches below for exact values."""
    data = Path(x['image_path']).read_bytes()
    need(sha(data) == x['image_sha256'], 'SOURCE_DRIFT:' + x['id'])
    with Image.open(io.BytesIO(data)) as a:
        im = a.convert('RGB')
    w, h = im.size
    x1, y1, x2, y2 = x['bbox']
    need(0 <= x1 < x2 <= w + 0.001 and 0 <= y1 < y2 <= h + 0.001, 'BAD_BBOX:' + x['id'])
    dx = 0.1 * (x2 - x1)
    dy = 0.1 * (y2 - y1)
    bb = (max(0, math.floor(x1 - dx)), max(0, math.floor(y1 - dy)), min(w, math.ceil(x2 + dx)), min(h, math.ceil(y2 + dy)))
    roi = im.crop(bb)
    return (roi, {'id': x['id'], 'roi_bbox': list(bb), 'roi_size': list(roi.size), 'roi_rgb_sha256': sha(roi.tobytes())})

def crop(x, prior):
    """Create a bounded image region; invalid coordinates are handled by the local checks.

    Args:
        x: Input to the operation; see its use in the implementation. Accesses: ['id'].
        prior: Input to the operation; see its use in the implementation.

    Returns:
        `roi`. See the branches below for exact values."""
    roi, meta = roi_raw(x)
    need(meta == prior, 'ROI_DRIFT:' + x['id'])
    return roi

def verify():
    """Validate the inputs or run evidence against the experiment’s declared constraints.

    Returns:
        2-element tuple. See the branches below for exact values."""
    p, _ = frozen()
    pre = read(O / 'PREFLIGHT.json')
    old = {x['id']: x for x in pre['rows']}
    need(pre['plan_sha256'] == fs(R / 'plan.json') and len(old) == 139 and (set(old) == {x['id'] for x in p}), 'PREFLIGHT_DRIFT')
    return (p, old)

def preflight(explicit):
    """Check prerequisites, frozen inputs and runtime conditions before execution.

    Args:
        explicit: Input to the operation; see its use in the implementation."""
    p, _ = frozen()
    model = clip_path(explicit)
    need(fs(model / 'config.json') == read(R / 'pilot_env.json')['model_config_sha256'], 'PILOT_MODEL_CONFIG_DRIFT')
    rows = [roi_raw(x)[1] for x in p]
    write(O / 'PREFLIGHT.json', {'plan_sha256': fs(R / 'plan.json'), 'model_path': str(model), 'model_config_sha256': fs(model / 'config.json'), 'rows': rows, 'no_gpu': True})
    print('V47_PREFLIGHT_PASS 139/139', model)

def evaluate(p, refs, rr):
    """Evaluate the specified candidate using the current experiment’s metric definitions.

    Args:
        p: Local path or input record, as used below.
        refs: Input to the operation; see its use in the implementation.
        rr: Evaluation or output records.

    Returns:
        2-element tuple. See the branches below for exact values."""
    by = {x['id']: x for x in rr}
    need(len(rr) == len(by) == len(p) and set(by) == {x['id'] for x in p}, 'RESULT_KEYS')
    ref = {x['id']: x for x in refs}
    out = []
    for x in p:
        v = by[x['id']]
        a = ref[x['id']]
        rec = {'id': x['id'], 'case_id': x['case_id'], 'instance_id': x['instance_id'], 'source_seen_in_pilot': x['source_seen_in_pilot'], 'target': a['target'], 'v5_category': x['v5_category'], 'wall_ms': v['wall_ms']}
        for f in FIELDS:
            gt = normalize(f, a['gt_' + f]) if a['target'] == 'determinate' else None
            pr = v['prediction'][f]
            ranks = v['ranked_cosine_scores'][f]
            need(pr in LABELS[f] and len(ranks) == len(LABELS[f]) and ({q['label'] for q in ranks} == set(LABELS[f])) and (ranks[0]['label'] == pr) and all((math.isfinite(q['cosine']) for q in ranks)) and all((ranks[i]['cosine'] >= ranks[i + 1]['cosine'] for i in range(len(ranks) - 1))), 'RANKS')
            margin = ranks[0]['cosine'] - ranks[1]['cosine']
            rec.update({f + '_reference': a['gt_' + f], f + '_gt': gt or 'NA', f + '_historical': a['pred_' + f], f + '_clip': pr, f + '_margin': margin, f + '_historical_correct': 'NA' if gt is None else int(normalize(f, a['pred_' + f]) == gt), f + '_clip_correct': 'NA' if gt is None else int(pr == gt)})
        rec['category_margin_review'] = rec['category_margin'] < 0.01
        rec['category_v5_agrees'] = v['prediction']['category'] == x['v5_category']
        rec['category_v5_correct'] = 'NA' if rec['category_gt'] == 'NA' else int(x['v5_category'] == rec['category_gt'])
        out.append(rec)

    def report(rows):
        """Implement the report operation in this experiment.

        Args:
            rows: Input to the operation; see its use in the implementation.

        Returns:
            `res`. See the branches below for exact values."""
        res = {}
        for f in FIELDS:
            known = [r for r in rows if r[f + '_gt'] != 'NA']
            res[f] = {'known': len(known), 'unknown': len(rows) - len(known)}
            for arm in ('historical', 'clip'):
                c = sum((r[f + '_' + arm + '_correct'] == 1 for r in known))
                res[f][arm] = {'correct': c, 'accuracy': c / len(known) if known else None, 'all_n_lower_bound': c / len(rows) if rows else None}
        known = [r for r in rows if r['category_gt'] != 'NA']
        gates = {}
        for name, keep in [('margin_ge_0_01', lambda r: not r['category_margin_review']), ('v5_agreement', lambda r: r['category_v5_agrees'])]:
            retained = [r for r in rows if keep(r)]
            evaluated = [r for r in known if keep(r)]
            c = sum((r['category_clip_correct'] == 1 for r in evaluated))
            gates[name] = {'retained_all': len(retained), 'total': len(rows), 'retained_known': len(evaluated), 'retained_correct': c, 'retained_wrong': len(evaluated) - c, 'unknown_retained': len(retained) - len(evaluated), 'correct_referred': sum((r['category_clip_correct'] == 1 and (not keep(r)) for r in known)), 'conditional_accuracy': c / len(evaluated) if evaluated else None, 'correct_over_known': c / len(known) if known else None}
        all3 = [r for r in rows if all((r[f + '_gt'] != 'NA' for f in FIELDS))]
        res['three_field_joint'] = {'known': len(all3), 'clip_correct': sum((all((r[f + '_clip_correct'] == 1 for f in FIELDS)) for r in all3)), 'historical_correct': sum((all((r[f + '_historical_correct'] == 1 for f in FIELDS)) for r in all3))}
        res['category_v5_correct'] = sum((r['category_v5_correct'] == 1 for r in known))
        res['category_gates'] = gates
        return res
    times = sorted((x['wall_ms'] for x in rr))
    return (out, {'status': 'DEV_REGRESSION_NOT_ACCEPTANCE', 'n': len(p), 'metrics': report(out), 'source_seen_in_pilot_n': sum((r['source_seen_in_pilot'] for r in out)), 'source_not_seen_in_pilot_metrics': report([r for r in out if not r['source_seen_in_pilot']]), 'timing': {'mean_wall_ms': statistics.mean(times), 'p50_wall_ms': statistics.median(times), 'p95_wall_ms': times[math.ceil(0.95 * len(times)) - 1], 'max_wall_ms': max(times), 'wall_le_100': sum((t <= 100 for t in times)), 'mean_request_model_ms': statistics.mean((x['request_model_ms'] for x in rr))}, 'scope': 'Frozen V43 user-confirmed AI-assisted dev references; excludes 32 pilot instance keys, some source images overlap. Single-label only. Category margin .01 heuristic, not calibrated probability. No new design, copy, detection, or production release.', 'production_allowed': False})

def score():
    """Apply the experiment’s scoring procedure to the recorded predictions or review evidence."""
    p, refs = frozen()
    _, old = verify()
    live = read(O / 'LIVE.json')
    env = read(O / 'ENV.json')
    need(live['env_sha256'] == fs(O / 'ENV.json') and env['plan_sha256'] == fs(R / 'plan.json') and (env['labels'] == LABELS) and (env['templates'] == TEMPLATES) and (env['model_config_sha256'] == read(R / 'pilot_env.json')['model_config_sha256']) and (env['publish_allowed'] is False), 'ENV_CONTRACT')
    rr = live['records']
    by = {x['id']: x for x in rr}
    need(len(rr) == len(by) == 139 and set(by) == {x['id'] for x in p}, 'RESULT_KEYS')
    for x in p:
        v = by[x['id']]
        need(v['image_sha256'] == x['image_sha256'] and v['roi_rgb_sha256'] == old[x['id']]['roi_rgb_sha256'] and (v['publish_allowed'] is False), 'IMAGE_DRIFT')
        need(all((math.isfinite(v[k]) and v[k] >= 0 for k in ('crop_ms', 'preprocess_ms', 'vision_ms', 'ranking_ms', 'request_model_ms', 'wall_ms'))), 'BAD_TIMING')
    rows, summary = evaluate(p, refs, rr)
    csvwrite(O / 'V47_COMPARISON.csv', rows)
    write(O / 'V47_SUMMARY.json', summary)
    print('V47_SCORE_PASS', json.dumps(summary, ensure_ascii=False))

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    score()
    dest = H / 'PRD32_1124_V47_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for folder in (R, O):
            for f in sorted(folder.iterdir()):
                if f.is_file():
                    z.write(f, f.relative_to(H))
    print('RESULT_ZIP', dest)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    p, refs = frozen()
    rr = []
    for x in p:
        scores = {f: [{'label': v, 'cosine': 0.2 - 0.02 * i} for i, v in enumerate(LABELS[f])] for f in FIELDS}
        rr.append({'id': x['id'], 'prediction': {f: scores[f][0]['label'] for f in FIELDS}, 'ranked_cosine_scores': scores, 'wall_ms': 10.0, 'request_model_ms': 7.0})
    rows, res = evaluate(p, refs, rr)
    assert len(rows) == 139 and res['timing']['wall_le_100'] == 139
    assert res['metrics']['category_gates']['margin_ge_0_01']['retained_all'] == 139
    assert normalize('primary_color', '黑白') is None
    print('V47_SELFTEST_PASS 139 frozen rows + synthetic scoring; NO_GPU')
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--phase', required=True, choices=['selftest', 'preflight', 'gpu', 'score', 'pack'])
    a.add_argument('--clip-model')
    a.add_argument('--allow-live-gpu', action='store_true')
    x = a.parse_args()
    need(x.phase != 'gpu' or x.allow_live_gpu, 'EXPLICIT_GPU_REQUIRED')
    {'selftest': selftest, 'preflight': lambda: preflight(x.clip_model), 'gpu': lambda: infer(x.clip_model), 'score': score, 'pack': pack}[x.phase]()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
