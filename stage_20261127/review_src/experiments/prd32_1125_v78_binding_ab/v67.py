# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Live ROI shadow regression, no production promotion or training."""
import argparse, collections, json, os, statistics, time, traceback, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import v65
import v61_shadow as v61
H = Path(__file__).resolve().parent
O = H / 'output_v67'
R = H / 'reference_v67'
need = v61.need
fs = v61.fs
read = v61.read
write = v61.write
HEAD_SHA = '0c552666c2c179c21e7faa063282abd07f3d8bd6c20e40dc84a5702b56b52374'
DEV_SHA = '6fa67d19de3b1c82cc1ea0b29dcbc49191f58c811e2df38387bb015796c8a710'

def guard(b):
    """Apply the experiment’s guard rules before returning the candidate prediction.

    Args:
        b: Second operand or bounding-box input, as used below. Accesses: ['v61'], ['shadow'], ['zero_full'], ['head_7'].

    Returns:
        computed result. See the branches below for exact values."""
    old = b['v61']
    new = b['shadow']
    return new if old == '纯色' and new != '纯色' and (b['zero_full'] == new) and (b['head_7'] == new) else old

def locked():
    """Implement the locked operation in this experiment.

    Returns:
        10-element tuple. See the branches below for exact values."""
    p, refs, old, prior, e, labs, head, texts = v61.frozen()
    path = H / 'output_v65' / 'V65_HEADS.npz'
    need(fs(path) == HEAD_SHA, 'V65_HEAD_DRIFT')
    path2 = R / 'V65_DEV60_PREDICTIONS.json'
    need(fs(path2) == DEV_SHA, 'V65_REPLAY_DRIFT')
    with np.load(path, allow_pickle=False) as f:
        need(list(f['labels']) == v65.LABELS and float(f['weight']) == 0.5, 'V65_VOCAB')
        new = f['balanced'].copy()
    need(new.shape == (513, 7) and np.isfinite(new).all(), 'HEAD_SHAPE')
    hist = {r['id']: r for r in read(path2)}
    need(len(hist) == 139 and set(hist) == {q['id'] for q in p}, 'DEV_IDS')
    return (p, refs, old, prior, e, labs, head, texts, new, hist)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    v61.selftest()
    p, refs, old, prior, e, labs, head, texts, new, hist = locked()
    known = [r for r in hist.values() if r['gt'] is not None]
    need(len(known) == 59, 'DENOMINATOR')
    need(sum((r['gt'] == r['balanced']['v61'] for r in known)) == 46 and sum((r['gt'] == guard(r['balanced']) for r in known)) == 49, 'REPLAY')
    assert guard({'v61': '纯色', 'shadow': '条纹', 'zero_full': '条纹', 'head_7': '条纹'}) == '条纹'
    assert guard({'v61': '纯色', 'shadow': '条纹', 'zero_full': '条纹', 'head_7': '格纹'}) == '纯色'
    assert guard({'v61': '格纹', 'shadow': '条纹', 'zero_full': '条纹', 'head_7': '条纹'}) == '格纹'
    print('V67_SELFTEST_PASS 139 records, V61 46/59, V66 B 49/59; no GPU')

def live(a):
    """Execute the experiment’s live inference path; do not interpret it as formal acceptance.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .allow_live_gpu, .confirm_data_authorization, .clip_model."""
    need(a.allow_live_gpu and a.confirm_data_authorization, 'CONFIRMATIONS_REQUIRED')
    p, refs, old, prior, e, labs, head, texts, new, hist = locked()
    model = v61.clip_path(a.clip_model or e['model_path'])
    for k, h in e['checkpoint_file_sha256'].items():
        need((model / k).is_file() and fs(model / k) == h, 'MODEL_DRIFT:' + k)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch, transformers
    from transformers import CLIPModel, CLIPProcessor
    need(torch.cuda.is_available() and torch.__version__ == e['torch'] and (transformers.__version__ == e['transformers']), 'ENV_DRIFT')
    free, total = torch.cuda.mem_get_info()
    need(free >= 3 * 1024 ** 3, 'GPU_FREE_LT_3GIB')
    proc = CLIPProcessor.from_pretrained(str(model), local_files_only=True)
    net = CLIPModel.from_pretrained(str(model), local_files_only=True).eval().to('cuda', dtype=torch.float16)
    net.requires_grad_(False)
    norm = lambda z: torch.nn.functional.normalize(z.float(), dim=-1)
    sync = torch.cuda.synchronize
    rows = []
    colors = []
    with torch.inference_mode():
        prompts = [tpl.format(v) for v in v61.LABELS['category'].values() for tpl in v61.TEMPLATES['category']]
        enc = proc(text=prompts, return_tensors='pt', padding=True, truncation=True)
        enc = {k: v.to('cuda') for k, v in enc.items() if k in ('input_ids', 'attention_mask', 'position_ids')}
        z = norm(net.text_projection(net.text_model(**enc, return_dict=True).pooler_output))
        cat = norm(z.reshape(len(v61.LABELS['category']), len(v61.TEMPLATES['category']), -1).mean(1)).cpu().numpy()

        def encode(im):
            """Encode the supplied input using this module’s representation or model.

            Args:
                im: Image input.

            Returns:
                computed result. See the branches below for exact values."""
            v = proc(images=im, return_tensors='pt')['pixel_values'].to('cuda', dtype=torch.float16)
            return norm(net.visual_projection(net.vision_model(pixel_values=v, return_dict=True).pooler_output)).cpu().numpy()[0]
        for _ in range(3):
            encode(Image.new('RGB', (224, 224), (125, 125, 125)))
        sync()
        for q in p:
            i = q['id']
            roi = v61.crop(q, old[i])
            need(v61.sha(roi.tobytes()) == old[i]['roi_rgb_sha256'], 'ROI_DRIFT:' + i)
            sync()
            t = time.perf_counter()
            f = encode(roi)
            sc = {'category': f @ cat.T, 'primary_color': f @ texts['primary_color'].T, 'pattern': f @ texts['pattern'].T}
            base, oldpred, _ = v61.predict(sc, f, labs, head)
            t2 = time.perf_counter()
            b = v65.preds(f, new, texts['pattern'], labs, head)
            newpred = dict(oldpred)
            oldpred['pattern'] = b['v61']
            newpred['pattern'] = guard(b)
            t3 = time.perf_counter()
            need(all((np.isfinite(x).all() for x in sc.values())), 'NONFINITE')
            need(newpred['category'] == oldpred['category'] and newpred['primary_color'] == oldpred['primary_color'], 'UNRELATED_FIELD_CHANGED')
            rows.append({'id': i, 'source_sha256': q['image_sha256'], 'roi_rgb_sha256': old[i]['roi_rgb_sha256'], 'zero': base, 'candidate': newpred, 'v61': oldpred, 'balanced': b, 'v65_exact_match': b == hist[i]['balanced'], 'guard_replay_match': guard(b) == guard(hist[i]['balanced']), 'roi_to_scores_ms': (t3 - t) * 1000, 'extra_guard_ms': (t3 - t2) * 1000, 'publish_allowed': False})
            ref = refs[i]
            gt = v61.normalize('primary_color', ref['gt_primary_color']) if ref['target'] == 'determinate' else None
            if gt is not None:
                order = np.argsort(-sc['primary_color'], kind='stable')
                names = list(v61.LABELS['primary_color'])
                colors.append({'id': i, 'gt': gt, 'prediction': newpred['primary_color'], 'top3': [names[j] for j in order[:3]], 'top1_top2_cosine_gap': float(sc['primary_color'][order[0]] - sc['primary_color'][order[1]])})
            print('V67', i, b['v61'], '->', newpred['pattern'], flush=True)
    report = v61.score(p, refs, prior, rows)
    need(len(colors) == 90, 'COLOR_DENOMINATOR')
    oldrows = [dict(r, candidate=r['v61']) for r in rows]
    oldscore = v61.score(p, refs, prior, oldrows)
    pat = report['metrics']['pattern']['methods']['candidate']['correct']
    oldpat = oldscore['metrics']['pattern']['methods']['candidate']['correct']
    exact = sum((r['v65_exact_match'] for r in rows))
    guard_match = sum((r['guard_replay_match'] for r in rows))
    pairs = collections.Counter(((r['gt'], r['prediction']) for r in colors if r['gt'] != r['prediction']))
    report.update({'status': 'LIVE_SHADOW_NOT_ACCEPTANCE', 'baseline_metrics': oldscore['metrics'], 'replay': {'exact_v65': exact, 'guard_agreement': guard_match, 'n': 139, 'expected_v61': 46, 'actual_v61': oldpat, 'expected_v66_b': 49, 'actual_v66_b': pat, 'pass': exact == 139 and guard_match == 139 and (oldpat == 46) and (pat == 49)}, 'color_diagnostic': {'n': 90, 'top1_correct': sum((r['gt'] == r['prediction'] for r in colors)), 'top3_correct': sum((r['gt'] in r['top3'] for r in colors)), 'confusions': [{'gt': g, 'pred': q, 'n': n} for (g, q), n in pairs.most_common()]}, 'extra_guard_ms': {'mean': statistics.mean((r['extra_guard_ms'] for r in rows)), 'max': max((r['extra_guard_ms'] for r in rows))}, 'holdout_image_reads': 0, 'v65_head_sha256': HEAD_SHA, 'gpu': torch.cuda.get_device_name(0), 'limitations': ['Historical DEV60 only; no independent acceptance.', 'ROI timing excludes localization, segmentation, image decode, network and queue. Extra guard timing includes recomputation of old pattern scores.', 'Color top3 is oracle diagnostic, not accuracy improvement.', 'No training or promotion.']})
    write(O / 'V67_LIVE.json', rows)
    write(O / 'V67_COLOR_DIAGNOSTIC.json', colors)
    write(O / 'V67_SUMMARY.json', report)
    print(json.dumps({k: report[k] for k in ['replay', 'color_diagnostic', 'timing', 'extra_guard_ms']}, ensure_ascii=False, indent=2))

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / 'PRD32_1125_V67_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.glob('*.json')):
            z.write(f, f.name)
        z.write(H / 'v67.py', 'v67.py')
    with zipfile.ZipFile(dest) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    print(dest)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['selftest', 'live', 'pack'], required=True)
    ap.add_argument('--allow-live-gpu', action='store_true')
    ap.add_argument('--confirm-data-authorization', action='store_true')
    ap.add_argument('--clip-model')
    a = ap.parse_args()
    try:
        if a.phase == 'selftest':
            selftest()
        elif a.phase == 'live':
            O.mkdir(exist_ok=True)
            need(not (O / 'V67_SUMMARY.json').exists(), 'PRESERVE_PRIOR_RESULT')
            selftest()
            live(a)
            pack()
        else:
            pack()
    except Exception as e:
        O.mkdir(exist_ok=True)
        write(O / 'V67_BLOCKER.json', {'phase': a.phase, 'error': str(e), 'traceback': traceback.format_exc()})
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
