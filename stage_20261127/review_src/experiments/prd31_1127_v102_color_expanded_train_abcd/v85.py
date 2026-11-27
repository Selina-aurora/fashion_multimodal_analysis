# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""DEV60 color-only multi-view diagnostic; fixed CLIP and heads, no training."""
import argparse, json, os, time, traceback, zipfile, shutil, statistics
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance
import v74, v61_shadow as v61, v70_color as color
H = Path(__file__).resolve().parent
O = H / 'output_v85'
NAME = 'PRD31_1126_V85_COLOR_VIEW_FUSION_ABC_RESULTS.zip'
need = v61.need
read = v61.read
write = v61.write
fs = v61.fs

def lock():
    """Implement the lock operation in this experiment."""
    need(all((fs(H / k) == v for k, v in read(H / 'V85_LOCK.json').items())), 'V85_LOCK_DRIFT')

def views(im):
    """Implement the views operation in this experiment.

    Args:
        im: Image input. Accesses: .size, .crop, .convert.

    Returns:
        3-element tuple. See the branches below for exact values."""
    median = float(np.median(np.asarray(im.convert('L'))))
    gain = float(np.clip(128 / max(median, 1), 0.85, 1.15))
    bright = ImageEnhance.Brightness(im).enhance(gain)
    w, h = im.size
    dx = int(0.1 * w)
    dy = int(0.1 * h)
    center = im.crop((dx, dy, w - dx, h - dy))
    return (bright, center, gain)

def fuse(a, b):
    """Implement the fuse operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below.
        b: Second operand or bounding-box input, as used below.

    Returns:
        computed result. See the branches below for exact values."""
    f = (a + b) * 0.5
    n = float(np.linalg.norm(f))
    need(n > 1e-08 and np.isfinite(n), 'INVALID_FUSION')
    return f / n

def summarize(rows):
    """Aggregate per-record evidence using this experiment’s grouping rules.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    known = [r for r in rows if r['gt'] is not None]
    need(len(rows) == 139 and len(known) == 90, 'COUNT')
    out = {}
    for k in ('A', 'B', 'C'):
        correct = sum((r[k] == r['gt'] for r in known))
        fixed = sum((r['A'] != r['gt'] and r[k] == r['gt'] for r in known))
        lost = sum((r['A'] == r['gt'] and r[k] != r['gt'] for r in known))
        out[k] = {'correct': correct, 'known': len(known), 'accuracy': correct / len(known), 'fixed': fixed, 'regressed': lost, 'changed_all': sum((r[k] != r['A'] for r in rows)), 'per_class': {g: {'n': sum((r['gt'] == g for r in known)), 'correct': sum((r['gt'] == g == r[k] for r in known))} for g in sorted({r['gt'] for r in known})}, 'mean_color_path_ms': statistics.mean((r[k + '_ms'] for r in rows)), 'exploratory_gate': k != 'A' and fixed > 0 and (lost == 0)}
    return out

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    lock()
    v74.selftest()
    p, refs, old, prior, e, labs, head, texts, b, c, co, pa, expect = v74.load()
    im = Image.new('RGB', (100, 80), (40, 40, 40))
    br, ce, g = views(im)
    need(ce.size == (80, 64) and g == 1.15 and (br.getpixel((0, 0))[0] > 40), 'VIEW_TEST')
    need(views(Image.new('RGB', (1, 1)))[1].size == (1, 1), 'SMALL_ROI')
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    need(np.allclose(fuse(a, b), [2 ** (-0.5), 2 ** (-0.5)]), 'FUSION_TEST')
    rows = []
    for q in p:
        i = q['id']
        r = refs[i]
        gt = v61.normalize('primary_color', r['gt_primary_color']) if r['target'] == 'determinate' else None
        rows.append(dict(id=i, gt=gt, **{k: expect[i]['primary_color'] for k in 'ABC'}, **{k + '_ms': 0.0 for k in 'ABC'}))
    need(summarize(rows)['A']['correct'] == 66, 'BASELINE_SCORE')
    print('V85_SELFTEST_PASS 139 ROI / 90 known / 66 historical correct; CPU only', flush=True)

def preflight(a):
    """Check prerequisites, frozen inputs and runtime conditions before execution.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .clip_model.

    Returns:
        `model`. See the branches below for exact values."""
    p, refs, old, prior, e, *_ = v74.load()
    model = v61.clip_path(a.clip_model or e['model_path'])
    need(all(((model / k).is_file() and fs(model / k) == h for k, h in e['checkpoint_file_sha256'].items())), 'MODEL_DRIFT')
    for q in p:
        roi = v61.crop(q, old[q['id']])
        need(roi.width > 0 and roi.height > 0, 'ROI_EMPTY')
    print('V85_PREFLIGHT_PASS 139/139 source and ROI hashes; model hash verified', flush=True)
    return model

def live(a, model):
    """Execute the experiment’s live inference path; do not interpret it as formal acceptance.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .allow_live_gpu, .confirm_data_authorization.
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
    heads = {n: co[n] for n in ('ordinary', 'balanced')}
    labels = list(co['labels'])
    counts = dict(zip(labels, co['counts']))

    def encode(im):
        """Encode the supplied input using this module’s representation or model.

        Args:
            im: Image input.

        Returns:
            `f`. See the branches below for exact values."""
        with torch.inference_mode():
            v = proc(images=im, return_tensors='pt')['pixel_values'].to('cuda', dtype=torch.float16)
            f = torch.nn.functional.normalize(net.visual_projection(net.vision_model(pixel_values=v, return_dict=True).pooler_output).float(), dim=-1).cpu().numpy()[0]
        need(f.shape == (512,) and np.isfinite(f).all(), 'FEATURE_INVALID')
        return f

    def pred(f):
        """Implement the pred operation in this experiment.

        Args:
            f: Feature or field input, as used below.

        Returns:
            result of str. See the branches below for exact values."""
        return str(color.predict(f, texts['primary_color'], heads, labels, counts)['guard'])
    for _ in range(3):
        encode(Image.new('RGB', (224, 224), (125, 125, 125)))
    rows = []
    for j, q in enumerate(p):
        i = q['id']
        roi = v61.crop(q, old[i])
        r = refs[i]
        gt = v61.normalize('primary_color', r['gt_primary_color']) if r['target'] == 'determinate' else None
        torch.cuda.synchronize()
        t = time.perf_counter()
        f = encode(roi)
        pa0 = pred(f)
        ams = (time.perf_counter() - t) * 1000
        need(pa0 == expect[i]['primary_color'], 'HISTORICAL_COLOR_DRIFT:' + i)
        t = time.perf_counter()
        br, ce, g = views(roi)
        prep = (time.perf_counter() - t) * 1000
        res = {}
        for k, im in [('B', br), ('C', ce)] if j % 2 == 0 else [('C', ce), ('B', br)]:
            torch.cuda.synchronize()
            t = time.perf_counter()
            f2 = encode(im)
            pr = pred(fuse(f, f2))
            res[k] = (pr, ams + prep + (time.perf_counter() - t) * 1000)
        rows.append({'id': i, 'source_sha256': q['image_sha256'], 'roi_rgb_sha256': old[i]['roi_rgb_sha256'], 'gt': gt, 'A': pa0, 'B': res['B'][0], 'C': res['C'][0], 'A_ms': ams, 'B_ms': res['B'][1], 'C_ms': res['C'][1], 'brightness_gain': g, 'center_size': list(ce.size)})
        write(O / 'V85_ROWS.json', rows)
        print('V85', j + 1, '/139', i, pa0, res['B'][0], res['C'][0], flush=True)
    s = summarize(rows)
    need(s['A']['correct'] == 66, 'BASELINE_SCORE')
    report = {'status': 'DEV_COLOR_VIEW_DIAGNOSTIC_NOT_ACCEPTANCE', 'arms': s, 'model_path': str(model), 'model_hashes': e['checkpoint_file_sha256'], 'torch': torch.__version__, 'transformers': transformers.__version__, 'encoder_calls': 417, 'warmup_calls': 3, 'holdout_image_reads': 0, 'publish_allowed': False, 'limitations': ['Historical predicted ROI; 90 determinate references of 139; user-confirmed AI-assisted labels. Not independent.', 'A uses original ROI; B averages normalized original and brightness-view features; C averages original and center-view features. No training.', 'Color-only timings include preprocessing/encoding/head and estimated reuse of original feature, exclude ROI crop, detection, HTTP and other tasks. Both view prep costs counted conservatively.', 'Brightness scaling and inner crop may remove evidence; not guaranteed to improve.']}
    write(O / 'V85_SUMMARY.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H / NAME
    latest = Path('/workspace/00_PRD_LATEST/by_name') / NAME
    need(not dest.exists() and (not latest.exists()), 'PRESERVE_PRIOR_ZIP')
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.glob('*.json')):
            z.write(f, f.name)
        for f in ('v85.py', 'V85_LOCK.json', 'README_V85_CN.md'):
            z.write(H / f, f)
    with zipfile.ZipFile(dest) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    latest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dest, latest)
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
        model = preflight(a)
        if a.phase == 'live':
            need(a.allow_live_gpu, 'ALLOW_GPU_REQUIRED')
            need(not O.exists() and (not (H / NAME).exists()) and (not (Path('/workspace/00_PRD_LATEST/by_name') / NAME).exists()), 'PRESERVE_PRIOR_OUTPUT')
            O.mkdir()
            try:
                live(a, model)
            except Exception as ex:
                write(O / 'V85_BLOCKER.json', {'error': str(ex), 'traceback': traceback.format_exc()})
                pack()
                raise
            pack()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L15: B: conservative luminance scaling; original view always retains half weight.
# Original L18: C: inner 80% of anchored ROI, intended to suppress peripheral background.
# Original L70: Alternate order of additional encodes to reduce systematic timing bias.
