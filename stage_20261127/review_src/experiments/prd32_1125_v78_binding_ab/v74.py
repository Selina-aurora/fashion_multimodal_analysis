# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V74: shared live CLIP encoder; frozen V72 geometry evidence, no promotion."""
import argparse, json, os, time, traceback, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import v61_shadow as v61
import v65, v67, v70_color as color, v73_category as cat
H = Path(__file__).resolve().parent
R = H / 'frozen_heads'
O = H / 'output_v74'
need = v61.need
read = v61.read
write = v61.write
fs = v61.fs

def load():
    """Implement the load operation in this experiment.

    Returns:
        13-element tuple. See the branches below for exact values."""
    need(all((fs(H / k) == v for k, v in read(H / 'V74_LOCK.json').items())), 'V74_LOCK_DRIFT')
    p, refs, old, prior, e, labs, head, texts = v61.frozen()
    _, _, _, _, binding = cat.refs()

    def arr(n):
        """Implement the arr operation in this experiment.

        Args:
            n: Input to the operation; see its use in the implementation.

        Returns:
            computed result. See the branches below for exact values."""
        with np.load(R / n, allow_pickle=False) as f:
            return {k: f[k].copy() for k in f.files}
    c = arr('V73_HEADS.npz')
    co = arr('V70_COLOR_HEADS.npz')
    pa = arr('V65_HEADS.npz')
    need(list(c['labels']) == cat.CATS and list(co['labels']) == color.LABELS and (list(pa['labels']) == v65.LABELS), 'VOCAB_DRIFT')
    for d, k in [(c, 8), (co, 15), (pa, 7)]:
        need(all((d[n].shape == (513, k) and np.isfinite(d[n]).all() for n in ('ordinary', 'balanced'))), 'HEAD_SHAPE')
    need(c['text'].shape == (8, 512) and np.isfinite(c['text']).all() and (c['counts'] > 0).all() and (co['counts'] > 0).all(), 'ARRAY_INVALID')
    need(float(pa['weight']) == 0.5 and int(co['min_support']) == color.MIN_SUPPORT, 'RULE_DRIFT')
    hist = [{x['id']: x for x in read(R / n)} for n in ('V73_DEV.json', 'V70_DEV60.json', 'V67_LIVE.json')]
    ids = {x['id'] for x in p}
    need(all((set(h) == ids and len(h) == 139 for h in hist)), 'HIST_IDS')
    expect = {i: {'category': hist[0][i]['pred']['conservative'], 'primary_color': hist[1][i]['pred']['guard'], 'pattern': hist[2][i]['candidate']['pattern']} for i in ids}
    for i in ids:
        need(hist[0][i]['gt'] == binding[i]['gt']['category'] and hist[0][i]['joint_color'] == expect[i]['primary_color'] and (hist[0][i]['joint_pattern'] == expect[i]['pattern']), 'JOINT_REFERENCE_DRIFT:' + i)
        need(hist[2][i]['roi_rgb_sha256'] == old[i]['roi_rgb_sha256'], 'ROI_REFERENCE_DRIFT')
    return (p, refs, old, prior, e, labs, head, texts, binding, c, co, pa, expect)

def infer(f, labs, head, texts, b, c, co, pa):
    """Run the configured inference operation and collect its output.

    Args:
        f: Feature or field input, as used below.
        labs: Input to the operation; see its use in the implementation.
        head: Input to the operation; see its use in the implementation.
        texts: Input to the operation; see its use in the implementation. Accesses: ['primary_color'], ['pattern'].
        b: Second operand or bounding-box input, as used below. Accesses: ['pred'].
        c: Input to the operation; see its use in the implementation. Accesses: ['text'], ['counts'].
        co: Input to the operation; see its use in the implementation. Accesses: ['labels'], ['counts'].
        pa: Input to the operation; see its use in the implementation. Accesses: ['balanced'].

    Returns:
        2-element tuple. See the branches below for exact values."""
    cs = cat.predict(f, c['text'], {n: c[n] for n in ('ordinary', 'balanced')}, b['pred']['clip'], b['pred']['guard'], c['counts'])
    col = color.predict(f, texts['primary_color'], {n: co[n] for n in ('ordinary', 'balanced')}, list(co['labels']), dict(zip(co['labels'], co['counts'])))
    pat = v65.preds(f, pa['balanced'], texts['pattern'], labs, head)
    zero = {'category': cs['zero'], 'primary_color': col['zero'], 'pattern': pat['zero_full']}
    pred = {'category': cs['conservative'], 'primary_color': col['guard'], 'pattern': v67.guard(pat)}
    return (zero, pred)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    p, refs, old, prior, e, labs, head, texts, b, c, co, pa, expect = load()
    v61.selftest()
    rows = [{'id': q['id'], 'zero': prior[q['id']]['prediction'], 'candidate': expect[q['id']], 'roi_to_scores_ms': 0.0} for q in p]
    m = v61.score(p, refs, prior, rows)['metrics']
    need([m[k]['methods']['candidate']['correct'] for k in v61.FIELDS] == [85, 66, 49] and m['joint_three']['correct']['candidate'] == 23, 'EXPECTED_METRICS')
    f = np.ones(512, dtype=np.float32) / np.sqrt(512)
    for q in p[:3]:
        zero, pred = infer(f, labs, head, texts, b[q['id']], c, co, pa)
        need(all((pred[k] in v61.LABELS[k] for k in v61.FIELDS)), 'SYNTHETIC_VOCAB')
    print('V74_SELFTEST_PASS 139 frozen rows; 85/117, 66/90, 49/59, joint 23/45; CPU only', flush=True)

def live(a):
    """Execute the experiment’s live inference path; do not interpret it as formal acceptance.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .allow_live_gpu, .confirm_data_authorization, .clip_model."""
    need(a.allow_live_gpu and a.confirm_data_authorization, 'CONFIRMATIONS_REQUIRED')
    p, refs, old, prior, e, labs, head, texts, b, c, co, pa, expect = load()
    model = v61.clip_path(a.clip_model or e['model_path'])
    need(all(((model / k).is_file() and fs(model / k) == h for k, h in e['checkpoint_file_sha256'].items())), 'MODEL_DRIFT')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch, transformers
    from transformers import CLIPModel, CLIPProcessor
    need(torch.cuda.is_available() and torch.__version__ == e['torch'] and (transformers.__version__ == e['transformers']), 'ENV_DRIFT')
    need(torch.cuda.mem_get_info()[0] >= 3 * 1024 ** 3, 'GPU_FREE_LT_3GIB')
    proc = CLIPProcessor.from_pretrained(str(model), local_files_only=True)
    net = CLIPModel.from_pretrained(str(model), local_files_only=True).eval().to('cuda', dtype=torch.float16)
    net.requires_grad_(False)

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
    for _ in range(3):
        encode(Image.new('RGB', (224, 224), (125, 125, 125)))
    rows = []
    for q in p:
        i = q['id']
        roi = v61.crop(q, old[i])
        need(v61.sha(roi.tobytes()) == old[i]['roi_rgb_sha256'], 'ROI_DRIFT:' + i)
        torch.cuda.synchronize()
        t = time.perf_counter()
        f = encode(roi)
        t2 = time.perf_counter()
        zero, pred = infer(f, labs, head, texts, b[i], c, co, pa)
        t3 = time.perf_counter()
        rows.append({'id': i, 'source_sha256': q['image_sha256'], 'roi_rgb_sha256': old[i]['roi_rgb_sha256'], 'zero': zero, 'candidate': pred, 'expected': expect[i], 'replay_match': pred == expect[i], 'encoder_ms': (t2 - t) * 1000, 'heads_ms': (t3 - t2) * 1000, 'roi_to_scores_ms': (t3 - t) * 1000})
    report = v61.score(p, refs, prior, rows)
    report.update(status='SHARED_ENCODER_SHADOW_NOT_ACCEPTANCE', replay_match=sum((q['replay_match'] for q in rows)), per_field_match={k: sum((q['candidate'][k] == q['expected'][k] for q in rows)) for k in v61.FIELDS}, zero_match=sum((q['zero'] == prior[q['id']]['prediction'] for q in rows)), mean_encoder_ms=float(np.mean([q['encoder_ms'] for q in rows])), mean_heads_ms=float(np.mean([q['heads_ms'] for q in rows])), holdout_image_reads=0, publish_allowed=False, limitations=['Frozen historical predicted ROIs and V72 segmentation evidence; segmentation not rerun.', 'Timing excludes source decode/crop, segmentation, language query, HTTP and queue.', 'DEV60 only, not independent; no training or promotion.'])
    write(O / 'V74_LIVE.json', rows)
    write(O / 'V74_SUMMARY.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / 'PRD32_1125_V74_SHARED_ENCODER_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in O.glob('*.json'):
            z.write(f, f.name)
        z.write(H / 'v74.py', 'v74.py')
        z.write(H / 'V74_LOCK.json', 'V74_LOCK.json')
    with zipfile.ZipFile(dest) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    print(dest, flush=True)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', required=True, choices=['selftest', 'live', 'pack'])
    ap.add_argument('--allow-live-gpu', action='store_true')
    ap.add_argument('--confirm-data-authorization', action='store_true')
    ap.add_argument('--clip-model')
    a = ap.parse_args()
    if a.phase == 'selftest':
        selftest()
    elif a.phase == 'pack':
        pack()
    else:
        O.mkdir(exist_ok=True)
        need(not (O / 'V74_SUMMARY.json').exists(), 'PRESERVE_PRIOR_RESULT')
        try:
            selftest()
            live(a)
            pack()
        except Exception as e:
            write(O / 'V74_BLOCKER.json', {'error': str(e), 'traceback': traceback.format_exc()})
            pack()
            raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
