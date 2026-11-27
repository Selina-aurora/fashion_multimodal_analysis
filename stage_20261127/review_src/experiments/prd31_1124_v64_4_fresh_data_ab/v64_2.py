# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Frozen V64.1 balanced weights; resolution-only A/B, development diagnostic."""
import argparse, json, math, statistics, sys, traceback, zipfile
from pathlib import Path
import v64 as base
import v64_1 as prev
H = Path(__file__).resolve().parent
R = H / 'reference'
O = H / 'output'
O.mkdir(exist_ok=True)
need, sha, read, write = (base.need, base.sha, base.read, base.write)
SCALES = {'640x1024': (640, 1024), '736x1200': (736, 1200), '800x1280': (800, 1280)}
SETS = ('new_dev', 'legacy_dev')

def summarize(rows):
    """Aggregate per-record evidence using this experiment’s grouping rules.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""
    n = len(rows)
    good = [r['mask_iou'] for r in rows if r['correct']]
    return {'n': n, 'tp': len(good), 'recall': len(good) / n, 'bbox_recall': sum((r['localized'] for r in rows)) / n, 'matched_mask_iou': statistics.mean(good) if good else None, 'all_gt_iou': sum(good) / n}

def keyed(rows):
    """Implement the keyed operation in this experiment.

    Args:
        rows: Input to the operation; see its use in the implementation.

    Returns:
        `d`. See the branches below for exact values."""
    d = {(x['image_sha256'], x['instance']): x for x in rows}
    need(len(d) == len(rows), 'DUPLICATE_INSTANCE')
    return d

def validate_records(ev, data):
    """Implement the validate records operation in this experiment.

    Args:
        ev: Input to the operation; see its use in the implementation. Accesses: ['records'], ['overall'], ['timing'].
        data: Input to the operation; see its use in the implementation.

    Returns:
        `d`. See the branches below for exact values."""
    d = keyed(ev['records'])
    expected = {(r['image_sha256'], t['id']): t['cat'] for r in data for t in r['targets']}
    need(d.keys() == expected.keys(), 'EVAL_ID_DRIFT')
    for k, x in d.items():
        need(x['category'] == expected[k] and 0 <= x['mask_iou'] <= 1 and (not x['correct'] or x['localized']) and (x['correct'] or x['mask_iou'] == 0), 'INVALID_RECORD')
    for k, v in summarize(list(d.values())).items():
        a = ev['overall'][k]
        need(v is None and a is None or (v is not None and a is not None and (abs(v - a) < 1e-09)), 'SUMMARY_DRIFT:' + k)
    need(len(ev['timing']) == len(data) and all((math.isfinite(x) and x > 0 for x in ev['timing'])), 'BAD_TIMING')
    return d

def verify():
    """Validate the inputs or run evidence against the experiment’s declared constraints.

    Returns:
        3-element tuple. See the branches below for exact values."""
    for n, h in read(R / 'v642_lock.json').items():
        need(sha(R / n) == h, 'REFERENCE_DRIFT:' + n)
    p, s, f = prev.verify()
    v = read(R / 'V64_1_SUMMARY.json')
    q = read(R / 'V64_1_SCHEDULE.json')
    need(v['status'] == 'COMPLETE_DIAGNOSTIC_NOT_ACCEPTED' and v['publish_allowed'] is False, 'PARENT_STATUS')
    need(v['plan_sha256'] == sha(R / 'V64_PLAN.json') and v['schedule_sha256'] == sha(R / 'V64_1_SCHEDULE.json') and (v['initial_checkpoint_sha256'] == s['candidate_checkpoint_sha256']), 'PARENT_CHAIN')
    need(v['geometry'] == [640, 1024], 'GEOMETRY_DRIFT')
    need(q['orders'] == {'balanced': prev.schedule(p['train'], 180, prev.SEED), 'mask_only': prev.schedule(p['train'], 120, prev.SEED + 1)}, 'SCHEDULE_DRIFT')
    for k in SETS:
        for a in ['balanced', 'mask_only']:
            validate_records(v['arms'][a]['evaluation'][k], p[k])
    return (p, f, v)

def compare(a, b):
    """Compare the designated arms under this experiment’s fixed comparison rules.

    Args:
        a: Parsed configuration or first operand, as used below.
        b: Second operand or bounding-box input, as used below.

    Returns:
        mapping. See the branches below for exact values."""
    x, y = (keyed(a), keyed(b))
    need(x.keys() == y.keys(), 'PAIR_DRIFT')
    both = [k for k in x if x[k]['correct'] and y[k]['correct']]
    return {'fixed': sum((not x[k]['correct'] and y[k]['correct'] for k in x)), 'regressed': sum((x[k]['correct'] and (not y[k]['correct']) for k in x)), 'both_correct': len(both), 'paired_mask_iou_delta': statistics.mean((y[k]['mask_iou'] - x[k]['mask_iou'] for k in both)) if both else None}

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    base.selftest()
    p, f, v = verify()
    need(len(p['new_dev']) == 200 and len(p['legacy_dev']) == 32, 'SET_SIZE')
    a = v['arms']['balanced']['evaluation']['new_dev']['records']
    need(compare(a, a) == {'fixed': 0, 'regressed': 0, 'both_correct': 245, 'paired_mask_iou_delta': 0.0}, 'PAIR_SELFTEST')
    print('V64_2_SELFTEST_PASS')

def gpu(allow, workspace):
    """Implement the gpu operation in this experiment.

    Args:
        allow: Input to the operation; see its use in the implementation.
        workspace: Input to the operation; see its use in the implementation."""
    need(allow, 'EXPLICIT_GPU_PERMISSION_REQUIRED')
    p, f, v = verify()
    need(not (O / 'V64_2_SUMMARY.json').exists(), 'OUTPUT_EXISTS_PRESERVE')
    import torch, torchvision
    need(torch.cuda.is_available(), 'CUDA_REQUIRED')
    sys.path.insert(0, str(workspace / 'PRD32_NEW100_FRESH_E2E_DEV_RUN_V9'))
    import common_v9 as cv
    cfg = f['config']
    need(sha(cv.__file__) == cfg['common_v9_sha256'] and cv.MODEL_FACTORY_SHA == cfg['source_factory_sha256'], 'FACTORY_DRIFT')
    cv.check_v5()
    sys.path.insert(0, str(cv.SRC))
    from fashion_multimodal_analysis.segmentation.modeling import build_evaluation_model
    from fashion_multimodal_analysis.evaluation.runtime import predict_timed
    from fashion_multimodal_analysis.common.schema import ID_TO_CLASS
    need({int(k): v for k, v in ID_TO_CLASS.items()} == {v: k for k, v in base.CID.items()}, 'CLASS_MAP_DRIFT')
    a = v['arms']['balanced']
    ck = Path(a['checkpoint'])
    need(ck.is_file(), 'CHECKPOINT_MISSING:' + str(ck))
    need(sha(ck) == a['checkpoint_sha256'], 'CHECKPOINT_HASH_DRIFT')
    cp = torch.load(ck, map_location='cpu', weights_only=False)
    need(cp['stage'] == 'balanced' and cp['plan_sha256'] == v['plan_sha256'] and (cp['schedule_sha256'] == v['schedule_sha256']) and (cp['parent_sha256'] == v['initial_checkpoint_sha256']), 'CHECKPOINT_PROVENANCE')
    need([cp['args']['min_size'], cp['args']['max_size']] == v['geometry'], 'CHECKPOINT_GEOMETRY')
    m = build_evaluation_model(*SCALES['640x1024'])
    m.load_state_dict(cp['model_state_dict'], strict=True)
    del cp
    m = m.cuda().eval()
    checked = {}
    for k in SETS:
        for r in p[k]:
            need(sha(r['image']) == r['image_sha256'], 'IMAGE_DRIFT:' + r['image'])
            ap = r['annotation']
            if ap not in checked:
                checked[ap] = sha(ap)
            need(checked[ap] == r['annotation_sha256'], 'ANNOTATION_DRIFT:' + ap)
    res = {'status': 'RUNNING', 'publish_allowed': False, 'checkpoint_sha256': sha(ck), 'plan_sha256': v['plan_sha256'], 'device': torch.cuda.get_device_name(), 'torch': torch.__version__, 'torchvision': torchvision.__version__, 'scales': SCALES, 'passes': {}, 'comparison': {}, 'thresholds': {'score': 0.4, 'mask': 0.5, 'bbox': 0.5}, 'timing_scope': 'preprocess, forward, postprocess; excludes file I/O, GT decoding, load; 10 warmups per set/scale/pass'}

    def save():
        """Implement the save operation in this experiment."""
        write(O / 'V64_2_SUMMARY.json', res)
    save()
    for passid, order in [('forward', list(SCALES)), ('reverse', list(reversed(SCALES)))]:
        res['passes'][passid] = {}
        for scale in order:
            mi, ma = SCALES[scale]
            m.transform.min_size = (mi,)
            m.transform.max_size = ma
            res['passes'][passid][scale] = {}
            for k in SETS:
                e = base.evaluate(m, p[k], torch, predict_timed)
                validate_records(e, p[k])
                res['passes'][passid][scale][k] = e
                save()
                print(passid, scale, k, e['overall'], e['mean_ms'], flush=True)
                if passid == 'forward' and scale == '640x1024':
                    old = a['evaluation'][k]['overall']
                    new = e['overall']
                    need(abs(old['recall'] - new['recall']) <= 0.02 and abs(old['matched_mask_iou'] - new['matched_mask_iou']) <= 0.02, 'BASELINE_DRIFT:' + k)
    for scale in SCALES:
        res['comparison'][scale] = {}
        for k in SETS:
            fwd = res['passes']['forward'][scale][k]
            rev = res['passes']['reverse'][scale][k]
            b = res['passes']['forward']['640x1024'][k]
            br = res['passes']['reverse']['640x1024'][k]
            t = fwd['timing'] + rev['timing']
            res['comparison'][scale][k] = {'forward_overall': fwd['overall'], 'reverse_overall': rev['overall'], 'forward_vs_640': compare(b['records'], fwd['records']), 'reverse_vs_640': compare(br['records'], rev['records']), 'repeat_agreement': compare(fwd['records'], rev['records']), 'mean_ms': statistics.mean(t), 'median_ms': statistics.median(t), 'p95_ms': sorted(t)[math.ceil(0.95 * len(t)) - 1], 'max_ms': max(t), 'timed_images': len(t), 'fraction_le_50ms': sum((x <= 50 for x in t)) / len(t)}
    res['status'] = 'COMPLETE_DIAGNOSTIC_NOT_ACCEPTED'
    save()
    print('V64_2_FINISHED', flush=True)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    z = H.parent / 'PRD31_1124_V64_2_RESULTS.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
        for p in sorted([*R.glob('*.json'), *O.glob('*.json')]):
            f.write(p, p.relative_to(H))
    with zipfile.ZipFile(z) as f:
        need(f.testzip() is None, 'ZIP_CRC')
    print(z)
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--phase', choices=['selftest', 'gpu', 'pack'], required=True)
    a.add_argument('--workspace', default='/workspace')
    a.add_argument('--allow-live-gpu', action='store_true')
    x = a.parse_args()
    try:
        {'selftest': selftest, 'gpu': lambda: gpu(x.allow_live_gpu, Path(x.workspace)), 'pack': pack}[x.phase]()
    except Exception as e:
        write(O / 'V64_2_BLOCKER.json', {'phase': x.phase, 'error': str(e), 'traceback': traceback.format_exc()})
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L59: Run forward and reverse order. Both passes evaluate all fixed cases, no threshold tuning.
