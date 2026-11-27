# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Matched training control versus higher mask ROI resolution. Development only."""
import argparse, collections, gc, math, random, statistics, sys, time, traceback, zipfile
from pathlib import Path
from PIL import Image
import v64 as base
import v64_1 as prev
import v64_2 as ab
H = Path(__file__).resolve().parent
R = H / 'reference'
O = H / 'output'
O.mkdir(exist_ok=True)
need, sha, read, write = (base.need, base.sha, base.read, base.write)
SEED = 20261126
QUOTA = 120
ARMS = {'control28': 14, 'highres56': 28}
SETS = ('new_dev', 'legacy_dev')

def verify():
    """Validate the inputs or run evidence against the experiment’s declared constraints.

    Returns:
        4-element tuple. See the branches below for exact values."""
    for n, h in read(R / 'v643_lock.json').items():
        need(sha(R / n) == h, 'REFERENCE_DRIFT:' + n)
    p, f, v = ab.verify()
    d = read(R / 'V64_2_SUMMARY.json')
    a = v['arms']['balanced']
    need(d['status'] == 'COMPLETE_DIAGNOSTIC_NOT_ACCEPTED' and d['publish_allowed'] is False and (d['checkpoint_sha256'] == a['checkpoint_sha256']) and (d['plan_sha256'] == sha(R / 'V64_PLAN.json')), 'PARENT_DRIFT')
    for scale in ab.SCALES:
        for k in SETS:
            for mode in ('forward', 'reverse'):
                ab.validate_records(d['passes'][mode][scale][k], p[k])
    return (p, f, v, d)

def schedule(p):
    """Construct the experiment’s sampling or training schedule.

    Args:
        p: Local path or input record, as used below. Accesses: ['train'].

    Returns:
        list. See the branches below for exact values."""
    a = prev.schedule(p['train'], QUOTA, SEED)
    rng = random.Random(SEED + 1)
    return [{'idx': v['idx'], 'anchor': v['anchor'], 'flip': rng.random() < 0.5} for v in a]

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    base.selftest()
    p, f, v, d = verify()
    q = schedule(p)
    need(q == schedule(p), 'SCHEDULE_DRIFT')
    need(len(q) == 960 and collections.Counter((x['anchor'] for x in q)) == {c: QUOTA for c in base.CATS}, 'QUOTA')
    need(all((any((t['cat'] == x['anchor'] for t in p['train'][x['idx']]['targets'])) for x in q)), 'ANCHOR_DRIFT')
    print('V64_3_SELFTEST_PASS', prev.describe(p['train'], q))

def train(allow, ws):
    """Run the declared training procedure and record its results.

    Args:
        allow: Input to the operation; see its use in the implementation.
        ws: Input to the operation; see its use in the implementation."""
    need(allow, 'EXPLICIT_GPU_PERMISSION_REQUIRED')
    p, f, v, d = verify()
    need(not any(O.glob('checkpoint*.pth')) and (not (O / 'V64_3_SUMMARY.json').exists()), 'OUTPUT_EXISTS_PRESERVE')
    import torch, torchvision
    from torchvision.transforms import functional as F
    need(torch.cuda.is_available(), 'CUDA_REQUIRED')
    sys.path.insert(0, str(ws / 'PRD32_NEW100_FRESH_E2E_DEV_RUN_V9'))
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
    need(ck.is_file() and sha(ck) == a['checkpoint_sha256'], 'CHECKPOINT_MISSING_OR_DRIFT:' + str(ck))
    cp = torch.load(ck, map_location='cpu', weights_only=False)
    need(cp['stage'] == 'balanced' and cp['plan_sha256'] == v['plan_sha256'] and (cp['schedule_sha256'] == v['schedule_sha256']) and (cp['parent_sha256'] == v['initial_checkpoint_sha256']), 'CHECKPOINT_PROVENANCE')
    need([cp['args']['min_size'], cp['args']['max_size']] == [640, 1024], 'GEOMETRY')
    checked = {}
    for r in p['train'] + p['new_dev'] + p['legacy_dev']:
        need(sha(r['image']) == r['image_sha256'], 'IMAGE_DRIFT:' + r['image'])
        ap = r['annotation']
        if ap not in checked:
            checked[ap] = sha(ap)
        need(checked[ap] == r['annotation_sha256'], 'ANNOTATION_DRIFT:' + ap)
    q = schedule(p)
    write(O / 'V64_3_SCHEDULE.json', {'seed': SEED, 'orders': q, 'counts': prev.describe(p['train'], q), 'plan_sha256': sha(R / 'V64_PLAN.json'), 'parent_sha256': sha(ck)})
    res = {'status': 'RUNNING', 'publish_allowed': False, 'checkpoint_sha256': sha(ck), 'plan_sha256': sha(R / 'V64_PLAN.json'), 'schedule_sha256': sha(O / 'V64_3_SCHEDULE.json'), 'geometry': [640, 1024], 'device': torch.cuda.get_device_name(), 'torch': torch.__version__, 'torchvision': torchvision.__version__, 'arms': {}, 'baseline': {}, 'timing_scope': d['timing_scope'], 'thresholds': d['thresholds']}

    def save():
        """Implement the save operation in this experiment."""
        write(O / 'V64_3_SUMMARY.json', res)
    save()

    def build(roi):
        """Implement the build operation in this experiment.

        Args:
            roi: Target region of interest.

        Returns:
            result of m.cuda. See the branches below for exact values."""
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        random.seed(SEED)
        m = build_evaluation_model(640, 1024)
        m.load_state_dict(cp['model_state_dict'], strict=True)
        need(tuple(m.roi_heads.mask_roi_pool.output_size) == (14, 14), 'UNEXPECTED_PARENT_ROI')
        m.roi_heads.mask_roi_pool.output_size = (roi, roi)
        return m.cuda()
    m = build(14)
    for k in SETS:
        e = base.evaluate(m, p[k], torch, predict_timed)
        ab.validate_records(e, p[k])
        old = d['passes']['forward']['640x1024'][k]['overall']
        need(abs(e['overall']['recall'] - old['recall']) <= 0.02 and abs(e['overall']['matched_mask_iou'] - old['matched_mask_iou']) <= 0.02, 'BASELINE_DRIFT:' + k)
        res['baseline'][k] = e
        save()
    del m
    gc.collect()
    torch.cuda.empty_cache()
    for arm, roi in ARMS.items():
        m = build(roi)
        m.train()
        for mod in m.modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                mod.eval()
        params = [{'params': [x for n, x in m.named_parameters() if x.requires_grad and n.startswith('backbone.')], 'lr': 5e-05}, {'params': [x for n, x in m.named_parameters() if x.requires_grad and (not n.startswith('backbone.'))], 'lr': 0.00025}]
        opt = torch.optim.SGD(params, momentum=0.9, weight_decay=0.0005)
        shapes = []

        def hook(_, args, out):
            """Implement the hook operation in this experiment.

            Args:
                _: Input to the operation; see its use in the implementation.
                args: Input to the operation; see its use in the implementation.
                out: Input to the operation; see its use in the implementation. Accesses: .numel, .shape."""
            if not shapes and out.numel():
                shapes.append(list(out.shape))
                need(tuple(out.shape[-2:]) == (2 * roi, 2 * roi), 'MASK_LOGIT_GEOMETRY_DRIFT')
        handle = m.roi_heads.mask_predictor.register_forward_hook(hook)
        losses = []
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        for i, z in enumerate(q):
            r = p['train'][z['idx']]
            with Image.open(r['image']) as im:
                x = F.to_tensor(im.convert('RGB'))
            a, b, c = base.target_arrays(r)
            y = {'boxes': torch.from_numpy(b), 'labels': torch.from_numpy(c), 'masks': torch.from_numpy(a.copy())}
            if z['flip']:
                x = x.flip(-1)
                y['masks'] = y['masks'].flip(-1)
                b2 = y['boxes'].clone()
                b2[:, 0] = x.shape[-1] - y['boxes'][:, 2]
                b2[:, 2] = x.shape[-1] - y['boxes'][:, 0]
                y['boxes'] = b2
            opt.zero_grad(set_to_none=True)
            l = m([x.cuda()], [{k: t.cuda() for k, t in y.items()}])
            loss = sum(l.values())
            need(torch.isfinite(loss).item(), 'NONFINITE_LOSS:' + arm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0, error_if_nonfinite=True)
            opt.step()
            losses.append({k: float(t.detach().cpu()) for k, t in l.items()})
            if (i + 1) % 100 == 0:
                print(arm, i + 1, '/', len(q), losses[-1], flush=True)
        handle.remove()
        need(shapes, 'NO_MASK_LOGITS_OBSERVED')
        sec = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
        dest = O / f'checkpoint_v64_3_{arm}.pth'
        torch.save({'model_state_dict': m.state_dict(), 'args': {'min_size': 640, 'max_size': 1024, 'mask_roi_size': roi, 'mask_logit_size': roi * 2}, 'stage': arm, 'parent_sha256': res['checkpoint_sha256'], 'plan_sha256': res['plan_sha256'], 'schedule_sha256': res['schedule_sha256']}, dest)
        write(O / f'V64_3_{arm}_LOSSES.json', losses)
        res['arms'][arm] = {'checkpoint': str(dest), 'checkpoint_sha256': sha(dest), 'mask_roi_size': roi, 'mask_logit_shape': shapes[0], 'steps': len(losses), 'seconds': sec, 'peak_train_allocated_bytes': peak, 'mean_losses': {k: statistics.mean((x[k] for x in losses)) for k in losses[0]}, 'evaluation': {}}
        save()
        del opt
        for k in SETS:
            e = base.evaluate(m, p[k], torch, predict_timed)
            ab.validate_records(e, p[k])
            res['arms'][arm]['evaluation'][k] = e
            save()
            print(arm, k, e['overall'], e['mean_ms'], flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()
    res['comparison'] = {k: {'control_vs_parent': ab.compare(res['baseline'][k]['records'], res['arms']['control28']['evaluation'][k]['records']), 'highres_vs_parent': ab.compare(res['baseline'][k]['records'], res['arms']['highres56']['evaluation'][k]['records']), 'highres_vs_control': ab.compare(res['arms']['control28']['evaluation'][k]['records'], res['arms']['highres56']['evaluation'][k]['records'])} for k in SETS}
    res['status'] = 'COMPLETE_DIAGNOSTIC_NOT_ACCEPTED'
    save()
    print('V64_3_FINISHED', flush=True)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    z = H.parent / 'PRD31_1124_V64_3_RESULTS.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
        for x in sorted([*R.glob('*.json'), *O.glob('*.json')]):
            f.write(x, x.relative_to(H))
    with zipfile.ZipFile(z) as f:
        need(f.testzip() is None, 'ZIP_CRC')
    print(z)
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--phase', choices=['selftest', 'train', 'pack'], required=True)
    a.add_argument('--workspace', default='/workspace')
    a.add_argument('--allow-live-gpu', action='store_true')
    x = a.parse_args()
    try:
        {'selftest': selftest, 'train': lambda: train(x.allow_live_gpu, Path(x.workspace)), 'pack': pack}[x.phase]()
    except Exception as e:
        write(O / 'V64_3_BLOCKER.json', {'phase': x.phase, 'error': str(e), 'traceback': traceback.format_exc()})
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
