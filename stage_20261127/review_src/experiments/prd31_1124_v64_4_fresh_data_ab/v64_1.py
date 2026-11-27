# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V64.1 balanced replay and mask-only refinement; fixed dev, no Core400 tuning."""
import argparse, collections, hashlib, json, math, random, statistics, sys, time, traceback, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import v64 as base
H = Path(__file__).resolve().parent
R = H / 'reference'
O = H / 'output'
O.mkdir(exist_ok=True)
need, sha, read, write = (base.need, base.sha, base.read, base.write)
CATS = base.CATS
SEED = 20261125

def verify():
    """Validate the inputs or run evidence against the experiment’s declared constraints.

    Returns:
        3-element tuple. See the branches below for exact values."""
    base.lock()
    p = read(R / 'V64_PLAN.json')
    s = read(R / 'V64_TRAIN_SUMMARY.json')
    prep = read(R / 'V64_PREP.json')
    f = read(R / 'frozen.json')
    need(sha(R / 'V64_PLAN.json') == s['plan_sha256'] == prep['plan_sha256'], 'V64_PLAN_DRIFT')
    need(s['status'] == 'COMPLETE_DIAGNOSTIC_NOT_ACCEPTED' and s['publish_allowed'] is False, 'V64_STATUS')
    need(p['checkpoint']['sha256'] == s['checkpoint_sha256'] == f['checkpoint']['sha256'], 'PARENT_DRIFT')
    need([len(p[k]) for k in ['train', 'new_dev', 'legacy_dev']] == [1559, 200, 32], 'DATA_COUNT')
    for a, b in [('train', 'new_dev'), ('train', 'legacy_dev'), ('new_dev', 'legacy_dev')]:
        for k in ['image_sha256', 'pair']:
            need(not {r[k] for r in p[a] if r[k]} & {r[k] for r in p[b] if r[k]}, 'OVERLAP:' + a + ':' + b + ':' + k)
    need(not {r['image_sha256'] for r in p['train']} & {r['image_sha256'] for r in f['core_rows']}, 'CORE_OVERLAP')
    need(len({r['image_sha256'] for r in p['train']}) == 1559, 'DUPLICATE_TRAIN')
    return (p, s, f)

def schedule(data, quota, seed):
    """Balanced anchor assignments; complete image targets retained. Reuse only after class pool exhausted."""
    rng = random.Random(seed)
    pools = {c: [i for i, r in enumerate(data) if any((t['cat'] == c for t in r['targets']))] for c in CATS}
    need(all(pools.values()), 'EMPTY_POOL')
    used = collections.Counter()
    class_used = {c: set() for c in CATS}
    order = []
    for _ in range(quota):
        for c in sorted(CATS, key=lambda c: len(pools[c])):
            eligible = [i for i in pools[c] if i not in class_used[c]]
            if not eligible:
                class_used[c].clear()
                eligible = list(pools[c])
            idx = min(eligible, key=lambda i: (used[i], rng.random()))
            used[idx] += 1
            class_used[c].add(idx)
            order.append({'idx': idx, 'anchor': c})
    rng.shuffle(order)
    return order

def describe(data, order):
    """Implement the describe operation in this experiment.

    Args:
        data: Input to the operation; see its use in the implementation.
        order: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""
    return {'steps': len(order), 'unique_images': len({v['idx'] for v in order}), 'anchor_counts': dict(collections.Counter((v['anchor'] for v in order))), 'image_target_presentations': dict(collections.Counter((t['cat'] for v in order for t in data[v['idx']]['targets']))), 'max_image_repeats': max(collections.Counter((v['idx'] for v in order)).values())}

def prepare():
    """Prepare the experiment inputs and output artifacts before the requested phase."""
    p, s, f = verify()
    orders = {'balanced': schedule(p['train'], 180, SEED), 'mask_only': schedule(p['train'], 120, SEED + 1)}
    report = {k: describe(p['train'], v) for k, v in orders.items()}
    write(O / 'V64_1_SCHEDULE.json', {'plan_sha256': sha(R / 'V64_PLAN.json'), 'parent_sha256': s['candidate_checkpoint_sha256'], 'seed': SEED, 'orders': orders, 'counts': report, 'publish_allowed': False})
    print(json.dumps(report, ensure_ascii=False), flush=True)

def train(allow, workspace):
    """Run the declared training procedure and record its results.

    Args:
        allow: Input to the operation; see its use in the implementation.
        workspace: Input to the operation; see its use in the implementation."""
    need(allow, 'EXPLICIT_GPU_PERMISSION_REQUIRED')
    p, s, f = verify()
    need((O / 'V64_1_SCHEDULE.json').is_file(), 'RUN_PREPARE')
    q = read(O / 'V64_1_SCHEDULE.json')
    need(q['plan_sha256'] == sha(R / 'V64_PLAN.json') and q['parent_sha256'] == s['candidate_checkpoint_sha256'], 'SCHEDULE_DRIFT')
    need(q['orders'] == {'balanced': schedule(p['train'], 180, SEED), 'mask_only': schedule(p['train'], 120, SEED + 1)}, 'SCHEDULE_MISMATCH')
    for name in ['balanced', 'mask_only']:
        need(not (O / f'checkpoint_v64_1_{name}.pth').exists(), 'CHECKPOINT_EXISTS_PRESERVE')
    import torch
    from torchvision.transforms import functional as F
    need(torch.cuda.is_available(), 'CUDA_REQUIRED')
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    random.seed(SEED)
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
    ck = Path(s['candidate_checkpoint'])
    need(ck.is_file(), 'V64_CHECKPOINT_MISSING:' + str(ck))
    need(sha(ck) == s['candidate_checkpoint_sha256'], 'V64_CHECKPOINT_HASH_DRIFT')
    cp = torch.load(ck, map_location='cpu', weights_only=False)
    need(cp['plan_sha256'] == s['plan_sha256'] and cp['parent_sha256'] == s['checkpoint_sha256'], 'V64_CHECKPOINT_PROVENANCE_DRIFT')
    mi = int(cp['args']['min_size'])
    ma = int(cp['args']['max_size'])
    m = build_evaluation_model(mi, ma)
    m.load_state_dict(cp['model_state_dict'], strict=True)
    del cp
    m = m.cuda()
    checked = {}
    for r in p['train'] + p['new_dev'] + p['legacy_dev']:
        need(sha(r['image']) == r['image_sha256'], 'IMAGE_DRIFT:' + r['image'])
        ap = r['annotation']
        if ap not in checked:
            checked[ap] = sha(ap)
        need(checked[ap] == r['annotation_sha256'], 'ANNOTATION_DRIFT:' + ap)
    res = {'status': 'RUNNING', 'device': torch.cuda.get_device_name(), 'torch': torch.__version__, 'plan_sha256': sha(R / 'V64_PLAN.json'), 'schedule_sha256': sha(O / 'V64_1_SCHEDULE.json'), 'initial_checkpoint_sha256': sha(ck), 'geometry': [mi, ma], 'baseline': {}, 'arms': {}, 'publish_allowed': False}

    def save():
        """Implement the save operation in this experiment."""
        write(O / 'V64_1_SUMMARY.json', res)

    def evaluate():
        """Evaluate the specified candidate using the current experiment’s metric definitions.

        Returns:
            computed result. See the branches below for exact values."""
        return {k: base.evaluate(m, p[k], torch, predict_timed) for k in ('new_dev', 'legacy_dev')}
    res['baseline'] = evaluate()
    save()
    for k in ('new_dev', 'legacy_dev'):
        a = s['candidate'][k]['overall']
        b = res['baseline'][k]['overall']
        need(abs(a['recall'] - b['recall']) <= 0.02 and abs(a['matched_mask_iou'] - b['matched_mask_iou']) <= 0.02, 'BASELINE_DRIFT:' + k)
    parent = sha(ck)
    for stage in ('balanced', 'mask_only'):
        mask_only = stage == 'mask_only'
        m.train()
        for mod in m.modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                mod.eval()
        for name, v in m.named_parameters():
            if mask_only:
                v.requires_grad_(name.startswith('roi_heads.mask_head.') or name.startswith('roi_heads.mask_predictor.'))
        trainable = [(n, v) for n, v in m.named_parameters() if v.requires_grad]
        need(trainable, 'NO_TRAINABLE_PARAMS')
        if mask_only:
            opt = torch.optim.SGD([v for _, v in trainable], lr=0.0005, momentum=0.9, weight_decay=0.0005)
        else:
            opt = torch.optim.SGD([{'params': [v for n, v in trainable if n.startswith('backbone.')], 'lr': 5e-05}, {'params': [v for n, v in trainable if not n.startswith('backbone.')], 'lr': 0.00025}], momentum=0.9, weight_decay=0.0005)

        def outside_mask_hash():
            """Implement the outside mask hash operation in this experiment.

            Returns:
                result of hh.hexdigest. See the branches below for exact values."""
            hh = hashlib.sha256()
            for n, v in sorted(m.state_dict().items()):
                if n.startswith('roi_heads.mask_head.') or n.startswith('roi_heads.mask_predictor.'):
                    continue
                hh.update(n.encode())
                hh.update(v.detach().cpu().contiguous().numpy().tobytes())
            return hh.hexdigest()
        before = outside_mask_hash() if mask_only else None
        rng = random.Random(SEED + (2 if mask_only else 1))
        losses = []
        start = time.perf_counter()
        order = q['orders'][stage]
        for j, v in enumerate(order):
            r = p['train'][v['idx']]
            with Image.open(r['image']) as im:
                x = F.to_tensor(im.convert('RGB'))
            a, b, c = base.target_arrays(r)
            y = {'boxes': torch.from_numpy(b), 'labels': torch.from_numpy(c), 'masks': torch.from_numpy(a.copy())}
            if rng.random() < 0.5:
                x = x.flip(-1)
                y['masks'] = y['masks'].flip(-1)
                b2 = y['boxes'].clone()
                b2[:, 0] = x.shape[-1] - y['boxes'][:, 2]
                b2[:, 2] = x.shape[-1] - y['boxes'][:, 0]
                y['boxes'] = b2
            opt.zero_grad(set_to_none=True)
            l = m([x.cuda()], [{k: t.cuda() for k, t in y.items()}])
            loss = l['loss_mask'] if mask_only else sum(l.values())
            need(torch.isfinite(loss).item(), 'NONFINITE_LOSS:' + stage)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([v for _, v in trainable], 10.0)
            opt.step()
            losses.append({'optimized_loss': float(loss.detach().cpu()), **{k: float(t.detach().cpu()) for k, t in l.items()}})
            if (j + 1) % 100 == 0:
                print(stage, j + 1, '/', len(order), 'loss', losses[-1]['optimized_loss'], flush=True)
        after = outside_mask_hash() if mask_only else None
        need(not mask_only or before == after, 'NONMASK_PARAMETERS_CHANGED')
        dest = O / f'checkpoint_v64_1_{stage}.pth'
        need(not dest.exists(), 'CHECKPOINT_EXISTS_PRESERVE')
        torch.save({'model_state_dict': m.state_dict(), 'args': {'min_size': mi, 'max_size': ma}, 'parent_sha256': parent, 'plan_sha256': sha(R / 'V64_PLAN.json'), 'stage': stage, 'schedule_sha256': res['schedule_sha256']}, dest)
        parent = sha(dest)
        write(O / f'V64_1_{stage.upper()}_LOSSES.json', losses)
        res['arms'][stage] = {'checkpoint': str(dest), 'checkpoint_sha256': parent, 'seconds': time.perf_counter() - start, 'steps': len(losses), 'mean_losses': {k: statistics.mean((x[k] for x in losses)) for k in losses[0]}, 'nonmask_before_sha256': before, 'nonmask_after_sha256': after, 'trainable_parameter_count': sum((v.numel() for _, v in trainable)), 'evaluation': {}}
        save()
        res['arms'][stage]['evaluation'] = evaluate()
        save()
    res['status'] = 'COMPLETE_DIAGNOSTIC_NOT_ACCEPTED'
    save()
    print('V64.1 FINISHED', flush=True)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    base.selftest()
    p, s, f = verify()
    for quota, seed in [(180, SEED), (120, SEED + 1)]:
        a = schedule(p['train'], quota, seed)
        need(a == schedule(p['train'], quota, seed), 'NONDETERMINISTIC')
        d = describe(p['train'], a)
        need(d['steps'] == 8 * quota and all((d['anchor_counts'][c] == quota for c in CATS)), 'QUOTA')
        need(all((any((t['cat'] == v['anchor'] for t in p['train'][v['idx']]['targets'])) for v in a)), 'ANCHOR_INVALID')
        print(d)
    print('V64_1_SELFTEST_PASS')

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    z = H.parent / 'PRD31_1124_V64_1_RESULTS.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
        for x in sorted([*R.glob('*.json'), *O.glob('*.json')]):
            f.write(x, x.relative_to(H))
    with zipfile.ZipFile(z) as f:
        need(f.testzip() is None, 'ZIP_CRC')
    print(z)
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--phase', choices=['selftest', 'prepare', 'train', 'pack'], required=True)
    a.add_argument('--workspace', default='/workspace')
    a.add_argument('--allow-live-gpu', action='store_true')
    x = a.parse_args()
    try:
        {'selftest': selftest, 'prepare': prepare, 'train': lambda: train(x.allow_live_gpu, Path(x.workspace)), 'pack': pack}[x.phase]()
    except Exception as e:
        write(O / 'V64_1_BLOCKER.json', {'phase': x.phase, 'error': str(e), 'traceback': traceback.format_exc()})
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L28: Rare classes get first choice; least-used images first, random tie break.
# Original L65: Verify start checkpoint on fixed dev against V64 historical records. Small nondeterminism permitted; large drift blocks training.
# Original L80: Audit frozen weights including buffers to establish mask-only isolation.
