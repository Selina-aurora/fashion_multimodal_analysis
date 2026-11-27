# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V73: matched-step source mixture comparison on the V71 gated corpus."""
import argparse, collections, contextlib, hashlib, io, json, random, sys, time, traceback, zipfile
from pathlib import Path
from PIL import Image
import v64 as b
import v65_2 as prior
H = Path(__file__).resolve().parent
R = H / 'reference'
OUT = H / 'output_v73'
O = OUT / 'unselected'
ARM = ''
STEPS = 3000
need, sha, read, write = (b.need, b.sha, b.read, b.write)
PLAN = '4d3cb65f1fc14f46ec3911ccdf4422c79871e55f7aecded52d6c1c39e733acdb'
PARENT = '37322ce24e1631b295c752717ac330445fcc47e98eb8d77d7987f4e47bb79fb9'
SEED = 20261125

def schedule(arm):
    """Construct the experiment’s sampling or training schedule.

    Args:
        arm: Declared comparison arm.

    Returns:
        `order`. See the branches below for exact values."""
    need(arm in ('A', 'B'), 'ARM')
    old = list(range(1559))
    new = list(range(1559, 5744))
    random.Random(SEED + 11).shuffle(old)
    random.Random(SEED + 12).shuffle(new)
    n_old = 814 if arm == 'A' else 1500
    order = old[:n_old] + new[:STEPS - n_old]
    random.Random(SEED + 13).shuffle(order)
    need(len(order) == len(set(order)) == STEPS, 'SCHEDULE_UNIQUE')
    return order

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    import v71
    v71.selftest()
    b.selftest()
    for arm, expected in [('A', 814), ('B', 1500)]:
        q = schedule(arm)
        need(len(q) == 3000 and sum((i < 1559 for i in q)) == expected and (min(q) >= 0) and (max(q) < 5744) and (q == schedule(arm)), 'SCHEDULE')
    a, bset = (set(schedule('A')), set(schedule('B')))
    need(len(a & bset) == 2314, 'SHARED_SUBSET')
    print('V73_SELFTEST_PASS')

def verify():
    """Validate the inputs or run evidence against the experiment’s declared constraints.

    Returns:
        6-element tuple. See the branches below for exact values."""
    p, f, _ = prior.verify()
    pf = H / 'output/V71_PLAN.json'
    s = read(H / 'output/V71_SUMMARY.json')
    need(sha(pf) == PLAN == s['plan_sha256'], 'V71_PLAN_DRIFT')
    q = read(pf)
    a = read(R / 'V64_1_SUMMARY.json')['arms']['balanced']
    need(q['status'] == 'SEGMENTATION_EXPANSION_READY_DIAGNOSTIC' and q['authorization_user_attested'] is True and (q['publish_allowed'] is False), 'GATE_STATUS')
    need(q['old_plan_sha256'] == sha(R / 'V64_PLAN.json'), 'OLD_PLAN_DRIFT')
    ck = Path(q['parent_checkpoint'])
    need(str(ck) == a['checkpoint'] and sha(ck) == PARENT == q['parent_sha256'] == a['checkpoint_sha256'], 'PARENT_DRIFT')
    old = p['train']
    new = q['train']
    dev = {k: p[k] for k in ('new_dev', 'legacy_dev')}
    need(len(old) == 1559 and len(new) == 4185 and (sum((len(x['targets']) for x in new)) == 13032), 'COUNT_DRIFT')
    need(all((x['split'] == 'train' and x['license'] in (0, 6) and x['targets'] for x in new)), 'NEW_GATE_DRIFT')
    data = old + new
    hashes = {r['image_sha256'] for r in data}
    need(len(hashes) == 5744 and (not hashes & {r['image_sha256'] for v in dev.values() for r in v}), 'TRAIN_DEV_OVERLAP')
    hold = read(H.parent / 'PRD31_1125_V67_DATA_GATE/output/EXPANSION_MANIFEST.json')
    need(sha(H.parent / 'PRD31_1125_V67_DATA_GATE/output/EXPANSION_MANIFEST.json') == q['source_manifest_sha256'], 'V67_DRIFT')
    hh = {r['image_sha256'] for r in hold['images'] if r['split'] == 'new_holdout'}
    need(len(hh) == 768 and (not hh & hashes), 'HOLDOUT_LEAK')
    del hold
    return (p, f, a, ck, data, dev)

def train(ws, allow, auth):
    """Run the declared training procedure and record its results.

    Args:
        ws: Input to the operation; see its use in the implementation.
        allow: Input to the operation; see its use in the implementation.
        auth: Input to the operation; see its use in the implementation."""
    need(allow and auth, 'EXPLICIT_GPU_AND_DATA_AUTHORIZATION_REQUIRED')
    need(not any(O.glob('checkpoint*.pth')) and (not (O / 'V73_SUMMARY.json').exists()), 'RUN_EXISTS_PRESERVE')
    p, f, a, ck, data, dev = verify()
    import torch, torchvision
    from torchvision.transforms import functional as F
    need(torch.cuda.is_available(), 'CUDA_REQUIRED')
    free, total = torch.cuda.mem_get_info()
    need(free >= 10 * 1024 ** 3, 'FREE_GPU_MEMORY_BELOW_10_GIB')
    sys.path.insert(0, str(ws / 'PRD32_NEW100_FRESH_E2E_DEV_RUN_V9'))
    import common_v9 as cv
    cfg = f['config']
    need(sha(cv.__file__) == cfg['common_v9_sha256'] and cv.MODEL_FACTORY_SHA == cfg['source_factory_sha256'], 'FACTORY_DRIFT')
    cv.check_v5()
    sys.path.insert(0, str(cv.SRC))
    from fashion_multimodal_analysis.segmentation.modeling import build_evaluation_model
    from fashion_multimodal_analysis.evaluation.runtime import predict_timed
    from fashion_multimodal_analysis.common.schema import ID_TO_CLASS
    need({int(k): v for k, v in ID_TO_CLASS.items()} == {v: k for k, v in b.CID.items()}, 'CLASS_MAP_DRIFT')
    cp = torch.load(ck, map_location='cpu', weights_only=False)
    need(cp['stage'] == 'balanced' and [cp['args']['min_size'], cp['args']['max_size']] == [640, 1024], 'CHECKPOINT_PROVENANCE')
    checked = set()
    for r in data + [x for v in dev.values() for x in v]:
        ap = r['annotation']
        if ap not in checked:
            need(sha(ap) == r['annotation_sha256'], 'ANNOTATION_DRIFT')
            checked.add(ap)
        if 'image' in r:
            need(sha(r['image']) == r['image_sha256'], 'IMAGE_DRIFT')
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    random.seed(SEED)
    m = build_evaluation_model(640, 1024)
    m.load_state_dict(cp['model_state_dict'], strict=True)
    m = m.cuda()
    del cp
    result = {'status': 'RUNNING', 'plan_sha256': PLAN, 'parent_sha256': PARENT, 'device': torch.cuda.get_device_name(), 'torch': torch.__version__, 'torchvision': torchvision.__version__, 'arm': ARM, 'available_train_images': len(data), 'train_images': STEPS, 'epochs': None, 'old_samples': 814 if ARM == 'A' else 1500, 'new_samples': 2186 if ARM == 'A' else 1500, 'holdout_image_reads': 0, 'publish_allowed': False, 'authorization_user_attested': True, 'baseline': {}, 'evaluation': {}, 'steps_completed': 0}

    def save():
        """Implement the save operation in this experiment."""
        write(O / 'V73_SUMMARY.json', result)
    save()
    for k, v in dev.items():
        result['baseline'][k] = b.evaluate(m, v, torch, predict_timed)
        save()
        observed = result['baseline'][k]['overall']
        expected = a['evaluation'][k]['overall']
        need(observed['n'] == expected['n'] and observed['tp'] == expected['tp'], 'BASELINE_REPRODUCTION_DRIFT:' + k)
    m.train()
    for mod in m.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.eval()
    opt = torch.optim.SGD([{'params': [x for n, x in m.named_parameters() if x.requires_grad and n.startswith('backbone.')], 'lr': 5e-05}, {'params': [x for n, x in m.named_parameters() if x.requires_grad and (not n.startswith('backbone.'))], 'lr': 0.00025}], momentum=0.9, weight_decay=0.0005)
    order = schedule(ARM)
    rng = random.Random(SEED + 1)
    losses = []
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with contextlib.ExitStack() as stack:
        archives = {}
        for step, i in enumerate(order, 1):
            r = data[i]
            if 'image' in r:
                with Image.open(r['image']) as im:
                    x = F.to_tensor(im.convert('RGB'))
            else:
                s = r['source']
                path = s['archive']
                if path not in archives:
                    archives[path] = stack.enter_context(zipfile.ZipFile(path))
                raw = archives[path].read(s['member'])
                need(hashlib.sha256(raw).hexdigest() == r['image_sha256'], 'SOURCE_IMAGE_HASH_DRIFT')
                with Image.open(io.BytesIO(raw)) as im:
                    need(im.size == tuple(r['size']), 'IMAGE_SIZE_DRIFT')
                    x = F.to_tensor(im.convert('RGB'))
            aa, bb, cc = b.target_arrays(r)
            y = {'boxes': torch.from_numpy(bb), 'labels': torch.from_numpy(cc), 'masks': torch.from_numpy(aa.copy())}
            if rng.random() < 0.5:
                x = x.flip(-1)
                y['masks'] = y['masks'].flip(-1)
                boxes = y['boxes'].clone()
                boxes[:, 0] = x.shape[-1] - y['boxes'][:, 2]
                boxes[:, 2] = x.shape[-1] - y['boxes'][:, 0]
                y['boxes'] = boxes
            opt.zero_grad(set_to_none=True)
            l = m([x.cuda()], [{k: t.cuda() for k, t in y.items()}])
            loss = sum(l.values())
            need(torch.isfinite(loss).item(), 'NONFINITE_LOSS')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0, error_if_nonfinite=True)
            opt.step()
            losses.append({'step': step, 'source': 'old' if i < 1559 else 'new', **{k: float(t.detach().cpu()) for k, t in l.items()}})
            if step % 200 == 0 or step == len(order):
                result['steps_completed'] = step
                result['seconds'] = time.perf_counter() - start
                save()
                write(O / 'V73_LOSSES.json', losses)
                print('V73', ARM, step, '/', len(order), 'loss', float(loss.detach().cpu()), flush=True)
    dest = O / 'checkpoint_v73.pth'
    torch.save({'model_state_dict': m.state_dict(), 'args': {'min_size': 640, 'max_size': 1024}, 'stage': 'source_mix_' + ARM, 'parent_sha256': PARENT, 'plan_sha256': PLAN}, dest)
    result.update(checkpoint=str(dest), checkpoint_sha256=sha(dest), peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
    save()
    del opt
    for k, v in dev.items():
        result['evaluation'][k] = b.evaluate(m, v, torch, predict_timed)
        save()
    result['status'] = 'COMPLETE_DIAGNOSTIC_NOT_ACCEPTED'
    save()

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / 'PRD31_1125_V73_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for arm in ('A', 'B'):
            for p in sorted((OUT / arm).glob('*.json')):
                z.write(p, arm + '/' + p.name)
    with zipfile.ZipFile(dest) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    print(dest, flush=True)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['selftest', 'train', 'pack'], required=True)
    ap.add_argument('--arm', choices=['A', 'B'])
    ap.add_argument('--workspace', default='/workspace')
    ap.add_argument('--allow-live-gpu', action='store_true')
    ap.add_argument('--confirm-data-authorization', action='store_true')
    a = ap.parse_args()
    try:
        if a.phase == 'selftest':
            selftest()
        elif a.phase == 'train':
            need(a.arm is not None, 'ARM_REQUIRED')
            ARM = a.arm
            O = OUT / ARM
            O.mkdir(parents=True, exist_ok=True)
            train(Path(a.workspace), a.allow_live_gpu, a.confirm_data_authorization)
            pack()
        else:
            pack()
    except Exception as e:
        if a.phase == 'train' and a.arm:
            write(O / 'V73_BLOCKER.json', {'phase': a.phase, 'error': str(e), 'traceback': traceback.format_exc()})
            pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
