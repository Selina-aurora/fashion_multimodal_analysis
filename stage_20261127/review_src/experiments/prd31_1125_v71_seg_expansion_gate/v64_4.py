# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Equal-budget fresh-data vs old-data training. Development only; no new FP val training."""
import argparse, collections, gc, math, random, re, statistics, sys, time, traceback, zipfile
from pathlib import Path
from PIL import Image
import v64 as base
import v64_1 as prev
import v64_2 as ab
import v64_3 as prior
H = Path(__file__).resolve().parent
R = H / 'reference'
O = H / 'output'
O.mkdir(exist_ok=True)
need, sha, read, write = (base.need, base.sha, base.read, base.write)
SEED = 20261127
QUOTA = 400
FRESH = 300
CATS = base.CATS
SETS = ('new_dev', 'legacy_dev')
ARMS = ('old_data', 'fresh_data')

def verify():
    """Validate the inputs or run evidence against the experiment’s declared constraints.

    Returns:
        4-element tuple. See the branches below for exact values."""
    for n, h in read(R / 'v644_lock.json').items():
        need(sha(R / n) == h, 'REFERENCE_DRIFT:' + n)
    p, f, v, d = prior.verify()
    s = read(R / 'V64_3_SUMMARY.json')
    q = read(R / 'V64_3_SCHEDULE.json')
    need(s['status'] == 'COMPLETE_DIAGNOSTIC_NOT_ACCEPTED' and s['publish_allowed'] is False and (s['checkpoint_sha256'] == v['arms']['balanced']['checkpoint_sha256']) and (s['plan_sha256'] == sha(R / 'V64_PLAN.json')) and (s['schedule_sha256'] == sha(R / 'V64_3_SCHEDULE.json')), 'V643_CHAIN')
    need(q['orders'] == prior.schedule(p), 'V643_SCHEDULE')
    for k in SETS:
        ab.validate_records(s['baseline'][k], p[k])
        for a in s['arms'].values():
            ab.validate_records(a['evaluation'][k], p[k])
    return (p, f, v, s)

def quality(r, d, anchor):
    """Use native annotations only; no candidate predictions or evaluation feedback."""
    w, h = r['size']
    good = False
    for t in r['targets']:
        a = d[t['id']]
        b = list(map(float, a['bounding_box']))
        mb = t['bbox']
        if len(b) != 4 or not all((math.isfinite(v) for v in b)) or (not (0 <= b[0] < b[2] <= w and 0 <= b[1] < b[3] <= h)):
            return False
        if base.boxiou(mb, b) < 0.8:
            return False
        bw, bh = (mb[2] - mb[0], mb[3] - mb[1])
        if t['cat'] == anchor and min(bw, bh) >= 40 and (t['pixels'] >= max(300, 0.003 * w * h)):
            good = True
    return good

def identities(data, key):
    """Implement the identities operation in this experiment.

    Args:
        data: Input to the operation; see its use in the implementation.
        key: Input to the operation; see its use in the implementation.

    Returns:
        computed result. See the branches below for exact values."""
    return {r[key] for r in data if r.get(key)}

def protected(ws, p, f):
    """Implement the protected operation in this experiment.

    Args:
        ws: Input to the operation; see its use in the implementation.
        p: Local path or input record, as used below. Accesses: ['legacy_dev'], ['train'], ['new_dev'].
        f: Feature or field input, as used below. Accesses: ['core_rows'].

    Returns:
        4-element tuple. See the branches below for exact values."""
    root = ws / 'fashion_multimodal_analysis'
    cfg = root / 'configs'
    ex = read(R / 'exclusions.json')
    paths = set(ex['paths'])
    hashes = set(ex['hashes'])
    pairs = set()
    missing = []
    allrows = p['train'] + p['new_dev'] + p['legacy_dev']
    paths.update((r['image'] for r in allrows))
    hashes.update(identities(allrows, 'image_sha256'))
    pairs.update(identities(allrows, 'pair'))
    for x in f['core_rows']:
        need(sha(x['image']) == x['image_sha256'], 'CORE_IMAGE_DRIFT')
        paths.add(x['image'])
        hashes.add(x['image_sha256'])
    ep = sorted(set([*cfg.glob('*val*.csv'), *cfg.glob('*test*.csv'), *(root / 'benchmark').glob('**/manifests/*.csv')]))
    expected = read(R / 'V64_PREP.json')['protected_manifest_paths']
    need(set(expected) <= set(map(str, ep)), 'PRIOR_EVAL_MANIFEST_MISSING')
    for m in ep:
        for x in base.rows(m):
            v = x.get('source_image') or x.get('image_path')
            if v:
                paths.add(str(base.resolve(v, root)))
    paths = {str(Path(x).resolve()) for x in paths}
    for path in sorted(paths):
        im = Path(path)
        if not im.is_file():
            missing.append(path)
            continue
        hashes.add(sha(im))
        try:
            k = base.pair_of(im, ws)
            if k:
                pairs.add(k)
        except Exception:
            missing.append(path)
    need(not missing, 'PROTECTED_IDENTITY_UNRESOLVED:' + str(missing[:5]))
    train_missing = []
    train_manifests = sorted(cfg.glob('*train*.csv'))
    need(train_manifests, 'NO_TRAIN_MANIFESTS')
    for m in train_manifests:
        for x in base.rows(m):
            v = x.get('source_image')
            if not v:
                continue
            im = base.resolve(v, root)
            if str(im) in paths:
                continue
            paths.add(str(im))
            if im.is_file():
                hashes.add(sha(im))
            else:
                train_missing.append(str(im))
            try:
                k = base.pair_of(im, ws)
                if k:
                    pairs.add(k)
            except Exception:
                train_missing.append(str(im))
    return (paths, hashes, pairs, {'protected_manifests': list(map(str, ep)), 'old_train_manifests': list(map(str, train_manifests)), 'unresolved_old_train_paths': len(set(train_missing))})

def make_schedule(old, fresh):
    """Implement the make schedule operation in this experiment.

    Args:
        old: Input to the operation; see its use in the implementation.
        fresh: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    q = prev.schedule(old, QUOTA, SEED)
    rng = random.Random(SEED + 1)
    pools = {c: [i for i, r in enumerate(fresh) if r['anchor'] == c] for c in CATS[:5]}
    for z in pools.values():
        rng.shuffle(z)
        need(len(z) == FRESH, 'FRESH_QUOTA')
    left = collections.Counter()
    out = {a: [] for a in ARMS}
    for z in q:
        c = z['anchor']
        flip = rng.random() < 0.5
        a = {'pool': 'old', 'idx': z['idx'], 'anchor': c, 'flip': flip}
        b = dict(a)
        if c in pools and left[c] < FRESH:
            b.update(pool='fresh', idx=pools[c][left[c]])
            left[c] += 1
        out['old_data'].append(a)
        out['fresh_data'].append(b)
    return out

def validate_plan(p, new):
    """Implement the validate plan operation in this experiment.

    Args:
        p: Local path or input record, as used below. Accesses: ['train'], ['legacy_dev'], ['new_dev'].
        new: Input to the operation; see its use in the implementation. Accesses: ['fresh'], ['orders'].

    Returns:
        `q`. See the branches below for exact values."""
    f = new['fresh']
    need(len(f) == FRESH * 5 and collections.Counter((r['anchor'] for r in f)) == {c: FRESH for c in CATS[:5]}, 'FRESH_COUNT')
    for key in ('image_sha256', 'pair', 'image'):
        need(len(identities(f, key)) == len(f), 'DUPLICATE_FRESH:' + key)
        need(not identities(f, key) & identities(p['train'] + p['new_dev'] + p['legacy_dev'], key), 'SPLIT_OVERLAP:' + key)
    need(all((r['source'] == 'DeepFashion2' and r['split'] == 'train' and any((t['cat'] == r['anchor'] for t in r['targets'])) for r in f)), 'BAD_FRESH_RECORD')
    q = new['orders']
    need(q == make_schedule(p['train'], f), 'SCHEDULE_DRIFT')
    need(all((len(v) == QUOTA * 8 for v in q.values())), 'TRAIN_STEPS')
    need(all(((a['anchor'], a['flip']) == (b['anchor'], b['flip']) for a, b in zip(q['old_data'], q['fresh_data']))), 'MATCHED_BUDGET')
    need(sum((z['pool'] == 'fresh' for z in q['fresh_data'])) == FRESH * 5, 'FRESH_PRESENTATIONS')
    return q

def prepare(ws):
    """Prepare the experiment inputs and output artifacts before the requested phase.

    Args:
        ws: Input to the operation; see its use in the implementation."""
    p, f, v, s = verify()
    need(not (O / 'V64_4_PLAN.json').exists(), 'PLAN_EXISTS_PRESERVE')
    paths, hashes, pairs, meta = protected(ws, p, f)
    raw = ws / 'fashion_data/raw/train/train'
    files = sorted((raw / 'annos').glob('*.json'))
    random.Random(SEED).shuffle(files)
    fresh = []
    count = collections.Counter()
    skip = collections.Counter()
    scanned = 0
    for ap in files:
        if len(fresh) == FRESH * 5:
            break
        scanned += 1
        im = raw / 'image' / f'{ap.stem}.jpg'
        if str(im.resolve()) in paths:
            skip['path'] += 1
            continue
        try:
            d = read(ap)
            pair = base.pair_key(d)
            if pair in pairs:
                skip['pair'] += 1
                continue
            its = base.items_df2(d)
            cats = {t[1] for t in its}
            eligible = [c for c in CATS[:5] if c in cats and count[c] < FRESH]
            if not eligible:
                continue
            anchor = min(eligible, key=lambda c: (count[c], CATS.index(c)))
            r = base.record(im, ap, 'DeepFashion2', its, anchor, 'train', pair)
            if r['image_sha256'] in hashes:
                skip['hash'] += 1
                continue
            if not quality(r, d, anchor):
                skip['quality'] += 1
                continue
            paths.add(str(im.resolve()))
            hashes.add(r['image_sha256'])
            pairs.add(pair)
            fresh.append(r)
            count[anchor] += 1
        except Exception as e:
            skip[type(e).__name__] += 1
    need(len(fresh) == FRESH * 5, 'FRESH_QUOTA_UNMET:' + str(count))
    q = make_schedule(p['train'], fresh)
    plan = {'fresh': fresh, 'orders': q, 'parent_sha256': v['arms']['balanced']['checkpoint_sha256'], 'old_plan_sha256': sha(R / 'V64_PLAN.json'), 'reference_lock_sha256': sha(R / 'v644_lock.json'), 'seed': SEED, 'publish_allowed': False}
    validate_plan(p, plan)
    write(O / 'V64_4_PLAN.json', plan)
    write(O / 'V64_4_PREP.json', {'plan_sha256': sha(O / 'V64_4_PLAN.json'), 'fresh_images': len(fresh), 'fresh_instances': dict(collections.Counter((t['cat'] for r in fresh for t in r['targets']))), 'anchors': dict(count), 'scanned': scanned, 'skips': dict(skip), 'exclusion_counts': {'paths': len(paths), 'hashes': len(hashes), 'pairs': len(pairs)}, **meta, 'note': 'Known visible eval/hash/pair exclusions; near duplicates and all historical checkpoints not independently proven. No Core inference or new FP val training.'})
    print('READY', dict(count), flush=True)

def train(allow, ws):
    """Run the declared training procedure and record its results.

    Args:
        allow: Input to the operation; see its use in the implementation.
        ws: Input to the operation; see its use in the implementation."""
    need(allow, 'EXPLICIT_GPU_PERMISSION_REQUIRED')
    p, f, v, s = verify()
    plan = read(O / 'V64_4_PLAN.json')
    q = validate_plan(p, plan)
    need(sha(O / 'V64_4_PLAN.json') == read(O / 'V64_4_PREP.json')['plan_sha256'] and plan['old_plan_sha256'] == sha(R / 'V64_PLAN.json') and (plan['reference_lock_sha256'] == sha(R / 'v644_lock.json')) and (plan['parent_sha256'] == v['arms']['balanced']['checkpoint_sha256']), 'PLAN_CHAIN')
    need(not any(O.glob('checkpoint*.pth')) and (not (O / 'V64_4_SUMMARY.json').exists()), 'OUTPUT_EXISTS_PRESERVE')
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
    need(ck.is_file() and sha(ck) == a['checkpoint_sha256'], 'CHECKPOINT_MISSING_OR_DRIFT')
    cp = torch.load(ck, map_location='cpu', weights_only=False)
    need(cp['stage'] == 'balanced' and cp['plan_sha256'] == v['plan_sha256'] and (cp['schedule_sha256'] == v['schedule_sha256']) and (cp['parent_sha256'] == v['initial_checkpoint_sha256']), 'CHECKPOINT_PROVENANCE')
    need([cp['args']['min_size'], cp['args']['max_size']] == [640, 1024], 'GEOMETRY')
    checked = {}
    for r in p['train'] + p['new_dev'] + p['legacy_dev'] + plan['fresh']:
        need(sha(r['image']) == r['image_sha256'], 'IMAGE_DRIFT:' + r['image'])
        ap = r['annotation']
        if ap not in checked:
            checked[ap] = sha(ap)
        need(checked[ap] == r['annotation_sha256'], 'ANNOTATION_DRIFT:' + ap)
    res = {'status': 'RUNNING', 'publish_allowed': False, 'parent_sha256': sha(ck), 'plan_sha256': sha(O / 'V64_4_PLAN.json'), 'geometry': [640, 1024], 'device': torch.cuda.get_device_name(), 'torch': torch.__version__, 'torchvision': torchvision.__version__, 'arms': {}, 'baseline': {}, 'thresholds': s['thresholds'], 'timing_scope': 'preprocess, forward, postprocess; excludes file I/O, GT decoding and model load'}

    def save():
        """Implement the save operation in this experiment."""
        write(O / 'V64_4_SUMMARY.json', res)

    def build():
        """Implement the build operation in this experiment.

        Returns:
            result of m.cuda. See the branches below for exact values."""
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        random.seed(SEED)
        m = build_evaluation_model(640, 1024)
        m.load_state_dict(cp['model_state_dict'], strict=True)
        need(tuple(m.roi_heads.mask_roi_pool.output_size) == (14, 14), 'MASK_ROI')
        return m.cuda()
    save()
    m = build()
    for k in SETS:
        e = base.evaluate(m, p[k], torch, predict_timed)
        ab.validate_records(e, p[k])
        old = s['baseline'][k]['overall']
        need(abs(e['overall']['recall'] - old['recall']) <= 0.02 and abs(e['overall']['matched_mask_iou'] - old['matched_mask_iou']) <= 0.02, 'BASELINE_DRIFT:' + k)
        res['baseline'][k] = e
        save()
    del m
    gc.collect()
    torch.cuda.empty_cache()
    for arm in ARMS:
        m = build()
        m.train()
        for mod in m.modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                mod.eval()
        params = [{'params': [x for n, x in m.named_parameters() if x.requires_grad and n.startswith('backbone.')], 'lr': 5e-05}, {'params': [x for n, x in m.named_parameters() if x.requires_grad and (not n.startswith('backbone.'))], 'lr': 0.00025}]
        opt = torch.optim.SGD(params, momentum=0.9, weight_decay=0.0005)
        losses = []
        start = time.perf_counter()
        for i, z in enumerate(q[arm]):
            r = (p['train'] if z['pool'] == 'old' else plan['fresh'])[z['idx']]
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
            if (i + 1) % 200 == 0:
                print(arm, i + 1, '/', len(q[arm]), losses[-1], flush=True)
        dest = O / f'checkpoint_v64_4_{arm}.pth'
        torch.save({'model_state_dict': m.state_dict(), 'args': {'min_size': 640, 'max_size': 1024, 'mask_roi_size': 14}, 'stage': arm, 'parent_sha256': res['parent_sha256'], 'plan_sha256': res['plan_sha256']}, dest)
        write(O / f'V64_4_{arm}_LOSSES.json', losses)
        res['arms'][arm] = {'checkpoint': str(dest), 'checkpoint_sha256': sha(dest), 'steps': len(losses), 'seconds': time.perf_counter() - start, 'mean_losses': {k: statistics.mean((x[k] for x in losses)) for k in losses[0]}, 'evaluation': {}}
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
    res['comparison'] = {k: {'fresh_vs_old': ab.compare(res['arms']['old_data']['evaluation'][k]['records'], res['arms']['fresh_data']['evaluation'][k]['records']), 'fresh_vs_parent': ab.compare(res['baseline'][k]['records'], res['arms']['fresh_data']['evaluation'][k]['records'])} for k in SETS}
    res['status'] = 'COMPLETE_DIAGNOSTIC_NOT_ACCEPTED'
    save()

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    base.selftest()
    p, f, v, s = verify()
    r = {'size': [100, 100], 'targets': [{'id': 'item1', 'cat': 'top', 'bbox': [10, 10, 61, 61], 'pixels': 1500}]}
    need(quality(r, {'item1': {'bounding_box': [10, 10, 60, 60]}}, 'top'), 'QUALITY_GOOD')
    need(not quality(r, {'item1': {'bounding_box': [0, 0, 20, 20]}}, 'top'), 'QUALITY_BAD')
    fresh = [{'anchor': c, 'source': 'DeepFashion2', 'split': 'train', 'image_sha256': f'{c}{i}', 'image': f'{c}{i}', 'pair': f'fresh{c}{i}', 'targets': [{'cat': c}]} for c in CATS[:5] for i in range(FRESH)]
    validate_plan(p, {'fresh': fresh, 'orders': make_schedule(p['train'], fresh)})
    print('V64_4_SELFTEST_PASS')

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    z = H.parent / 'PRD31_1124_V64_4_RESULTS.zip'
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
        {'selftest': selftest, 'prepare': lambda: prepare(Path(x.workspace)), 'train': lambda: train(x.allow_live_gpu, Path(x.workspace)), 'pack': pack}[x.phase]()
    except Exception as e:
        write(O / 'V64_4_BLOCKER.json', {'phase': x.phase, 'error': str(e), 'traceback': traceback.format_exc()})
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L48: Evaluation identity paths must resolve; do not silently discard unknowns.
# Original L59: Old visible training paths/pairs are also excluded from new-data selection.
