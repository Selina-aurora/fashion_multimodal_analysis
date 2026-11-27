# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Frozen license-screened segmentation pilot; preparation is read-only on source data.
GPU stage requires explicit rights/company authorization; never publish automatically."""
import argparse, collections as C, gc, hashlib, io, json, random, statistics, sys, time, traceback, zipfile
from pathlib import Path
from PIL import Image
import v64 as b
import v64_1 as bal
import v65_1 as prior
H = Path(__file__).resolve().parent
R = H / 'reference'
O = H / 'output'
O.mkdir(exist_ok=True)
need, sha, read, write = (b.need, b.sha, b.read, b.write)
MAP = {0: 'top', 1: 'top', 2: 'top', 3: 'outerwear', 4: 'outerwear', 5: 'top', 6: 'pants', 7: 'pants', 8: 'skirt', 9: 'outerwear', 10: 'dress', 12: 'outerwear', **{k: 'accessory' for k in [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 25]}, 23: 'shoe', 24: 'bag'}
RARE = ('shoe', 'bag', 'accessory')
SEED = 20261130
QUOTA = 200
REPLACE = 120

def verify():
    """Validate the inputs or run evidence against the experiment’s declared constraints.

    Returns:
        3-element tuple. See the branches below for exact values."""
    for n, h in read(R / 'v652_lock.json').items():
        need(sha(R / n) == h, 'REFERENCE_DRIFT:' + n)
    p, f, q, _, _ = prior.verify()
    plan = read(R / 'V65_1_PLAN.json')
    report = read(R / 'V65_1_REPORT.json')
    need(sha(R / 'V65_1_PLAN.json') == report['plan_sha256'] and (not report['training_authorized']), 'PLAN_CHAIN')
    a = plan['images']
    need(len(a) == 1204 and all((len({x[k] for x in a}) == 1204 for k in ('image_id', 'image_sha256', 'file_name'))), 'IMAGE_IDENTITY')
    ids = [i for x in a for i in x['annotation_ids']]
    need(len(ids) == len(set(ids)) == 10226, 'ANNOTATION_IDENTITY')
    need(all((x['license'] in (0, 6) for x in a)), 'LICENSE_FILTER')
    need(C.Counter(((x['split'], x['task']) for x in a)) == {('train', 'rare'): 450, ('dev', 'rare'): 120, ('train', 'parts'): 446, ('dev', 'parts'): 188}, 'SPLIT_COUNT')
    return (p, f, plan)

def image_bytes(x, z):
    """Implement the image bytes operation in this experiment.

    Args:
        x: Input to the operation; see its use in the implementation. Accesses: ['source'], ['image_sha256'].
        z: Input to the operation; see its use in the implementation. Accesses: .read.

    Returns:
        `d`. See the branches below for exact values."""
    s = x['source']
    d = Path(s['path']).read_bytes() if 'path' in s else z.read(s['member'])
    need(hashlib.sha256(d).hexdigest() == x['image_sha256'], 'IMAGE_HASH_DRIFT')
    return d

def make_record(x, anns, ap, ah, cache):
    """Implement the make record operation in this experiment.

    Args:
        x: Input to the operation; see its use in the implementation. Accesses: ['size'], ['annotation_ids'], ['image_sha256'], ['anchor'], ['split'].
        anns: Input to the operation; see its use in the implementation.
        ap: Input to the operation; see its use in the implementation.
        ah: Input to the operation; see its use in the implementation.
        cache: Input to the operation; see its use in the implementation.

    Returns:
        2-element tuple. See the branches below for exact values."""
    w, h = x['size']
    targets = []
    unsupported = []
    for aid in x['annotation_ids']:
        a = anns[aid]
        need(int(a['image_id']) == x['image_id'], 'INSTANCE_BINDING')
        c = int(a['category_id'])
        if c >= 27:
            continue
        if c not in MAP:
            unsupported.append(c)
            continue
        m = b.decode(a['segmentation'], w, h)
        need(m.shape == (h, w) and m.any(), 'MASK_EMPTY')
        box = b.maskbox(m)
        targets.append({'id': str(aid), 'cat': MAP[c], 'seg': a['segmentation'], 'bbox': box, 'pixels': int(m.sum())})
    if unsupported:
        return (None, 'unsupported_main_category')
    if not any((t['cat'] == x['anchor'] for t in targets)):
        return (None, 'anchor_missing')
    return ({'image': str(cache / x['file_name']), 'image_sha256': x['image_sha256'], 'annotation': str(ap), 'annotation_sha256': ah, 'source': 'Fashionpedia_train', 'anchor': x['anchor'], 'split': x['split'], 'size': [w, h], 'targets': targets, 'pair': None, 'license': x['license'], 'image_id': x['image_id']}, None)

def schedule(old, fresh):
    """Construct the experiment’s sampling or training schedule.

    Args:
        old: Input to the operation; see its use in the implementation.
        fresh: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    rng = random.Random(SEED)
    order = bal.schedule(old, QUOTA, SEED)
    pools = {c: [i for i, r in enumerate(fresh) if r['anchor'] == c] for c in RARE}
    need(all((len(v) >= REPLACE for v in pools.values())), 'RARE_QUOTA_AFTER_QC')
    for v in pools.values():
        rng.shuffle(v)
    counts = C.Counter()
    out = {'old': [], 'fresh': []}
    for z in order:
        c = z['anchor']
        a = {'pool': 'old', 'idx': z['idx'], 'anchor': c, 'flip': rng.random() < 0.5}
        d = dict(a)
        if c in RARE and counts[c] < REPLACE:
            d.update(pool='fresh', idx=pools[c][counts[c]])
            counts[c] += 1
        out['old'].append(a)
        out['fresh'].append(d)
    return out

def prepare():
    """Prepare the experiment inputs and output artifacts before the requested phase."""
    p, f, plan = verify()
    need(not (O / 'V65_2_PLAN.json').exists(), 'PLAN_EXISTS_PRESERVE')
    ap = Path(plan['annotation_path'])
    ah = sha(ap)
    need(ah == plan['annotation_sha256'], 'SOURCE_ANNOTATION_DRIFT')
    d = read(ap)
    anns = {int(a['id']): a for a in d['annotations']}
    ims = {int(a['id']): a for a in d['images']}
    cats = {int(a['id']): a['name'] for a in d['categories']}
    cache = O / 'image_cache'
    cache.mkdir(exist_ok=True)
    need(cats[23] == 'shoe' and cats[24] == 'bag, wallet' and (len(cats) == 46), 'ONTOLOGY_DRIFT')
    rare = {'train': [], 'dev': []}
    skips = C.Counter()
    part_counts = {s: C.Counter() for s in rare}
    attr = {s: C.Counter() for s in rare}
    parent_diag = C.Counter()
    checked = 0
    with zipfile.ZipFile(plan['source_archive']) as z:
        for x in plan['images']:
            im = ims[x['image_id']]
            need(im['license'] == x['license'] and Path(im['file_name']).name == x['file_name'], 'SOURCE_IDENTITY')
            raw = image_bytes(x, z)
            with Image.open(io.BytesIO(raw)) as pic:
                need(pic.size == tuple(x['size']), 'IMAGE_SIZE')
                pic.verify()
            checked += 1
            w, h = x['size']
            parts = []
            garments = []
            for aid in x['annotation_ids']:
                a = anns[aid]
                need(int(a['image_id']) == x['image_id'], 'ANNOTATION_BINDING')
                cid = int(a['category_id'])
                m = b.decode(a['segmentation'], w, h)
                need(m.shape == (h, w) and m.any(), 'MASK_INVALID')
                attr[x['split']].update(set(map(int, a.get('attribute_ids', []))))
                if cid >= 27:
                    part_counts[x['split']][cats[cid]] += 1
                    parts.append((aid, m > 0))
                elif cid <= 12:
                    garments.append((aid, m > 0))
            for aid, m in parts:
                candidates = [i for i, g in garments if (m & g).sum() / m.sum() >= 0.8]
                parent_diag['no_candidate' if not candidates else 'unique_candidate' if len(candidates) == 1 else 'ambiguous'] += 1
            if x['task'] != 'rare':
                continue
            row, reason = make_record(x, anns, ap, ah, cache)
            if reason:
                skips[x['split'] + '/' + reason] += 1
                continue
            dest = Path(row['image'])
            need(dest.parent == cache, 'UNSAFE_FILENAME')
            if dest.exists():
                need(sha(dest) == x['image_sha256'], 'CACHE_DRIFT')
            else:
                dest.write_bytes(raw)
            rare[x['split']].append(row)
    need(checked == 1204, 'COUNT_DRIFT')
    need(not {r['image_sha256'] for r in rare['train']} & {r['image_sha256'] for r in rare['dev']}, 'SPLIT_LEAK')
    need(all((any((r['anchor'] == c for r in rare['dev'])) for c in RARE)), 'DEV_CLASS_MISSING')
    q = schedule(p['train'], rare['train'])
    payload = {'source_plan_sha256': sha(R / 'V65_1_PLAN.json'), 'parent_sha256': read(R / 'V64_1_SUMMARY.json')['arms']['balanced']['checkpoint_sha256'], 'rare': rare, 'orders': q, 'publish_allowed': False, 'training_authorized': False}
    write(O / 'V65_2_PLAN.json', payload)
    write(O / 'V65_2_PREP.json', {'status': 'READY_AWAITING_DATA_AUTHORIZATION', 'plan_sha256': sha(O / 'V65_2_PLAN.json'), 'checked_images': checked, 'rare_images': {s: len(v) for s, v in rare.items()}, 'rare_anchors': {s: dict(C.Counter((r['anchor'] for r in v))) for s, v in rare.items()}, 'rare_targets': {s: dict(C.Counter((t['cat'] for r in v for t in r['targets']))) for s, v in rare.items()}, 'skips': dict(skips), 'part_counts': {s: dict(v) for s, v in part_counts.items()}, 'parent_geometry_diagnostic_not_gt': dict(parent_diag), 'attribute_positive_counts': {s: dict(v) for s, v in attr.items()}, 'steps_per_arm': len(q['old']), 'fresh_replacements': sum((x['pool'] == 'fresh' for x in q['fresh'])), 'training_authorized': False, 'publish_allowed': False})
    print('READY_AWAITING_DATA_AUTHORIZATION', {s: len(v) for s, v in rare.items()}, flush=True)

def train(ws, allow, authorized):
    """Run the declared training procedure and record its results.

    Args:
        ws: Input to the operation; see its use in the implementation.
        allow: Input to the operation; see its use in the implementation.
        authorized: Input to the operation; see its use in the implementation."""
    need(allow and authorized, 'GPU_AND_COMPANY_DATA_AUTHORIZATION_REQUIRED')
    p, f, _ = verify()
    q = read(O / 'V65_2_PLAN.json')
    need(sha(O / 'V65_2_PLAN.json') == read(O / 'V65_2_PREP.json')['plan_sha256'] and q['orders'] == schedule(p['train'], q['rare']['train']), 'PLAN_DRIFT')
    need(not any(O.glob('checkpoint*.pth')), 'CHECKPOINT_EXISTS_PRESERVE')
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
    need({int(k): v for k, v in ID_TO_CLASS.items()} == {v: k for k, v in b.CID.items()}, 'CLASS_MAP_DRIFT')
    a = read(R / 'V64_1_SUMMARY.json')['arms']['balanced']
    ck = Path(a['checkpoint'])
    need(sha(ck) == a['checkpoint_sha256'] == q['parent_sha256'], 'CHECKPOINT_DRIFT')
    cp = torch.load(ck, map_location='cpu', weights_only=False)
    need(cp['stage'] == 'balanced' and [cp['args']['min_size'], cp['args']['max_size']] == [640, 1024], 'CHECKPOINT_PROVENANCE')
    data = {'rare_dev': q['rare']['dev'], 'new_dev': p['new_dev'], 'legacy_dev': p['legacy_dev']}
    checked = set()
    for r in p['train'] + q['rare']['train'] + [x for v in data.values() for x in v]:
        need(sha(r['image']) == r['image_sha256'], 'IMAGE_DRIFT')
        ap = r['annotation']
        if ap not in checked:
            need(sha(ap) == r['annotation_sha256'], 'ANNOTATION_DRIFT')
            checked.add(ap)
    result = {'status': 'RUNNING', 'publish_allowed': False, 'data_authorization_user_attested': True, 'plan_sha256': sha(O / 'V65_2_PLAN.json'), 'parent_sha256': q['parent_sha256'], 'device': torch.cuda.get_device_name(), 'torch': torch.__version__, 'torchvision': torchvision.__version__, 'baseline': {}, 'arms': {}}

    def save():
        """Implement the save operation in this experiment."""
        write(O / 'V65_2_SUMMARY.json', result)

    def build():
        """Implement the build operation in this experiment.

        Returns:
            result of m.cuda. See the branches below for exact values."""
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        m = build_evaluation_model(640, 1024)
        m.load_state_dict(cp['model_state_dict'], strict=True)
        return m.cuda()
    m = build()
    save()
    for k, v in data.items():
        result['baseline'][k] = b.evaluate(m, v, torch, predict_timed)
        save()
    del m
    gc.collect()
    torch.cuda.empty_cache()
    for arm, order in q['orders'].items():
        m = build()
        m.train()
        for mod in m.modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                mod.eval()
        opt = torch.optim.SGD([{'params': [x for n, x in m.named_parameters() if x.requires_grad and n.startswith('backbone.')], 'lr': 5e-05}, {'params': [x for n, x in m.named_parameters() if x.requires_grad and (not n.startswith('backbone.'))], 'lr': 0.00025}], momentum=0.9, weight_decay=0.0005)
        losses = []
        start = time.perf_counter()
        for i, z in enumerate(order):
            r = (p['train'] if z['pool'] == 'old' else q['rare']['train'])[z['idx']]
            with Image.open(r['image']) as im:
                x = F.to_tensor(im.convert('RGB'))
            aa, bb, cc = b.target_arrays(r)
            y = {'boxes': torch.from_numpy(bb), 'labels': torch.from_numpy(cc), 'masks': torch.from_numpy(aa.copy())}
            if z['flip']:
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
            losses.append({k: float(t.detach().cpu()) for k, t in l.items()})
            if (i + 1) % 200 == 0:
                print(arm, i + 1, '/', len(order), flush=True)
        dest = O / f'checkpoint_v65_2_{arm}.pth'
        torch.save({'model_state_dict': m.state_dict(), 'args': {'min_size': 640, 'max_size': 1024}, 'stage': arm, 'parent_sha256': q['parent_sha256'], 'plan_sha256': result['plan_sha256']}, dest)
        write(O / f'V65_2_{arm}_LOSSES.json', losses)
        result['arms'][arm] = {'checkpoint': str(dest), 'checkpoint_sha256': sha(dest), 'steps': len(losses), 'seconds': time.perf_counter() - start, 'evaluation': {}}
        save()
        del opt
        for k, v in data.items():
            result['arms'][arm]['evaluation'][k] = b.evaluate(m, v, torch, predict_timed)
            save()
        del m
        gc.collect()
        torch.cuda.empty_cache()
    result['status'] = 'COMPLETE_DIAGNOSTIC_NOT_ACCEPTED'
    save()

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    p, f, plan = verify()
    b.selftest()
    x = {'size': [8, 8], 'annotation_ids': [1, 2], 'image_id': 3, 'anchor': 'shoe', 'split': 'train', 'file_name': 'a.jpg', 'image_sha256': 'x', 'license': 0}
    a = {1: {'image_id': 3, 'category_id': 23, 'segmentation': [[1, 1, 5, 1, 5, 5, 1, 5]]}, 2: {'image_id': 3, 'category_id': 31, 'segmentation': [[1, 1, 3, 1, 3, 3, 1, 3]]}}
    r, e = make_record(x, a, Path('a.json'), 'h', Path('/tmp'))
    need(e is None and len(r['targets']) == 1 and (r['targets'][0]['cat'] == 'shoe'), 'MAP_TEST')
    a[2]['category_id'] = 11
    need(make_record(x, a, Path('a.json'), 'h', Path('/tmp'))[1] == 'unsupported_main_category', 'UNSUPPORTED_TEST')
    q = schedule(p['train'], [{'anchor': c} for c in RARE for _ in range(150)])
    need(len(q['old']) == len(q['fresh']) == 1600 and sum((x['pool'] == 'fresh' for x in q['fresh'])) == 360, 'SCHEDULE_TEST')
    print('V65_2_SELFTEST_PASS')

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    z = H.parent / 'PRD31_1124_V65_2_RESULTS.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
        for x in sorted(O.glob('*.json')):
            f.write(x, x.relative_to(H))
        f.write(R / 'v652_lock.json', 'reference/v652_lock.json')
    with zipfile.ZipFile(z) as f:
        need(f.testzip() is None, 'ZIP_CRC')
    print(z)
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--phase', required=True, choices=['selftest', 'prepare', 'train', 'pack'])
    a.add_argument('--workspace', default='/workspace')
    a.add_argument('--allow-live-gpu', action='store_true')
    a.add_argument('--confirm-data-authorization', action='store_true')
    x = a.parse_args()
    try:
        {'selftest': selftest, 'prepare': prepare, 'train': lambda: train(Path(x.workspace), x.allow_live_gpu, x.confirm_data_authorization), 'pack': pack}[x.phase]()
    except Exception as e:
        write(O / 'V65_2_BLOCKER.json', {'phase': x.phase, 'error': str(e), 'traceback': traceback.format_exc()})
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L12: Native category mapping. Exclude whole images with unsupported main items instead of silently making them background.
# Original L57: Spatial coverage only, never treated as human-confirmed parent assignment.
