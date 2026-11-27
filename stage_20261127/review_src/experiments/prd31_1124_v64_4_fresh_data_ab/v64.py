# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""V64 one-epoch supervised pilot. New DF2 + only historical FP replay, no Core training."""
import argparse, collections, csv, hashlib, json, math, random, statistics, sys, time, zipfile, re
from pathlib import Path
import numpy as np
from PIL import Image
from gt_recovery import decode, DF2, selftest as gt_test
H = Path(__file__).resolve().parent
R = H / 'reference'
O = H / 'output'
O.mkdir(exist_ok=True)
CATS = ['top', 'pants', 'skirt', 'outerwear', 'dress', 'shoe', 'bag', 'accessory']
CID = {c: i + 1 for i, c in enumerate(CATS)}
SEED = 20261124
QTRAIN = 200
QDEV = 40

def need(x, msg):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        msg: Input to the operation; see its use in the implementation.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not x:
        raise RuntimeError(msg)

def sha(p):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        p: Local path or input record, as used below.

    Returns:
        result of h.hexdigest. See the branches below for exact values."""
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def read(p):
    """Load the recorded JSON artifact from its specified path.

    Args:
        p: Local path or input record, as used below.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write(p, v):
    """Persist the supplied artifact according to this experiment’s output format.

    Args:
        p: Local path or input record, as used below.
        v: Input to the operation; see its use in the implementation."""
    Path(p).write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')

def rows(p):
    """Read tabular records from the specified CSV input.

    Args:
        p: Local path or input record, as used below.

    Returns:
        result of list. See the branches below for exact values."""
    with Path(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def lock():
    """Implement the lock operation in this experiment."""
    for n, s in read(R / 'lock.json').items():
        need(sha(R / n) == s, 'REFERENCE_DRIFT:' + n)

def resolve(p, root):
    """Resolve the supplied identity or request according to local constraints.

    Args:
        p: Local path or input record, as used below.
        root: Input to the operation; see its use in the implementation.

    Returns:
        result of (q if q.is_absolute() else root / q).resolve. See the branches below for exact values."""
    q = Path(p)
    return (q if q.is_absolute() else root / q).resolve()

def pair_of(p, ws):
    """Implement the pair of operation in this experiment.

    Args:
        p: Local path or input record, as used below. Accesses: .as_posix, .stem.
        ws: Input to the operation; see its use in the implementation.

    Returns:
        None, result of pair_key. See the branches below for exact values."""
    p = Path(p)
    if 'fashion_data/raw/train/train/image/' not in p.as_posix():
        return None
    a = ws / 'fashion_data/raw/train/train/annos' / f'{p.stem}.json'
    need(a.is_file(), 'DF2_ANNOTATION_MISSING:' + str(a))
    return pair_key(read(a))

def pair_key(d):
    """Implement the pair key operation in this experiment.

    Args:
        d: Input to the operation; see its use in the implementation. Accesses: .get.

    Returns:
        result of str. See the branches below for exact values."""
    p = d.get('pair_id')
    need(p is not None and str(p).strip() not in ('', '0', '-1', 'None'), 'MISSING_PAIR_ID')
    return str(p)

def maskbox(a):
    """Implement the maskbox operation in this experiment.

    Args:
        a: Parsed configuration or first operand, as used below.

    Returns:
        list. See the branches below for exact values."""
    y, x = np.nonzero(a)
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]

def items_df2(d):
    """Implement the items df2 operation in this experiment.

    Args:
        d: Input to the operation; see its use in the implementation. Accesses: .items.

    Returns:
        `out`. See the branches below for exact values.

    Raises:
        ValueError: When its explicit validation branch is reached."""
    out = []
    for k, v in sorted(d.items()):
        if not re.fullmatch('item\\d+', k) or not isinstance(v, dict):
            continue
        cat = DF2.get(int(v.get('category_id', -1)))
        if cat is None:
            raise ValueError('UNMAPPED_DF2_ITEM')
        out.append((k, cat, v['segmentation']))
    need(out, 'NO_SUPPORTED_ITEMS')
    return out

def record(im, ap, ident, items, anchor, split, pair=None, annotation_sha=None):
    """Implement the record operation in this experiment.

    Args:
        im: Image input.
        ap: Input to the operation; see its use in the implementation.
        ident: Input to the operation; see its use in the implementation.
        items: Input to the operation; see its use in the implementation.
        anchor: Input to the operation; see its use in the implementation.
        split: Input to the operation; see its use in the implementation.
        pair: Input to the operation; see its use in the implementation.
        annotation_sha: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""
    with Image.open(im) as img:
        w, h = img.size
    ts = []
    for k, c, s in items:
        a = decode(s, w, h)
        b = maskbox(a)
        need(b[2] > b[0] and b[3] > b[1], 'BAD_MASK_BOX')
        ts.append({'id': str(k), 'cat': c, 'seg': s, 'bbox': b, 'pixels': int(a.sum())})
    need(len({x['id'] for x in ts}) == len(ts), 'DUPLICATE_INSTANCE')
    return {'image': str(im), 'image_sha256': sha(im), 'annotation': str(ap), 'annotation_sha256': annotation_sha or sha(ap), 'source': ident, 'anchor': anchor, 'split': split, 'pair': pair, 'size': [w, h], 'targets': ts}

def prepare(ws):
    """Prepare the experiment inputs and output artifacts before the requested phase.

    Args:
        ws: Input to the operation; see its use in the implementation."""
    lock()
    f = read(R / 'frozen.json')
    ex = read(R / 'exclusions.json')
    root = ws / 'fashion_multimodal_analysis'
    cfg = root / 'configs'
    raw = ws / 'fashion_data/raw/train/train'
    fp = ws / 'fashion_data/raw/fashionpedia/annotations/instances_attributes_val2020.json'
    legacy = cfg / 'prd_8class_train_v5_no_jumpsuit619_20261008.csv'
    val = cfg / 'prd_8class_val_v2_full_targets.csv'
    core = root / 'benchmark/prd_3_1_v1/manifests/segmentation_test_v1.csv'
    need(sha(legacy) == f['legacy_manifest_sha256'], 'LEGACY_MANIFEST_DRIFT')
    need(sha(core) == f['core_manifest_sha256'], 'CORE_MANIFEST_DRIFT')
    need(val.is_file(), 'LEGACY_VAL_MISSING')
    need(sha(fp) == f['fp_annotation_sha256'], 'FP_ANNOTATION_DRIFT')
    protected_paths = {str(Path(p).resolve()) for p in ex['paths']}
    protected_hash = set(ex['hashes'])
    protected_pairs = set()
    missing = []
    for r in f['core_rows']:
        protected_paths.add(str(Path(r['image']).resolve()))
        protected_hash.add(r['image_sha256'])
    ep = sorted(set([val, core, *cfg.glob('*val*.csv'), *cfg.glob('*test*.csv'), *(root / 'benchmark').glob('**/manifests/*.csv')]))
    for p in ep:
        for r in rows(p):
            v = r.get('source_image') or r.get('image_path')
            if not v:
                continue
            im = resolve(v, root)
            protected_paths.add(str(im))
            if im.is_file():
                protected_hash.add(sha(im))
            else:
                missing.append(str(im))
    for p in protected_paths:
        try:
            k = pair_of(p, ws)
            if k:
                protected_pairs.add(k)
        except Exception:
            missing.append(p)
    for r in f['core_rows']:
        need(sha(r['image']) == r['image_sha256'], 'CORE_IMAGE_DRIFT')
        need(sha(r['gt_provenance']['annotation_path']) == r['gt_provenance']['annotation_sha256'], 'CORE_ANNOTATION_DRIFT')
    need(not missing, 'PROTECTED_IMAGE_OR_PAIR_UNRESOLVED:' + str(len(missing)) + ' sample=' + str(missing[:3]))
    fpdata = read(fp)
    fa = {int(a['id']): a for a in fpdata['annotations']}
    fi = {int(a['id']): a for a in fpdata['images']}
    need(len(fa) == len(fpdata['annotations']), 'FP_DUP_IDS')
    fp_hash = sha(fp)
    alltrain_paths = set()
    alltrain_hash = set()
    alltrain_pairs = set()
    for p in sorted(cfg.glob('*train*.csv')):
        for r in rows(p):
            v = r.get('source_image')
            if not v:
                continue
            im = resolve(v, root)
            alltrain_paths.add(str(im))
            if im.is_file():
                alltrain_hash.add(sha(im))
            if 'fashion_data/raw/train/train/image/' in im.as_posix():
                try:
                    alltrain_pairs.add(pair_of(im, ws))
                except Exception:
                    pass
    groups = collections.defaultdict(list)
    for r in rows(legacy):
        groups[str(resolve(r['source_image'], root))].append(r)
    need(len(groups) == 619 and sum(map(len, groups.values())) == 2282, 'LEGACY_COUNT_DRIFT')
    replay = []
    legacy_skips = []
    seen = set()
    seen_pairs = set()

    def load_old(group, split):
        """Implement the load old operation in this experiment.

        Args:
            group: Input to the operation; see its use in the implementation. Accesses: [0].
            split: Input to the operation; see its use in the implementation.

        Returns:
            result of record. See the branches below for exact values.

        Raises:
            ValueError: When its explicit validation branch is reached."""
        im = Path(group[0]['source_image'])
        im = resolve(im, root)
        ds = group[0]['source_dataset']
        its = []
        pair = None
        if ds == 'DeepFashion2':
            ap = raw / 'annos' / f'{im.stem}.json'
            d = read(ap)
            pair = pair_key(d)
            for r in group:
                k = r['annotation_ref']
                v = d[k]
                c = DF2[int(v['category_id'])]
                need(c == r['garment_category'] and int(r['source_category_id']) == int(v['category_id']), 'LEGACY_DF2_MAP_DRIFT')
                its.append((k, c, v['segmentation']))
        elif ds == 'Fashionpedia':
            ap = fp
            for r in group:
                k = int(r['annotation_ref'])
                a = fa[k]
                info = fi[int(a['image_id'])]
                need(Path(info['file_name']).name == im.name and int(r['source_category_id']) == int(a['category_id']), 'FP_ID_DRIFT')
                need(r['garment_category'] in CID, 'FP_CLASS')
                its.append((k, r['garment_category'], a['segmentation']))
        else:
            raise ValueError('UNSUPPORTED_LEGACY_SOURCE')
        return record(im, ap, ds, its, 'legacy', split, pair, fp_hash if ds == 'Fashionpedia' else None)
    for p, g in sorted(groups.items()):
        try:
            r = load_old(g, 'train')
            need(r['image_sha256'] not in protected_hash and p not in protected_paths and (not r['pair'] or r['pair'] not in protected_pairs), 'PROTECTED_LEGACY_IMAGE_OR_PAIR')
            need(r['image_sha256'] not in seen, 'DUPLICATE_LEGACY_HASH')
            seen.add(r['image_sha256'])
            if r['pair']:
                seen_pairs.add(r['pair'])
            replay.append(r)
        except Exception as e:
            legacy_skips.append({'image': p, 'reason': str(e)})
    counts = collections.Counter((t['cat'] for r in replay for t in r['targets']))
    need(len(replay) >= 450 and all((counts[c] >= 30 for c in CATS)), 'LEGACY_REPLAY_INSUFFICIENT:' + str(counts))
    new = []
    dev = []
    rng = random.Random(SEED)
    files = sorted((raw / 'annos').glob('*.json'))
    rng.shuffle(files)
    quota = {s: collections.Counter() for s in ['dev', 'train']}
    skips = collections.Counter()
    scanned = 0
    for ap in files:
        if all((quota[s][c] >= q for s, q in [('dev', QDEV), ('train', QTRAIN)] for c in CATS[:5])):
            break
        scanned += 1
        try:
            im = raw / 'image' / f'{ap.stem}.jpg'
            p = str(im.resolve())
            if p in protected_paths or p in alltrain_paths:
                continue
            d = read(ap)
            pair = pair_key(d)
            if pair in protected_pairs or pair in seen_pairs or pair in alltrain_pairs:
                continue
            its = items_df2(d)
            cats = set((t[1] for t in its))
            split = 'dev' if any((quota['dev'][c] < QDEV for c in CATS[:5])) else 'train'
            q = QDEV if split == 'dev' else QTRAIN
            eligible = [c for c in CATS[:5] if c in cats and quota[split][c] < q]
            if not eligible:
                continue
            anchor = min(eligible, key=lambda c: (quota[split][c], CATS.index(c)))
            r = record(im, ap, 'DeepFashion2', its, anchor, split, pair)
            if r['image_sha256'] in protected_hash | alltrain_hash | seen:
                continue
            seen.add(r['image_sha256'])
            seen_pairs.add(pair)
            quota[split][anchor] += 1
            (dev if split == 'dev' else new).append(r)
        except Exception as e:
            skips[type(e).__name__] += 1
    need(len(new) == QTRAIN * 5 and len(dev) == QDEV * 5, 'NEW_QUOTA_INCOMPLETE:' + str(quota))
    legacyval = []
    vg = collections.defaultdict(list)
    for r in rows(val):
        vg[str(resolve(r['source_image'], root))].append(r)
    for g in vg.values():
        legacyval.append(load_old(g, 'legacy_dev'))
    need(len(legacyval) == 32 and sum((len(r['targets']) for r in legacyval)) == 88, 'LEGACY_VAL_COUNT_DRIFT')
    train = replay + new
    need(not {r['image_sha256'] for r in train} & {r['image_sha256'] for r in dev + legacyval}, 'TRAIN_DEV_HASH_OVERLAP')
    need(not {r['pair'] for r in train if r['pair']} & {r['pair'] for r in dev + legacyval if r['pair']}, 'TRAIN_DEV_PAIR_OVERLAP')
    plan = {'status': 'READY_DIAGNOSTIC_TRAINING', 'seed': SEED, 'reference_lock_sha256': sha(R / 'lock.json'), 'train': train, 'new_dev': dev, 'legacy_dev': legacyval, 'checkpoint': f['checkpoint'], 'legacy_manifest_sha256': sha(legacy), 'val_manifest_sha256': sha(val), 'publish_allowed': False}
    write(O / 'V64_PLAN.json', plan)
    report = {'status': plan['status'], 'train_images': len(train), 'legacy_replay_images': len(replay), 'new_train_images': len(new), 'new_dev_images': len(dev), 'legacy_dev_images': len(legacyval), 'legacy_skips': legacy_skips, 'new_anchor_counts': {s: dict(x) for s, x in quota.items()}, 'train_instances': dict(collections.Counter((t['cat'] for r in train for t in r['targets']))), 'protected_hash_count': len(protected_hash), 'protected_pair_count': len(protected_pairs), 'protected_manifest_paths': [str(p) for p in ep], 'candidate_annotations_scanned': scanned, 'candidate_errors': dict(skips), 'plan_sha256': sha(O / 'V64_PLAN.json'), 'note': 'New dev excludes visible prior train and known eval; not independently proven unseen to all historical checkpoints. FP replay only from historical training manifest; no new FP val use.'}
    write(O / 'V64_PREP.json', report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('legacy_skips', 'protected_manifest_paths')}, ensure_ascii=False), flush=True)

def target_arrays(r):
    """Implement the target arrays operation in this experiment.

    Args:
        r: Input to the operation; see its use in the implementation. Accesses: ['size'], ['targets'].

    Returns:
        3-element tuple. See the branches below for exact values."""
    w, h = r['size']
    a = np.stack([decode(t['seg'], w, h) for t in r['targets']])
    b = np.array([maskbox(x) for x in a], dtype=np.float32)
    need(np.array_equal(b, np.array([t['bbox'] for t in r['targets']])), 'MASK_BOX_DRIFT')
    return (a, b, np.array([CID[t['cat']] for t in r['targets']], dtype=np.int64))

def boxiou(a, b):
    """Compute box intersection-over-union for the supplied coordinates.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: [2], [0], [3], [1].
        b: Second operand or bounding-box input, as used below. Accesses: [2], [0], [3], [1].

    Returns:
        computed result. See the branches below for exact values."""
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u else 0.0

def evaluate(m, data, torch, predict):
    """Evaluate the specified candidate using the current experiment’s metric definitions.

    Args:
        m: Failure message or metric input, as used below. Accesses: .eval.
        data: Input to the operation; see its use in the implementation. Accesses: [0].
        torch: Input to the operation; see its use in the implementation. Accesses: .device.
        predict: Input to the operation; see its use in the implementation.

    Returns:
        mapping. See the branches below for exact values."""
    m.eval()
    rec = []
    lat = []
    device = torch.device('cuda')
    with Image.open(data[0]['image']) as im:
        first = im.convert('RGB')
    for _ in range(10):
        predict(first, m, device, 0.4, 0.5)
    for r in data:
        with Image.open(r['image']) as im:
            im = im.convert('RGB')
        a, b, c = target_arrays(r)
        boxes, labels, scores, masks, ms = predict(im, m, device, 0.4, 0.5)
        lat.append(ms)
        avail = set(range(len(c)))
        matched = {}
        for j in sorted(range(len(scores)), key=lambda k: (-scores[k], k)):
            if not avail:
                break
            i = max(sorted(avail), key=lambda k: boxiou(boxes[j], b[k]))
            v = boxiou(boxes[j], b[i])
            if v >= 0.5:
                matched[i] = j
                avail.remove(i)
        for i, t in enumerate(r['targets']):
            j = matched.get(i)
            ok = j is not None and labels[j] == c[i]
            mi = 0.0
            if ok:
                pm = np.asarray(masks[j]) > 0
                g = a[i] > 0
                mi = float(np.logical_and(pm, g).sum() / np.logical_or(pm, g).sum())
            rec.append({'image_sha256': r['image_sha256'], 'instance': t['id'], 'category': t['cat'], 'localized': j is not None, 'correct': bool(ok), 'mask_iou': mi})

    def summ(rr):
        """Implement the summ operation in this experiment.

        Args:
            rr: Evaluation or output records.

        Returns:
            mapping. See the branches below for exact values."""
        n = len(rr)
        v = [r['mask_iou'] for r in rr if r['correct']]
        return {'n': n, 'tp': len(v), 'recall': len(v) / n, 'bbox_recall': sum((r['localized'] for r in rr)) / n, 'matched_mask_iou': statistics.mean(v) if v else None, 'all_gt_iou': sum(v) / n}
    return {'overall': summ(rec), 'per_class': {c: summ([r for r in rec if r['category'] == c]) for c in CATS if any((r['category'] == c for r in rec))}, 'mean_ms': statistics.mean(lat), 'p95_ms': sorted(lat)[math.ceil(0.95 * len(lat)) - 1], 'records': rec, 'timing': lat}

def train(allow):
    """Run the declared training procedure and record its results.

    Args:
        allow: Input to the operation; see its use in the implementation."""
    lock()
    need(allow, 'EXPLICIT_GPU_TRAIN_PERMISSION_REQUIRED')
    p = read(O / 'V64_PLAN.json')
    need(p['status'] == 'READY_DIAGNOSTIC_TRAINING' and p['reference_lock_sha256'] == sha(R / 'lock.json') and (sha(O / 'V64_PLAN.json') == read(O / 'V64_PREP.json')['plan_sha256']), 'PLAN_DRIFT')
    need(not (O / 'checkpoint_v64_epoch01.pth').exists(), 'CHECKPOINT_EXISTS_PRESERVE')
    import torch
    from torchvision.transforms import functional as F
    need(torch.cuda.is_available(), 'CUDA_REQUIRED')
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    random.seed(SEED)
    sys.path.insert(0, '/workspace/PRD32_NEW100_FRESH_E2E_DEV_RUN_V9')
    import common_v9 as cv
    config = read(R / 'frozen.json')['config']
    need(sha(cv.__file__) == config['common_v9_sha256'] and cv.MODEL_FACTORY_SHA == config['source_factory_sha256'], 'FACTORY_DRIFT')
    cv.check_v5()
    sys.path.insert(0, str(cv.SRC))
    from fashion_multimodal_analysis.segmentation.modeling import build_evaluation_model
    from fashion_multimodal_analysis.evaluation.runtime import predict_timed
    from fashion_multimodal_analysis.common.schema import ID_TO_CLASS
    need({int(k): v for k, v in ID_TO_CLASS.items()} == {v: k for k, v in CID.items()}, 'CLASS_MAP_DRIFT')
    ck = Path(p['checkpoint']['paths'][0])
    need(sha(ck) == p['checkpoint']['sha256'], 'CHECKPOINT_DRIFT')
    cp = torch.load(ck, map_location='cpu', weights_only=False)
    args = cp.get('args', {})
    mi = int(args.get('min_size', 640))
    ma = int(args.get('max_size', 1024))
    m = build_evaluation_model(mi, ma)
    m.load_state_dict(cp['model_state_dict'], strict=True)
    del cp
    m = m.cuda()
    checked = set()
    for r in p['train'] + p['new_dev'] + p['legacy_dev']:
        need(sha(r['image']) == r['image_sha256'], 'IMAGE_DRIFT')
        if r['annotation'] not in checked:
            need(sha(r['annotation']) == r['annotation_sha256'], 'ANNOTATION_DRIFT')
            checked.add(r['annotation'])
    result = {'status': 'BASELINE_RUNNING', 'device': torch.cuda.get_device_name(), 'torch': torch.__version__, 'plan_sha256': sha(O / 'V64_PLAN.json'), 'checkpoint_sha256': sha(ck), 'baseline': {}, 'candidate': {}, 'publish_allowed': False}
    write(O / 'V64_TRAIN_SUMMARY.json', result)
    for s in ('new_dev', 'legacy_dev'):
        result['baseline'][s] = evaluate(m, p[s], torch, predict_timed)
    write(O / 'V64_TRAIN_SUMMARY.json', result)
    m.train()
    for mod in m.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.eval()
    params = [{'params': [v for n, v in m.named_parameters() if v.requires_grad and n.startswith('backbone.')], 'lr': 0.0001}, {'params': [v for n, v in m.named_parameters() if v.requires_grad and (not n.startswith('backbone.'))], 'lr': 0.0005}]
    opt = torch.optim.SGD(params, momentum=0.9, weight_decay=0.0005)
    order = list(p['train'])
    rng = random.Random(SEED)
    rare = [r for r in order if r['anchor'] == 'legacy' and any((t['cat'] in ('bag', 'accessory') for t in r['targets']))]
    rng.shuffle(rare)
    extra = rare[:150]
    order += extra
    rng.shuffle(order)
    result['extra_rare_replay_images'] = len(extra)
    result['train_image_presentations'] = len(order)
    losses = []
    start = time.perf_counter()
    for i, r in enumerate(order):
        with Image.open(r['image']) as im:
            x = F.to_tensor(im.convert('RGB'))
        a, b, c = target_arrays(r)
        y = {'boxes': torch.from_numpy(b), 'labels': torch.from_numpy(c), 'masks': torch.from_numpy(a.copy())}
        if rng.random() < 0.5:
            x = x.flip(-1)
            y['masks'] = y['masks'].flip(-1)
            b2 = y['boxes'].clone()
            b2[:, 0] = x.shape[-1] - y['boxes'][:, 2]
            b2[:, 2] = x.shape[-1] - y['boxes'][:, 0]
            y['boxes'] = b2
        opt.zero_grad(set_to_none=True)
        l = m([x.cuda()], [{k: v.cuda() for k, v in y.items()}])
        loss = sum(l.values())
        need(torch.isfinite(loss).item(), 'NONFINITE_LOSS')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0)
        opt.step()
        losses.append({k: float(v.detach().cpu()) for k, v in l.items()})
        if (i + 1) % 100 == 0:
            print('V64 train', i + 1, '/', len(order), 'loss', float(loss.detach().cpu()), flush=True)
    dest = O / 'checkpoint_v64_epoch01.pth'
    need(not dest.exists(), 'CHECKPOINT_EXISTS_PRESERVE')
    torch.save({'model_state_dict': m.state_dict(), 'args': {'min_size': mi, 'max_size': ma}, 'epoch': 1, 'parent_sha256': result['checkpoint_sha256'], 'plan_sha256': result['plan_sha256']}, dest)
    result.update(candidate_checkpoint=str(dest), candidate_checkpoint_sha256=sha(dest), train_seconds=time.perf_counter() - start, train_steps=len(losses), mean_losses={k: statistics.mean((v[k] for v in losses)) for k in losses[0]}, status='TRAINED_EVALUATING')
    write(O / 'V64_TRAIN_SUMMARY.json', result)
    write(O / 'V64_LOSSES.json', losses)
    for s in ('new_dev', 'legacy_dev'):
        result['candidate'][s] = evaluate(m, p[s], torch, predict_timed)
    result['status'] = 'COMPLETE_DIAGNOSTIC_NOT_ACCEPTED'
    write(O / 'V64_TRAIN_SUMMARY.json', result)
    print('V64 finished', result['candidate_checkpoint_sha256'], flush=True)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    lock()
    gt_test()
    a = decode([[1, 1, 4, 1, 4, 4, 1, 4]], 6, 6)
    need(maskbox(a) == [1, 1, 5, 5], 'MASKBOX')
    r = {'size': [6, 6], 'targets': [{'seg': [[1, 1, 4, 1, 4, 4, 1, 4]], 'bbox': [1, 1, 5, 5], 'cat': 'top'}]}
    aa, b, c = target_arrays(r)
    need(aa.shape == (1, 6, 6) and c[0] == 1 and (boxiou(b[0], b[0]) == 1), 'TARGET')
    need(pair_key({'pair_id': 123}) == '123', 'PAIR')
    print('V64_SELFTEST_PASS')

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    z = H.parent / 'PRD31_1124_V64_RESULTS.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
        for p in sorted([*R.glob('*.json'), *O.glob('*.json')]):
            f.write(p, p.relative_to(H))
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
        {'selftest': selftest, 'prepare': lambda: prepare(Path(x.workspace)), 'train': lambda: train(x.allow_live_gpu), 'pack': pack}[x.phase]()
    except Exception as e:
        import traceback
        write(O / 'V64_BLOCKER.json', {'phase': x.phase, 'error': str(e), 'traceback': traceback.format_exc()})
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L11: 200 new training images and 40 new dev images per anchor category.
# Original L31: Raw DF2 train source; identical pair_id is reserved together.
# Original L57: Exact source files and historical eval identities, fail closed if absent.
# Original L62: All visible historical val/test/pilot evaluation manifests. Other historical
# Original L63: runs may remain undiscovered; no independent acceptance is claimed.
# Original L77: For core, annotation hash and exact image hash mandatory.
# Original L114: Existing train only, including existing FP subset (not new validation-set expansion).
# Original L116: Fresh DF2 pool. Reject any prior visible training path/hash/pair and all protected pairs.
# Original L188: One pass over all images plus one targeted replay of up to 150 existing images.
# Original L189: No threshold or inference architecture changes; same 640/1024 checkpoint geometry.
# Original L191: Keep normalization statistics fixed for batch-size-one fine-tuning.
