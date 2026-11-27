# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Matched native 160/320 continuation pilot. Existing V66 directory; no holdout reads."""
import argparse, collections, hashlib, json, math, pathlib, random, shutil, statistics, time, traceback, zipfile
H = pathlib.Path(__file__).resolve().parent
O = H / 'output_v107'
DEST = H.parent / 'PRD31_1127_V107_PART_RESOLUTION_TRAIN_AB_RESULTS.zip'
LATEST = H.parent / '00_PRD_LATEST/by_name' / DEST.name
SEED = 20261127
DRAWS = 4096
MICRO = 4
ACCUM = 4

def need(ok, msg):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        ok: Input to the operation; see its use in the implementation.
        msg: Input to the operation; see its use in the implementation.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not ok:
        raise RuntimeError(msg)

def sha(p):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        p: Local path or input record, as used below. Accesses: .open.

    Returns:
        result of hashlib.file_digest(f, 'sha256').hexdigest. See the branches below for exact values."""
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read(p):
    """Load the recorded JSON artifact from its specified path.

    Args:
        p: Local path or input record, as used below. Accesses: .read_text.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(p.read_text())

def scalar(x):
    """Implement the scalar operation in this experiment.

    Args:
        x: Input to the operation; see its use in the implementation. Accesses: .item.

    Returns:
        result of x.item. See the branches below for exact values.

    Raises:
        TypeError: When its explicit validation branch is reached."""
    if hasattr(x, 'item'):
        return x.item()
    raise TypeError(type(x).__name__)

def write(p, x):
    """Persist the supplied artifact according to this experiment’s output format.

    Args:
        p: Local path or input record, as used below. Accesses: .with_suffix, .suffix.
        x: Input to the operation; see its use in the implementation."""
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2, default=scalar, allow_nan=False))
    tmp.replace(p)

def weights(areas, classes, counts):
    """Implement the weights operation in this experiment.

    Args:
        areas: Input to the operation; see its use in the implementation.
        classes: Input to the operation; see its use in the implementation.
        counts: Input to the operation; see its use in the implementation.

    Returns:
        list. See the branches below for exact values."""
    return [(3 if v < 0.001 else 2 if v < 0.01 else 1.5 if v < 0.05 else 1) / math.sqrt(counts[c]) for v, c in zip(areas, classes)]

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    need(DRAWS % (MICRO * ACCUM) == 0 and DRAWS // (MICRO * ACCUM) == 256, 'STEP_COUNT')
    need(weights([0, 0.001, 0.01, 0.05], [0] * 4, [4]) == [1.5, 1.0, 0.75, 0.5], 'WEIGHT_BOUNDARIES')
    import numpy as np
    from PIL import Image
    mask = np.zeros((31, 47), dtype='uint8')
    mask[8:13, 10:15] = 255
    for s in (160, 320):
        y = np.asarray(Image.fromarray(mask).resize((s, s), Image.Resampling.NEAREST))
        need(y.shape == (s, s) and y.any(), 'RESIZE_TEST')
    print('V107_SELFTEST_PASS', flush=True)

def fresh():
    """Implement the fresh operation in this experiment."""
    need(not any((p.exists() for p in (O, DEST, LATEST))), 'PRESERVE_PRIOR_OUTPUT')

def load():
    """Implement the load operation in this experiment.

    Returns:
        result of v83.sources. See the branches below for exact values."""
    import v83
    return v83.sources()

def smoke(torch, v, a, b, state):
    """Implement the smoke operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .zeros, .cuda, .isfinite.
        v: Input to the operation; see its use in the implementation. Accesses: .build.
        a: Parsed configuration or first operand, as used below. Accesses: .seed, .loss_fn.
        b: Second operand or bounding-box input, as used below. Accesses: .K.
        state: Input to the operation; see its use in the implementation. Accesses: ['model']."""
    need(torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 7 * 2 ** 30, 'GPU_FREE_LT_7GIB; do not stop services automatically')
    for s in (160, 320):
        a.seed(torch)
        m = v.build(torch)
        m.load_state_dict(state['model'], strict=True)
        m = m.cuda().train()
        x = torch.zeros(MICRO, 4, s, s, device='cuda')
        y = torch.zeros(MICRO, s, s, device='cuda')
        y[:, s // 4:s // 2, s // 4:s // 2] = 1
        p = m(x)
        need(tuple(p.shape) == (MICRO, b.K, s, s), 'SHAPE')
        loss = a.loss_fn(torch, p[:, 0], y, 'focal_dice')
        need(bool(torch.isfinite(loss).item()), 'LOSS')
        loss.backward()
        del m, x, y, p, loss
        torch.cuda.empty_cache()
    print('V107_GPU_SMOKE_PASS', flush=True)

def preflight():
    """Check prerequisites, frozen inputs and runtime conditions before execution."""
    fresh()
    selftest()
    torch, u, t, b, d, a, v, p, old, entries, nums, state, ref = load()
    need(b.S == 160, 'BASE_SIZE')
    smoke(torch, v, a, b, state)
    print('V107_PREFLIGHT_PASS', flush=True)

def native_cache(b, t, p, old, entries, selected):
    """Implement the native cache operation in this experiment.

    Args:
        b: Second operand or bounding-box input, as used below. Accesses: .S, .O, .read, .input_image, .decode.
        t: Input to the operation; see its use in the implementation. Accesses: .source, .O.
        p: Local path or input record, as used below. Accesses: ['images'], ['source_archive'], ['annotation_path'].
        old: Input to the operation; see its use in the implementation. Accesses: ['cases'].
        entries: Input to the operation; see its use in the implementation.
        selected: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    import numpy as np
    _, _, _, _, _, new, train = t.source()
    manifest = read(t.O / 'CACHE_MANIFEST.json')
    newpaths = {(r['image_id'], r['parent_id']): t.O / r['file'] for r in manifest['rows']}
    legacy = {r['image_id']: r for r in p['images'] if r['split'] == 'train'}
    by = {b.O / r['cache']: (r, legacy[r['image_id']]) for r in old['cases'] if r['split'] == 'train'}
    for r in new['cases']:
        by[newpaths[r['image_id'], r['parent_id']]] = (r, train[r['image_id']])
    groups = collections.defaultdict(set)
    for i in selected:
        f, j, c = entries[i]
        groups[f].add(j)
        need(f in by and by[f][0]['queries'][j]['category'] == c + 27, 'QUERY_MAP')
    anns = {int(q['id']): q for q in b.read(p['annotation_path'])['annotations']}
    cache = O / 'native320'
    cache.mkdir()
    need(shutil.disk_usage(O).free > 2 * 2 ** 30, 'DISK_FREE_LT_2GIB')
    out = {}
    rows = []
    original = b.S
    try:
        with zipfile.ZipFile(p['source_archive']) as z:
            for k, (f, js) in enumerate(groups.items(), 1):
                r, src = by[f]
                need(r['split'] in ('train', 'new_train') and src['split'] in ('train', 'new_train') and (r['image_sha256'] == src['image_sha256']), 'TRAIN_SCOPE')
                im = b.input_image(src, z)
                w, h = im.size
                parent = b.decode(anns[r['parent_id']]['segmentation'], w, h) > 0
                box = r['box']
                need(b.crop_box(parent) == box, 'PARENT_BOX')
                x, y, X, Y = box
                ys = []
                ids = sorted(js)
                with np.load(f, allow_pickle=False) as prior:
                    b.S = 160
                    need(np.array_equal(b.tensor_input(im, parent, box), prior['x']), 'RGB_OR_PARENT_REPLAY')
                    for j in ids:
                        q = r['queries'][j]
                        gt = np.logical_or.reduce([b.decode(anns[aid]['segmentation'], w, h) > 0 for aid in q['part_ids']])
                        need(b.bbox(gt) == q['bbox'] and int(gt.sum()) == q['pixels'], 'GT_DRIFT')
                        g = gt[y:Y, x:X]
                        need(np.array_equal(b.resize_mask(g, (160, 160)), prior['y'][j] > 0), 'MASK_REPLAY')
                        yy = b.resize_mask(g, (320, 320))
                        need(yy.any(), '320_EMPTY_TARGET')
                        ys.append(yy.astype('uint8'))
                b.S = 320
                dest = cache / f'{k:06d}.npz'
                np.savez_compressed(dest, x=b.tensor_input(im, parent, box), y=np.stack(ys))
                rows.append({'file': dest.name, 'sha256': sha(dest), 'source_image_sha256': r['image_sha256'], 'parent_id': r['parent_id'], 'queries': ids})
                for i, j in enumerate(ids):
                    out[f, j] = (dest, i)
                if k % 200 == 0:
                    print('V107_NATIVE_CACHE', k, '/', len(groups), flush=True)
    finally:
        b.S = original
    write(O / 'CACHE_MANIFEST.json', rows)
    need(all((sha(cache / r['file']) == r['sha256'] for r in rows)), 'CACHE_HASH')
    return out

def train():
    """Run the declared training procedure and record its results."""
    fresh()
    selftest()
    torch, u, t, b, d, a, v, p, old, entries, nums, state, ref = load()
    import numpy as np
    need(b.S == 160, 'BASE_SIZE')
    smoke(torch, v, a, b, state)
    O.mkdir()
    idx = d.TH.index(0.4)
    keys = {d.key(r) for r in ref}
    need(len(keys) == 908, 'REF_KEYS')
    result = {'status': 'RUNNING', 'parent_sha256': __import__('v83').CK, 'seed': SEED, 'train_pool': len(entries), 'draws_per_arm': DRAWS, 'microbatch': MICRO, 'accumulation': ACCUM, 'optimizer_steps_per_arm': DRAWS // (MICRO * ACCUM), 'threshold': 0.4, 'holdout_image_reads': 0, 'arms': {}, 'limits': ['Short single-seed continuation, not full training; same draws and flips across arms.', 'Geometric GT parent and positive-only DEV908, not end-to-end evaluation.', 'Native high-resolution cache built only for selected authorized training queries.', 'Wall times include data loading and metrics, not production latency. No promotion.']}
    write(O / 'SUMMARY.json', result)
    a.seed(torch)
    m = v.build(torch)
    m.load_state_dict(state['model'], strict=True)
    m = m.cuda().eval()
    rows = a.evaluate(torch, m, old, p, nums, keys)
    lookup = {d.key(r): r['sweep'][idx] for r in ref}
    mis = sum((r['sweep'][idx]['pred_bbox'] != lookup[d.key(r)]['pred_bbox'] or r['sweep'][idx]['success'] != lookup[d.key(r)]['success'] for r in rows))
    result['baseline_mismatches'] = mis
    write(O / 'SUMMARY.json', result)
    need(mis == 0 and sum((r['sweep'][idx]['success'] for r in rows)) == 524, 'V69_REPLAY_FAIL')
    del m
    torch.cuda.empty_cache()
    groups = collections.defaultdict(list)
    for i, (f, j, c) in enumerate(entries):
        groups[f].append((i, j))
    areas = np.zeros(len(entries))
    for f, items in groups.items():
        with np.load(f, allow_pickle=False) as z:
            ys = z['y']
            for i, j in items:
                areas[i] = np.count_nonzero(ys[j]) / ys[j].size
    need(bool(np.all(areas > 0)), 'EMPTY_TARGET')
    w = weights(areas, [c for _, _, c in entries], nums)
    draw = torch.multinomial(torch.tensor(w, dtype=torch.double), DRAWS, replacement=True, generator=torch.Generator().manual_seed(SEED)).tolist()
    rng = random.Random(SEED)
    flips = [rng.random() < 0.5 for _ in draw]
    write(O / 'DRAW_PLAN.json', {'indices': draw, 'horizontal_flip': flips})
    result['draw_plan_sha256'] = sha(O / 'DRAW_PLAN.json')
    result['unique_queries'] = len(set(draw))
    write(O / 'SUMMARY.json', result)
    cache = native_cache(b, t, p, old, entries, set(draw))
    result['cache_manifest_sha256'] = sha(O / 'CACHE_MANIFEST.json')
    write(O / 'SUMMARY.json', result)
    import v106
    for arm, size in [('A', 160), ('B', 320)]:
        b.S = size
        a.seed(torch)
        m = v.build(torch)
        m.load_state_dict(state['model'], strict=True)
        m = m.cuda().train()
        opt = torch.optim.AdamW([{'params': m.encoder.parameters(), 'lr': 5e-05}, {'params': [q for k, q in m.named_parameters() if not k.startswith('encoder.')], 'lr': 0.0005}], weight_decay=0.0001)
        opt.zero_grad(set_to_none=True)
        losses = []
        start = time.perf_counter()
        for step in range(0, DRAWS, MICRO):
            xx = []
            yy = []
            cc = []
            for pos in range(step, step + MICRO):
                f, j, c = entries[draw[pos]]
                if size == 320:
                    f, j = cache[f, j]
                with np.load(f, allow_pickle=False) as z:
                    x = z['x'].copy()
                    y = z['y'][j].copy()
                if flips[pos]:
                    x = x[:, :, ::-1].copy()
                    y = y[:, ::-1].copy()
                xx.append(x)
                yy.append(y)
                cc.append(c)
            x = torch.from_numpy(np.stack(xx)).cuda().float() / 255.0
            y = torch.from_numpy(np.stack(yy)).cuda().float()
            c = torch.tensor(cc, device='cuda')
            loss = a.loss_fn(torch, m(x)[torch.arange(MICRO, device='cuda'), c], y, 'focal_dice')
            need(bool(torch.isfinite(loss).item()), 'NONFINITE')
            (loss / ACCUM).backward()
            losses.append(float(loss.detach().cpu()))
            if (step // MICRO + 1) % ACCUM == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
            if (step // MICRO + 1) % 128 == 0:
                print('V107', arm, (step + MICRO) // (MICRO * ACCUM), '/', DRAWS // (MICRO * ACCUM), flush=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        write(O / f'{arm}_LOSSES.json', losses)
        dest = O / f'{arm}.pth'
        torch.save({**state, 'model': m.state_dict(), 'size': size, 'v107_arm': arm, 'v107_steps': DRAWS // (MICRO * ACCUM), 'v107_parent_sha256': __import__('v83').CK, 'v107_draw_plan_sha256': result['draw_plan_sha256']}, dest)
        m.eval()
        rr = a.evaluate(torch, m, old, p, nums, keys)
        write(O / f'{arm}_RECORDS.json', rr)
        s = a.summarize(rr, old)
        result['arms'][arm] = {'resolution': size, 'fixed_0.4': s['overall']['sweep'][idx], 'per_class': {k: q['sweep'][idx] for k, q in s['per_class'].items()}, 'vs_v69': v106.compare(ref, rr, d.key, idx), 'checkpoint_sha256': sha(dest), 'mean_loss': statistics.mean(losses), 'train_wall_seconds': elapsed}
        write(O / 'SUMMARY.json', result)
        print('V107', arm, result['arms'][arm]['fixed_0.4'], flush=True)
        del m, opt, x, y, c, loss
        torch.cuda.empty_cache()
    b.S = 160
    result['B_vs_A'] = v106.compare(read(O / 'A_RECORDS.json'), read(O / 'B_RECORDS.json'), d.key, idx)
    result['status'] = 'DIAGNOSTIC_ONLY'
    write(O / 'SUMMARY.json', result)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    need(O.is_dir() and (not DEST.exists()) and (not LATEST.exists()), 'PACK_PATH_EXISTS_OR_NO_OUTPUT')
    with zipfile.ZipFile(DEST, 'x', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.glob('*.json')):
            z.write(f, f.name)
    with zipfile.ZipFile(DEST) as z:
        need(z.testzip() is None, 'ZIP_CRC')
    LATEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open('rb') as src, LATEST.open('xb') as dst:
        shutil.copyfileobj(src, dst)
    print('UPLOAD:', LATEST, flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=['selftest', 'preflight', 'train', 'pack'])
    p.add_argument('--allow-live-gpu', action='store_true')
    p.add_argument('--confirm-data-authorization', action='store_true')
    args = p.parse_args()
    if args.phase == 'selftest':
        selftest()
    elif args.phase == 'pack':
        pack()
    else:
        need(args.allow_live_gpu and args.confirm_data_authorization, 'GPU_AND_DATA_AUTHORIZATION_REQUIRED')
        if args.phase == 'preflight':
            preflight()
        else:
            try:
                train()
            except Exception as e:
                if O.is_dir() and (not DEST.exists()) and (not LATEST.exists()):
                    write(O / 'BLOCKER.json', {'error': str(e), 'traceback': traceback.format_exc()})
                    pack()
                raise
            pack()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
