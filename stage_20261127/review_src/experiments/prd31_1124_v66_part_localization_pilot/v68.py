# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Authorized expanded positive-only localization training; sealed holdout not decoded."""
import argparse, collections, math, random, statistics, traceback, zipfile, shutil
from pathlib import Path
import numpy as np
import v66 as b
import v66_1 as d
import v66_2 as a
import v66_4 as v
H = b.H
O = H / 'output_v68'
O.mkdir(exist_ok=True)
G = H.parent / 'PRD31_1125_V67_DATA_GATE'
M = H.parent / 'PRD31_1125_V67_1_MASK_GATE'
NEW = '67670d5dea38219ac8f8ef32ce002c6a6cf0f5dbde98cceaa87f980a3a7eef48'
MAN = 'a32757171bd4231a272dd2d9053eb61c3a99862cc35819a32904d88c25078428'
CK = '62793d786eeea15a61bfff7274aa368c6541cba3e49650aea2b012a1bf23ec04'
EPOCHS = 15
CHECKS = (3, 5, 10, 15)
SEED = 20261125
FIXED = 0.4

def source():
    """Implement the source operation in this experiment.

    Returns:
        7-element tuple. See the branches below for exact values."""
    p = b.frozen()
    pf = b.O / 'PLAN.json'
    old = b.read(pf)
    orig = b.read(b.O / 'SUMMARY.json')
    prev = b.read(H / 'output_v66_5/SUMMARY.json')
    ck = H / 'output_v66_5/epoch_7.pth'
    nf = M / 'output/TRAIN_PLAN.json'
    mf = G / 'output/EXPANSION_MANIFEST.json'
    b.need(b.sha(pf) == d.EXPECTED_PLAN == prev['plan_sha256'] == orig['plan_sha256'], 'OLD_PLAN_DRIFT')
    b.need(b.sha(ck) == CK == prev['checkpoints']['epoch_7']['checkpoint_sha256'] and prev['latency_replay_status'] == 'PASS', 'CK_DRIFT')
    b.need(b.sha(nf) == NEW and b.sha(mf) == MAN, 'EXPANSION_DRIFT')
    n = b.read(nf)
    m = b.read(mf)
    b.need(n['manifest_sha256'] == MAN and n['status'] == 'MASK_SCREENED_NOT_AUTHORIZED' and (n['size'] == 160) and (n['names'] == old['names']), 'NEW_PLAN_STATE')
    b.need(b.sha(p['annotation_path']) == old['annotation_sha256'] == n['annotation_sha256'] == m['annotation_sha256'], 'ANN_DRIFT')
    train = {r['image_id']: r for r in m['images'] if r['split'] == 'new_train'}
    hold = {r['image_id']: r for r in m['images'] if r['split'] == 'new_holdout'}
    b.need(len(train) == 4351 and len(hold) == 768 and (not set(train) & set(hold)), 'SPLIT')
    b.need(not set(train) & {r['image_id'] for r in p['images']} and (not set(hold) & {r['image_id'] for r in p['images']}), 'LEGACY_ID_LEAK')
    b.need(not {r['image_sha256'] for r in train.values()} & {r['image_sha256'] for r in list(hold.values()) + p['images']}, 'SHA_LEAK')
    b.need(len(n['cases']) == 5580 and all((r['split'] == 'new_train' and r['image_id'] in train and (train[r['image_id']]['image_sha256'] == r['image_sha256']) and (train[r['image_id']]['source'] == r['source']) for r in n['cases'])), 'NEW_CASES')
    b.need(sum((q['resized_positive'] for r in n['cases'] for q in r['queries'])) == 9941, 'NEW_QUERY_COUNT')
    return (p, old, orig, prev, ck, n, train)

def prepare(auth):
    """Prepare the experiment inputs and output artifacts before the requested phase.

    Args:
        auth: Input to the operation; see its use in the implementation."""
    b.need(auth, 'CONFIRM_DATA_AUTHORIZATION_REQUIRED')
    p, old, orig, prev, ck, n, train = source()
    b.need(not (O / 'CACHE_MANIFEST.json').exists(), 'CACHE_MANIFEST_EXISTS: use train phase')
    b.need(shutil.disk_usage(O).free > 2 * 1024 ** 3, 'DISK_FREE_LT_2GIB')
    cache = O / 'cache'
    cache.mkdir(exist_ok=True)
    data = b.read(p['annotation_path'])
    anns = {int(x['id']): x for x in data['annotations']}
    by = collections.defaultdict(list)
    for r in n['cases']:
        by[r['image_id']].append(r)
    manifest = []
    nums = np.zeros(b.K, int)
    with zipfile.ZipFile(p['source_archive']) as z:
        for i, (iid, rs) in enumerate(by.items()):
            im = b.input_image(train[iid], z)
            w, h = im.size
            allowed = set(train[iid]['annotation_ids'])
            for r in rs:
                pid = r['parent_id']
                b.need(pid in allowed and anns[pid]['image_id'] == iid and (anns[pid]['category_id'] <= 12), 'PARENT_ANN')
                par = b.decode(anns[pid]['segmentation'], w, h) > 0
                box = r['box']
                b.need(b.crop_box(par) == box, 'BOX_DRIFT')
                x, y, X, Y = box
                ys = []
                for q in r['queries']:
                    c = q['category']
                    ids = q['part_ids']
                    b.need(c in b.IDS and all((k in allowed and anns[k]['image_id'] == iid and (anns[k]['category_id'] == c) for k in ids)), 'PART_ANN')
                    gt = np.logical_or.reduce([b.decode(anns[k]['segmentation'], w, h) > 0 for k in ids])
                    b.need(b.bbox(gt) == q['bbox'] and int(gt.sum()) == q['pixels'], 'GT_DRIFT')
                    small = b.resize_mask(gt[y:Y, x:X], (160, 160))
                    b.need(bool(small.any()) == q['resized_positive'], 'RESIZE_DRIFT')
                    ys.append(small.astype('uint8'))
                    nums[c - 27] += int(small.any())
                f = cache / f'{iid}_{pid}.npz'
                np.savez_compressed(f, x=b.tensor_input(im, par, box), y=np.stack(ys))
                manifest.append({'image_id': iid, 'parent_id': pid, 'file': str(f.relative_to(O)), 'sha256': b.sha(f)})
            if (i + 1) % 200 == 0:
                print('V68 cache', i + 1, '/', len(by), flush=True)
    b.need(len(manifest) == 5580 and nums.sum() == 9941, 'CACHE_COUNT')
    b.write(O / 'CACHE_MANIFEST.json', {'new_plan_sha256': NEW, 'rows': manifest, 'counts': nums.tolist()})
    b.write(O / 'PREP.json', {'status': 'READY', 'data_authorization_user_attested': True, 'new_plan_sha256': NEW, 'cache_manifest_sha256': b.sha(O / 'CACHE_MANIFEST.json'), 'new_positive_queries': int(nums.sum()), 'new_positive_images': len({r['image_id'] for r in n['cases'] if any((q['resized_positive'] for q in r['queries']))}), 'holdout_image_reads': 0})
    print('V68_PREP_PASS', flush=True)

def entries_for(old, n):
    """Implement the entries for operation in this experiment.

    Args:
        old: Input to the operation; see its use in the implementation. Accesses: ['cases'].
        n: Input to the operation; see its use in the implementation. Accesses: ['cases'].

    Returns:
        3-element tuple. See the branches below for exact values."""
    cm = O / 'CACHE_MANIFEST.json'
    pr = b.read(O / 'PREP.json')
    b.need(b.sha(cm) == pr['cache_manifest_sha256'] and pr['data_authorization_user_attested'], 'CACHE_MANIFEST_DRIFT')
    mf = b.read(cm)
    b.need(mf['new_plan_sha256'] == NEW, 'CACHE_PLAN')
    by = {(r['image_id'], r['parent_id']): r for r in mf['rows']}
    b.need(len(by) == 5580, 'CACHE_UNIQUE')
    entries = []
    nums = np.zeros(b.K, int)
    counts = []
    for split, rs in [('old', [r for r in old['cases'] if r['split'] == 'train']), ('new', n['cases'])]:
        before = nums.copy()
        for r in rs:
            c = r if split == 'old' else by[r['image_id'], r['parent_id']]
            f = b.O / c['cache'] if split == 'old' else O / c['file']
            b.need(b.sha(f) == c.get('cache_sha256', c.get('sha256')), 'CACHE_DRIFT')
            with np.load(f, allow_pickle=False) as z:
                b.need(z['x'].shape == (4, 160, 160) and z['y'].shape == (len(r['queries']), 160, 160), 'CACHE_SHAPE')
                for j, q in enumerate(r['queries']):
                    b.need(bool(z['y'][j].any()) == q['resized_positive'], 'CACHE_TARGET')
                    if q['resized_positive']:
                        k = q['category'] - 27
                        entries.append((f, j, k))
                        nums[k] += 1
        counts.append(nums - before)
    b.need(counts[0].sum() == 2484 and counts[1].sum() == 9941 and (len(entries) == 12425) and (counts[1].tolist() == mf['counts']), 'TRAIN_COUNTS')
    return (entries, nums, counts[0])

def train(args):
    """Run the declared training procedure and record its results.

    Args:
        args: Input to the operation; see its use in the implementation. Accesses: .allow_live_gpu, .confirm_data_authorization."""
    b.need(args.allow_live_gpu and args.confirm_data_authorization, 'GPU_AND_DATA_AUTHORIZATION_REQUIRED')
    import torch
    b.need(torch.cuda.is_available(), 'CUDA_REQUIRED')
    free, total = torch.cuda.mem_get_info()
    b.need(free >= 7 * 1024 ** 3, f'GPU_FREE_LT_7GIB: {free / 1024 ** 3:.2f} GiB; stop only your own vLLM service')
    b.need(not (O / 'SUMMARY.json').exists(), 'RUN_EXISTS: preserve previous run')
    p, old, orig, prev, ck, n, _ = source()
    entries, nums, oldnums = entries_for(old, n)
    keys = {d.key(r) for r in orig['records']}
    b.need(len(keys) == 908, 'DEV_KEYS')
    state = torch.load(ck, map_location='cpu', weights_only=True)
    b.need(state['architecture'] == 'resnet18_l1_l3_raw_skip' and state['epochs'] == 7 and (state['size'] == 160) and (state['classes'] == old['names']) and (state['plan_sha256'] == d.EXPECTED_PLAN) and (state['train_counts'] == oldnums.tolist()), 'CK_METADATA')
    a.seed(torch)
    m = v.build(torch)
    m.load_state_dict(state['model'], strict=True)
    m = m.cuda().eval()
    idx = d.TH.index(FIXED)
    rows = a.evaluate(torch, m, old, p, oldnums, keys)
    refs = {d.key(r): r['sweep'][idx] for r in b.read(H / 'output_v66_5/epoch_7_RECORDS.json')}
    b.need(set(refs) == keys, 'REPLAY_KEYS')
    mismatches = sum((r['sweep'][idx]['pred_bbox'] != refs[d.key(r)]['pred_bbox'] or r['sweep'][idx]['success'] != refs[d.key(r)]['success'] for r in rows))
    baseline = a.summarize(rows, old)
    b.write(O / 'REPLAY_CHECK.json', {'mismatches': mismatches, 'correct': baseline['overall']['sweep'][idx]['correct']})
    b.need(mismatches == 0 and baseline['overall']['sweep'][idx]['correct'] == 429, 'REPLAY_FAIL')
    result = {'status': 'RUNNING', 'data_authorization_user_attested': True, 'device': torch.cuda.get_device_name(), 'old_plan_sha256': d.EXPECTED_PLAN, 'new_plan_sha256': NEW, 'reference_checkpoint_sha256': CK, 'train_queries': len(entries), 'old_queries': int(oldnums.sum()), 'new_queries': int(nums.sum() - oldnums.sum()), 'train_counts': nums.tolist(), 'epochs_planned': EPOCHS, 'batch_size': 16, 'seed': SEED, 'fixed_threshold': FIXED, 'baseline': baseline['overall'], 'checkpoints': {}, 'holdout_image_reads': 0, 'limits': ['Expanded warm start with reset optimizer, more steps and changed class sampling; not isolated causal data-size ablation', 'Single seed, geometric parent, positive only, legacy DEV diagnostic with duplicate flags', 'No holdout or production promotion; timing excludes upstream and language parsing']}
    b.write(O / 'SUMMARY.json', result)

    class DS(torch.utils.data.Dataset):
        """DS encapsulates the state and operations for this experiment.
        Base classes: torch.utils.data.Dataset."""

        def __len__(self):
            return len(entries)

        def __getitem__(self, i):
            f, j, c = entries[i]
            with np.load(f, allow_pickle=False) as z:
                x = z['x'].copy()
                y = z['y'][j].copy()
            if random.random() < 0.5:
                x = x[:, :, ::-1].copy()
                y = y[:, ::-1].copy()
            return (torch.from_numpy(x), torch.from_numpy(y), c)
    opt = torch.optim.AdamW([{'params': m.encoder.parameters(), 'lr': 0.0001}, {'params': [q for k, q in m.named_parameters() if not k.startswith('encoder.')], 'lr': 0.001}], weight_decay=0.0001)
    hist = []
    best = None
    best_correct = -1
    for ep in range(1, EPOCHS + 1):
        random.seed(SEED + ep)
        np.random.seed(SEED + ep)
        torch.manual_seed(SEED + ep)
        torch.cuda.manual_seed_all(SEED + ep)
        sampler = torch.utils.data.WeightedRandomSampler([1 / math.sqrt(nums[c]) for _, _, c in entries], num_samples=len(entries), replacement=True, generator=torch.Generator().manual_seed(SEED + ep))
        loader = torch.utils.data.DataLoader(DS(), batch_size=16, sampler=sampler, num_workers=0)
        m.train()
        losses = []
        for step, (x, y, c) in enumerate(loader, 1):
            x = x.cuda().float() / 255.0
            y = y.cuda().float()
            c = c.cuda()
            loss = a.loss_fn(torch, m(x)[torch.arange(len(x), device='cuda'), c], y, 'focal_dice')
            b.need(torch.isfinite(loss).item(), 'NONFINITE')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
            if step % 200 == 0:
                print('V68 epoch', ep, 'step', step, '/', len(loader), 'loss', statistics.mean(losses[-200:]), flush=True)
        hist.append({'epoch': ep, 'steps': len(losses), 'mean_loss': statistics.mean(losses)})
        b.write(O / 'LOSSES.json', hist)
        print('V68 epoch', ep, 'mean_loss', hist[-1]['mean_loss'], flush=True)
        if ep in CHECKS:
            tag = f'epoch_{ep}'
            m.eval()
            dest = O / f'{tag}.pth'
            torch.save({**state, 'model': m.state_dict(), 'epochs': 7 + ep, 'expanded_epochs': ep, 'new_plan_sha256': NEW, 'train_counts': nums.tolist(), 'warm_start_sha256': CK, 'optimizer_reset': True}, dest)
            rr = a.evaluate(torch, m, old, p, nums, keys)
            b.write(O / f'{tag}_RECORDS.json', rr)
            s = a.summarize(rr, old)
            s['fixed_0.4'] = s['overall']['sweep'][idx]
            s['checkpoint_sha256'] = b.sha(dest)
            result['checkpoints'][tag] = s
            if s['fixed_0.4']['correct'] > best_correct:
                best_correct = s['fixed_0.4']['correct']
                best = tag
            result['best_diagnostic'] = best
            b.write(O / 'SUMMARY.json', result)
            print(tag, s['fixed_0.4'], flush=True)
    bestfile = O / f'{best}.pth'
    m.load_state_dict(torch.load(bestfile, map_location='cpu', weights_only=True)['model'])
    m.eval()
    anns = {int(x['id']): x for x in b.read(p['annotation_path'])['annotations']}
    imgs = {x['image_id']: x for x in p['images']}
    saved = v.O
    try:
        v.O = O
        timing = v.timing(torch, m, old, p, nums, anns, imgs, best, b.read(O / f'{best}_RECORDS.json'))
    finally:
        v.O = saved
    result['best_latency'] = timing
    result['status'] = 'DIAGNOSTIC_ONLY' if timing['prediction_mismatches'] == 0 else 'LATENCY_REPLAY_REVIEW'
    b.write(O / 'SUMMARY.json', result)
    print('V68_COMPLETE', best, flush=True)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    import torch
    torch.set_num_threads(2)
    v.selftest()
    m = v.build(torch)
    x = torch.rand(2, 4, 160, 160)
    y = torch.zeros(2, 160, 160)
    y[:, 15:25, 20:25] = 1
    opt = torch.optim.AdamW(m.parameters(), lr=0.001)
    z = m(x)
    loss = a.loss_fn(torch, z[:, 0], y, 'focal_dice')
    loss.backward()
    opt.step()
    b.need(torch.isfinite(loss).item(), 'LOSS')
    print('V68_SELFTEST_PASS', flush=True)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / 'PRD31_1125_V68_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.glob('*.json')):
            if f.name != 'CACHE_MANIFEST.json':
                z.write(f, f.name)
    with zipfile.ZipFile(dest) as z:
        b.need(z.testzip() is None, 'ZIP_CRC')
    print(dest, flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=['selftest', 'prepare', 'train', 'pack'])
    p.add_argument('--confirm-data-authorization', action='store_true')
    p.add_argument('--allow-live-gpu', action='store_true')
    args = p.parse_args()
    try:
        if args.phase == 'selftest':
            selftest()
        elif args.phase == 'prepare':
            prepare(args.confirm_data_authorization)
        elif args.phase == 'train':
            train(args)
        else:
            pack()
    except Exception as e:
        b.write(O / 'BLOCKER.json', {'phase': args.phase, 'error': str(e), 'traceback': traceback.format_exc()})
        pack()
        raise

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L13: Actual source checkpoint hash (from V66.5 result).
