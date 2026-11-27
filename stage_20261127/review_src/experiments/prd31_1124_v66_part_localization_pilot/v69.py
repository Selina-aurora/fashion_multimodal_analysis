# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Equal-step continuation pilot; only sampling weights differ, no holdout access."""
import argparse, collections, math, random, statistics, traceback, zipfile
import numpy as np
import v68 as t
b, d, a, v = (t.b, t.d, t.a, t.v)
H = t.H
O = H / 'output_v69'
O.mkdir(exist_ok=True)
CK = '81ab2a661e786cc1923d7832acb4b179c12f586908a4f90d2ebe84416e72ece7'
SEED = 20261125
EPOCHS = 3
IDX = d.TH.index(0.4)
ARMS = ('class_only', 'class_area')

def factor(frac):
    """Implement the factor operation in this experiment.

    Args:
        frac: Input to the operation; see its use in the implementation.

    Returns:
        computed result. See the branches below for exact values."""
    return 3.0 if frac < 0.001 else 2.0 if frac < 0.01 else 1.5 if frac < 0.05 else 1.0

def paired(ref, rows):
    """Implement the paired operation in this experiment.

    Args:
        ref: Input to the operation; see its use in the implementation.
        rows: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    r = {d.key(x): x for x in ref}
    q = {d.key(x): x for x in rows}
    b.need(len(r) == len(q) == 908 and set(r) == set(q), 'PAIR_KEYS')
    out = {}
    for name in ['all'] + sorted({x['area_bin'] for x in ref}):
        keys = [k for k in r if name == 'all' or r[k]['area_bin'] == name]
        counts = collections.Counter(((bool(r[k]['sweep'][IDX]['success']), bool(q[k]['sweep'][IDX]['success'])) for k in keys))
        out[name] = {'n': len(keys), 'reference_correct': counts[True, True] + counts[True, False], 'candidate_correct': counts[True, True] + counts[False, True], 'fixes': counts[False, True], 'regressions': counts[True, False]}
    return out

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    import torch
    b.need([factor(x) for x in [0, 0.0009, 0.001, 0.009, 0.01, 0.049, 0.05, 1]] == [3, 3, 2, 2, 1.5, 1.5, 1, 1], 'AREA_BOUNDARIES')
    t.selftest()
    print('V69_SELFTEST_PASS', flush=True)

def train(args):
    """Run the declared training procedure and record its results.

    Args:
        args: Input to the operation; see its use in the implementation. Accesses: .allow_live_gpu, .confirm_data_authorization."""
    import torch
    b.need(args.allow_live_gpu and args.confirm_data_authorization, 'GPU_AND_DATA_AUTHORIZATION_REQUIRED')
    b.need(torch.cuda.is_available(), 'CUDA_REQUIRED')
    b.need(torch.cuda.mem_get_info()[0] >= 7 * 1024 ** 3, 'GPU_FREE_LT_7GIB')
    b.need(not (O / 'SUMMARY.json').exists() and (not any(O.glob('*.pth'))), 'RUN_EXISTS')
    p, old, orig, prev, _, n, _ = t.source()
    entries, nums, _ = t.entries_for(old, n)
    prev68 = b.read(t.O / 'SUMMARY.json')
    ck = t.O / 'epoch_15.pth'
    b.need(prev68['status'] == 'DIAGNOSTIC_ONLY' and prev68['best_diagnostic'] == 'epoch_15' and (prev68['holdout_image_reads'] == 0) and prev68['data_authorization_user_attested'], 'V68_STATE')
    b.need(b.sha(ck) == CK == prev68['checkpoints']['epoch_15']['checkpoint_sha256'], 'V68_HASH')
    b.need(prev68['checkpoints']['epoch_15']['fixed_0.4']['correct'] == 515 and prev68['train_counts'] == nums.tolist(), 'V68_COUNTS')
    state = torch.load(ck, map_location='cpu', weights_only=True)
    b.need(state['architecture'] == 'resnet18_l1_l3_raw_skip' and state['expanded_epochs'] == 15 and (state['new_plan_sha256'] == t.NEW) and (state['train_counts'] == nums.tolist()), 'CK_META')
    keys = {d.key(x) for x in orig['records']}
    ref = b.read(t.O / 'epoch_15_RECORDS.json')
    b.need({d.key(x) for x in ref} == keys, 'REFERENCE_KEYS')
    a.seed(torch)
    m = v.build(torch)
    m.load_state_dict(state['model'], strict=True)
    m = m.cuda().eval()
    rows = a.evaluate(torch, m, old, p, nums, keys)
    lookup = {d.key(x): x['sweep'][IDX] for x in ref}
    mismatch = sum((x['sweep'][IDX]['pred_bbox'] != lookup[d.key(x)]['pred_bbox'] or x['sweep'][IDX]['success'] != lookup[d.key(x)]['success'] for x in rows))
    b.need(mismatch == 0 and sum((x['sweep'][IDX]['success'] for x in rows)) == 515, 'V68_REPLAY')
    del m
    torch.cuda.empty_cache()
    groups = collections.defaultdict(list)
    for i, (f, j, c) in enumerate(entries):
        groups[f].append((i, j))
    areas = np.zeros(len(entries), dtype=np.float64)
    for f, ii in groups.items():
        with np.load(f, allow_pickle=False) as z:
            y = z['y']
            for i, j in ii:
                areas[i] = float(np.count_nonzero(y[j])) / y[j].size
    b.need(np.all(areas > 0), 'ZERO_POSITIVE_MASK')
    weights = np.array([1 / math.sqrt(nums[c]) for _, _, c in entries])
    fac = np.array([factor(x) for x in areas])
    b.need(np.isfinite(weights).all() and np.all(weights > 0), 'WEIGHTS')
    freq = collections.Counter((str(x) for x in fac))
    result = {'status': 'RUNNING', 'source_checkpoint_sha256': CK, 'train_queries': len(entries), 'seed': SEED, 'epochs_per_arm': EPOCHS, 'batch_size': 16, 'fixed_threshold': 0.4, 'area_proxy': 'foreground fraction of resized cached parent ROI mask', 'multipliers': {'lt_0.1pct': 3, '0.1_to_1pct': 2, '1_to_5pct': 1.5, 'ge_5pct': 1}, 'train_factor_counts': dict(freq), 'expected_weight_mass': {arm: {str(x): float(w[fac == x].sum() / w.sum()) for x in [1.0, 1.5, 2.0, 3.0]} for arm, w in [('class_only', weights), ('class_area', weights * fac)]}, 'baseline_replay_mismatches': mismatch, 'baseline_correct': 515, 'arms': {}, 'holdout_image_reads': 0, 'limits': ['single seed; same starting checkpoint and steps; realized sample distribution differs', 'legacy diagnostic DEV908, positive queries with geometric parent only', 'no promotion or holdout use; resized mask area proxy differs from original continuous area']}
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
            return (torch.from_numpy(x), torch.from_numpy(y), c, i)
    for arm in ARMS:
        a.seed(torch)
        m = v.build(torch)
        m.load_state_dict(state['model'], strict=True)
        m = m.cuda()
        opt = torch.optim.AdamW([{'params': m.encoder.parameters(), 'lr': 5e-05}, {'params': [q for k, q in m.named_parameters() if not k.startswith('encoder.')], 'lr': 0.0005}], weight_decay=0.0001)
        hist = []
        w = weights if arm == 'class_only' else weights * fac
        for ep in range(1, EPOCHS + 1):
            random.seed(SEED + ep)
            np.random.seed(SEED + ep)
            torch.manual_seed(SEED + ep)
            torch.cuda.manual_seed_all(SEED + ep)
            sampler = torch.utils.data.WeightedRandomSampler(w.tolist(), num_samples=len(entries), replacement=True, generator=torch.Generator().manual_seed(SEED + ep))
            loader = torch.utils.data.DataLoader(DS(), batch_size=16, sampler=sampler, num_workers=0, generator=torch.Generator().manual_seed(SEED + ep))
            m.train()
            losses = []
            draws = collections.Counter()
            for step, (x, y, c, ii) in enumerate(loader, 1):
                draws.update((str(fac[i]) for i in ii.tolist()))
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
                    print(arm, ep, step, '/', len(loader), flush=True)
            hist.append({'epoch': ep, 'steps': len(losses), 'mean_loss': statistics.mean(losses), 'draw_counts': dict(draws)})
            b.write(O / f'{arm}_LOSSES.json', hist)
            print(arm, ep, hist[-1], flush=True)
        m.eval()
        dest = O / f'{arm}.pth'
        torch.save({**state, 'model': m.state_dict(), 'epochs': state['epochs'] + EPOCHS, 'v69_arm': arm, 'v69_parent_sha256': CK, 'v69_epochs': EPOCHS}, dest)
        rr = a.evaluate(torch, m, old, p, nums, keys)
        b.write(O / f'{arm}_RECORDS.json', rr)
        s = a.summarize(rr, old)
        s['fixed_0.4'] = s['overall']['sweep'][IDX]
        s['checkpoint_sha256'] = b.sha(dest)
        s['vs_v68'] = paired(ref, rr)
        result['arms'][arm] = s
        b.write(O / 'SUMMARY.json', result)
        del m, opt
        torch.cuda.empty_cache()
    result['paired_candidate_vs_control'] = paired(b.read(O / 'class_only_RECORDS.json'), b.read(O / 'class_area_RECORDS.json'))
    result['status'] = 'DIAGNOSTIC_ONLY'
    b.write(O / 'SUMMARY.json', result)
    print('V69_COMPLETE', flush=True)

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    dest = H.parent / 'PRD31_1125_V69_RESULTS.zip'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.glob('*.json')):
            z.write(f, f.name)
    with zipfile.ZipFile(dest) as z:
        b.need(z.testzip() is None, 'ZIP_CRC')
    print(dest, flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=['selftest', 'train', 'pack'])
    p.add_argument('--allow-live-gpu', action='store_true')
    p.add_argument('--confirm-data-authorization', action='store_true')
    args = p.parse_args()
    try:
        if args.phase == 'selftest':
            selftest()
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
# Original L30: Compute target-size proxy from cached resized masks, without opening any new holdout.
