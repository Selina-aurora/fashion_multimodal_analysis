# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Matched one-epoch sampling pilot; legacy DEV only; no model-service changes."""
import argparse, collections, hashlib, json, math, random, statistics, traceback, zipfile, shutil
import numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent
O = H / 'output_v83'
DEST = H.parent / 'PRD31_1126_V83_PART_TARGETED_SAMPLING_AB_RESULTS.zip'
LATEST = H.parent / '00_PRD_LATEST/by_name' / DEST.name
CK = '6583afe719c301c556930255c02f196c92ee42f46d0935638887baa4146ec4e9'
REF = '43dc0c71adc0af9a337114746305010e15b9f4fba13b5de249353eab7faa298b'
SUM = 'b7aeae0c0c4c4bc2ddb874f518da5ca1252447505245f2dfe0e9c6c892434ec3'
SEED = 20261126
N = 12425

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

def json_default(x):
    """Implement the json default operation in this experiment.

    Args:
        x: Input to the operation; see its use in the implementation. Accesses: .item, .tolist.

    Returns:
        result of x.item, result of x.tolist. See the branches below for exact values.

    Raises:
        TypeError: When its explicit validation branch is reached."""
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f'Unsupported JSON type: {type(x).__name__}')

def write(p, obj):
    """Persist the supplied artifact according to this experiment’s output format.

    Args:
        p: Local path or input record, as used below. Accesses: .with_suffix, .suffix.
        obj: Input to the operation; see its use in the implementation."""
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=json_default, allow_nan=False))
    tmp.replace(p)

def boost(category, area):
    """Implement the boost operation in this experiment.

    Args:
        category: Input to the operation; see its use in the implementation.
        area: Input to the operation; see its use in the implementation.

    Returns:
        computed result. See the branches below for exact values."""
    return (2.0 if category == 32 else 1.5 if category == 33 else 1.0) * (1.5 if area < 0.001 else 1.0)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    need([boost(c, s) for c, s in [(32, 0.0009), (32, 0.001), (33, 0.0009), (33, 0.01), (31, 0.0009), (31, 0.001)]] == [3, 2, 2.25, 1.5, 1.5, 1], 'WEIGHT_BOUNDARY')
    need(math.ceil(N / 16) == 777, 'STEP_COUNT')
    need(json.loads(json.dumps({'count': np.int64(7), 'flag': np.bool_(True), 'value': np.float32(0.5)}, default=json_default)) == {'count': 7, 'flag': True, 'value': 0.5}, 'NUMPY_JSON')
    print('V83_RESUME_SELFTEST_PASS', flush=True)

def sources():
    """Implement the sources operation in this experiment.

    Returns:
        13-element tuple. See the branches below for exact values."""
    import v69 as u
    import torch
    t, b, d, a, v = (u.t, u.b, u.d, u.a, u.v)
    need(t.H.resolve() == H, 'PROJECT_DIR_MISMATCH')
    ck = u.O / 'class_area.pth'
    rf = u.O / 'class_area_RECORDS.json'
    sf = u.O / 'SUMMARY.json'
    need(sha(ck) == CK and sha(rf) == REF and (sha(sf) == SUM), 'V69_SOURCE_DRIFT')
    s = read(sf)
    ref = read(rf)
    need(s['status'] == 'DIAGNOSTIC_ONLY' and s['holdout_image_reads'] == 0 and (s['arms']['class_area']['checkpoint_sha256'] == CK) and (s['arms']['class_area']['fixed_0.4']['correct'] == 524), 'V69_STATE')
    p, old, orig, _, _, n, _ = t.source()
    entries, nums, _ = t.entries_for(old, n)
    need(len(entries) == N and len(ref) == 908 and (len({d.key(r) for r in ref}) == 908), 'COUNTS')
    names = old['names']
    need(names['32'] == 'pocket' and names['33'] == 'neckline', 'CATEGORY_MAPPING')
    state = torch.load(ck, map_location='cpu', weights_only=True)
    need(state['v69_arm'] == 'class_area' and state['architecture'] == 'resnet18_l1_l3_raw_skip' and (state['train_counts'] == nums.tolist()) and (state['classes'] == names), 'CHECKPOINT_METADATA')
    return (torch, u, t, b, d, a, v, p, old, entries, nums, state, ref)

def preflight():
    """Check prerequisites, frozen inputs and runtime conditions before execution."""
    selftest()
    torch, u, t, b, d, a, v, p, old, entries, nums, state, ref = sources()
    need(torch.cuda.is_available(), 'CUDA_REQUIRED')
    free, total = torch.cuda.mem_get_info()
    print('GPU_FREE_GIB', round(free / 1024 ** 3, 3), flush=True)
    need(free >= 7 * 1024 ** 3, 'GPU_FREE_LT_7GIB: do not stop other services automatically')
    print('V83_PREFLIGHT_PASS', flush=True)

def metrics(ref, rows, key, idx):
    """Implement the metrics operation in this experiment.

    Args:
        ref: Input to the operation; see its use in the implementation.
        rows: Input to the operation; see its use in the implementation.
        key: Input to the operation; see its use in the implementation.
        idx: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    r = {key(x): x for x in ref}
    q = {key(x): x for x in rows}
    need(len(r) == len(q) == 908 and set(r) == set(q), 'DEV_KEYS')
    out = {}
    groups = {'all': lambda x: True, 'pocket': lambda x: x['category'] == 32, 'neckline': lambda x: x['category'] == 33, 'tiny_lt_0.1pct': lambda x: x['area_fraction'] < 0.001}
    for name, pred in groups.items():
        ids = [k for k, x in r.items() if pred(x)]
        c = collections.Counter(((bool(r[k]['sweep'][idx]['success']), bool(q[k]['sweep'][idx]['success'])) for k in ids))
        out[name] = {'n': len(ids), 'reference_correct': c[True, True] + c[True, False], 'candidate_correct': c[True, True] + c[False, True], 'fixes': c[False, True], 'regressions': c[True, False]}
    return out

def recovery_files(torch, state, ref, d):
    """Implement the recovery files operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .load.
        state: Input to the operation; see its use in the implementation. Accesses: ['architecture'], ['classes'], ['train_counts'], ['epochs'], ['model'].
        ref: Input to the operation; see its use in the implementation.
        d: Input to the operation; see its use in the implementation. Accesses: .key, .TH.

    Returns:
        2-element tuple. See the branches below for exact values."""
    need(sha(H / 'v83.py') == '981d92e6834fc26b3152ca50600de50cb521819a6d0c5d5617a920fd9722caf5', 'ORIGINAL_V83_SCRIPT_DRIFT')
    need(O.is_dir() and (not DEST.exists()) and (not LATEST.exists()), 'PRESERVE_PRIOR_OUTPUT')
    need(all(((O / f).is_file() for f in ('A.pth', 'A_RECORDS.json', 'SUMMARY.json', 'REPLAY_CHECK.json'))), 'MISSING_A_RECOVERY_FILES')
    need(not any(((O / f).exists() for f in ('B.pth', 'B_RECORDS.json', 'SUMMARY_BEFORE_RESUME.json', 'RECOVERED_BLOCKER.json'))), 'B_OR_RECOVERY_ALREADY_EXISTS')
    prior = read(O / 'SUMMARY.json')
    replay = read(O / 'REPLAY_CHECK.json')
    rr = read(O / 'A_RECORDS.json')
    need(prior.get('status') == 'RUNNING' and prior.get('arms') == {} and (prior.get('source_checkpoint_sha256') == CK) and (prior.get('reference_records_sha256') == REF) and (prior.get('steps_per_arm') == 777) and (prior.get('seed') == SEED), 'UNEXPECTED_PRIOR_SUMMARY')
    need(replay.get('mismatches') == 0 and replay.get('correct') == 524, 'BASELINE_REPLAY_INVALID')
    saved = torch.load(O / 'A.pth', map_location='cpu', weights_only=True)
    need(saved.get('v83_arm') == 'A' and saved.get('v83_parent_sha256') == CK and (saved.get('v83_epochs') == 1) and (saved.get('epochs') == state['epochs'] + 1) and (saved.get('architecture') == state['architecture']) and (saved.get('classes') == state['classes']) and (saved.get('train_counts') == state['train_counts']), 'A_CHECKPOINT_METADATA')
    need(set(saved['model']) == set(state['model']) and all((saved['model'][k].shape == state['model'][k].shape for k in state['model'])), 'A_CHECKPOINT_SHAPES')
    metrics(ref, rr, d.key, d.TH.index(0.4))
    if (O / 'BLOCKER.json').exists():
        err = read(O / 'BLOCKER.json')
        need('int64 is not JSON serializable' in err.get('error', ''), 'UNEXPECTED_PRIOR_BLOCKER')
    return (prior, rr)

def resume_preflight():
    """Implement the resume preflight operation in this experiment."""
    preflight()
    torch, u, t, b, d, a, v, p, old, entries, nums, state, ref = sources()
    recovery_files(torch, state, ref, d)
    print('V83_RESUME_PREFLIGHT_PASS: A checkpoint and records present', flush=True)

def train(args):
    """Run the declared training procedure and record its results.

    Args:
        args: Input to the operation; see its use in the implementation. Accesses: .allow_live_gpu, .confirm_data_authorization."""
    need(args.allow_live_gpu and args.confirm_data_authorization, 'GPU_AND_DATA_AUTHORIZATION_REQUIRED')
    selftest()
    torch, u, t, b, d, a, v, p, old, entries, nums, state, ref = sources()
    need(torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 7 * 1024 ** 3, 'GPU_FREE_LT_7GIB')
    prior, rr = recovery_files(torch, state, ref, d)
    idx = d.TH.index(0.4)
    keys = {d.key(r) for r in ref}
    mismatches = 0
    shutil.copy2(O / 'SUMMARY.json', O / 'SUMMARY_BEFORE_RESUME.json')
    if (O / 'BLOCKER.json').exists():
        (O / 'BLOCKER.json').rename(O / 'RECOVERED_BLOCKER.json')
    groups = collections.defaultdict(list)
    for i, (f, j, c) in enumerate(entries):
        groups[f].append((i, j))
    areas = np.zeros(N, dtype=np.float64)
    for f, ii in groups.items():
        with np.load(f, allow_pickle=False) as z:
            for i, j in ii:
                areas[i] = np.count_nonzero(z['y'][j]) / z['y'][j].size
    need(np.all(areas > 0), 'ZERO_POSITIVE_MASK')
    base = np.array([u.factor(areas[i]) / math.sqrt(nums[c]) for i, (_, _, c) in enumerate(entries)])
    extra = np.array([boost(c + 27, areas[i]) for i, (_, _, c) in enumerate(entries)])
    need(np.all(np.isfinite(base)) and np.all(base > 0), 'WEIGHTS')
    result = {'status': 'RUNNING', 'source_checkpoint_sha256': CK, 'reference_records_sha256': REF, 'seed': SEED, 'train_queries': N, 'epochs_per_arm': 1, 'steps_per_arm': 777, 'batch_size': 16, 'fixed_threshold': 0.4, 'holdout_image_reads': 0, 'baseline_correct': 524, 'baseline_replay_mismatches': mismatches, 'arms': {}, 'limits': ['Single seed and one continuation epoch, development-only; same frozen V69 checkpoint and training cache, reset optimizers; only sampling weights differ', 'Target priorities selected using legacy DEV908; no independent validation; positive-only geometric parent ROI; original full-image area and resized training proxy differ', 'No model-service changes, production promotion or full-chain latency test']}
    s = a.summarize(rr, old)
    result['recovery'] = {'A_reused': True, 'A_records_sha256': sha(O / 'A_RECORDS.json'), 'A_training_loss_and_draw_counts': 'not persisted before original serialization failure', 'A_steps_source': 'checkpoint metadata and original save-after-777-step gate; not independently logged in summary'}
    result['arms']['A'] = {'fixed_0.4': s['overall']['sweep'][idx], 'per_class': {k: z['sweep'][idx] for k, z in s['per_class'].items()}, 'vs_v69': metrics(ref, rr, d.key, idx), 'checkpoint_sha256': sha(O / 'A.pth'), 'mean_loss': None, 'draw_counts': None, 'steps': 777, 'recovered': True}
    write(O / 'SUMMARY.json', result)
    print('V83 A_RECOVERED', result['arms']['A']['fixed_0.4'], flush=True)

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
    for arm, w in [('B', base * extra)]:
        a.seed(torch)
        m = v.build(torch)
        m.load_state_dict(state['model'], strict=True)
        m = m.cuda()
        opt = torch.optim.AdamW([{'params': m.encoder.parameters(), 'lr': 5e-05}, {'params': [q for k, q in m.named_parameters() if not k.startswith('encoder.')], 'lr': 0.0005}], weight_decay=0.0001)
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        sampler = torch.utils.data.WeightedRandomSampler(w.tolist(), num_samples=N, replacement=True, generator=torch.Generator().manual_seed(SEED))
        loader = torch.utils.data.DataLoader(DS(), batch_size=16, sampler=sampler, num_workers=0, generator=torch.Generator().manual_seed(SEED))
        m.train()
        losses = []
        draws = collections.Counter()
        for step, (x, y, c, ii) in enumerate(loader, 1):
            draws.update((str(entries[i][2] + 27) for i in ii.tolist()))
            draws['tiny_proxy'] += sum((areas[i] < 0.001 for i in ii.tolist()))
            x = x.cuda().float() / 255.0
            y = y.cuda().float()
            c = c.cuda()
            loss = a.loss_fn(torch, m(x)[torch.arange(len(x), device='cuda'), c], y, 'focal_dice')
            need(torch.isfinite(loss).item(), 'NONFINITE')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
            if step % 100 == 0:
                print('V83', arm, step, '/777', statistics.mean(losses[-100:]), flush=True)
        need(len(losses) == 777, 'STEPS')
        m.eval()
        dest = O / f'{arm}.pth'
        torch.save({**state, 'model': m.state_dict(), 'epochs': state['epochs'] + 1, 'v83_arm': arm, 'v83_parent_sha256': CK, 'v83_epochs': 1}, dest)
        rr = a.evaluate(torch, m, old, p, nums, keys)
        write(O / f'{arm}_RECORDS.json', rr)
        s = a.summarize(rr, old)
        result['arms'][arm] = {'fixed_0.4': s['overall']['sweep'][idx], 'per_class': {k: z['sweep'][idx] for k, z in s['per_class'].items()}, 'vs_v69': metrics(ref, rr, d.key, idx), 'checkpoint_sha256': sha(dest), 'mean_loss': statistics.mean(losses), 'draw_counts': dict(draws), 'steps': len(losses)}
        write(O / 'SUMMARY.json', result)
        print(arm, result['arms'][arm]['fixed_0.4'], flush=True)
        del m, opt
        torch.cuda.empty_cache()
    result['B_vs_A'] = metrics(read(O / 'A_RECORDS.json'), read(O / 'B_RECORDS.json'), d.key, idx)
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
        import shutil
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
    elif args.phase == 'preflight':
        need(args.confirm_data_authorization, 'CONFIRM_DATA_AUTHORIZATION_REQUIRED')
        resume_preflight()
    elif args.phase == 'pack':
        pack()
    else:
        try:
            train(args)
        except Exception as e:
            if O.is_dir() and (not DEST.exists()) and (not LATEST.exists()) and (not (O / 'BLOCKER.json').exists()):
                write(O / 'BLOCKER.json', {'error': str(e), 'traceback': traceback.format_exc()})
            raise
        pack()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L42: Historical label indices verified against V69 report and source category IDs.
# Original L84: Preserve original evidence; A is not retrained or re-evaluated.
