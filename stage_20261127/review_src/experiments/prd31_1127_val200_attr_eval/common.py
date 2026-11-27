# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Shared VAL200 I/O, identity joins, prediction lookup and geometry helpers."""
import argparse, collections as C, csv, hashlib, io, json, math, statistics, sys, time, zipfile, traceback
from pathlib import Path
import numpy as np
from PIL import Image
H = Path(__file__).resolve().parent
PAIR = {'E0116': 'E0049', 'E0142': 'E0139'}

def need(x, m):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        m: Failure message or metric input, as used below.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not x:
        raise RuntimeError(m)

def read(p):
    """Load the recorded JSON artifact from its specified path.

    Args:
        p: Local path or input record, as used below. Accesses: .read_text.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(p.read_text(encoding='utf-8-sig'))

def sha(p):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        p: Local path or input record, as used below. Accesses: .open.

    Returns:
        result of hashlib.file_digest(f, 'sha256').hexdigest. See the branches below for exact values."""
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def rows(p):
    """Read tabular records from the specified CSV input.

    Args:
        p: Local path or input record, as used below. Accesses: .open.

    Returns:
        result of list. See the branches below for exact values."""
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def table(p, rr):
    """Write a CSV table using the current record schema.

    Args:
        p: Local path or input record, as used below. Accesses: .with_suffix.
        rr: Evaluation or output records. Accesses: [0]."""
    need(rr, 'EMPTY_TABLE')
    tmp = p.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rr[0]))
        w.writeheader()
        w.writerows(rr)
    tmp.replace(p)

def dump(p, x):
    """Serialize the supplied record to the specified artifact path.

    Args:
        p: Local path or input record, as used below. Accesses: .with_suffix.
        x: Input to the operation; see its use in the implementation."""
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    t.replace(p)

def unique(rr, key):
    """Build a keyed index and reject ambiguous duplicate identities.

    Args:
        rr: Evaluation or output records.
        key: Input to the operation; see its use in the implementation.

    Returns:
        `d`. See the branches below for exact values."""
    d = {key(x): x for x in rr}
    need(len(d) == len(rr), 'DUPLICATE_KEYS')
    return d

def setup(a):
    """Assemble the local inputs and dependencies required by this experiment.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .workspace.

    Returns:
        8-element tuple. See the branches below for exact values."""
    par = a.workspace / 'PRD31_32_1127_VAL200_PARALLEL'
    sys.path.insert(0, str(par))
    import run_eval as pe
    v, r, refs, _ = pe.setup(a)
    import gt_gate as g
    seg = par / 'seg'
    need((seg / 'SUMMARY.json').is_file(), 'COMPLETE_SEG_FIRST')
    pred = unique(read(seg / 'LOCAL_ONLY_PREDICTIONS.json'), lambda x: x['image_group'])
    ledger = unique(rows(seg / 'LOCAL_ONLY_SEG_LEDGER.csv'), lambda x: x['target'])
    need(len(pred) == 200 and set(pred) == {x['review_image_id'] for x in r} and (set(ledger) == set(refs)), 'SEG_SCOPE')
    ix = {t['target_id']: (row, t) for row in r for t in row['targets']}
    need(len(ix) == 611 and set(ix) == set(refs), 'TARGET_SCOPE')
    for row in r:
        q = pred[row['review_image_id']]
        need(q['image_sha256'] == row['image_sha256'], 'PRED_IMAGE_DRIFT')
        need(all((ledger[t['target_id']]['image_group'] == row['review_image_id'] and ledger[t['target_id']]['category'] == t['category'] for t in row['targets'])), 'LEDGER_ID_DRIFT')
    return (v, g, r, refs, ix, seg, pred, ledger)

def image(z, row):
    """Implement the image operation in this experiment.

    Args:
        z: Input to the operation; see its use in the implementation. Accesses: .read.
        row: One experiment record. Accesses: ['member'], ['image_sha256'], ['size'].

    Returns:
        `im`. See the branches below for exact values."""
    raw = z.read(row['member'])
    need(hashlib.sha256(raw).hexdigest() == row['image_sha256'], 'IMAGE_DRIFT')
    im = Image.open(io.BytesIO(raw)).convert('RGB')
    need(list(im.size) == row['size'], 'SIZE_DRIFT')
    return im

def predictions(row, pred, seg, ledger):
    """Retrieve the local predicted-instance evidence for the evaluation row.

    Args:
        row: One experiment record. Accesses: ['size'], ['targets'], ['review_image_id'].
        pred: Input to the operation; see its use in the implementation.
        seg: Input to the operation; see its use in the implementation. Accesses: .resolve.
        ledger: Input to the operation; see its use in the implementation.

    Returns:
        `out`. See the branches below for exact values."""
    q = pred[row['review_image_id']]
    ps = q['predictions']
    p = (seg / q['mask_file']).resolve()
    need(p.is_relative_to(seg.resolve()) and sha(p) == q['mask_sha256'], 'PRED_MASK_DRIFT')
    w, h = row['size']
    with np.load(p, allow_pickle=False) as f:
        need(f['size'].tolist() == [w, h] and f['packed'].shape == (len(ps), (w * h + 7) // 8), 'PRED_MASK_SHAPE')
        ms = [np.unpackbits(m, count=w * h).reshape(h, w).astype(bool) for m in f['packed']]
    out = {}
    used = set()
    for t in row['targets']:
        rec = ledger[t['target_id']]
        j = rec['pred_index']
        matched = rec['matched'].lower() == 'true'
        need(matched == bool(j), 'MATCH_DRIFT')
        if matched:
            j = int(j)
            need(0 <= j < len(ps) and j not in used, 'PRED_INDEX')
            used.add(j)
            out[t['target_id']] = (ps[j], ms[j])
    return out

def pack(a, out, name, summary):
    """Package the designated experiment outputs for local review or transfer.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .workspace.
        out: Input to the operation; see its use in the implementation.
        name: Input to the operation; see its use in the implementation.
        summary: Input to the operation; see its use in the implementation."""
    dump(out / 'SUMMARY.json', summary)
    dest = a.workspace / '00_PRD_LATEST/by_name' / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    need(not dest.exists(), 'PRESERVE_RESULTS:' + str(dest))
    tmp = dest.with_suffix('.tmp')
    need(not tmp.exists(), 'PRESERVE_TMP')
    with zipfile.ZipFile(tmp, 'x', zipfile.ZIP_DEFLATED) as z:
        z.write(out / 'SUMMARY.json', 'SUMMARY.json')
    with zipfile.ZipFile(tmp) as z:
        need(z.testzip() is None, 'CRC')
    tmp.replace(dest)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print('RESULT', dest, flush=True)

def configure(a):
    """Configure the local runtime for the selected evaluation device.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: .threads, .device.

    Returns:
        `torch`. See the branches below for exact values."""
    import torch
    torch.set_num_threads(a.threads)
    need(a.device == 'cpu' or (torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 3 * 1024 ** 3), 'GPU_UNAVAILABLE_OR_FREE_LT_3GIB; use CPU')
    return torch

def mask_iou(a, b):
    """Compute mask intersection-over-union under the module’s convention.

    Args:
        a: Parsed configuration or first operand, as used below.
        b: Second operand or bounding-box input, as used below.

    Returns:
        computed result. See the branches below for exact values."""
    n = int(np.count_nonzero(a | b))
    return float(np.count_nonzero(a & b) / n) if n else 0.0

def bbox(m):
    """Derive or validate the bounding box using the local coordinate convention.

    Args:
        m: Failure message or metric input, as used below.

    Returns:
        computed result. See the branches below for exact values."""
    y, x = np.where(m)
    return [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)] if len(x) else None

def box_iou(a, b):
    """Compute box intersection-over-union for the supplied coordinates.

    Args:
        a: Parsed configuration or first operand, as used below.
        b: Second operand or bounding-box input, as used below.

    Returns:
        0.0, computed result. See the branches below for exact values."""
    if a is None or b is None:
        return 0.0
    x, y, X, Y = a
    u, v, U, V = b
    i = max(0, min(X, U) - max(x, u)) * max(0, min(Y, V) - max(y, v))
    return i / max(1, (X - x) * (Y - y) + (U - u) * (V - v) - i)

def crop_box(m):
    """Implement the crop box operation in this experiment.

    Args:
        m: Failure message or metric input, as used below. Accesses: .shape.

    Returns:
        list. See the branches below for exact values."""
    h, w = m.shape
    x, y, X, Y = bbox(m)
    px = max(4, round(0.12 * (X - x)))
    py = max(4, round(0.12 * (Y - y)))
    return [max(0, x - px), max(0, y - py), min(w, X + px), min(h, Y + py)]

def resize_mask(m, size):
    """Implement the resize mask operation in this experiment.

    Args:
        m: Failure message or metric input, as used below.
        size: Input to the operation; see its use in the implementation.

    Returns:
        computed result. See the branches below for exact values."""
    return np.asarray(Image.fromarray((m > 0).astype('uint8') * 255).resize(size, Image.Resampling.NEAREST)) > 0

def tensor_input(im, parent, box):
    """Implement the tensor input operation in this experiment.

    Args:
        im: Image input. Accesses: .crop.
        parent: Input to the operation; see its use in the implementation.
        box: Input to the operation; see its use in the implementation.

    Returns:
        result of np.concatenate. See the branches below for exact values."""
    x, y, X, Y = box
    rgb = np.asarray(im.crop(tuple(box)).resize((160, 160), Image.Resampling.BILINEAR))
    m = resize_mask(parent[y:Y, x:X], (160, 160))
    return np.concatenate([rgb.transpose(2, 0, 1), m[None].astype('uint8') * 255], axis=0)

def common_limits():
    """Implement the common limits operation in this experiment.

    Returns:
        list. See the branches below for exact values."""
    return ['Historical data provenance is incomplete; diagnostic only. No TEST500 access.', 'V5 prediction cache uses fixed class-agnostic one-to-one box matching. Predicted-condition score is conditioned on reference target association; not a full production request benchmark.', 'CPU timing with possible contention is not formal GPU acceptance.']
