# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Common strict-I/O utilities. No labels, target boxes or GT exist in GPU package.
PRD3.2 NEW100 V9: Development-only integrated run, NOT an approved blind test.
"""
from __future__ import annotations
import csv, hashlib, json, math, os, statistics, zipfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = Path('/workspace')
RAW = ROOT / 'fashion_data/raw'
OUT = ROOT / 'PRD32_NEW100_FRESH_E2E_DEV_RUN_V9_RUN01'
MAN = HERE / 'RUN_INPUT_ONLY_100.jsonl'
MAN_SHA = 'af69290aa7fb2714ed6a3e19fe936e6bec53ed7dab5fe9269e853ff58de2af19'
V2_FROZEN = HERE / 'FROZEN_V2_PIXEL_SOURCE_DO_NOT_EDIT.py'
V2_FROZEN_SHA = 'd7c40505c3aec64440fa2d0e40c9e2fc4ed8ed8e0cb252bbe879797761167549'
PRJ = ROOT / 'fashion_multimodal_analysis'
SRC = PRJ / 'src'
CKPT = PRJ / 'outputs/recovery_20261008/v5_balanced150/checkpoint_epoch_15.pth'
CKPT_SHA = 'c5ba795225349b1c521aac0517ac7c493d9818dcc17d558ac4a3f6f8669452f0'
MODEL_FACTORY = SRC / 'fashion_multimodal_analysis/segmentation/modeling.py'
MODEL_FACTORY_SHA = 'e17c526cfae507e12d79f83ac1662aae6334497ee20be5547d54642da44d2454'
QWEN = ROOT / 'models/Qwen2.5-VL-7B-Instruct'
QWEN_CONFIG_SHA = '77d9ec7321cc572e3579e2c84799c9cadaded63c49ce93b101733349fc330c43'
EXPECTED_KEYS = {'candidate_id', 'source_group', 'image_path', 'image_sha256', 'width', 'height', 'referring_expression', 'vqa_question'}
CONTRACT = {'schema': 'prd32_new100_v9_development_integrated_evaluation', 'scope': '100_assistant_prefilled_user_chat_confirmed_five_categories_only', 'official_blind_test': False, 'formal_gt_signed': False, 'independent_source_approved': False, 'image_list_sha256': MAN_SHA, 'v5_checkpoint_sha256': CKPT_SHA, 'qwen_config_sha256': QWEN_CONFIG_SHA, 'frozen_language_source_sha256': V2_FROZEN_SHA, 'new_v5_predictions': True, 'live_qwen_language_two_repeats': True, 'binder': 'NEW_CONSERVATIVE_LEXICON_GEOMETRY_V1_NOT_HISTORIC_V3', 'binding_min_iou': 0.6, 'binding_min_margin': 0.15, 'primary_vqa_view': 'LANGUAGE_BBOX_FULL', 'diagnostic_vqa_view': 'BOUND_V5_MASK_FULL', 'never_read_gt_on_gpu': True, 'no_target_box_supplied_to_inference': True, 'no_automatic_fail_open': True, 'not_prd_8_class_acceptance': True}

def sha(path: Path) -> str:
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        path: Path of the local artifact.

    Returns:
        result of h.hexdigest. See the branches below for exact values."""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(2 ** 20), b''):
            h.update(chunk)
    return h.hexdigest()

def read_rows(path):
    """Implement the read rows operation in this experiment.

    Args:
        path: Path of the local artifact.

    Returns:
        result of list. See the branches below for exact values."""
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def save_json(path, obj):
    """Persist the specified object to JSON.

    Args:
        path: Path of the local artifact. Accesses: .with_name, .parent, .name.
        obj: Input to the operation; see its use in the implementation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)

def save_csv(path, rows, fields):
    """Persist the specified records to CSV.

    Args:
        path: Path of the local artifact. Accesses: .with_name, .parent, .name.
        rows: Input to the operation; see its use in the implementation.
        fields: Input to the operation; see its use in the implementation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    os.replace(temp, path)

def load_jl(path):
    """Read the JSONL records from the local result ledger.

    Args:
        path: Path of the local artifact. Accesses: .exists, .read_text.

    Returns:
        list. See the branches below for exact values."""
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text('utf8').splitlines() if l.strip()]

def append_jsonl(path, row):
    """Append one result record to the local JSONL ledger.

    Args:
        path: Path of the local artifact. Accesses: .parent, .open.
        row: One experiment record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf8') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())

def manifest(check_images=True):
    """Implement the manifest operation in this experiment.

    Args:
        check_images: Input to the operation; see its use in the implementation.

    Returns:
        `rs`. See the branches below for exact values.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    from PIL import Image
    if sha(MAN) != MAN_SHA:
        raise RuntimeError('V9_MODEL_INPUT_MANIFEST_SHA_MISMATCH')
    if sha(V2_FROZEN) != V2_FROZEN_SHA:
        raise RuntimeError('FROZEN_LANGUAGE_SOURCE_SHA_MISMATCH')
    rs = load_jl(MAN)
    if len(rs) != 100 or len({r['candidate_id'] for r in rs}) != 100 or len({r['image_sha256'] for r in rs}) != 100:
        raise RuntimeError('EXPECT_100_UNIQUE_IMAGES')
    if any((set(r) != EXPECTED_KEYS for r in rs)):
        raise RuntimeError('INPUT_SCHEMA_HAS_UNEXPECTED_FIELDS_OR_MISSING_FIELDS')
    known = {'fashionai_test_a', 'generic_test'}
    for r in rs:
        cid = r['candidate_id']
        if r['source_group'] not in known:
            raise RuntimeError('UNEXPECTED_SOURCE_GROUP:' + cid)
        if not cid.startswith('NEW') or not cid[3:].isdigit():
            raise RuntimeError('BAD_IMAGE_ID:' + cid)
        if not isinstance(r['width'], int) or not isinstance(r['height'], int) or r['width'] < 100 or (r['height'] < 100):
            raise RuntimeError('BAD_IMAGE_SIZE:' + cid)
        for k in ['referring_expression', 'vqa_question']:
            s = r[k]
            bad = ['human_gt', 'GT:', '标准答案：', '答案是', '红框标注', 'pred_000']
            if not isinstance(s, str) or len(s.strip()) < 5 or any((t.lower() in s.lower() for t in bad)):
                raise RuntimeError('UNSAFE_MODEL_INPUT_TEXT:' + cid + ':' + k)
        if not isinstance(r['image_sha256'], str) or len(r['image_sha256']) != 64:
            raise RuntimeError('BAD_IMAGE_SHA:' + cid)
        path = Path(r['image_path']).resolve()
        if not path.is_relative_to(RAW.resolve()):
            raise RuntimeError('IMAGE_PATH_OUTSIDE_RAW_ROOT:' + cid)
        if check_images:
            if not path.is_file() or sha(path) != r['image_sha256']:
                raise RuntimeError('RAW_IMAGE_MISSING_OR_SHA_MISMATCH:' + cid)
            with Image.open(path) as im:
                if im.size != (r['width'], r['height']):
                    raise RuntimeError('RAW_IMAGE_DIMENSION_MISMATCH:' + cid)
                im.verify()
    return rs

def check_v5():
    """Validate the frozen V5 prerequisites for this NEW100 run.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not CKPT.is_file() or sha(CKPT) != CKPT_SHA:
        raise RuntimeError('FROZEN_V5_CHECKPOINT_MISSING_OR_SHA_MISMATCH')
    if not MODEL_FACTORY.is_file() or sha(MODEL_FACTORY) != MODEL_FACTORY_SHA:
        raise RuntimeError('MODEL_FACTORY_MISSING_OR_SHA_MISMATCH')
    runtime = SRC / 'fashion_multimodal_analysis/evaluation/runtime.py'
    if not runtime.is_file():
        raise RuntimeError('V5_EVALUATION_RUNTIME_MISSING')

def check_qwen():
    """Validate the local Qwen prerequisites for this NEW100 run.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    conf = QWEN / 'config.json'
    if not conf.is_file() or sha(conf) != QWEN_CONFIG_SHA:
        raise RuntimeError('PINNED_QWEN_CONFIG_MISSING_OR_SHA_MISMATCH')

def output_init():
    """Create or validate the isolated experiment output location.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / 'RUN_PROTOCOL.json'
    if p.exists():
        if json.loads(p.read_text(encoding='utf8')) != CONTRACT:
            raise RuntimeError('OUTPUT_PROTOCOL_CHANGED__NEW_DIR_NEEDED')
    elif any(OUT.iterdir()):
        raise RuntimeError('OUTPUT_NONEMPTY_WITHOUT_PROTOCOL')
    else:
        save_json(p, CONTRACT)

def pct(arr, q):
    """Implement the pct operation in this experiment.

    Args:
        arr: Input to the operation; see its use in the implementation.
        q: Input to the operation; see its use in the implementation.

    Returns:
        None, result of round. See the branches below for exact values."""
    if not arr:
        return None
    s = sorted(arr)
    i = (len(s) - 1) * q
    low = int(i)
    hi = min(len(s) - 1, low + 1)
    return round(s[low] * (hi - i) + s[hi] * (i - low), 3)

def iou(a, b):
    """Compute overlap for the boxes or masks using this module’s convention.

    Args:
        a: Parsed configuration or first operand, as used below. Accesses: [0], [1], [2], [3].
        b: Second operand or bounding-box input, as used below. Accesses: [0], [1], [2], [3].

    Returns:
        computed result. See the branches below for exact values."""
    a = [float(x) for x in a]
    b = [float(x) for x in b]
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0

def zip_result():
    """Implement the zip result operation in this experiment.

    Returns:
        `dest`. See the branches below for exact values.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT / 'PRD32_NEW100_V9_STAGE_OUTPUT_UPLOAD_THIS.zip'
    with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for file in sorted(OUT.iterdir()):
            if file.is_file() and file != dest and (file.suffix in ('.json', '.jsonl', '.csv', '.txt')):
                z.write(file, file.name)
        selections = OUT / 'BINDING_STABLE100_NO_GT.csv'
        if selections.exists():
            for row in read_rows(selections):
                if row.get('stable_selection') != 'True':
                    continue
                file = OUT / row['mask_file']
                if file.is_file():
                    z.write(file, row['mask_file'])
        for name in ['v5_previews', 'vqa_previews']:
            folder = OUT / name
            if folder.is_dir():
                for file in sorted(folder.glob('*.jpg')):
                    z.write(file, str(file.relative_to(OUT)))
    with zipfile.ZipFile(dest, 'r') as z:
        bad = z.testzip()
        if bad:
            raise RuntimeError('OUTPUT_ZIP_CORRUPT:' + bad)
    print('UPLOAD_THIS:', dest, flush=True)
    return dest

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L133: only selected masks, no raw photographs; keep output compact.
