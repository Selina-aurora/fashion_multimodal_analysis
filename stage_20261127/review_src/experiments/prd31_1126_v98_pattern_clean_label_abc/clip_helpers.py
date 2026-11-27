# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""DEV60 expansion, 139 remaining instances. No production release."""
import argparse, csv, hashlib, io, json, math, os, statistics, time, zipfile
from pathlib import Path
from PIL import Image
H = Path(__file__).resolve().parent
R = H / 'reference'
O = H / 'output'
LABELS = {'category': {'top': 'a shirt or top', 'dress': 'a one-piece dress', 'pants': 'trousers or shorts', 'skirt': 'a separate skirt', 'shoe': 'footwear or a shoe', 'outerwear': 'a jacket or coat', 'bag': 'a handbag or bag', 'accessory': 'a fashion accessory such as jewelry or sunglasses'}, 'primary_color': {'黑色': 'black', '白色': 'white', '灰色': 'gray', '蓝色': 'blue', '深蓝色': 'navy blue', '浅蓝色': 'light blue', '红色': 'red', '粉色': 'pink', '绿色': 'green', '黄色': 'yellow', '棕色': 'brown', '米色': 'beige', '紫色': 'purple', '橙色': 'orange', '多色': 'multicolored'}, 'pattern': {'纯色': 'plain solid color without a visible pattern', '条纹': 'striped', '格纹': 'checkered or plaid', '波点': 'polka dots', '文字': 'visible printed text or lettering', '图案印花': 'a graphic print', '花卉': 'a floral print', '几何': 'geometric patterns', '动物图案': 'animal print', '破洞': 'ripped or distressed holes', '拼色': 'color blocking'}}
TEMPLATES = {'category': ['a photo of {}.', 'a close-up photo of {}.'], 'primary_color': ['a photo of a mainly {} fashion item.', 'a close-up of a fashion item whose main visible color is {}.'], 'pattern': ['a photo of a fashion item with {}.', 'a close-up of clothing or an accessory showing {}.']}
FIELDS = tuple(LABELS)

def need(x, msg):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        msg: Input to the operation; see its use in the implementation.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not x:
        raise RuntimeError(msg)

def sha(b):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        b: Second operand or bounding-box input, as used below.

    Returns:
        result of hashlib.sha256(b).hexdigest. See the branches below for exact values."""
    return hashlib.sha256(b).hexdigest()

def fs(p):
    """Implement the fs operation in this experiment.

    Args:
        p: Local path or input record, as used below.

    Returns:
        result of sha. See the branches below for exact values."""
    return sha(Path(p).read_bytes())

def read(p):
    """Load the recorded JSON artifact from its specified path.

    Args:
        p: Local path or input record, as used below.

    Returns:
        result of json.loads. See the branches below for exact values."""
    return json.loads(Path(p).read_text(encoding='utf8'))

def write(p, obj):
    """Persist the supplied artifact according to this experiment’s output format.

    Args:
        p: Local path or input record, as used below. Accesses: .write_text, .parent.
        obj: Input to the operation; see its use in the implementation."""
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')

def csvwrite(p, rows):
    """Write the rows to the specified CSV artifact.

    Args:
        p: Local path or input record, as used below. Accesses: .parent, .open.
        rows: Input to the operation; see its use in the implementation. Accesses: [0]."""
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def clip_path(explicit):
    """Implement the clip path operation in this experiment.

    Args:
        explicit: Input to the operation; see its use in the implementation.

    Returns:
        `p`, computed result. See the branches below for exact values."""

    def valid(p):
        """Implement the valid operation in this experiment.

        Args:
            p: Local path or input record, as used below.

        Returns:
            computed result, False. See the branches below for exact values."""
        try:
            return read(p / 'config.json').get('model_type') == 'clip' and ((p / 'model.safetensors').exists() or (p / 'pytorch_model.bin').exists() or (p / 'model.safetensors.index.json').exists() or (p / 'pytorch_model.bin.index.json').exists())
        except (OSError, ValueError):
            return False
    if explicit:
        p = Path(explicit).expanduser().resolve()
        need(valid(p), 'CLIP_MODEL_REQUIRED: local Hugging Face CLIP checkpoint directory, not an OpenAI .pt file')
        return p
    root = Path('/workspace/models')
    candidates = [root / 'clip-vit-base-patch32', root / 'openai' / 'clip-vit-base-patch32', root / 'CLIP' / 'clip-vit-base-patch32']
    for env in ('HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE'):
        if os.environ.get(env):
            candidates.extend((Path(os.environ[env]) / 'models--openai--clip-vit-base-patch32' / 'snapshots').glob('*'))
    caches = [Path('/workspace/fashion_multimodal_analysis/hf_cache/hub'), Path(os.environ.get('HF_HOME', str(Path.home() / '.cache/huggingface'))) / 'hub', Path('/workspace/.cache/huggingface/hub')]
    for cache in caches:
        candidates.extend((cache / 'models--openai--clip-vit-base-patch32' / 'snapshots').glob('*'))
    if root.exists():
        for config in root.glob('*clip*/config.json'):
            candidates.append(config.parent)
        for config in root.glob('*/*clip*/config.json'):
            candidates.append(config.parent)
    found = sorted({p.resolve() for p in candidates if valid(p)}, key=str)
    need(len(found) == 1, 'CLIP_MODEL_REQUIRED: found ' + str([str(x) for x in found]) + '; pass --clip-model /actual/local/HF_CLIP_directory. No automatic download.')
    return found[0]

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
