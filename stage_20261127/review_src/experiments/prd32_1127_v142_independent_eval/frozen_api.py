# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Frozen local JSON API contract for the paired visual evaluation."""
import json, base64, urllib.request
BASE = 'http://127.0.0.1:8000/v1'
FIELDS = ('category', 'primary_color', 'pattern', 'visible_design', 'copy')
CATS = ('top', 'pants', 'skirt', 'outerwear', 'dress', 'shoe', 'bag', 'accessory')

def need(v, m):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        v: Input to the operation; see its use in the implementation.
        m: Failure message or metric input, as used below.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not v:
        raise RuntimeError(m)
SYSTEM = '你是电商服饰视觉解析助手。仅描述红框目标，不借用其他服饰的特征。类别必须属于 top,pants,skirt,outerwear,dress,shoe,bag,accessory。输出单个JSON对象，字段为 category,primary_color,pattern,visible_design,copy。颜色和图案用中文简洁描述；visible_design描述实际可见的领口、袖型、轮廓、结构或装饰，不可辨认用null。copy是一句简洁的中文商品描述，不虚构材质、工艺、品牌、功能、品质；不确定的细节不写入文案。不能识别的字段用null。禁止输出额外字段或分析过程。'

def payload(model, row, im, arm):
    """Create paired full-visual or prediction-conditioned JSON requests without reference answers.

    Args:
        model: Model object or model identifier used by the current operation.
        row: One experiment record. Accesses: ['pred'].
        im: Image input.
        arm: Declared comparison arm.

    Returns:
        mapping. See the branches below for exact values."""
    text = '识别红框内目标，输出完整商品标签和一条商品描述。'
    # The B arm receives upstream predictions, explicitly not human reference labels.
    if arm == 'B':
        text += ' 以下是已匹配的上游预测（不是人工真值，可能有误）：' + json.dumps(row['pred'], ensure_ascii=False) + '。保持这三个预测字段原样输出；仅根据红框视觉证据补充visible_design。文案仅在与图像及预测一致时生成；如预测与图像冲突，copy设为null，禁止自行编造。'
    return {'model': model, 'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(im).decode()}}, {'type': 'text', 'text': text}]}], 'temperature': 0, 'top_p': 1, 'max_tokens': 192, 'stream': False}

def parse(s):
    """Reject duplicate JSON keys, unexpected fields, invalid values and unknown categories.

    Args:
        s: Input to the operation; see its use in the implementation. Accesses: .strip, .startswith, .endswith, .split.

    Returns:
        `x`. See the branches below for exact values."""
    s = s.strip()
    if s.startswith('```') and s.endswith('```'):
        s = s.split('\n', 1)[1][:-3].strip()

    def unique(pairs):
        """Build a keyed index and reject ambiguous duplicate identities.

        Args:
            pairs: Input to the operation; see its use in the implementation.

        Returns:
            `d`. See the branches below for exact values."""
        d = {}
        for k, v in pairs:
            # Reject duplicate keys before normal JSON decoding can overwrite them.
            need(k not in d, 'DUPLICATE_KEY')
            d[k] = v
        return d
    x = json.loads(s, object_pairs_hook=unique)
    need(isinstance(x, dict) and set(x) == set(FIELDS), 'SCHEMA')
    need(all((v is None or (isinstance(v, str) and bool(v.strip())) for v in x.values())), 'FIELD_TYPE')
    need(x['category'] is None or x['category'] in CATS, 'CATEGORY')
    return x

def call(path, body=None, timeout=90):
    """Send a JSON request to the configured loopback endpoint with proxies disabled.

    Args:
        path: Path of the local artifact.
        body: Input to the operation; see its use in the implementation.
        timeout: Request timeout in seconds.

    Returns:
        result of json.load. See the branches below for exact values."""
    q = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body, ensure_ascii=False).encode(), headers={'Content-Type': 'application/json'})
    # Disable environment proxies for this loopback-only request.
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(q, timeout=timeout) as f:
        return json.load(f)

def model_id():
    """Require exactly one original Qwen2.5-VL-7B-Instruct model, not AWQ or GPTQ.

    Returns:
        `n`. See the branches below for exact values."""
    m = call('/models')['data']
    need(len(m) == 1, 'SINGLE_MODEL_REQUIRED')
    n = m[0]['id']
    need('qwen2.5-vl-7b-instruct' in n.lower() and (not any((x in n.lower() for x in ('awq', 'gptq')))), 'ORIGINAL_MODEL_REQUIRED')
    return n
