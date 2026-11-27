# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""PRD 3.2 language-only target localization V2: original image + referring phrase -> ORIGINAL-IMAGE PIXEL bbox.

The inference process NEVER reads previous instance IDs, marked images, masks, boxes, labels, or GT.
Results are DEV60 non-blind research only. Evaluation must be performed in a separate process.
"""
from __future__ import annotations
import argparse, datetime, hashlib, json, os, random, re, statistics, sys, time, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'INPUT_ONLY' / 'REQUESTS39.jsonl'
EXPECTED_MANIFEST_SHA = 'ef16ea6e98d5049d81dde5e6492bb14c34deace02e436d31e80c48b9a1e85b2a'
EXPECTED_MODEL_CONFIG_SHA = '77d9ec7321cc572e3579e2c84799c9cadaded63c49ce93b101733349fc330c43'
MAX_PIXELS = 401408
MAX_OUTPUT_TOKENS = 192
SYSTEM_PROMPT = '你是服饰图片目标定位器。根据自然语言指代，定位唯一对应的衣物或区域。你收到的用户消息会给出原始图片宽度W和高度H（单位都是像素）。只输出严格合法的 JSON 对象：{"bbox":[x1,y1,x2,y2]} 或 {"bbox":null}。坐标使用原始图片像素坐标，不是0到1000归一化坐标，不是内部缩放后的图像坐标。左上角(0,0)，右下角(W,H)；必须满足0<=x1<x2<=W，0<=y1<y2<=H。请尽量贴合被指代的目标衣物而非整个人。目标不存在、指代歧义或边界无法判断时输出 {"bbox":null}。不要添加解释、Markdown、代码块、额外冒号或多余括号。'

def sha(data):
    """Compute a SHA-256 digest for reproducible identity checks.

    Args:
        data: Input to the operation; see its use in the implementation.

    Returns:
        result of hashlib.sha256(data).hexdigest. See the branches below for exact values."""
    return hashlib.sha256(data).hexdigest()

def dump(path, obj):
    """Serialize the supplied record to the specified artifact path.

    Args:
        path: Path of the local artifact.
        obj: Input to the operation; see its use in the implementation."""
    p = Path(path)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, p)

def load_input():
    """Implement the load input operation in this experiment.

    Returns:
        `rows`. See the branches below for exact values.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if sha(MANIFEST.read_bytes()) != EXPECTED_MANIFEST_SHA:
        raise RuntimeError('MODEL_INPUT_MANIFEST_SHA_CHANGED')
    rows = [json.loads(line) for line in MANIFEST.read_text('utf-8').splitlines() if line.strip()]
    required = {'question_id', 'case_id', 'image_relpath', 'image_sha256', 'referring_expression'}
    forbidden_tokens = ('红框', 'pred_', 'mask', 'bbox', 'gt标注', '第021题')
    if len(rows) != 39 or len({r['question_id'] for r in rows}) != 39 or len({r['case_id'] for r in rows}) != 39:
        raise RuntimeError('EXPECTED_39_DISTINCT_INPUTS')
    if any((r['question_id'] == 'VQA3.2-021' for r in rows)):
        raise RuntimeError('DISPUTED_021_MUST_BE_EXCLUDED')
    for r in rows:
        if set(r) != required:
            raise RuntimeError('UNEXPECTED_MODEL_INPUT_FIELDS:' + r['question_id'])
        if not (r['question_id'].startswith('VQA3.2-') and r['case_id'].startswith('fresh_dev_')):
            raise RuntimeError('UNEXPECTED_IDS')
        phrase = r['referring_expression'].strip()
        if not phrase or any((x in phrase.lower() for x in forbidden_tokens)):
            raise RuntimeError('UNSAFE_EXPRESSION:' + r['question_id'])
        path = (ROOT / r['image_relpath']).resolve()
        allowed = (ROOT / 'INPUT_ONLY' / 'verified_originals').resolve()
        if path.parent != allowed or not path.is_file():
            raise RuntimeError('IMAGE_PATH_NOT_ALLOWED:' + str(path))
        if sha(path.read_bytes()) != r['image_sha256']:
            raise RuntimeError('IMAGE_SHA_MISMATCH:' + r['question_id'])
        from PIL import Image
        with Image.open(path) as im:
            im.verify()
        r['resolved_image_path'] = str(path)
    return rows

def parse_box(text, width, height):
    """Do not silently infer coordinates from free text; strict JSON is deliberate."""
    s = text.strip()
    if s.startswith('```'):
        s = re.sub('^```(?:json)?\\s*|\\s*```$', '', s, flags=re.IGNORECASE).strip()
    try:
        obj = json.loads(s)
    except Exception:
        return ('UNPARSEABLE', None)
    if not isinstance(obj, dict) or 'bbox' not in obj:
        return ('INVALID_SCHEMA', None)
    b = obj['bbox']
    if b is None:
        return ('ABSTAIN', None)
    if not isinstance(b, list) or len(b) != 4 or any((isinstance(v, bool) or not isinstance(v, (float, int)) for v in b)):
        return ('INVALID_BBOX', None)
    vals = [float(v) for v in b]
    if not (0 <= vals[0] < vals[2] <= width and 0 <= vals[1] < vals[3] <= height):
        return ('OUT_OF_IMAGE_BOUNDS', None)
    return ('BOX_VALID', vals)

def self_test():
    """Exercise the experiment’s embedded checks before a live run."""
    assert parse_box('{"bbox":[10,20,500,900]}', 1000, 1000)[0] == 'BOX_VALID'
    assert parse_box('```json\n{"bbox":null}\n```', 1000, 1000)[0] == 'ABSTAIN'
    assert parse_box('{"bbox":[1000,100,10,90]}', 1000, 1000)[0] == 'OUT_OF_IMAGE_BOUNDS'
    assert parse_box('bbox=10,20,30,40', 1000, 1000)[0] == 'UNPARSEABLE'
    assert parse_box('{"bbox":[1,true,5,8]}', 1000, 1000)[0] == 'INVALID_BBOX'
    rows = load_input()
    print('SELF_TEST_OK, SHA_VERIFIED_MODEL_INPUTS:', len(rows), 'NO_GT_NO_MARKED_IMAGE')

def main():
    """Parse the command-line configuration and dispatch the requested experiment phase.

    Returns:
        None. See the branches below for exact values.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    p = argparse.ArgumentParser(description=__doc__)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument('--self-test', action='store_true')
    m.add_argument('--check', action='store_true')
    m.add_argument('--smoke', action='store_true')
    m.add_argument('--run', action='store_true')
    p.add_argument('--model-dir', default='/workspace/models/Qwen2.5-VL-7B-Instruct')
    p.add_argument('--output-dir', default='/workspace/PRD32_1120_LANGUAGE_ONLY_LOCALIZATION_V2_PIXEL_RUN01')
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--seed', type=int, default=20261123)
    p.add_argument('--gpu-memory-utilization', type=float, default=0.82)
    p.add_argument('--max-model-len', type=int, default=2048)
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if args.repeats not in (1, 2, 3):
        p.error('--repeats must be 1, 2 or 3')
    if not 0.65 <= args.gpu_memory_utilization <= 0.92:
        p.error('GPU utilization outside .65-.92')
    rows = load_input()
    print('INPUT_CHECK_OK: 39/39 originals SHA verified; 021 excluded; no GT/mask/marked images')
    print('MANIFEST_SHA:', EXPECTED_MANIFEST_SHA, 'SYSTEM_PROMPT_SHA:', sha(SYSTEM_PROMPT.encode()))
    if args.check:
        return
    modeldir = Path(args.model_dir)
    conf = modeldir / 'config.json'
    if not conf.is_file():
        raise RuntimeError('MISSING_LOCAL_MODEL_CONFIG:' + str(conf))
    if sha(conf.read_bytes()) != EXPECTED_MODEL_CONFIG_SHA:
        raise RuntimeError('MODEL_CONFIG_SHA_MISMATCH: model differs from frozen Graph baseline')
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA_REQUIRED')
    free, total = torch.cuda.mem_get_info()
    if free / 2 ** 30 < 19:
        raise RuntimeError('GPU_FREE_MEMORY_LT_19GiB')
    processor = AutoProcessor.from_pretrained(str(modeldir), local_files_only=True)
    processor.image_processor.max_pixels = MAX_PIXELS
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    os.environ.setdefault('VLLM_NO_USAGE_STATS', '1')
    out = Path(args.output_dir).resolve()
    if out == ROOT.resolve() or ROOT.resolve() in out.parents:
        raise RuntimeError('OUTPUT_MUST_BE_OUTSIDE_PACKAGE')
    if out.exists() and any(out.iterdir()) and (not (out / 'run_config.json').is_file()):
        raise RuntimeError('OUTPUT_NONEMPTY_WITHOUT_CONFIG; USE_NEW_OUTPUT_DIR')
    out.mkdir(parents=True, exist_ok=True)
    order = []
    repeats = 1 if args.smoke else args.repeats
    if args.smoke:
        sample_ids = {'VQA3.2-007', 'VQA3.2-016', 'VQA3.2-018', 'VQA3.2-035'}
        subset = [r for r in rows if r['question_id'] in sample_ids]
        assert len(subset) == 4
    else:
        subset = rows
    for rep in range(1, repeats + 1):
        group = list(subset)
        random.Random(args.seed + rep).shuffle(group)
        order += [(rep, r) for r in group]
    cfg = {'schema': 'prd32_1120_language_only_localization_v2_pixel', 'mode': 'smoke' if args.smoke else 'run', 'scope': 'DEV60_ONLY_NONBLIND', 'holdout_used': False, 'gt_loaded': False, 'case_count': len(subset), 'repeats': repeats, 'seed': args.seed, 'manifest_sha256': EXPECTED_MANIFEST_SHA, 'system_prompt_sha256': sha(SYSTEM_PROMPT.encode()), 'model_config_sha256': EXPECTED_MODEL_CONFIG_SHA, 'model_dir': str(modeldir.resolve()), 'dtype': 'bfloat16', 'engine': 'vllm-graph', 'max_model_len': args.max_model_len, 'max_pixels': MAX_PIXELS, 'max_output_tokens': MAX_OUTPUT_TOKENS, 'decode': 'greedy: temperature=0 top_p=1 top_k=-1', 'coordinate_contract': 'strict JSON ORIGINAL_IMAGE_PIXEL xyxy; 0<=x1<x2<=width; 0<=y1<y2<=height; null=abstain', 'gpu_memory_utilization': args.gpu_memory_utilization, 'versions': {'torch': torch.__version__, 'transformers': __import__('transformers').__version__, 'vllm': __import__('vllm').__version__}, 'note': 'V2 changes coordinate contract and prompt, not model or images. NONBLIND DEV60; reference GT is never loaded by GPU runner.'}
    cfgpath = out / 'run_config.json'
    if cfgpath.exists():
        if json.loads(cfgpath.read_text('utf-8')) != cfg:
            raise RuntimeError('OUTPUT_CONFIG_CONFLICT: USE_NEW_OUTPUT_DIR')
    else:
        dump(cfgpath, cfg)
    print('LOADING_VLLM_GRAPH_MODEL', flush=True)
    llm = LLM(model=str(modeldir), dtype='bfloat16', tensor_parallel_size=1, max_model_len=args.max_model_len, max_num_seqs=1, gpu_memory_utilization=args.gpu_memory_utilization, limit_mm_per_prompt={'image': 1}, mm_processor_kwargs={'max_pixels': MAX_PIXELS}, enforce_eager=False, trust_remote_code=False, generation_config='vllm')
    gen_cfg = modeldir / 'generation_config.json'
    gen = json.loads(gen_cfg.read_text('utf-8')) if gen_cfg.exists() else {}
    eos_ids = gen.get('eos_token_id') or [151645, 151643]
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    eos_ids = [int(x) for x in eos_ids]
    sampling = SamplingParams(temperature=0, top_p=1.0, top_k=-1, min_p=0.0, max_tokens=MAX_OUTPUT_TOKENS, min_tokens=0, repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0, ignore_eos=False, stop_token_ids=[x for x in eos_ids if x != eos_ids[0]], skip_special_tokens=True, detokenize=True)

    def infer(r, rep, idx):
        """Run the configured inference operation and collect its output.

        Args:
            r: Input to the operation; see its use in the implementation. Accesses: ['resolved_image_path'], ['question_id'], ['case_id'], ['image_sha256'], ['referring_expression'].
            rep: Input to the operation; see its use in the implementation.
            idx: Input to the operation; see its use in the implementation.

        Returns:
            mapping. See the branches below for exact values."""
        path = Path(r['resolved_image_path'])
        torch.cuda.synchronize()
        start = time.perf_counter()
        with Image.open(path) as f:
            im = f.convert('RGB')
        w, h = im.size
        prompt = processor.apply_chat_template([{'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM_PROMPT}]}, {'role': 'user', 'content': [{'type': 'image', 'image': str(path)}, {'type': 'text', 'text': f"原图尺寸：宽={w}像素，高={h}像素。请用原图像素坐标定位：{r['referring_expression']}"}]}], tokenize=False, add_generation_prompt=True)
        result = llm.generate([{'prompt': prompt, 'multi_modal_data': {'image': im}}], sampling_params=sampling, use_tqdm=False)
        rr = result[0].outputs[0]
        torch.cuda.synchronize()
        ms = round((time.perf_counter() - start) * 1000, 3)
        status, xyxy = parse_box(rr.text, w, h)
        return {'question_id': r['question_id'], 'case_id': r['case_id'], 'repeat': rep, 'order_index': idx, 'image_sha256': r['image_sha256'], 'referring_expression': r['referring_expression'], 'response_text': rr.text, 'parse_status': status, 'bbox_original_pixel_xyxy': xyxy, 'bbox_norm_0_1000': None if xyxy is None else [round(xyxy[0] * 1000 / w, 2), round(xyxy[1] * 1000 / h, 2), round(xyxy[2] * 1000 / w, 2), round(xyxy[3] * 1000 / h, 2)], 'image_width': w, 'image_height': h, 'generated_tokens': len(rr.token_ids or []), 'finish_reason': getattr(rr, 'finish_reason', None), 'wall_e2e_ms': ms, 'time_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    samples = out / 'samples.jsonl'
    existing = [json.loads(line) for line in samples.read_text('utf-8').splitlines() if line.strip()] if samples.exists() else []
    keymap = {(x['repeat'], x['question_id']): x for x in existing}
    if len(existing) != len(keymap):
        raise RuntimeError('DUPLICATE_RESUME_SAMPLES')
    expected = {(rep, r['question_id']): i for i, (rep, r) in enumerate(order, 1)}
    for k, v in keymap.items():
        if k not in expected or v['order_index'] != expected[k]:
            raise RuntimeError('RESUME_ORDER_CONFLICT')
    _ = infer(subset[0], 0, 0)
    print('WARMUP_OK', flush=True)
    for i, (rep, r) in enumerate(order, 1):
        key = (rep, r['question_id'])
        if key in keymap:
            continue
        result = infer(r, rep, i)
        with samples.open('a', encoding='utf-8') as f:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')
        keymap[key] = result
        print(f"{i}/{len(order)} {r['question_id']} rep={rep} {result['parse_status']} {result['wall_e2e_ms']}ms", flush=True)
    allrows = [keymap[rep, r['question_id']] for rep, r in order]
    vals = [x['wall_e2e_ms'] for x in allrows]
    counts = {s: sum((x['parse_status'] == s for x in allrows)) for s in sorted({x['parse_status'] for x in allrows})}
    summ = {'status': 'COMPLETE' if len(allrows) == len(order) else 'PARTIAL', 'requested': len(order), 'measured': len(allrows), 'unique_questions': len(subset), 'parse_status_counts': counts, 'valid_box_count': counts.get('BOX_VALID', 0), 'abstain_count': counts.get('ABSTAIN', 0), 'parse_or_format_failure_count': sum((v for k, v in counts.items() if k not in ('BOX_VALID', 'ABSTAIN'))), 'mean_latency_ms': round(statistics.mean(vals), 2) if vals else None, 'quality_scored': False, 'instance_binding_accuracy_scored': False, 'holdout_used': False, 'note': 'Boxes are only model outputs; no correctness without independent reference comparison.'}
    dump(out / 'summary.json', summ)
    archive = out / 'PRD32_1120_LANGUAGE_ONLY_LOCALIZATION_V2_PIXEL_RESULTS.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for name in ('run_config.json', 'summary.json', 'samples.jsonl'):
            z.write(out / name, name)
    print('RUN_COMPLETE:', json.dumps(summ, ensure_ascii=False))
    print('UPLOAD:', archive)
if __name__ == '__main__':
    main()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
# Original L2: -*- coding: utf-8 -*-
# Original L206: Warmup is explicitly excluded from measured records.
