#!/usr/bin/env bash
# PRD 3.2 NEW100 V9 controlled development-only integrated run.
# Does NOT contain scoring reference, human target box or answer.
set -Eeuo pipefail
cd /workspace
P=/workspace/PRD32_NEW100_FRESH_E2E_DEV_RUN_V9
PY_V5="${PY_V5:-python}"
PY_QWEN="${PY_QWEN:-/workspace/.venvs/prd32_vllm/bin/python}"
CMD="${1:-}"
case "$CMD" in
  preflight)
    "$PY_V5" "$P/STAGE1_NEW100_V5_GPU.py" --selftest
    "$PY_V5" "$P/STAGE2_NEW100_FRESH_LANGUAGE_GPU.py" --selftest
    "$PY_V5" "$P/STAGE3_NEW100_BIND_CPU.py" --selftest
    "$PY_V5" "$P/STAGE4_NEW100_QWEN_VQA_GPU.py" --selftest
    "$PY_V5" "$P/STAGE1_NEW100_V5_GPU.py" --check
    "$PY_V5" "$P/STAGE2_NEW100_FRESH_LANGUAGE_GPU.py" --check
    ;;
  v5_pilot)
    "$PY_V5" -u "$P/STAGE1_NEW100_V5_GPU.py" --run --limit 5
    ;;
  v5_full)
    "$PY_V5" -u "$P/STAGE1_NEW100_V5_GPU.py" --run --limit 100
    ;;
  lang_pilot)
    "$PY_QWEN" -u "$P/STAGE2_NEW100_FRESH_LANGUAGE_GPU.py" --run --limit 5
    ;;
  lang_full)
    "$PY_QWEN" -u "$P/STAGE2_NEW100_FRESH_LANGUAGE_GPU.py" --run --limit 100
    ;;
  bind)
    "$PY_V5" -u "$P/STAGE3_NEW100_BIND_CPU.py" --run
    ;;
  vqa_pilot)
    "$PY_QWEN" -u "$P/STAGE4_NEW100_QWEN_VQA_GPU.py" --run --limit 1
    ;;
  vqa_full)
    "$PY_QWEN" -u "$P/STAGE4_NEW100_QWEN_VQA_GPU.py" --run --limit 100
    ;;
  pack)
    "$PY_V5" "$P/STAGE1_NEW100_V5_GPU.py" --pack
    ;;
  *)
    echo 'Usage: bash RUN_NEW100_V9_SERVER.sh preflight|v5_pilot|v5_full|lang_pilot|lang_full|bind|vqa_pilot|vqa_full|pack' >&2
    exit 2;;
esac
