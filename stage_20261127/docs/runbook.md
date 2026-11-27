# GPU 运行与复现说明

## 运行前

- 原始服务器目录中的输入、输出和模型必须保持原位；不要从归档阅读副本运行。
- 先核查授权、锁文件、模型哈希、Python/Torch/Transformers/vLLM 版本、显存和输出目录。
- 不要删除 `PRESERVE_*`、LOCK、数据准入或参考答案隔离检查来绕过失败。
- 不在已有结果目录重复运行会写入结果的阶段；按原脚本支持的参数新建运行路径。

## 关键实验顺序

| 模块 | 原始 GPU 目录（以服务器现有实际路径为准） | 入口 | 说明 |
|---|---|---|---|
| PRD 3.1 分割 | PRD31_1124_V64_4_FRESH_DATA_AB | v64_4.py | 等预算新/旧数据训练对照 |
| PRD 3.1 分割 | PRD31_1125_V71_SEG_EXPANSION_GATE | v71.py、v72.py、v73.py | 数据门禁、扩大训练及配比对照 |
| PRD 3.1 部件 | PRD31_1124_V66_PART_LOCALIZATION_PILOT | v66.py、v69.py、v115–v124.py | 几何、监督、检测器及回归 |
| PRD 3.1 属性 | PRD31_1126_V95_PATTERN_CONFIDENCE_ROUTING 等 | v95.py、v98.py、v102.py | 图案置信度、标签及颜色特征 |
| PRD 3.2 NEW100 | PRD32_NEW100_FRESH_E2E_DEV_RUN_V9 | RUN_NEW100_V9_SERVER.sh | V5→语言定位→绑定→VQA |
| PRD 3.2 VQA | PRD32_1126_V102_TYPED_EVIDENCE_REVIEW_AB | v102–v106.py | 同端点配对，设计证据与单次回答 |
| PRD 3.2 Tags/Copy | PRD32_1126_V96_TAGS_COPY_AB 等 | v96.py、v124.py、v140.py | 结构化设计、ROI 比较 |
| VAL200 样本与参考 | PRD32_1127_V142_INDEPENDENT_EVAL | v142.py | audit→prepare→lock-reference；参考锁固定 |
| VAL200 样本包装 | PRD31_32_1127_SHARED_VAL200 | shared_val.py | 共享样本审计及聚类 |
| VAL200 GT 门禁 | PRD31_32_1127_VAL200_GT_GATE | gt_gate.py | 掩码、父实例、来源审计 |
| VAL200 人工复核准备 | PRD31_32_1127_VAL200_REVIEW_PREP | review_prep.py | prepare，几何绑定与来源证据 |
| VAL200 分割与 Tags | PRD31_32_1127_VAL200_PARALLEL | run_eval.py | seg / tags 两条诊断支路 |
| VAL200 第二阶段 | PRD31_32_1127_VAL200_STAGE2 | stage2.py | prepare、lock-parts、score-tags、VQA/Copy 推理与评分 |
| VAL200 部件 | PRD31_1127_VAL200_PART_EVAL | part_eval.py | GT / 预测父框条件对比 |
| VAL200 属性 | PRD31_1127_VAL200_ATTR_EVAL | attr_eval.py、attr_eval_compat.py | GT/PRED × BASE/CAND；兼容版诊断单列 |
| PRD 3.3 检索 | PRD33_1127_V92_KB_RETRIEVAL_GATE | v92.py | CPU BM25、来源门禁与检索诊断 |
| PRD 3.3 预测接入 | PRD33_1127_V108_PRD31_PREDICTION_BRIDGE | v108.py | 真实上游预测接入，无 oracle 回退 |

上表是归档目录名及源码依赖推导，不是已经验证的运行环境清单。
各脚本实际参数以 `cli_reference.md` 和原始服务器文件为准。

## 可在本归档独立执行的无数据检查

```bash
python3 src/experiments/prd31_32_1127_val200_parallel/run_eval.py --phase selftest
python3 src/experiments/prd33_1127_v92_kb_retrieval_gate/v92.py --phase selftest
```

## NEW100 原服务器命令

仅在对应冻结文件、清单和虚拟环境均存在的授权 GPU 上运行：

```bash
cd /workspace/PRD32_NEW100_FRESH_E2E_DEV_RUN_V9
bash RUN_NEW100_V9_SERVER.sh preflight
# 后续按阶段运行 v5_pilot / v5_full / lang_pilot / lang_full /
# bind / vqa_pilot / vqa_full / pack；不要跳过检查。
```

本归档不自带原图、参考答案、模型、冻结配置或完整环境，不能在新机器上直接重跑全流程。
