# 依赖与已知缺口

## 软件依赖

原源码实际导入 Python 标准库、numpy、Pillow、torch、torchvision、transformers、
vllm、pycocotools、joblib 等，并依赖项目主包 `fashion_multimodal_analysis`。
不同实验使用不同虚拟环境及冻结模型，不生成未经核验的统一 GPU requirements.txt。
当前新增归档验证工具仅依赖 Python 3.10+ 标准库；历史实验部分调用
`hashlib.file_digest` 等较新接口，请继续使用原始 py312 环境。

## 缺失的运行资产（示例，非穷尽）

| 依赖 | 证据/用途 |
|---|---|
| 项目主包 `fashion_multimodal_analysis` | 多个历史实验直接 import；本包只收集实验脚本 |
| `PRD32_1127_V125_INSTANCE_MASK_AB/v125.py` | VAL200 `run_eval.py` 的分割加载器 |
| V5、V69、CLIP、Qwen 检查点 | 模型加载、冻结头和源模型一致性检查 |
| `V70_COLOR_HEADS.npz`、`V65_HEADS.npz`、`V102_D_HEADS.npz`、`V92_HEADS.npz`、`V58_HEADS.npz`、`V58_ZERO_SCORES.npz` | VAL200 `attr_eval.py` 冻结属性头 |
| `LOCK.json`、`attribute_plan.json`、`encoder_env.json` | 属性模型规则、版本和哈希检查 |
| `LOCK_V99.json`、`V96_MODEL.joblib` | PRD 3.3 `integration.py` 的路由加载 |
| `knowledge_seed.jsonl`、`DEMO_QUERIES_DRAFT.jsonl` | V92 demo 路径；selftest 不依赖这两个文件 |
| Fashionpedia / DeepFashion2 源数据、标注、源清单 | 需要授权后在原环境读取，不随本包上传 |
| 历史局部 JSON/CSV、参考锁、逐条输出 | 多轮实验的配对、复核与评分依赖 |

`source_index.csv` 给出原始源码中静态发现的 import、资产文件名与锁字符串。
动态路径、运行时导入和跨目录依赖需继续在 GPU 核实。缺口不可用模拟结果、
猜测模型版本或新造 LOCK 替代。业务数据和模型资产保持原环境，不提交仓库。
