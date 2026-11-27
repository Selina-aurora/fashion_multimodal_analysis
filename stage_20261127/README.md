# 多模态服饰解析系统 | PRD 3.1–3.3 阶段源码归档

日期：2026-11-27。开发与诊断阶段交付，非正式验收、非生产部署包。

## 1. 交付范围

本归档来自 GPU 端实际收集的 159 个文件（158 Python、1 Shell），分布于 26 个实验目录。
保留 PRD 3.1 实例分割、部件定位、颜色/图案，PRD 3.2 绑定、VQA、Tags、Copy，
VAL200 统一诊断，以及 PRD 3.3 组合链路、检索门禁与预测框接入原型。
不含 PRD 3.4；也不声称覆盖全部历史版本。

```text
stage_20261127/
├── src/experiments/       # GPU 原始源码，字节不变，保留内部依赖和旧文件名
├── review_src/experiments/# 阅读审查副本，补充文档字符串；不是运行入口
├── docs/                  # 模块说明、运行入口、依赖、工程规范、评估协议
├── configs/               # GPU 运行配置说明（不含密钥）
├── reports/               # 静态检查及验证记录
├── scripts/               # 新增可独立运行的归档完整性验证工具
├── tests/unit/            # 新增归档工具测试
├── source_manifest.csv    # 原始文件 SHA256 与历史静态问题
├── pyproject.toml
├── requirements_dev.txt
└── .gitignore
```

## 2. 为什么提供两个源码树

冻结实验中存在按字节计算的 SHA256、LOCK、固定阈值与相邻模块导入。
修改注释、文件名、缩进或路径均可能使锁校验失效。因此 `src/experiments`
是原始证据，不直接格式化、重命名或去重。
`review_src/experiments` 用于代码阅读、审查和后续逐模块整改；添加了基于源码的
静态 docstring、参数/返回信息及原注释索引，展开紧凑语句；其 AST 与原始源码
忽略文档字符串后相同。自动生成的接口描述仍需人工核实，不能作为 API 契约。
不要将 review_src 加入 PYTHONPATH，不要用它替代冻结 GPU 脚本。

## 3. 本地检查（不调用模型、不访问数据、不安装 GPU 依赖）

```bash
cd stage_20261127
python3 scripts/verify_archive.py
python3 -m unittest discover -s tests/unit -v
```

原始实验依赖和目录详见 `docs/runbook.md`、`docs/dependencies.md`。
完整入口选项见 `docs/cli_reference.md`，模块级索引见 `docs/source_index.csv`。

## 4. 实验评估边界

- NEW100、DEV60、各开发 A/B 用于迭代，不能替代独立验收。
- VAL200 是当前诊断基线，完整训练/商品级来源隔离仍需核实。
- 正样本定位、条件准确率、端到端准确率分开统计；拒答、不可评估、漏检不能混算。
- 颜色/图案/设计必须统计鞋、包、配饰的有效样本、修复及退化。
- 真实父框与预测父框、HTTP 时延与隔离端到端时延不能互相替代。
- PRD 3.3 原型与正式服务集成、验收分别记录。

## 5. 提交说明

仅将本目录作为现有仓库下的独立阶段归档提交，不覆盖已有项目的 `src/`、配置或 README。
在获批私有仓库中创建独立分支，审查变更，按约定式提交信息提交并走评审流程。
不得提交原图、业务标注、权重、逐条结果、访问凭证、内部环境文件或未授权资料。
详细命令见 `docs/github_submission.md`。

本归档验证了文件完整性与静态 AST 结构，不等同于全部代码符合编码规范，
也不等同于 GPU 全量回归、生产可部署或正式验收通过。
