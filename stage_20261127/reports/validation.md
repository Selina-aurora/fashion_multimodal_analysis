# 归档构建验证记录

- 原始文件清单与 SHA256：159/159 通过（158 Python、1 Shell）。
- 原始 Python AST 解析：158/158 通过。
- 阅读副本去除 docstring 后的 AST 比较：158/158 通过。
- 新增归档验证器单元测试：4/4 通过。
- 原始 `run_eval.py --phase selftest`：SELFTEST_PASS（匹配与 IoU 合成用例）。
- 原始 `v92.py --phase selftest`：V92_SELFTEST_PASS（检索及去重合成用例）。
- 原始 `gt_gate.py --phase selftest`：GT_GATE_SELFTEST_PASS（RLE 及绑定合成用例）。
- 常见凭证字面量模式扫描：未发现匹配项；非完整安全审计。
- Black/isort/flake8/mypy/pylint：当前环境不可用，未执行完整检查。
- 全量 GPU 模型加载、训练、服务联调和回归：未执行；所需依赖和冻结资产未齐。

源文件历史静态问题保留在 source_manifest.csv。阅读副本静态注释需要核实，不代表正式 API 契约。
