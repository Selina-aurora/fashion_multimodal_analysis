# 编码规范与整改说明

依据历史《编码规范.pdf》：PEP 8、Google Python Style Guide、Black 88 字符、
4 空格缩进、语义化命名、三组导入、公共 API 类型注解与 Google 风格 docstring。
注释应说明设计原因与边界；避免注释掉的代码、裸 except、硬编码密钥和可变默认参数。
新增模块需有单元测试，提交使用 Conventional Commits；合入前评审。

## 本次执行范围

- 原始实验文件保持字节不变，不对冻结代码实施自动改名、自动拆分或重排导入。
- 阅读副本通过 AST 展开紧凑语句，添加模块/类/函数静态说明及原注释行号索引。
  Google 样式的参数、返回、异常描述来自代码结构，仍存在需人工核实的语义。
- 新增归档验证工具遵循 4 空格、88 字符、类型标注、Google docstring、明确异常处理。
- 提供 Black/isort/flake8/mypy/pylint 配置与本地检查命令。
- 当前构建环境缺少上述第三方检查器，未宣称 lint 或类型检查已通过。
  阅读副本仍有超长行、原有类型注解缺失等问题；原始源码也存在历史问题。

## GPU 或开发机可用检查器时

在独立开发环境运行，不修改模型虚拟环境。只先检查新增工具：

```bash
python3 -m black --check scripts tests/unit
python3 -m isort --check-only scripts tests/unit
python3 -m flake8 scripts tests/unit
python3 -m mypy scripts tests/unit
python3 -m pylint scripts/verify_archive.py
python3 -m unittest discover -s tests/unit -v
```

阅读副本可作为后续逐模块整改起点，不应直接 black 整个冻结源码树。完成单模块注释、
命名、类型检查和回归后，在新的候选目录中生成新版本锁；保留旧版本记录。
