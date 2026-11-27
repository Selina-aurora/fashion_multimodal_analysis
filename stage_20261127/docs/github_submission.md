# GitHub 提交步骤

历史仓库：`https://github.com/Selina-aurora/fashion_multimodal_analysis`。
请确认该仓库为本项目获批的私有仓库、已有提交权限和对应源码披露授权。
本阶段包是独立目录，不覆盖现有仓库文件。

1. 在 GPU `/workspace` 解压 ZIP：`python3 -m zipfile -e PRD_stage_20261127_github.zip .`
2. 进入解压目录 `stage_20261127`，运行 `python3 scripts/verify_archive.py` 与单元测试。
3. 确认仓库的真实本地路径和 origin、工作树清洁且无其他待提交内容。
4. 在现有仓库中新建独立分支；将整个阶段目录复制到仓库根目录。
5. 只暂存 `stage_20261127`，核对 diff 及文件清单，确认无数据/密钥/受限资产。
6. 按约定式提交并 push 至独立分支，走代码评审；不要强制 push 或直接覆盖主分支。

示例（在 `/workspace/fashion_multimodal_analysis` 确为已授权仓库时使用）：

```bash
cd /workspace/fashion_multimodal_analysis
git remote -v
git status --short
# 如果工作树不干净，先停止处理已有改动。
git switch -c chore/prd-stage-20261127
# 如果同名归档已存在，先停止；不要覆盖旧版本。
cp -a /workspace/stage_20261127 ./stage_20261127
git add -- stage_20261127
git diff --cached --stat
git diff --cached --check
# 阅读 staged diff、核验权限及测试后，方可执行：
git commit -m "chore: archive prd stage experiments and review documentation"
git push -u origin chore/prd-stage-20261127
```

归档源码的历史空白、行宽等问题可能触发 `git diff --cached --check`，
不应为消除警告而直接修改锁定的源码。应先记录例外并经评审确定处理方式。
