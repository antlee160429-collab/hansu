# 发布到 GitHub 与 PyPI

仓库已经初始化并有一次提交（`hansu 0.1.0`）。下面是从这里到「别人能装」的全部步骤。

## 1. 推到 GitHub

```bash
cd 珩速最优/pkg
git remote add origin git@github.com:<你的账号>/hansu.git   # 先建空仓库
git branch -M main
git push -u origin main
```

建仓库时不要勾 README / .gitignore / licence，本目录自带，避免冲突。

## 2. 改两处占位

- `pyproject.toml` 里 `Homepage = "https://github.com/your-org/hansu"` 换成真实地址
- `README.md` 顶部如需徽章，加 CI badge：`![ci](https://github.com/<账号>/hansu/actions/workflows/ci.yml/badge.svg)`

## 3. 打 tag 与发布 Release

```bash
git tag -a v0.1.0 -m "hansu 0.1.0"
git push origin v0.1.0
```

GitHub Release 上传 `dist/hansu-0.1.0-py3-none-any.whl` 和 sdist。

## 4. 发 PyPI（可选）

```bash
python -m pip install build twine
python -m build                    # 生成 dist/*.whl + *.tar.gz
twine check dist/*
twine upload dist/*                # 需要 PyPI token
```

包名 `hansu` 未被占用的话可直接用；被占则改名（`pyproject.toml` 的 `name` 与目录都要改）。

## 5. 别人怎么装

```bash
pip install hansu                  # PyPI 后
pip install git+https://github.com/<账号>/hansu.git   # 直接从仓库
python -m hansu.build_c            # 可选，快 60 倍
```

## 6. CI 已经在

`.github/workflows/ci.yml` 跑 Python 3.9/3.11/3.12，编译 C，跑全量测试（含慢的跨后端一致性）。

## 7. 发布前自查

```bash
python -m pytest -q              # 24 passed
python -m hansu.cli info         # backend / format
python benchmarks/make_set.py && python benchmarks/bench.py benchmarks/set/set256
```
