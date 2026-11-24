# PLAN9 修复复跑说明

从 PLAN8 冻结提交派生的 `codex/plan9-implementation-fixes` 分支。复用 PLAN8 因子池，仅修复组合；不进行公式生成或付费调用。

组合求解采用 float64 QR 后对小矩阵做 SVD，保持无正则最小二乘目标，相对截断容差固定 1e-10。阈值、选池、窗口和滞后不调整（仅适用于 SAGE／PROBE）。

在本仓库执行 `PYTHONPATH=.:src OMP_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -p 'test_plan9_*.py' -v`；AlphaGen 使用相邻 AlphaForge 的 `.venv/bin/python`。测试不加载行情、不调用 API。

统一真实数据运行由父仓库 `operations/plan9.py` 管理，配置为 `benchmark/plan9.json`。启动前冻结本仓库完整提交和逐项补丁到独立源码快照；运行中不依赖可编辑的当前源码。新产物全部位于父仓库 `out/plan9/`，旧 PLAN8 产物只读。

正式对照采用 2010–2018 训练、2019 验证、2020–2021 已见区间复评，种子 0–4，容量 20，搜索预算与原 PLAN8 一致。独立复评须等全部预定训练和验证成功后开始。短跑不作为五种子结论。共享服务器上训练、验证和复评合计最多 4 张 GPU，排除 2 号卡。

修复前失败证据、修复后测试回执、来源清单及实际后台服务命令见父仓库 `out/plan9/` 和 `doc-to-Agent/EXPERIMENTS.md`。正确性修复不预设性能提升。
