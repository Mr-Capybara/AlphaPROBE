# AlphaPROBE Linux 部署

上游固定为 `872299dc9841f3c3096a2786fe976a2e2e1ad23f`，部署分支为 `codex/alphaprobe-deployment`。上游 PDM 锁保持原样，包含 PyTorch 2.4.0+cu121、PyQLib 0.9.6、Transformers 4.56.0 和 Sentence Transformers 3.3.1。

## 环境与公开模型缓存

从子仓库根目录运行。以 Linux x86_64、Python 3.11.14 为准，PDM 的 `locked` extra 固定安装器依赖。

```bash
export UV_PYTHON_INSTALL_DIR="$PWD/.python"
uv python install 3.11.14 --no-bin
python="$(uv python find 3.11.14)"
pdm_local() { uv tool run --from 'pdm[locked]==2.26.0' --python "$python" pdm "$@"; }
pdm_local use -f "$python"
pdm_local lock --check
pdm_local sync --no-self
```

```bash
export HF_HOME="$PWD/.model-cache"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/src"
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
from alpha_knowledge.alpha_pool import load_embedding_model

path = snapshot_download('Qwen/Qwen3-Embedding-4B',
    revision='5cf2132abc99cad020ac570b19d031efec650f2b',
    ignore_patterns=['*.gguf','*.bin','*.md','.gitattributes','onnx/*','openvino/*'])
encoder = load_embedding_model(path, 'cuda:0')
print(path)
print(encoder.encode(['Intraday price reversal.', 'Rolling price volatility.']).shape)
PY
```

Embedding 权重在本地运行，加载模型声明的权重精度，不要求单独的 embedding API。下载约 8 GB，缓存目录已排除在 Git 外。

## 两阶段验收

两阶段都读取 AlphaGen 的前复权沪深 300 快照，标签为 `Close[t+20] / Close[t] - 1`。2018 年挖掘留 223 个特征日，2019 年验证留 224 个。两段末尾各剔除 20 个特征日。组合沿用上游 21 日滞后。短跑只评估验证集。

聊天设置保存在仓库外的 `~/.config/alphaprobe/env.sh`，定义 `OPENAI_BASE_URL`、`OPENAI_API_KEY` 和 `ALPHAPROBE_MODEL`。下面只在挖掘子进程加载凭据。每次验收挖掘最多发送 1 次请求，关闭 SDK 自动重试。组合阶段不调用聊天服务。

```bash
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/out/mpl"
export QLIB_PATH_CN="$(realpath ../AlphaGen/data/tushare-csi300)"
embedding="$PWD/.model-cache/hub/models--Qwen--Qwen3-Embedding-4B/snapshots/5cf2132abc99cad020ac570b19d031efec650f2b"
for run in plan6live plan6live_repeat; do
  (
    . "$HOME/.config/alphaprobe/env.sh"
    .venv/bin/python -u train_new_work.py --cuda 0 --instruments csi300 \
      --train-start 2018-01-01 --train-end 2018-12-31 --validation-only \
      --embedding_model_name "$embedding" --seed 0 --temp 0.5 --pool_capacity 12 \
      --top_k 1 --generate_num 2 --search_time 1 --max-requests 1 \
      --max-response-tokens 8192 --output-dir "out/$run"
  )
  .venv/bin/python -u run_adaptive_combination.py --cuda 0 --instruments csi300 \
    --train_end_year 2018 --history-start 2018-01-01 --validation-only --n_factors 3 \
    --expressions_file "out/$run/pool_1.json" --output-dir "out/$run/adaptive"
done
```

挖掘输出 `pool_1.json`、`graph_1.json`、`requests.jsonl` 和 `search.json`。请求日志记录模型、父公式、采样参数、用量、耗时和状态。组合输出 `predictions.pt` 和 `validation.json`，其中包括日期、证券顺序及每日实际用于回归的因子数。使用相同公式池和不同输出目录再运行一次组合，可检查同池复跑一致性。

初始 2,048 token 上限会截断部分 deepseek-flash 推理响应，最终验收用 8,192 token 上限和每轮 1 个父因子。两轮各评估 2 个候选，接纳子公式数为 0 和 2，12 个池公式中有 10 个重合。同一池的组合复跑预测逐元素一致。结果索引见 `out/plan6-comparison.json`。
