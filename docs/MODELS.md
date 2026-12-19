# 摘要模型选型基准（离线评测）

**目标**：为「turn → 索引标签（summary/subject/question/purpose/claims）」挑一个 LM Studio 本地模型，要求质量够用 + 单条够快。

**方法**
- 语料：从 `data/turns.jsonl` 按 assistant 长度分位取 10 条（短/中/长覆盖），存 `data/bench_turns.json`
- 每个模型跑同一份 prompt（`summarize.SYSTEM` + 前一轮原文当上文），temperature 0.2，max_tokens 400
- 裁判：DeepSeek `deepseek-flash`，对每条产出打 4 维 1-5 分：completeness / self_contained / accuracy / retrieval
- 脚本：`phase0/model_bench.py`（推理 + 测速）、`phase0/bench_judge.py`（裁判打分）

**筛选口径**：只测 4B ≤ 参数量 < 30B 的模型（内存有限，小模型不考虑）

## 结果总表（10 turn，judge=DeepSeek 1-5 分）

| 模型 | load | 串行 s/turn | 并发 p=4 有效 s/turn | parse | 总分 | 完整/自包含/准确/检索 |
|---|---|---|---|---|---|---|
| gemma-4-12b-coder-fable5-composer2.5 | 7.4s | 42.2 | — | 1.0 | **4.50** | 5.0/4.0/5.0/4.0 |
| gemma-4-26b-a4b-it-mlx | 13.0s | 19.7 | — | 1.0 | 3.83 | 4.0/3.9/3.5/3.9 |
| gemma-4-e4b-it-mlx (gemma4 4B) | 7.5s | 13.2 | **5.33** | 1.0 | 3.77 | 4.0/3.9/3.2/4.0 |
| qwen3-4b-instruct-2507 | 13.7s | 18.2 (5.2 w/ gpu max) | 4.39 | 1.0 | 3.75 | 4.0/4.0/4.0/3.0 |
| qwen3.5-9b | 2.9s | 11.5 | 6.47 | 1.0 | 3.72 | 3.8/3.9/3.4/3.8 |
| qwen3.5-4b | 0.9s | 7.3 | **3.82** | 1.0 | 3.60 | 3.7/3.5/3.4/3.8 |
| qwythos-9b-…-mlx | 5.9s | 55.2 | — | 0.0 | — | 输出 400 token 顶断 |

（qwythos 不可用；laya / north-mini-code / qwen4-2b / qwen3.5-0.8b 因大小或 HTTP 400 排除）

**qwen3.5-4b / 9b 是 reasoning 模型**：默认会把 max_tokens 全烧在 thinking 上（content 空）。请求里加
`"reasoning_effort": "none"` 后正常（4.5s → 有效 3.8s/turn，10/10 解析）。非 reasoning 模型可能报 400，
代码里已做降级回退（`model_bench.call_model`）。

## 关键发现：`--gpu max` 是 3.4 倍速

默认 `lms load` 是部分 offload（按 context/资源自动决定）。显式 `--gpu max` 后：

| 模型 | 默认 offload | `--gpu max` |
|---|---|---|
| qwen3-4b-instruct-2507 | 18.2 s/turn | **5.2 s/turn** |
| gemma-4-26b-a4b-it-mlx | 19.7 s/turn | **7.1 s/turn** |
| gemma-4-12b-coder-fable5-composer2.5 | 42.2 s/turn | 16.5 s/turn |

## 选型结论

**qwen3.5-4b / gemma-4-e4b-it-mlx / qwen3-4b 三者裁判分 3.60~3.77，n=10 下在噪声内**，按速度选：

| 模型 | 935 turn 全量耗时（p=4） |
|---|---|
| qwen3.5-4b | ~60 min |
| qwen3-4b | ~68 min |
| gemma-4-e4b-it-mlx | ~83 min |
| qwen3.5-9b | ~100 min |

当前 离线评测 摘要用 qwen3-4b 跑的（935 条已齐），保持不动。若后续要换更快的，用 qwen3.5-4b + `reasoning_effort=none`。

**并行度**：`--parallel 4` + `ThreadPoolExecutor(4)` 比串行快约 2 倍（qwen3.5-4b 7.3→3.8s/turn）。

加载命令（**每次测完/跑完记得 `lms unload --all`**）：
```bash
lms load qwen3-4b-instruct-2507 -c 8192 --parallel 4 --ttl 7200 --gpu max -y
```
