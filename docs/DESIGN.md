# 设计说明

> 一句话：把**每一轮对话（turn）**切成记忆单元，配上自包含摘要，组成「卡片 → 故事线」两层情景记忆；
> 新提问到来时并行召回，把最相关的旧对话注入当前 system prompt。

和 `pi-memory` 的分工：`pi-memory` 存的是**语义记忆**（事实 / 偏好 / 目标 / 决定），
`turn-memory` 存的是**情景记忆**（我们聊过什么、聊到哪了）。两者并存，各自独立注入。

## 核心决策

| # | 决策 | 理由 |
|---|---|---|
| 1 | **turn 是唯一检索单元**（不是 session） | 检索粒度从 session 降到 turn，话题污染被天然隔离 |
| 2 | turn = 一次 user query + 其后所有 assistant 叙述文本 | tool result 块动辄几万 token，只记 tool 名 |
| 3 | **摘要带上文**（前 1 轮提问 + 前 1 轮摘要，有界窗口） | 短 query「这个怎么改」单 embed 无信息量；链式传递会误差累积 |
| 4 | **检索 = 两路并行召回**（故事线 + 卡片），不是串行瀑布 | 串行 storyline→summary→detail 是单点故障 + 3 跳延迟 |
| 5 | **索引文本 = 原话 + 摘要**（concat） | 实测：只摘要 0.71、只原话 0.56、拼一起 0.79（@1） |
| 6 | **storyline 离线批处理**（LLM 分组 + 写叙事摘要） | 在线聚类错了会永远锁死；离线可重跑 |
| 7 | **不做 LLM rerank** | 实测 @3 0.94 → 0.89，没收益还多一跳延迟 |
| 8 | **不做自动剪 context** | 可丢弃性判别准确率 0.67 < 0.8，误剪代价不对称 |
| 9 | **摘要异步生成**：先用原话向量顶上，摘要好了换成 concat 向量 | 不让摘要阻塞对话 |
| 10 | **注入有预算**：故事线 2 条 + 卡片 3 条，全文 ≤1100 字符，2s 超时 | 污染实测：垫无关前文让 57% 的回答变差 |
| 11 | **跨进程共享**：文件 mtime 变化即重读索引 | 多个 pi 进程共用同一份 `~/.pi/turn-memory/` |

## 结构

```
turn        user query + assistant 叙述文本 + tool 名列表
  │         id / session / ts / project
  ▼
卡片         user 原话 + 摘要（summary / subject / question / purpose / claims）
  │         向量文本 = user[:900] + "\n" + summary + question + claims
  ▼
故事线       abstract（叙事：起点 → 中途改了啥 → 现在定在哪 → 还没决的）
            挂在若干卡片上（card_ids）
```

## 存储

`~/.pi/turn-memory/`（`PTM_STORE` 可覆盖）：

| 文件 | 内容 |
|---|---|
| `turns.jsonl` | 一张卡一行（同 id 多行时后者为准 —— 摘要完成后追加一行） |
| `vectors.jsonl` | `{"id","v":"<base64 float32>","kind":"user\|concat"}`，后写覆盖前写 |
| `storylines.jsonl` | 故事线元数据 + abstract |
| `storyline_vectors.jsonl` | 故事线向量（title + abstract 的 embedding） |

## 扩展钩子

| 时机 | 做什么 |
|---|---|
| `before_agent_start` | 一次 embedding → 卡片召回 top3 + 故事线召回 top2（并行）；超 2s 本轮不注入；顺便更新 footer 状态条 / 漂移提示 |
| `agent_end` | 存卡 → 立刻算原话向量 → 后台生成摘要后换成 concat 向量 |
| `turn_memory_search` | agent 主动翻卡片 / 故事线 |
| `turn_memory_expand` | 按 id 展开卡片原文（或故事线，列出它含的所有卡片） |
| `/turnmemory` | 看库状态 + 当前会话轮数 / ctx 占用 |

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `PTM_STORE` | `~/.pi/turn-memory` | 存储目录 |
| `PTM_LM_BASE` | `http://127.0.0.1:1234/v1` | 本地 LM Studio |
| `PTM_EMBED_MODEL` | `text-embedding-bge-m3` | 向量模型（换模型需重建索引） |
| `PTM_SUMMARY_BACKEND` | `auto` | `auto`（有 deepseek key 就用它）/ `deepseek` / `lmstudio` / `off` |
| `PTM_SUMMARY_MODEL` | `gemma-4-12b-coder-fable5-composer2.5` | 本地摘要模型 |
| `PTM_DEEPSEEK_MODEL` | `deepseek-flash` | 云端摘要模型 |
| `PTM_DRIFT_OFF` | - | `1` 关掉话题漂移提示 |
| `PTM_DRIFT_MIN_SIM` | `0.45` | 漂移判定阈值 |
| `PTM_STATUS_OFF` | - | `1` 关掉 footer 状态条 |
| `PTM_STATUS_WARN_PCT` | `60` | ctx 占用到多少 % 加「⚠ 考虑 /new」 |
| `PTM_COMPACT_RESERVE` | `16384` | pi 的 compaction reserve（算「距 compact」用） |

## 已知局限

- 故事线是离线产物：新卡不会自动并线，攒一批重跑 `phase2/build_storylines.py`。
- 漂移检测只对「本进程里聊了几轮」的会话有效；`--continue` 续接的会话没有预热缓冲。
- 召回阈值（0.60 / 0.55）是在中文语料上调的，换语言/换 embedding 模型要重新校准。
