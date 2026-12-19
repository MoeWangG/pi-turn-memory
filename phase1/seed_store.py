#!/usr/bin/env python3
"""把 Phase 0 的语料灌进插件存储（~/.pi/turn-memory/）：
   turns.jsonl    ← data/turns.jsonl + data/summaries.gemma12b.jsonl
   vectors.jsonl  ← data/embeddings.gemma12b.npz 里的 emb_concat（base64 float32）

已有的存储会先备份成 *.bak，可重复执行。
用法：python3 phase1/seed_store.py [--store ~/.pi/turn-memory]
"""
import argparse
import base64
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")


def clean(v):
    """清洗 gemma 偶发把 JSON 尾巴塞进字段里的脏数据"""
    if not isinstance(v, str):
        return ""
    for marker in ('","', '","', '\"', '","'):
        if marker in v:
            v = v.split(marker)[0]
    return v.strip().rstrip('"').strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=os.path.expanduser("~/.pi/turn-memory"))
    args = ap.parse_args()
    os.makedirs(args.store, exist_ok=True)

    turns = [json.loads(l) for l in open(os.path.join(DATA, "turns.jsonl"))]
    sums = {}
    for l in open(os.path.join(DATA, "summaries.jsonl")):
        s = json.loads(l)
        sums[s["turn_id"]] = s
    z = np.load(os.path.join(DATA, "embeddings.npz"), allow_pickle=True)
    ids = [str(x) for x in z["ids"]]
    vec = z["emb_concat"]

    tpath = os.path.join(args.store, "turns.jsonl")
    vpath = os.path.join(args.store, "vectors.jsonl")
    for p in (tpath, vpath):
        if os.path.exists(p):
            shutil.copy(p, p + ".bak")

    n_t = 0
    with open(tpath, "w") as f:
        for t in turns:
            s = sums.get(t["turn_id"], {})
            if not s.get("summary"):
                continue  # 没摘要的卡片先不灌（原话向量也缺）
            rec = {
                "id": t["turn_id"],
                "session_id": t["session_id"],
                "ts": t["ts"] or "",
                "project": t.get("project") or "",
                "cwd": t.get("cwd") or "",
                "user": t["user"],
                "assistant": t["assistant"],
                "tool_calls": t.get("tool_calls") or [],
                "summary": clean(s.get("summary", "")),
                "subject": clean(s.get("subject", "")),
                "question": clean(s.get("question", "")),
                "purpose": clean(s.get("purpose", "")),
                "claims": [clean(c) for c in (s.get("claims") or [])],
                "summary_model": s.get("model", ""),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_t += 1

    n_v = 0
    with open(vpath, "w") as f:
        for i, tid in enumerate(ids):
            if tid not in sums or not sums[tid].get("summary"):
                continue
            b = base64.b64encode(np.ascontiguousarray(vec[i], dtype=np.float32).tobytes()).decode()
            f.write(json.dumps({"id": tid, "v": b, "kind": "concat"}, ensure_ascii=False) + "\n")
            n_v += 1

    print(f"→ {tpath}: {n_t} 张卡片")
    print(f"→ {vpath}: {n_v} 条向量（dim={vec.shape[1]}）")


if __name__ == "__main__":
    main()
