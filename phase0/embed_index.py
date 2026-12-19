#!/usr/bin/env python3
"""summaries.jsonl → embeddings.npz

同时建两套向量，供 A/B 对比：
  emb_summary : summary + question + claims（本方案）
  emb_user    : 原始 user 提问文本（基线）

用法：python3 embed_index.py [--batch 16]
"""
import argparse
import json
import os
import sys
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C


def embed(texts, batch=16):
    out = []
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        body = json.dumps({"model": C.EMBED_MODEL, "input": chunk}).encode()
        req = urllib.request.Request(C.BASE_URL + "/embeddings", data=body,
                                     headers={"Content-Type": "application/json",
                                              "Authorization": "Bearer " + C.API_KEY})
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.loads(r.read())
        data = sorted(d["data"], key=lambda x: x["index"])
        out.extend([x["embedding"] for x in data])
        print(f"  embedded {min(i + batch, len(texts))}/{len(texts)}")
    return np.array(out, dtype=np.float32)


def norm(a):
    n = np.linalg.norm(a, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return a / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--summaries", default=C.SUMMARIES_FILE)
    ap.add_argument("--out", default=C.EMB_FILE)
    args = ap.parse_args()

    sums = [json.loads(l) for l in open(args.summaries)]
    turns = {t["turn_id"]: t for t in (json.loads(l) for l in open(C.TURNS_FILE))}
    sums = [s for s in sums if s["turn_id"] in turns]
    ids = [s["turn_id"] for s in sums]

    def s_text(s):
        return " ".join(x for x in [s["summary"], s["question"],
                                    " ".join(s.get("claims") or [])] if x)

    print(f"embedding {len(sums)} summaries …")
    es = norm(embed([s_text(s) for s in sums], args.batch))
    print("embedding raw user baseline …")
    u_texts = [turns[i]["user"][:1500] for i in ids]
    eu = norm(embed(u_texts, args.batch))
    print("embedding concat(user+summary) …")
    ec = norm(embed([u[:900] + "\n" + s_text(s) for u, s in zip(u_texts, sums)], args.batch))

    np.savez_compressed(args.out, ids=np.array(ids), emb_summary=es, emb_user=eu, emb_concat=ec)
    print(f"→ {args.out}  shape={es.shape} dim={es.shape[1]}")


if __name__ == "__main__":
    main()
