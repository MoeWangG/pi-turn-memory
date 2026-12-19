#!/usr/bin/env python3
"""把 data/storylines.json 灌进插件存储（~/.pi/turn-memory/storylines.jsonl + storyline_vectors.jsonl）

用法：python3 phase2/seed_storylines.py [--store ~/.pi/turn-memory]
"""
import argparse
import base64
import json
import os
import sys
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "phase0"))
import config as C  # noqa: E402

LM = os.environ.get("PTM_LM_BASE", "http://127.0.0.1:1234/v1")
EMBED_MODEL = os.environ.get("PTM_EMBED_MODEL", "text-embedding-bge-m3")


def embed(texts, batch=16):
    out = []
    for i in range(0, len(texts), batch):
        body = json.dumps({"model": EMBED_MODEL, "input": texts[i:i + batch]}).encode()
        req = urllib.request.Request(LM + "/embeddings", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.loads(r.read())
        data = sorted(d["data"], key=lambda x: x["index"])
        out.extend([x["embedding"] for x in data])
    return np.array(out, dtype=np.float32)


def norm(a):
    n = np.linalg.norm(a, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return a / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=os.path.expanduser("~/.pi/turn-memory"))
    ap.add_argument("--storylines", default=os.path.join(DATA, "storylines.json"))
    args = ap.parse_args()
    os.makedirs(args.store, exist_ok=True)

    sl = json.load(open(args.storylines))
    if not sl:
        print("storylines.json 是空的，先跑 build_storylines.py")
        return
    texts = [f"{s['title']}\n{s['abstract']}" for s in sl]
    emb = norm(embed(texts))
    sp = os.path.join(args.store, "storylines.jsonl")
    vp = os.path.join(args.store, "storyline_vectors.jsonl")
    with open(sp, "w") as f:
        for s in sl:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(vp, "w") as f:
        for s, v in zip(sl, emb):
            b = base64.b64encode(np.ascontiguousarray(v, dtype=np.float32).tobytes()).decode()
            f.write(json.dumps({"id": s["id"], "v": b}, ensure_ascii=False) + "\n")
    print(f"→ {sp}: {len(sl)} 条故事线")
    print(f"→ {vp}: {len(sl)} 条向量")


if __name__ == "__main__":
    main()
