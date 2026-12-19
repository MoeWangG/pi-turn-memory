#!/usr/bin/env python3
"""等 LM Studio 里的新模型下载完成（出现在 /v1/models）→ 自动跑 model_bench + bench_judge。

用法：python3 bench_when_ready.py --match "qwen3.5-4b,qwen3.5-9b" [--timeout-min 90]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(C.DATA_DIR, "bench_raw")


def ids_now():
    try:
        d = json.loads(urllib.request.urlopen(C.BASE_URL + "/models", timeout=15).read())
        return [m["id"] for m in d["data"]]
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", required=True, help="逗号分隔的子串，命中任一即视为就绪")
    ap.add_argument("--timeout-min", type=float, default=120)
    args = ap.parse_args()
    pats = [p.strip().lower() for p in args.match.split(",") if p.strip()]
    t0 = time.time()
    print(f"[watch] waiting for {pats} …", flush=True)

    while True:
        found = []
        for i in ids_now():
            low = i.lower()
            if any(p in low for p in pats) and ":" not in i:
                if not os.path.exists(os.path.join(RAW_DIR, MB.safe_name(i) + ".json")):
                    found.append(i)
        if found:
            print(f"[watch] ready: {found} → 跑 bench", flush=True)
            subprocess.run([sys.executable, "-u", os.path.join(HERE, "model_bench.py"),
                            "--no-judge", "--skip-existing", "--models", ",".join(found)])
            print(f"[watch] bench done → 跑 judge", flush=True)
            subprocess.run([sys.executable, "-u", os.path.join(HERE, "bench_judge.py"),
                            "--models", ",".join(found)])
            break
        if (time.time() - t0) / 60 > args.timeout_min:
            print("[watch] timeout, give up", flush=True)
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
