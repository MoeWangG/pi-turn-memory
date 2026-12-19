#!/usr/bin/env python3
"""并发吞吐基准：同一模型 --parallel N 下同时发 10 条 turn，量墙钟吞吐（有效 s/turn）。

用法：python3 bench_parallel.py --models "qwen3.5-4b,qwen3.5-9b" --parallel 4
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import model_bench as MB
import summarize as S

OUT = os.path.join(C.DATA_DIR, "bench_parallel.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--turns", type=int, default=10)
    args = ap.parse_args()

    bench = json.load(open(os.path.join(C.DATA_DIR, "bench_turns.json")))[:args.turns]
    by = {json.loads(l)["turn_id"]: json.loads(l) for l in open(C.TURNS_FILE)}
    msgs_list = [S.build_messages(t, by.get(t["prev_turn_id"]), None) for t in bench]

    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        subprocess.run(["lms", "unload", "--all"], capture_output=True)
        t0 = time.time()
        p = subprocess.run(["lms", "load", model, "-c", "8192", "--parallel", str(args.parallel),
                            "--ttl", "1200", "--gpu", "max", "-y"],
                           capture_output=True, text=True, timeout=900)
        load_s = time.time() - t0
        if p.returncode != 0:
            print(f"{model}: LOAD FAIL", flush=True)
            res[model] = {"error": "load fail", "parallel": args.parallel}
            json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
            continue

        t0 = time.time()
        def one(msgs):
            try:
                txt, el, pt, ct = MB.call_model(model, msgs)
                return {"s": el, "parsed": bool(S.parse_json(txt))}
            except Exception as e:
                return {"err": str(e)}
        with ThreadPoolExecutor(max_workers=args.parallel) as ex:
            out = list(ex.map(one, msgs_list))
        wall = time.time() - t0
        ok = [o for o in out if o.get("parsed")]
        res[model] = {"parallel": args.parallel, "load_s": round(load_s, 1), "n": len(out),
                      "n_parsed": len(ok), "wall_s": round(wall, 1),
                      "eff_s_per_turn": round(wall / len(out), 2),
                      "avg_call_s": round(sum(o.get("s", 0) for o in out) / max(len(out), 1), 1)}
        print(f"{model:40s} p={args.parallel} load={load_s:.0f}s wall={wall:.0f}s "
              f"eff={wall/len(out):.2f}s/turn parse={len(ok)}/{len(out)}", flush=True)
        json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
        subprocess.run(["lms", "unload", "--all"], capture_output=True)


if __name__ == "__main__":
    main()
