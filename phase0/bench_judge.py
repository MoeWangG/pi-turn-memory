#!/usr/bin/env python3
"""对 data/bench_raw/*.json 里的各模型产出，用 DeepSeek 当裁判打分（结果缓存到 data/bench_scores.json）

用法：python3 bench_judge.py [--models a,b] [--redo]
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import model_bench as MB
from model_bench import safe_name, model_from_file
import summarize as S

SCORES = os.path.join(C.DATA_DIR, "bench_scores.json")
RAW_DIR = os.path.join(C.DATA_DIR, "bench_raw")
DIMS = ("completeness", "self_contained", "accuracy", "retrieval")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()

    api_key = json.load(open(os.path.expanduser("~/.pi/agent/auth.json")))["deepseek"]["key"]
    turns = {t["turn_id"]: t for t in json.load(open(os.path.join(C.DATA_DIR, "bench_turns.json")))}
    cache = {}
    if os.path.exists(SCORES) and not args.redo:
        cache = json.load(open(SCORES))

    files = sorted(glob.glob(os.path.join(RAW_DIR, "*.json")))
    if args.models:
        want = {m.strip() for m in args.models.split(",")}
        files = [f for f in files if model_from_file(f) in want]

    usage_tot = {"in": 0, "out": 0}
    for f in files:
        model = model_from_file(f)
        raw = json.load(open(f))
        done = cache.setdefault(model, {})
        for r in raw:
            tid = r.get("turn_id")
            if tid not in turns or "raw" not in r:
                continue
            if tid in done and not args.redo:
                continue
            j, usage = MB.judge(turns[tid], r["raw"], api_key)
            done[tid] = j
            usage_tot["in"] += usage.get("prompt_tokens", 0)
            usage_tot["out"] += usage.get("completion_tokens", 0)
            print(f"{model:44s} {tid[-8:]} {j}", flush=True)
        json.dump(cache, open(SCORES, "w"), ensure_ascii=False, indent=1)

    # 汇总
    load_map = {}
    rp = os.path.join(C.DATA_DIR, "bench_result.json")
    if os.path.exists(rp):
        load_map = {m["model"]: m.get("load_s") for m in json.load(open(rp)).get("models", [])}
    rows = []
    for f in sorted(glob.glob(os.path.join(RAW_DIR, "*.json"))):
        model = model_from_file(f)
        raw = json.load(open(f))
        sc = cache.get(model, {})
        vs = [sc[t] for t in sc if isinstance(sc[t].get("completeness"), (int, float))]
        good = [r for r in raw if r.get("parsed")]
        lat = [r["latency_s"] for r in raw if r.get("latency_s")]
        row = {"model": model, "n_turns": len(raw), "n_parsed": len(good),
               "load_s": load_map.get(model),
               "parse_rate": round(len(good) / max(len(raw), 1), 2),
               "avg_call_s": round(sum(lat) / len(lat), 1) if lat else None,
               "tok_per_s": round(sum(r["completion_tokens"] for r in raw if r.get("completion_tokens")) /
                                  max(sum(lat), 0.1), 1) if lat else None}
        if vs:
            for d in DIMS:
                row[d] = round(sum(x[d] for x in vs if isinstance(x.get(d), (int, float))) / len(vs), 2)
            row["judge_avg"] = round(sum(row[d] for d in DIMS) / 4, 2)
            row["judge_n"] = len(vs)
        rows.append(row)

    print("\n=== 选型汇总（judge=DeepSeek, 1-5 分）===")
    print(f"{'model':42s} {'load':>5s} {'s/turn':>7s} {'tok/s':>6s} {'parse':>5s} {'总分':>5s}  完整/自包含/准确/检索")
    for r in sorted(rows, key=lambda x: -(x.get("judge_avg") or 0)):
        print(f"{r['model'][:42]:42s} {str(r.get('load_s','-')):>5s} {str(r.get('avg_call_s')):>7s} "
              f"{str(r.get('tok_per_s')):>6s} {str(r.get('parse_rate')):>5s} {str(r.get('judge_avg','-')):>5s}  "
              f"{r.get('completeness','-')}/{r.get('self_contained','-')}/{r.get('accuracy','-')}/{r.get('retrieval','-')}")
    json.dump(rows, open(os.path.join(C.DATA_DIR, "bench_summary.json"), "w"), ensure_ascii=False, indent=1)
    print("judge tokens this run:", usage_tot)


if __name__ == "__main__":
    main()
