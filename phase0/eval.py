#!/usr/bin/env python3
"""Phase 0 核心实验：summary 向量召回 vs 裸 user query 召回

eval_queries.json 格式：
[{"query":"...", "expected_turn_ids":["xxx#12"], "type":"fuzzy|keyword", "note":"..."}]

指标：hit@1 / hit@3 / hit@5（任一 expected turn 出现在 top-k 即命中）
      另报 session 级命中（top-k 里出现同 session 任意 turn）

用法：python3 eval.py [--k 5] [--show 0]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import embed_index as EI


def cosine_rank(q, mat):
    q = q / (np.linalg.norm(q) + 1e-9)
    return mat @ q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--queries", default=C.EVAL_QUERIES_FILE)
    ap.add_argument("--emb", default=C.EMB_FILE)
    ap.add_argument("--summaries", default=C.SUMMARIES_FILE)
    args = ap.parse_args()

    if not os.path.exists(args.queries):
        print(f"缺少 {args.queries}；先跑 gen_eval_queries.py 或手写几条"); return
    z = np.load(args.emb, allow_pickle=True)
    ids = [str(x) for x in z["ids"]]
    VARIANTS = {"A summary": z["emb_summary"], "B 裸 user": z["emb_user"]}
    if "emb_concat" in z.files:
        VARIANTS["C user+summary"] = z["emb_concat"]
    turns = {t["turn_id"]: t for t in (json.loads(l) for l in open(C.TURNS_FILE))}
    sums = {s["turn_id"]: s for s in (json.loads(l) for l in open(args.summaries))}
    sess_of = {i: turns[i]["session_id"] for i in ids if i in turns}

    queries = json.load(open(args.queries))
    if not queries:
        print("eval_queries.json 为空"); return
    qemb = EI.norm(EI.embed([q["query"] for q in queries]))

    acc = {k: {"@1": 0, "@3": 0, "@5": 0, "sess@5": 0, "by_type": {}} for k in VARIANTS}
    rows = []
    for qi, q in enumerate(queries):
        exp = set(q["expected_turn_ids"])
        exp_sess = {turns[i]["session_id"] for i in exp if i in turns}
        qtype = q.get("type", "")
        row = {"query": q["query"], "type": qtype, "expected": sorted(exp)}

        for name, mat in VARIANTS.items():
            sc = cosine_rank(qemb[qi], mat)
            order = np.argsort(-sc)
            top = [ids[j] for j in order[:args.k]]
            scores = [float(sc[j]) for j in order[:args.k]]
            hits = [any(x in top[:k] for x in exp) for k in (1, 3, 5)]
            sess = any(sess_of.get(t) in exp_sess for t in top[:5])
            a = acc[name]
            a["@1"] += hits[0]; a["@3"] += hits[1]; a["@5"] += hits[2]; a["sess@5"] += sess
            bt = a["by_type"].setdefault(qtype, [0, 0])
            bt[0] += hits[2]; bt[1] += 1
            row["hit_" + name] = hits
            if name == "A summary":
                row["topA"] = [{"id": t, "score": round(s, 3),
                                "summary": sums.get(t, {}).get("summary", "")} for t, s in zip(top, scores)]
            if args.show:
                print(f"\nQ{qi+1} [{qtype}] {q['query']}\n  expected: {sorted(exp)}\n  {name}: {hits}")
                if name == "A summary":
                    for t, s in zip(top, scores):
                        print(f"    {s:.3f} {t}  {sums.get(t,{}).get('summary','')[:60]}")
        rows.append(row)

    n = len(queries)
    print(f"\n=== Phase 0 召回对比（n={n}, k={args.k}）===")
    print(f"{'':20s} {'@1':>6s} {'@3':>6s} {'@5':>6s} {'sess@5':>7s}")
    for name in VARIANTS:
        a = acc[name]
        print(f"{name:20s} {a['@1']/n:6.2f} {a['@3']/n:6.2f} {a['@5']/n:6.2f} {a['sess@5']/n:7.2f}")
    for t in ("fuzzy", "keyword"):
        line = "  ".join(f"{name}@{t}={acc[name]['by_type'].get(t,[0,1])[0]}/{acc[name]['by_type'].get(t,[0,1])[1]}"
                        for name in VARIANTS if t in acc[name]["by_type"])
        if line:
            print("  hit@5 " + line)
    json.dump({"n": n, "k": args.k,
               "variants": {name: {kk: (vv / n if kk != "by_type" else vv) for kk, vv in acc[name].items()}
                            for name in VARIANTS},
               "rows": rows}, open(C.EVAL_RESULT_FILE, "w"), ensure_ascii=False, indent=1)
    print(f"→ {C.EVAL_RESULT_FILE}")


if __name__ == "__main__":
    main()
