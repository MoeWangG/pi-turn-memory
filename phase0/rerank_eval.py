#!/usr/bin/env python3
"""在向量召回 top-N 上加一层 LLM rerank，看召回率能不能再涨。

链路：concat 向量召回 top-20 → 本地/云模型从 20 条摘要里挑 top-3 → 算 hit@1/@3
用法：python3 rerank_eval.py --model gemma-4-12b-coder-fable5-composer2.5 --topn 20 --pick 3
"""
import argparse
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import embed_index as EI
import model_bench as MB

RERANK_SYSTEM = """你是检索排序员。给你「用户现在想找的一句话」和「20 条历史对话的索引摘要」，挑出最可能对应的 3 条。
判断标准：内容是同一件事（同一项目/同一决策/同一结论），不是字面词相同。
只输出 JSON：{"ids":[序号,序号,序号]}（序号是候选前面的数字，按匹配度从高到低）"""


def ask(model, query, cands, pick):
    lines = []
    for i, c in enumerate(cands, 1):
        lines.append(f"{i}. {c['short']}")
    msgs = [{"role": "system", "content": RERANK_SYSTEM},
            {"role": "user", "content": f"用户现在想找：{query}\n\n候选：\n" + "\n".join(lines) +
                                        f"\n\n输出最匹配的 {pick} 条的序号。"}]
    txt, el, pt, ct = MB.call_model(model, msgs, max_tokens=120)
    j = json.loads(txt[txt.find("{"):txt.rfind("}") + 1]) if "{" in txt else {"ids": []}
    ids = [int(x) for x in j.get("ids", []) if isinstance(x, (int, float)) or str(x).isdigit()]
    return ids[:pick], txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma-4-12b-coder-fable5-composer2.5")
    ap.add_argument("--topn", type=int, default=20)
    ap.add_argument("--pick", type=int, default=3)
    ap.add_argument("--variant", default="emb_concat")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    z = np.load(C.EMB_FILE, allow_pickle=True)
    ids = [str(x) for x in z["ids"]]
    mat = z[args.variant]
    sums = {s["turn_id"]: s for s in (json.loads(l) for l in open(C.SUMMARIES_FILE))}
    queries = json.load(open(C.EVAL_QUERIES_FILE))
    qemb = EI.norm(EI.embed([q["query"] for q in queries]))

    def short(tid):
        s = sums.get(tid, {})
        return (s.get("summary", "") + "｜" + s.get("question", ""))[:160].replace("\n", " ")

    rows = []
    hit1 = hit3 = 0

    def one(qi_q):
        qi, q = qi_q
        sc = mat @ qemb[qi]
        order = np.argsort(-sc)[:args.topn]
        cands = [{"id": ids[j], "short": short(ids[j]), "score": float(sc[j])} for j in order]
        picks, raw = ask(args.model, q["query"], cands, args.pick)
        return qi, q, cands, picks

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        outs = list(ex.map(one, list(enumerate(queries))))
    for qi, q, cands, picks in outs:
        chosen = [cands[p - 1]["id"] for p in picks if 0 < p <= len(cands)]
        exp = set(q["expected_turn_ids"])
        h1 = bool(chosen[:1]) and chosen[0] in exp
        h3 = any(c in exp for c in chosen[:3])
        hit1 += h1
        hit3 += h3
        rows.append({"query": q["query"], "expected": sorted(exp), "picks": chosen,
                     "hit@1": h1, "hit@3": h3,
                     "cand_has_expected": any(e in [c["id"] for c in cands] for e in exp)})
        print(f"Q{qi+1} h1={h1} h3={h3} picks={[c[:8] for c in chosen]}  {q['query'][:34]}", flush=True)

    n = len(queries)
    print(f"\n=== rerank（{args.variant} top{args.topn} → {args.model} pick{args.pick}）n={n} ===")
    print(f"hit@1={hit1/n:.2f}  hit@3={hit3/n:.2f}")
    json.dump({"n": n, "model": args.model, "topn": args.topn, "variant": args.variant,
               "hit@1": hit1 / n, "hit@3": hit3 / n, "rows": rows},
              open(os.path.join(C.DATA_DIR, "rerank_result.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
