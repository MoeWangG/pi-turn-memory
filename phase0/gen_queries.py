#!/usr/bin/env python3
"""生成「只记得结论、不记得原话」的评测 query，用来检验 summary 标签的真实价值。

做法：采样 holdout 的 turn → 让模型以「几个月后的用户」口吻，只凭结论/决定写一句他会问的话
（要求：不要复用原文里的具体措辞、不要抄文件名）。ground truth = 该 turn_id。

用法：python3 gen_queries.py --n 30 --model gemma-4-12b-coder-fable5-composer2.5
"""
import argparse
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import model_bench as MB

SYS = """你是"未来的用户"。给你一段过去你和助手的对话，请写一句**几个月后**你会用来回忆这件事的话。

要求：
1. 你只记得「结论/决定/做法」，不记得当时的具体措辞，所以用你自己现在的口语重述；
2. 不要照抄原文里的句子，不要出现具体的文件名、路径、代码符号（除非那是你一定会记住的名字）；
3. 一句话，20~40 字，像随手在输入框里打的，例如"去年定那个项目主线的时候为啥排掉了 A 方案来着"；
4. 只输出这一句话本身，不要引号、不要解释。"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--model", default="gemma-4-12b-coder-fable5-composer2.5")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_queries_t2.json"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    turns = [json.loads(l) for l in open(C.TURNS_FILE)]
    existing = json.load(open(C.EVAL_QUERIES_FILE)) if os.path.exists(C.EVAL_QUERIES_FILE) else []
    used = {t for q in existing for t in q["expected_turn_ids"]}
    used_sess = {t.split("#")[0] for t in used}
    pool = [t for t in turns
            if 300 <= len(t["assistant"]) <= 3000 and len(t["user"]) >= 30
            and t["session_id"] not in used_sess and t["turn_id"] not in used]
    print(f"pool={len(pool)} (排除已有的 {len(used_sess)} 个 session)")
    random.seed(args.seed)
    picked = random.sample(pool, min(args.n, len(pool)))

    def one(t):
        msgs = [{"role": "system", "content": SYS},
                {"role": "user", "content":
                    "【用户当时说】" + t["user"][:500] +
                    "\n\n【助手当时答】" + t["assistant"][:1200]}]
        try:
            txt, el, pt, ct = MB.call_model(args.model, msgs, max_tokens=120)
        except Exception as e:
            return None
        q = txt.strip().strip('"').replace("\n", " ")[:80]
        if not q:
            return None
        return {"query": q, "expected_turn_ids": [t["turn_id"]], "type": "conclusion_only",
                "note": "LLM 生成（只看结论、口未来忆述）；源 turn 摘要: " + t["user"][:40].replace("\n", " ")}

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        out = [r for r in ex.map(one, picked) if r]
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=1)
    print(f"→ {args.out}  {len(out)} queries")
    for r in out[:8]:
        print("  ", r["query"])


if __name__ == "__main__":
    main()
