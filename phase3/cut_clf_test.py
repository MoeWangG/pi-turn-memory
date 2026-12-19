#!/usr/bin/env python3
"""用 LLM 当「可丢弃性」判别器，跟 cutability.json 的标签对一下准确率。

输入：data/cutability.json（每条含 turn_id / safe_to_cut 标签）
用法：python3 phase3/cut_clf_test.py [--model qwen3-4b-instruct-2507]
"""
import argparse
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
LM = os.environ.get("PTM_LM_BASE", "http://127.0.0.1:1234/v1")

SYS = """你是对话系统的「可丢弃性」判别器。
给你一段前面对话的节选，和用户新说的一句话。判断：

*回答这句话时，前面那段对话的内容是否必需？*

- need_context=true：新问题里指代了前文、或答案要用到前文的项目/细节/决定
- need_context=false：把前文全部删掉、重新问这句话，助手也能同样答好

只输出 JSON：{"need_context": true|false, "reason": "≤20字"}"""


def chat(model, messages, max_tokens=120):
    body = json.dumps({"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(LM + "/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"].get("content") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-4b-instruct-2507")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    rows = json.load(open(os.path.join(DATA, "cutability.json")))
    turns = {json.loads(l)["turn_id"]: json.loads(l) for l in open(os.path.join(DATA, "turns.jsonl"))}
    bysess = {}
    for t in turns.values():
        bysess.setdefault(t["session_id"], []).append(t)
    for s in bysess.values():
        s.sort(key=lambda x: x["ts"] or "")

    def hist(tid):
        t = turns[tid]
        ss = bysess[t["session_id"]]
        i = next(k for k, x in enumerate(ss) if x["turn_id"] == tid)
        parts = []
        for j in range(max(0, i - 3), i):
            parts.append(f"用户：{ss[j]['user'][:300]}\n助手：{ss[j]['assistant'][:400]}")
        return "\n\n".join(parts)[-2500:]

    def one(r):
        h = hist(r["turn_id"])
        q = turns[r["turn_id"]]["user"][:1000]
        try:
            txt = chat(args.model, [{"role": "system", "content": SYS},
                                    {"role": "user", "content": f"前面对话：\n{h or '（无）'}\n\n新提问：{q}"}])
        except Exception as e:
            return dict(r, pred=None, err=str(e))
        j = None
        i, k = txt.find("{"), txt.rfind("}")
        if i >= 0:
            try:
                j = json.loads(txt[i:k + 1])
            except Exception:
                j = None
        if not j or "need_context" not in j:
            return dict(r, pred=None, raw=txt[:120])
        return dict(r, pred=not bool(j["need_context"]), reason2=str(j.get("reason", ""))[:40])

    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        out = list(ex.map(one, rows))

    ok = [r for r in out if r.get("pred") is not None]
    acc = sum(1 for r in ok if r["pred"] == r["safe_to_cut"]) / len(ok)
    tp = sum(1 for r in ok if r["pred"] and r["safe_to_cut"])
    fp = sum(1 for r in ok if r["pred"] and not r["safe_to_cut"])
    fn = sum(1 for r in ok if not r["pred"] and r["safe_to_cut"])
    tn = sum(1 for r in ok if not r["pred"] and not r["safe_to_cut"])
    print(f"n={len(ok)} 准确率={acc:.2f}")
    print(f"  TP(判可切且确实可切)={tp}  FP(判可切但前文有用)={fp}")
    print(f"  FN(判需前文但其实可切)={fn}  TN={tn}")
    print("\n判错（FP）样例：")
    for r in ok:
        if r["pred"] and not r["safe_to_cut"]:
            print("  ", r["q"][:50], "|", r.get("reason2", ""), "|真值:", r["reason"][:30])
    json.dump(out, open(os.path.join(DATA, "cut_clf.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
