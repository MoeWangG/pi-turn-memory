#!/usr/bin/env python3
"""分类器 v2：给更多前文（助手文本 2000 字）+ 更明确判据，再对 cutability2.json 的标签测准确率。

用法：python3 phase3/cut_clf_test2.py [--model qwen3.5-9b] [--threads 4]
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
给你一段前面几轮对话（含助手都做了些什么）和用户新说的一句话。判断：

*回答这句话时，前面那段对话的内容是否必需？*

判定 need_context=true（必须保留前文）的情形：
- 新句子里有指代（这个/那个/它/上面/刚才/继续…）
- 新句子在说前文提到的具体项目、文件、脚本、方案、设定、待办
- 新句子要求修改/延续/检查前文已产出的东西
- 新句子本身很短、信息不全，缺了前文就看不懂在说什么

判定 need_context=false（可以丢前文）的情形：
- 新句子是独立完整的新问题，换一个新会话来问也能同样答好
- 与前文做过的事无关的通用知识/通用写作要求

拿不准就判 true（保守）。只输出 JSON：{"need_context": true|false, "reason": "≤20字"}"""


def chat(model, messages, max_tokens=150):
    body = json.dumps({"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
                       "reasoning_effort": "none"}).encode()
    req = urllib.request.Request(LM + "/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"].get("content") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    rows = json.load(open(os.path.join(DATA, "cutability2.json")))
    turns = {json.loads(l)["turn_id"]: json.loads(l) for l in open(os.path.join(DATA, "turns.jsonl"))}
    bysess = {}
    for t in turns.values():
        bysess.setdefault(t["session_id"], []).append(t)
    for s in bysess.values():
        s.sort(key=lambda x: x["ts"] or "")

    def rich_hist(tid):
        t = turns[tid]
        ss = bysess[t["session_id"]]
        i = next(k for k, x in enumerate(ss) if x["turn_id"] == tid)
        parts = []
        for j in range(max(0, i - 3), i):
            parts.append(f"用户：{ss[j]['user'].strip()[:400]}\n助手：{ss[j]['assistant'].strip()[:2000]}")
        return "\n\n".join(parts)[-6000:]

    def one(r):
        h = rich_hist(r["turn_id"])
        q = turns[r["turn_id"]]["user"][:1000]
        try:
            txt = chat(args.model, [{"role": "system", "content": SYS},
                                    {"role": "user", "content": f"前面对话：\n{h or '（无）'}\n\n新提问：{q}"}])
        except Exception as e:
            return dict(r, pred2=None, err=str(e))
        j = {}
        i, k = txt.find("{"), txt.rfind("}")
        if i >= 0:
            try:
                j = json.loads(txt[i:k + 1])
            except Exception:
                pass
        if "need_context" not in j:
            return dict(r, pred2=None)
        return dict(r, pred2=not bool(j["need_context"]), reason3=str(j.get("reason", ""))[:40])

    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        out = list(ex.map(one, rows))

    ok = [r for r in out if r.get("pred2") is not None]
    acc = sum(r["pred2"] == r["safe_to_cut"] for r in ok) / len(ok)
    tp = sum(1 for r in ok if r["pred2"] and r["safe_to_cut"])
    fp = sum(1 for r in ok if r["pred2"] and not r["safe_to_cut"])
    fn = sum(1 for r in ok if not r["pred2"] and r["safe_to_cut"])
    tn = sum(1 for r in ok if not r["pred2"] and not r["safe_to_cut"])
    print(f"v2 分类器（更丰富前文）准确率={acc:.2f}  TP={tp} FP={fp} FN={fn} TN={tn} (n={len(ok)})")
    print("FP（判可切、实际前文有用）:")
    for r in ok:
        if r["pred2"] and not r["safe_to_cut"]:
            print(f"   sim={r['sim']:.2f} {r['q'][:44]} | 分类器:{r['reason3'][:26]}")
    json.dump(out, open(os.path.join(DATA, "cut_clf2.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
