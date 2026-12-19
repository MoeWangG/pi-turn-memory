#!/usr/bin/env python3
"""可丢弃性实验 v2（修掉 v1 的毛病）

v1 的问题：
  1) 生成 max_tokens=320，带前文的答案常被截断，盲评误判成「前文没用」
  2) 生成模型太弱（qwen3-4b），两份答案都浅 ⇒ tie 偏多、噪声大
  3) 样本 40 条，±8pp 噪声

v2 修法：
  - 生成用 qwen3.5-9b（reasoning_effort=none），max_tokens=700，截断(finish_reason=length)自动重试/剔除
  - 样本 50 候选(sim<0.55) + 10 对照(sim>=0.65)
  - 盲评仍用 DeepSeek（随机对调甲乙）
  - 同时让 LLM 分类器判「需不需要前文」，与盲评标签对准确率

用法：python3 phase3/cutability_test2.py
"""
import argparse
import json
import os
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "phase0"))
import model_bench as MB  # noqa: E402

LM = os.environ.get("PTM_LM_BASE", "http://127.0.0.1:1234/v1")
GEN_MODEL = os.environ.get("PTM_GEN_MODEL", "qwen3.5-9b")
JUDGE_MODEL = os.environ.get("PTM_JUDGE_MODEL", "deepseek-flash")

SYS_ANS = "你是一个有帮助的 AI 助手。回答要简洁、直接、可操作。"
JUDGE_SYS = """你是严格的评审。用户问了一个问题，两个回答：
一个是在「没有任何前文」的情况下答的，另一个是在「看过前面对话」的情况下答的。
请判断：哪个回答更能解决用户的问题？

- 若问题需要前面的信息（项目细节、之前的决定、被指代的东西），看过前文的回答会明显更好
- 若两个回答质量相当、或都能解决问题 → 判「平手」
- 只比较「是否解决了问题」，不要因为回答长短扣分
只输出 JSON：{"winner":"甲|乙|平手","reason":"≤30字"}"""

CLF_SYS = """你是对话系统的「可丢弃性」判别器。
给你一段前面对话的节选，和用户新说的一句话。判断：

*回答这句话时，前面那段对话的内容是否必需？*

- need_context=true：新问题里指代了前文、或答案要用到前文的项目/细节/决定
- need_context=false：把前文全部删掉、重新问这句话，助手也能同样答好

只输出 JSON：{"need_context": true|false, "reason": "≤20字"}"""


def lm_chat(messages, max_tokens=700, timeout=300):
    body = json.dumps({"model": GEN_MODEL, "messages": messages, "temperature": 0.3,
                       "max_tokens": max_tokens, "reasoning_effort": "none"}).encode()
    req = urllib.request.Request(LM + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    ch = d["choices"][0]
    return ch["message"].get("content") or "", ch.get("finish_reason", "")


def gen(msgs):
    txt, fin = lm_chat(msgs, 700)
    if fin == "length":
        txt, fin = lm_chat(msgs, 1500)
    return txt, fin


def parse_json(txt):
    i, k = txt.find("{"), txt.rfind("}")
    if i < 0:
        return {}
    for s in (txt[i:k + 1], txt[i:k + 1].replace(",\n}", "}")):
        try:
            return json.loads(s)
        except Exception:
            pass
    return {}


def judge(q, ans_a, ans_b, key, swap):
    first, second = (ans_b, ans_a) if swap else (ans_a, ans_b)
    msgs = [{"role": "system", "content": JUDGE_SYS},
            {"role": "user", "content": f"用户的问题：{q}\n\n【甲】{first}\n\n【乙】{second}"}]
    d = MB.http_json("https://api.deepseek.com/chat/completions",
                     {"model": JUDGE_MODEL, "messages": msgs, "temperature": 0, "max_tokens": 400},
                     {"Content-Type": "application/json", "Authorization": "Bearer " + key}, timeout=300)
    txt = d["choices"][0]["message"].get("content") or ""
    j = parse_json(txt)
    w = str(j.get("winner", "")).strip()
    if w == "甲":
        w = "B" if swap else "A"
    elif w == "乙":
        w = "A" if swap else "B"
    else:
        w = "tie"
    return w, str(j.get("reason", ""))[:60]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--control", type=int, default=10)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(DATA, "cutability2.json"))
    args = ap.parse_args()

    z = np.load(os.path.join(DATA, "user_vecs.npz"), allow_pickle=True)
    ids = [str(x) for x in z["ids"]]
    vec = {ids[i]: z["V"][i] for i in range(len(ids))}
    turns = [json.loads(l) for l in open(os.path.join(DATA, "turns.jsonl"))]
    bysess = {}
    for t in turns:
        bysess.setdefault(t["session_id"], []).append(t)
    for s in bysess.values():
        s.sort(key=lambda x: x["ts"] or "")

    cands, ctrl = [], []
    for sid, ss in bysess.items():
        cur, acc = [], []
        for i, t in enumerate(ss):
            v = vec.get(t["turn_id"])
            if v is None:
                continue
            if not cur:
                cur = [v]
                acc.append(0.0)
                continue
            c = np.mean(cur, axis=0)
            c /= np.linalg.norm(c) + 1e-9
            sim = float(v @ c)
            acc.append(sim)
            if sim < 0.55 and len(t["user"].strip()) >= 10 and len(ss) >= 3:
                cands.append({"sim": sim, "turn": t, "sess": ss, "idx": i, "kind": "candidate"})
                cur = [v]
            else:
                cur.append(v)
                if sim >= 0.65 and i > 0 and len(ss) >= 3:
                    ctrl.append({"sim": sim, "turn": t, "sess": ss, "idx": i, "kind": "control"})
            # 注意：control 只在没触发边界时考虑

    random.seed(11)
    random.shuffle(cands)
    random.shuffle(ctrl)
    picked = cands[:args.n] + ctrl[:args.control]
    print(f"候选 {min(args.n,len(cands))} + 对照 {min(args.control,len(ctrl))} = {len(picked)} 条", flush=True)

    def hist(p):
        ss, i = p["sess"], p["idx"]
        parts = []
        for j in range(max(0, i - 3), i):
            parts.append(f"用户：{ss[j]['user'].strip()[:300]}\n助手：{ss[j]['assistant'].strip()[:700]}")
        return "\n\n".join(parts)[-3000:]

    def work(p):
        q = p["turn"]["user"].strip()[:1200]
        h = hist(p)
        try:
            a, fa = gen([{"role": "system", "content": SYS_ANS}, {"role": "user", "content": q}])
            b, fb = gen([{"role": "system", "content": SYS_ANS},
                         {"role": "user", "content": f"以下是之前的对话：\n{h}\n\n现在用户说：{q}"}])
        except Exception as e:
            return dict(p, error=str(e))
        return dict(p, q=q, hist=h, ans_a=a, ans_b=b, trunc_a=(fa == "length"), trunc_b=(fb == "length"))

    print("生成 A/B 答案中 …", flush=True)
    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        done = list(ex.map(work, picked))

    key = json.load(open(os.path.expanduser("~/.pi/agent/auth.json")))["deepseek"]["key"]

    def clf(p):
        try:
            txt, _ = lm_chat([{"role": "system", "content": CLF_SYS},
                              {"role": "user", "content": f"前面对话：\n{p['hist'] or '（无）'}\n\n新提问：{p['q']}"}],
                             max_tokens=150)
        except Exception:
            return None, ""
        j = parse_json(txt)
        if "need_context" not in j:
            return None, ""
        return (not bool(j["need_context"])), str(j.get("reason", ""))[:40]

    rows = []
    for i, p in enumerate(done):
        if p.get("error"):
            print("  gen fail:", p["error"], flush=True)
            continue
        w, reason = judge(p["q"], p["ans_a"], p["ans_b"], key, swap=(i % 2 == 1))
        pred, creason = clf(p)
        rows.append({"kind": p["kind"], "sim": round(p["sim"], 3), "winner": w,
                     "safe_to_cut": w in ("A", "tie"), "reason": reason,
                     "clf_pred": pred, "clf_reason": creason,
                     "trunc_a": p["trunc_a"], "trunc_b": p["trunc_b"],
                     "q": p["q"][:90], "turn_id": p["turn"]["turn_id"]})
        print(f"  [{p['kind']}] sim={p['sim']:.2f} 盲评={w} 分类器={'可切' if pred else '需前文' if pred is not None else '?'} "
              f"trunc={int(p['trunc_a'])}{int(p['trunc_b'])} | {reason[:34]}", flush=True)

    json.dump(rows, open(args.out, "w"), ensure_ascii=False, indent=1)
    n = len(rows)
    safe = sum(r["safe_to_cut"] for r in rows)
    from collections import Counter
    print(f"\n=== v2 结果 n={n} ===")
    print("盲评:", Counter(r["winner"] for r in rows), f"→ 可切率 {safe/n:.2f}")
    print("截断样本: A截断", sum(r["trunc_a"] for r in rows), " B截断", sum(r["trunc_b"] for r in rows))
    ok = [r for r in rows if r["clf_pred"] is not None]
    if ok:
        acc = sum(1 for r in ok if r["clf_pred"] == r["safe_to_cut"]) / len(ok)
        tp = sum(1 for r in ok if r["clf_pred"] and r["safe_to_cut"])
        fp = sum(1 for r in ok if r["clf_pred"] and not r["safe_to_cut"])
        fn = sum(1 for r in ok if not r["clf_pred"] and r["safe_to_cut"])
        tn = sum(1 for r in ok if not r["clf_pred"] and not r["safe_to_cut"])
        print(f"LLM 分类器 准确率={acc:.2f}  TP={tp} FP={fp} FN={fn} TN={tn}  (n={len(ok)})")
    cand = [r for r in rows if r["kind"] == "candidate"]
    ctrl2 = [r for r in rows if r["kind"] == "control"]
    print(f"候选(sim<0.55) 可切率 {sum(r['safe_to_cut'] for r in cand)/max(len(cand),1):.2f} (n={len(cand)})")
    print(f"对照(sim>=0.65) 可切率 {sum(r['safe_to_cut'] for r in ctrl2)/max(len(ctrl2),1):.2f} (n={len(ctrl2)})")
    print("→", args.out)


if __name__ == "__main__":
    main()
