#!/usr/bin/env python3
"""可丢弃性测试（offline）：切掉前文后，回答会不会变差？

判据（用户定义）：把前面内容拿掉，这一轮还能答好吗？能→可切，不能→不可切。

做法：挑一批"漂移候选"轮（检测器分数低的）+ 少量对照轮，对每一轮生成两份答案：
  A：不给任何历史，只给这一句用户提问
  B：给前面 3 轮对话（用户 + 助手摘录），再给这一句
然后让裁判（DeepSeek）盲评 A vs B，谁更能回答好这个问题。

输出：按检测器分数分桶的「可切率」= P(A ≥ B)
用法：python3 phase3/cutability_test.py --n 30 --control 10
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
import config as C  # noqa: E402

LM = os.environ.get("PTM_LM_BASE", "http://127.0.0.1:1234/v1")
GEN_MODEL = os.environ.get("PTM_GEN_MODEL", "qwen3-4b-instruct-2507")
JUDGE_MODEL = os.environ.get("PTM_JUDGE_MODEL", "deepseek-flash")
AUTH = os.path.expanduser("~/.pi/agent/auth.json")

SYS = "你是一个有帮助的 AI 助手。回答要简洁、直接、可操作。"

JUDGE_SYS = """你是严格的评审。用户问了一个问题，两个回答里一个是在「没有任何前文」的情况下答的，另一个是在「看过前面对话」的情况下答的。
请判断：哪个回答更能解决用户的问题？
判断依据：
- 如果这个问题需要前面的信息（项目细节、之前的决定、被指代的东西），看过前文的回答会明显更好
- 如果这个问题不依赖前文（换个新会话也能直接问），两个回答质量相当 → 判「平手」
只输出 JSON：{"winner":"甲|乙|平手","reason":"≤30字"}"""


def local_chat(messages, max_tokens=320):
    body = json.dumps({"model": GEN_MODEL, "messages": messages, "temperature": 0.3,
                       "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(LM + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"].get("content") or ""


def judge(q, ans_a, ans_b, key, swap=False):
    first, second = (ans_b, ans_a) if swap else (ans_a, ans_b)
    msgs = [{"role": "system", "content": JUDGE_SYS},
            {"role": "user", "content": f"用户的问题：{q}\n\n【甲】{first[:600]}\n\n【乙】{second[:600]}"}]
    d = MB.http_json("https://api.deepseek.com/chat/completions",
                     {"model": JUDGE_MODEL, "messages": msgs, "temperature": 0, "max_tokens": 400},
                     {"Content-Type": "application/json", "Authorization": "Bearer " + key}, timeout=300)
    txt = d["choices"][0]["message"].get("content") or ""
    j = MB.S.parse_json(txt) if hasattr(MB, "S") else None
    if j is None:
        i, k = txt.find("{"), txt.rfind("}")
        try:
            j = json.loads(txt[i:k + 1]) if i >= 0 else {}
        except Exception:
            j = {}
    w = str(j.get("winner", "")).strip()
    # 把「甲/乙」映射回 A/B（swap 时甲乙对调）
    if w in ("甲", "乙"):
        w = ("B" if w == "甲" else "A") if swap else ("A" if w == "甲" else "B")
    elif w:
        w = "tie"
    if w not in ("A", "B", "tie"):
        w = "tie"
    return w, str(j.get("reason", ""))[:60]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="漂移候选条数")
    ap.add_argument("--control", type=int, default=10, help="对照（高分轮）条数")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(DATA, "cutability.json"))
    args = ap.parse_args()

    z = np.load(os.path.join(DATA, "user_vecs.npz"), allow_pickle=True)
    ids = [str(x) for x in z["ids"]]
    V = z["V"]
    vec = {ids[i]: V[i] for i in range(len(ids))}
    turns = [json.loads(l) for l in open(os.path.join(DATA, "turns.jsonl"))]
    bysess = {}
    for t in turns:
        bysess.setdefault(t["session_id"], []).append(t)
    for s in bysess.values():
        s.sort(key=lambda x: x["ts"] or "")

    # 计算检测器分数（与提示用时相同：与当前段 centroid 的相似度）
    cands = []
    for sid, ss in bysess.items():
        cur = []
        for i, t in enumerate(ss):
            v = vec.get(t["turn_id"])
            if v is None:
                continue
            if not cur:
                cur = [v]
                continue
            c = np.mean(cur, axis=0)
            c /= np.linalg.norm(c) + 1e-9
            sim = float(v @ c)
            if sim < 0.55 and len(t["user"].strip()) >= 10:
                if len(ss) >= 3:
                    cands.append({"sim": sim, "turn": t, "sess": ss, "idx": i})
                cur = [v]
            else:
                cur.append(v)
    # 对照：随机取高分轮
    high = []
    for sid, ss in bysess.items():
        for i in range(1, len(ss)):
            v = vec.get(ss[i]["turn_id"])
            vp = vec.get(ss[i - 1]["turn_id"])
            if v is None or vp is None:
                continue
            if float(v @ vp) >= 0.65 and len(ss) >= 3:
                high.append({"sim": float(v @ vp), "turn": ss[i], "sess": ss, "idx": i})
    random.seed(7)
    random.shuffle(cands)
    random.shuffle(high)
    picked = cands[:args.n] + [dict(h, kind="control") for h in high[:args.control]]
    for p in picked:
        p.setdefault("kind", "candidate")

    def history_of(p):
        ss, i = p["sess"], p["idx"]
        parts = []
        for j in range(max(0, i - 3), i):
            u = ss[j]["user"].strip().replace("\n", " ")[:300]
            a = ss[j]["assistant"].strip().replace("\n", " ")[:600]
            parts.append(f"用户：{u}\n助手：{a}")
        return "\n\n".join(parts)[-4000:]

    def work(p):
        q = p["turn"]["user"].strip()[:1200]
        hist = history_of(p)
        try:
            ans_a = local_chat([{"role": "system", "content": SYS},
                                {"role": "user", "content": q}])
            ans_b = local_chat([{"role": "system", "content": SYS},
                                {"role": "user", "content": f"以下是之前的对话：\n{hist}\n\n现在用户说：{q}"}])
        except Exception as e:
            return dict(p, error=str(e))
        return dict(p, q=q, ans_a=ans_a, ans_b=ans_b)

    print(f"候选 {len([p for p in picked if p['kind']=='candidate'])} + 对照 {len([p for p in picked if p['kind']=='control'])} → 生成中 …", flush=True)
    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        done = list(ex.map(work, picked))

    key = json.load(open(AUTH))["deepseek"]["key"]
    rows = []
    for i, p in enumerate(done):
        if p.get("error"):
            print("  gen fail:", p["error"], flush=True)
            continue
        w, reason = judge(p["q"], p["ans_a"], p["ans_b"], key, swap=(i % 2 == 1))
        safe = w in ("A", "tie")
        rows.append({"kind": p["kind"], "sim": round(p["sim"], 3), "winner": w, "safe_to_cut": safe,
                     "reason": reason, "q": p["q"][:80], "turn_id": p["turn"]["turn_id"]})
        print(f"  [{p['kind']}] sim={p['sim']:.2f} 赢家={w} {'(可切)' if safe else '(不可切)'}  {reason}", flush=True)

    json.dump(rows, open(args.out, "w"), ensure_ascii=False, indent=1)

    def rate(rs):
        return sum(r["safe_to_cut"] for r in rs) / len(rs) if rs else float("nan")

    cand = [r for r in rows if r["kind"] == "candidate"]
    ctrl = [r for r in rows if r["kind"] == "control"]
    print(f"\n=== 结果 n={len(rows)} ===")
    print(f"漂移候选（sim<0.55）可切率: {rate(cand):.2f}  (n={len(cand)})")
    print(f"对照组（sim>=0.65）可切率: {rate(ctrl):.2f}  (n={len(ctrl)})")
    for lo, hi in ((0, 0.4), (0.4, 0.45), (0.45, 0.5), (0.5, 0.55), (0.55, 0.65), (0.65, 1.01)):
        b = [r for r in rows if lo <= r["sim"] < hi]
        if b:
            print(f"  sim [{lo:.2f},{hi:.2f}): 可切率 {rate(b):.2f}  n={len(b)}")
    print("→", args.out)


if __name__ == "__main__":
    main()
