#!/usr/bin/env python3
"""污染影响实验：给「干净」vs「被无关旧话题污染」的两种上下文，测答案质量 + token 成本。

样本：沿用 data/cutability2.json 的 60 条 turn（便于和 v2 的「相关前文」效果对比：v2 里相关前文
      有帮助的占 63%、无影响 20%、变差 17%）

条件：
  C（clean）     ：只给这一句提问
  P（polluted）  ：在提问前面垫 3 轮「无关旧话题」对话（从别的 session 里随机抽，且与本轮相似度低）

裁判：DeepSeek 盲评（随机对调），judge whether 干净更好 / 污染更好 / 平手
成本：记录两种条件实际 prompt token 数

用法：python3 phase3/pollution_test.py [--model gemma-4-26b-a4b-it-mlx] [--threads 4]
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
GEN_MODEL = os.environ.get("PTM_GEN_MODEL", "gemma-4-26b-a4b-it-mlx")
JUDGE_MODEL = os.environ.get("PTM_JUDGE_MODEL", "deepseek-flash")

SYS_ANS = "你是一个有帮助的 AI 助手。回答要简洁、直接、可操作。"
JUDGE_SYS = """你是严格的评审。用户问了一个问题，两个回答：
一个是「没有任何前文」时答的（干净），另一个是「有一段与本问题无关的旧对话」垫在前面时答的（被污染）。
请判断哪个回答更能解决用户的问题。

- 如果两个回答质量相当 → 平手
- 「被污染」的回答如果被旧话题带偏、答非所问、漏掉重点 → 判干净更好
只输出 JSON：{"winner":"甲|乙|平手","reason":"≤30字"}"""


def chat(messages, max_tokens=600):
    body = json.dumps({"model": GEN_MODEL, "messages": messages, "temperature": 0.3,
                       "max_tokens": max_tokens, "reasoning_effort": "none"}).encode()
    req = urllib.request.Request(LM + "/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    u = d.get("usage", {})
    return d["choices"][0]["message"].get("content") or "", u.get("prompt_tokens", 0), u.get("completion_tokens", 0)


def parse_json(txt):
    i, k = txt.find("{"), txt.rfind("}")
    if i < 0:
        return {}
    try:
        return json.loads(txt[i:k + 1])
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(DATA, "pollution.json"))
    args = ap.parse_args()

    rows = json.load(open(os.path.join(DATA, "cutability2.json")))
    z = np.load(os.path.join(DATA, "user_vecs.npz"), allow_pickle=True)
    ids = [str(x) for x in z["ids"]]
    vec = {ids[i]: z["V"][i] for i in range(len(ids))}
    turns = {json.loads(l)["turn_id"]: json.loads(l) for l in open(os.path.join(DATA, "turns.jsonl"))}
    all_turns = list(turns.values())

    random.seed(3)

    def pollute(tid):
        """从别的 session 抽 3 轮，且与本轮向量相似度低的对话"""
        t = turns[tid]
        v = vec.get(tid)
        others = [x for x in all_turns if x["session_id"] != t["session_id"]
                  and len(x["user"]) > 20 and len(x["assistant"]) > 100]
        random.shuffle(others)
        picked = []
        for x in others:
            vx = vec.get(x["turn_id"])
            if v is None or vx is None or float(v @ vx) < 0.35:
                picked.append(x)
                if len(picked) == 3:
                    break
        parts = [f"用户：{x['user'].strip()[:250]}\n助手：{x['assistant'].strip()[:500]}" for x in picked]
        return "\n\n".join(parts)[-2500:]

    def work(r):
        tid = r["turn_id"]
        q = turns[tid]["user"].strip()[:1000]
        pol = pollute(tid)
        try:
            c_ans, c_pt, c_ct = chat([{"role": "system", "content": SYS_ANS}, {"role": "user", "content": q}])
            p_ans, p_pt, p_ct = chat([{"role": "system", "content": SYS_ANS},
                                      {"role": "user", "content": f"以下是之前的对话：\n{pol}\n\n现在用户说：{q}"}])
        except Exception as e:
            return dict(r, error=str(e))
        return dict(r, q=q, c_ans=c_ans, p_ans=p_ans, c_pt=c_pt, p_pt=p_pt, pol=pol)

    print(f"样本 {len(rows)} 条 → 生成 clean / polluted 两份答案 …", flush=True)
    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        done = list(ex.map(work, rows))

    key = json.load(open(os.path.expanduser("~/.pi/agent/auth.json")))["deepseek"]["key"]
    out = []
    for i, p in enumerate(done):
        if p.get("error"):
            print("  fail:", p["error"], flush=True)
            continue
        swap = (i % 2 == 1)
        first, second = (p["p_ans"], p["c_ans"]) if swap else (p["c_ans"], p["p_ans"])
        msgs = [{"role": "system", "content": JUDGE_SYS},
                {"role": "user", "content": f"用户的问题：{p['q']}\n\n【甲】{first}\n\n【乙】{second}"}]
        d = MB.http_json("https://api.deepseek.com/chat/completions",
                         {"model": JUDGE_MODEL, "messages": msgs, "temperature": 0, "max_tokens": 400},
                         {"Content-Type": "application/json", "Authorization": "Bearer " + key}, timeout=300)
        j = parse_json(d["choices"][0]["message"].get("content") or "")
        w = str(j.get("winner", "")).strip()
        if w == "甲":
            w = "polluted" if swap else "clean"
        elif w == "乙":
            w = "clean" if swap else "polluted"
        else:
            w = "tie"
        out.append({"turn_id": p["turn_id"], "q": p["q"][:90], "winner": w,
                    "reason": str(j.get("reason", ""))[:60],
                    "c_pt": p["c_pt"], "p_pt": p["p_pt"]})
        print(f"  sim={p['sim']:.2f} winner={w:8s} pt clean={p['c_pt']} polluted={p['p_pt']} | {j.get('reason','')[:40]}",
              flush=True)

    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=1)
    from collections import Counter
    cnt = Counter(r["winner"] for r in out)
    n = len(out)
    print(f"\n=== 污染影响 n={n} ===")
    print("盲评:", dict(cnt), f"→ 污染让答案变差的比例: {cnt['clean']/n:.2f}")
    print(f"平均 prompt tokens: clean={np.mean([r['c_pt'] for r in out]):.0f}  polluted={np.mean([r['p_pt'] for r in out]):.0f}  "
          f"(+{np.mean([r['p_pt']-r['c_pt'] for r in out]):.0f} token/次)")
    print("→", args.out)


if __name__ == "__main__":
    main()
