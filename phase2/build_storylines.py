#!/usr/bin/env python3
"""Phase 2：把卡片聚成「故事线」（LLM 分组 + 叙事摘要）

输入：data/turns.jsonl + data/summaries.gemma12b.jsonl
输出：data/storylines.json   [{id, project, title, abstract, card_ids, ts_start, ts_end, n}]

做法：按 project 分组 → 把该项目所有（过滤掉测试/闲聊）卡片按时间排好，编号 + 日期 + 一句话摘要
     交给本地 gemma-4-12b-coder，让它划成若干条故事线（每条 ≥3 张卡，写 120~220 字叙事 abstract）。

用法：python3 phase2/build_storylines.py [--project pi] [--min-cards 5] [--model ...]
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "phase0"))
import config as C  # noqa: E402  （复用端点与路径）

LM = os.environ.get("PTM_LM_BASE", "http://127.0.0.1:1234/v1")
MODEL = os.environ.get("PTM_STORY_MODEL", "qwen3.5-9b")

SYS = """你是知识整理员。给你某个项目在一段时间内的对话卡片（编号 | 日期 | 一句话摘要）。
请把它们归成若干条「故事线」——每条线是围绕同一件事、从提出到定稿的完整过程。

规则：
0. **全部用中文写**（title 和 abstract 都是中文，别写英文）。
1. 一条线至少 3 张卡；同一张卡只能属于一条线；线内卡片按时间升序。
2. 不要把不相关的事硬凑成一条线；归类不进去的卡片直接丢掉（不必全部用完）。
3. 每条线给三个字段：
   - title：≤16 字，说清这条线在做什么
   - idx：卡片编号数组
   - abstract：120~220 字，写成叙事，例如「起点是……→中途改成了……（谁的纠正/什么约束）→现在定在……，还没决的是……」
4. 只输出 JSON，形如 {"storylines":[{"title":"...","idx":[1,2,3],"abstract":"..."}]}"""


def chat(messages, max_tokens=6000, timeout=900):
    payload = {"model": MODEL, "messages": messages, "temperature": 0.2,
               "max_tokens": max_tokens, "reasoning_effort": "none"}
    body = json.dumps(payload).encode()
    req = urllib.request.Request(LM + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"]


def salvage(txt):
    """输出被截断时，把已经写完整的 storyline 对象捞出来"""
    out = []
    for m in re.finditer(r'\{[^{}]*"title"[^{}]*"idx"\s*:\s*\[[^\]]*\][^{}]*"abstract"[^{}]*\}', txt, re.S):
        try:
            out.append(json.loads(m.group(0)))
        except Exception:
            pass
    return out


def parse_json(txt):
    t = txt.strip()
    t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
    t = re.sub(r"\n?```$", "", t)
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j < 0:
        return None
    blob = t[i:j + 1]
    try:
        return json.loads(blob)
    except Exception:
        try:
            return json.loads(re.sub(r",\s*([}\]])", r"\1", blob))
        except Exception:
            return None


def is_junk(turn, s):
    summ = s.get("summary") or ""
    if len(summ) < 18:
        return True
    if "无实质" in summ or "无任何实质" in summ or "无实质内容" in summ:
        return True
    if len(turn["user"].strip()) < 15:
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="", help="只处理某个 project（试跑用）")
    ap.add_argument("--min-cards", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(DATA, "storylines.json"))
    args = ap.parse_args()

    turns = {json.loads(l)["turn_id"]: json.loads(l) for l in open(C.TURNS_FILE)}
    sums = {}
    for l in open(os.path.join(DATA, "summaries.gemma12b.jsonl")):
        s = json.loads(l)
        sums[s["turn_id"]] = s

    by_proj = {}
    for tid, s in sums.items():
        t = turns.get(tid)
        if not t:
            continue
        if is_junk(t, s):
            continue
        by_proj.setdefault(t.get("project") or "?", []).append((t.get("ts") or "", tid, s))

    out = []
    for proj, items in sorted(by_proj.items(), key=lambda kv: -len(kv[1])):
        if args.project and proj != args.project:
            continue
        if len(items) < args.min_cards:
            continue
        items.sort()
        lines = [f"{i+1}. {ts[:10]} | {s.get('summary','')[:80]}" for i, (ts, tid, s) in enumerate(items)]
        print(f"\n=== {proj}: {len(items)} 张卡 → 分组中 …", flush=True)
        t0 = time.time()
        try:
            txt = chat([{"role": "system", "content": SYS},
                        {"role": "user", "content": f"项目：{proj}\n\n" + "\n".join(lines)}])
        except Exception as e:
            print("  调用失败:", e, flush=True)
            continue
        j = parse_json(txt)
        if j is None or "storylines" not in j:
            got = salvage(txt)
            if got:
                print(f"  JSON 被截断，捞出 {len(got)} 条", flush=True)
                j = {"storylines": got}
            else:
                print("  解析失败:", txt[:200].replace("\n", " "), flush=True)
                continue
        n_ok = 0
        for k, sl in enumerate(j["storylines"]):
            idx = [int(x) for x in (sl.get("idx") or []) if str(x).isdigit() or isinstance(x, int)]
            idx = [x for x in idx if 1 <= x <= len(items)]
            if len(idx) < 3:
                continue
            idx = sorted(set(idx))
            cards = [items[x - 1] for x in idx]
            out.append({
                "id": f"SL{len(out)+1:03d}",
                "project": proj,
                "title": (sl.get("title") or "").strip()[:24],
                "abstract": (sl.get("abstract") or "").strip(),
                "card_ids": [c[1] for c in cards],
                "ts_start": cards[0][0][:10],
                "ts_end": cards[-1][0][:10],
                "n": len(cards),
            })
            n_ok += 1
            print(f"  [{sl.get('title','')[:20]}] {len(cards)} 张 ({cards[0][0][:10]}→{cards[-1][0][:10]})", flush=True)
        print(f"  → {n_ok} 条线（{time.time()-t0:.0f}s）", flush=True)

    if args.project:  # 试跑不覆盖全量
        out = out
    else:
        json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=1)
        print(f"\n→ {args.out}: {len(out)} 条故事线")
    if args.project:
        p = os.path.join(DATA, f"storylines.{args.project}.json")
        json.dump(out, open(p, "w"), ensure_ascii=False, indent=1)
        print(f"\n→ {p}: {len(out)} 条故事线")


if __name__ == "__main__":
    main()
