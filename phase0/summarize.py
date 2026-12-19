#!/usr/bin/env python3
"""turns.jsonl → summaries.jsonl（调本地 LLM，断点续跑）

每条 turn 产出：summary(自包含) / subject / question / purpose / claims / expandable / topic_shift
上文带上：prev turn 的 user 原文（截断）+ prev turn 的 summary，把短 query 补完整。

用法：python3 summarize.py [--limit N] [--workers 2] [--model NAME] [--redo]
"""
import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

SYSTEM = """你是对话切片标注器。给你「上一轮上下文」和「本轮对话」，给本轮打一个自包含的索引标签。
要求：
1. summary 必须自包含：不看原文也能懂，写清用户要做什么、得出什么结论/决定，60~120 字，陈述句。
   禁止「用户提问了X，助手回答了Y」这种空壳；要写内容和结论。
2. question 写用户真正想解决的问题；purpose 写他为什么要做（动机/目标）。
3. claims 是本轮的结论、论点或关键事实，0~3 条，每条≤40 字。
4. subject 是主体/项目/对象（≤20 字）。
5. expandable：本轮是否含具体细节（数字、方案、配置、路径、代码）值得日后展开原文。
6. topic_shift：本轮是否明显切换到新话题（与上一轮相比）。
只输出 JSON，不要任何解释。字段：
{"summary":"...","subject":"...","question":"...","purpose":"...","claims":["..."],"expandable":true,"topic_shift":false}"""


def post_chat(model, messages, max_tokens=900, timeout=300):
    body = json.dumps({
        "model": model, "messages": messages,
        "temperature": 0.2, "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(C.BASE_URL + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + C.API_KEY})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def trunc_mid(s, head, tail):
    s = s.strip()
    if len(s) <= head + tail:
        return s
    return s[:head] + "\n……（省略）……\n" + s[-tail:]


def parse_json(txt: str):
    t = txt.strip()
    t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
    t = re.sub(r"\n?```$", "", t)
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j < 0:
        return None
    blob = t[i:j + 1]
    for attempt in (blob, re.sub(r",\s*([}\]])", r"\1", blob)):
        try:
            return json.loads(attempt)
        except Exception:
            pass
    try:
        return json.loads(blob, strict=False)
    except Exception:
        pass
    return _regex_fields(blob)


def _regex_fields(blob: str):
    """小模型爱把未转义的引号/路径直接塞进字符串，导致 JSON 非法；退化成逐字段正则抠。"""
    out = {}
    keys = ["summary", "subject", "question", "purpose"]
    for k in keys:
        m = re.search(rf'"{k}"\s*:\s*"(.*?)"\s*(?:,\s*"[a-z_]+"\s*:|,\s*"claims"\s*:|\}})', blob, re.S)
        if m:
            out[k] = m.group(1)
    m = re.search(r'"claims"\s*:\s*\[(.*?)\]', blob, re.S)
    if m:
        out["claims"] = [c.strip().strip('"') for c in re.findall(r'"(?:[^"\\]|\\.)*"', m.group(1))][:3] or \
                         [c.strip() for c in m.group(1).split(",") if c.strip()][:3]
    for k in ("expandable", "topic_shift"):
        m = re.search(rf'"{k}"\s*:\s*(true|false)', blob, re.I)
        if m:
            out[k] = m.group(1).lower() == "true"
    return out if out.get("summary") else None


def build_messages(turn, prev_turn, prev_summary):
    ctx = []
    if prev_turn:
        ctx.append("上一轮用户提问：" + trunc_mid(prev_turn["user"], 300, 100))
    if prev_summary:
        ctx.append("上一轮摘要：" + prev_summary.get("summary", ""))
    cur = [
        "本轮用户提问：" + trunc_mid(turn["user"], 800, 200),
        "本轮助手回复：" + (trunc_mid(turn["assistant"], 1800, 700) or "（无叙述文本，仅工具调用：" + ",".join(turn.get("tool_calls") or []) + "）"),
    ]
    user = "\n\n".join(ctx + ["—— 本轮 ——"] + cur)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--model", default=C.LLM_MODEL)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--out", default=C.SUMMARIES_FILE)
    ap.add_argument("--max-tokens", type=int, default=900)
    args = ap.parse_args()

    turns = [json.loads(l) for l in open(C.TURNS_FILE)]
    by_id = {t["turn_id"]: t for t in turns}

    done = {}
    if os.path.exists(args.out) and not args.redo:
        for l in open(args.out, errors="ignore"):
            try:
                s = json.loads(l)
                done[s["turn_id"]] = s
            except Exception:
                continue
    if args.redo and os.path.exists(args.out):
        os.remove(args.out)
        done = {}

    todo = [t for t in turns if t["turn_id"] not in done and (t["user"].strip() or t["assistant"].strip())]
    if args.limit:
        todo = todo[:args.limit]
    print(f"turns={len(turns)} done={len(done)} todo={len(todo)} model={args.model}")

    lock = threading.Lock()
    out = open(args.out, "a")
    stat = {"ok": 0, "fail": 0}
    t0 = time.time()

    def work(turn):
        prev_turn = by_id.get(turn.get("prev_turn_id"))
        prev_s = done.get(turn.get("prev_turn_id")) if prev_turn else None
        try:
            txt = ""
            for attempt in range(3):
                try:
                    txt = post_chat(args.model, build_messages(turn, prev_turn, prev_s), max_tokens=args.max_tokens)
                    break
                except Exception as e:
                    if attempt == 2:
                        raise
                    time.sleep(5)
            j = parse_json(txt)
            if j is None:
                stat["fail"] += 1
                with lock:
                    print(f"[fail-parse] {turn['turn_id']}: {txt[:120]!r}")
                return
            rec = {
                "turn_id": turn["turn_id"],
                "session_id": turn["session_id"],
                "ts": turn["ts"],
                "project": turn["project"],
                "summary": (j.get("summary") or "").strip(),
                "subject": (j.get("subject") or "").strip(),
                "question": (j.get("question") or "").strip(),
                "purpose": (j.get("purpose") or "").strip(),
                "claims": j.get("claims") if isinstance(j.get("claims"), list) else [],
                "expandable": bool(j.get("expandable")),
                "topic_shift": bool(j.get("topic_shift")),
                "model": args.model,
            }
            if not rec["summary"]:
                stat["fail"] += 1
                return
            with lock:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                done[rec["turn_id"]] = rec
                stat["ok"] += 1
                if stat["ok"] % 10 == 0:
                    el = time.time() - t0
                    print(f"  {stat['ok']}/{len(todo)}  {el:.0f}s  {el / stat['ok']:.1f}s/turn")
        except Exception as e:
            stat["fail"] += 1
            with lock:
                print(f"[fail] {turn['turn_id']}: {e}")

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, todo))
    out.close()
    print(f"done: ok={stat['ok']} fail={stat['fail']} in {time.time() - t0:.0f}s → {args.out}")


if __name__ == "__main__":
    main()
