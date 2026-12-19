#!/usr/bin/env python3
"""会话 jsonl → turns.jsonl

一个 turn = 一条 user 消息 + 其后直到下一条 user 消息之前的所有 assistant 叙述文本。
assistant 的 toolCall 只记名字和次数；toolResult 内容不入库（体积大且是噪声）。

用法：python3 extract_turns.py [--include-bot] [--out PATH]
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

SKILL_RE = re.compile(r"<skill\b[^>]*>.*?</skill>", re.S)
MAX_USER_CHARS = 4000
MAX_ASSISTANT_CHARS = 12000

# 自动化/子代理任务的固定开场白（摘要子代理、连通性自检、heartbeat 等），不是用户真实对话
AUTO_PATTERNS = [
    r"^把下面这段对话压缩成", r"^先把下面这段对话整理成", r"^这是一次通道连通性证明任务",
    r"^用 bash 执行这两条", r"^用 bash 依次执行这两条", r"（不需要回复）$",
]
AUTO_RE = [re.compile(p, re.I) for p in AUTO_PATTERNS]


def is_auto_turn(user_text: str) -> bool:
    u = user_text.strip()
    return any(r.search(u) for r in AUTO_RE)


def strip_injections(text: str) -> str:
    """去掉注入进 user 消息的 skill 文档等大块内容。"""
    t = SKILL_RE.sub("", text)
    # 其它常见注入块（如整篇引用的文件内容）
    t = re.sub(r"<file\b[^>]*>.*?</file>", "", t, flags=re.S)
    return t.strip()


def content_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for b in content:
        if isinstance(b, dict) and b.get("type") == "text":
            parts.append(b.get("text", ""))
    return "\n".join(parts)


def is_bot_session(path: str) -> bool:
    base = os.path.basename(path)
    proj = path.split("sessions" + os.sep)[-1].split(os.sep)[0]
    if "heartbeat" in base or "waker" in base:
        return True
    if proj in ("----", "--private-tmp--"):
        return True
    return False


def parse_session(path: str):
    sid, cwd, ts0 = None, None, None
    turns = []
    cur = None

    def flush():
        nonlocal cur
        if cur is not None:
            if cur["user"] or cur["assistant"]:
                turns.append(cur)
            cur = None

    with open(path, errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            t = d.get("type")
            if t == "session":
                sid = d.get("id")
                cwd = d.get("cwd")
                ts0 = d.get("timestamp")
                continue
            if t != "message":
                continue
            m = d.get("message") or {}
            role = m.get("role")
            if role == "user":
                flush()
                txt = strip_injections(content_text(m.get("content")))
                cur = {
                    "user": txt[:MAX_USER_CHARS],
                    "user_len": len(txt),
                    "assistant": "",
                    "tool_calls": [],
                    "ts": d.get("timestamp") or ts0,
                }
            elif role == "assistant":
                if cur is None:
                    continue
                for b in m.get("content") or []:
                    if not isinstance(b, dict):
                        continue
                    bt = b.get("type")
                    if bt == "text":
                        cur["assistant"] += b.get("text", "")
                    elif bt == "toolCall":
                        cur["tool_calls"].append(b.get("name", "?"))
            # toolResult: 跳过
    flush()

    out = []
    for i, tr in enumerate(turns):
        if not tr["user"].strip():
            continue
        out.append({
            "turn_id": f"{sid}#{i}",
            "session_id": sid,
            "seq": i,
            "cwd": cwd,
            "project": os.path.basename(cwd) if cwd else "",
            "ts": tr["ts"],
            "user": tr["user"],
            "assistant": tr["assistant"][:MAX_ASSISTANT_CHARS],
            "user_len": tr["user_len"],
            "tool_calls": tr["tool_calls"][:50],
            "n_tool_calls": len(tr["tool_calls"]),
            "auto": is_auto_turn(tr["user"]),
            "prev_turn_id": None,
            "session_file": os.path.basename(path),
        })
    for i in range(1, len(out)):
        out[i]["prev_turn_id"] = out[i - 1]["turn_id"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-bot", action="store_true")
    ap.add_argument("--keep-auto", action="store_true")
    ap.add_argument("--out", default=C.TURNS_FILE)
    args = ap.parse_args()
    include_bot = args.include_bot or not C.SKIP_BOT_SESSIONS

    files = sorted(glob.glob(os.path.join(C.SESSIONS_DIR, "**", "*.jsonl"), recursive=True))
    all_turns, skipped = [], 0
    for p in files:
        if not include_bot and is_bot_session(p):
            skipped += 1
            continue
        try:
            all_turns.extend(parse_session(p))
        except Exception as e:
            print(f"[warn] {p}: {e}", file=sys.stderr)

    n_all = len(all_turns)
    if not args.keep_auto:
        all_turns = [t for t in all_turns if not t["auto"]]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for t in all_turns:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    sessions = len({t["session_id"] for t in all_turns})
    no_asst = sum(1 for t in all_turns if not t["assistant"].strip())
    long_u = sum(1 for t in all_turns if t["user_len"] > 2000)
    print(f"files={len(files)} skipped_bot_sessions={skipped}")
    print(f"turns={len(all_turns)} (auto dropped: {n_all - len(all_turns)}) sessions={sessions}")
    print(f"no_assistant_text={no_asst} long_user(>2000)={long_u}")
    print("top projects:", Counter(t["project"] for t in all_turns).most_common(8))
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
