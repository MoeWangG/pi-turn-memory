#!/usr/bin/env python3
"""选型基准：10 条 turn × LM Studio 各可用模型 → DeepSeek 当裁判打分 + 测速

产出 data/bench_result.json：
  models: [{model, ok, load_s, avg_call_s, tok_per_s, judge:{completeness,self_contained,accuracy,retrieval,avg}, per_turn:[...]}]

用法：python3 model_bench.py [--n 10] [--models a,b,c] [--no-judge]
"""
import argparse
import json
import os
import re
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import summarize as S

DATA = C.DATA_DIR
BENCH_TURNS = os.path.join(DATA, "bench_turns.json")
RAW_DIR = os.path.join(DATA, "bench_raw")
RESULT = os.path.join(DATA, "bench_result.json")

EXCLUDE = ("embedding", "whisper", "tts")
JUDGE_MODEL = os.environ.get("PTM_JUDGE_MODEL", "deepseek-flash")
JUDGE_URL = "https://api.deepseek.com/chat/completions"

JUDGE_SYSTEM = """你是严格的评审。给你「原始对话」和某模型产出的索引标签 JSON，按 4 个维度各打 1-5 分（整数）：
- completeness：是否说清用户要做什么、得出了什么结论/决定（空壳「用户提问X，助手回答Y」给低分）
- self_contained：不看原文能否看懂（人名/项目名/术语是否补全）
- accuracy：有无编造原文没有的内容或说反结论（编造即 ≤2）
- retrieval：日后用户用口语模糊提问时，这份标签能不能被检索到（是否覆盖了关键实体与说法）
只输出 JSON：{"completeness":4,"self_contained":4,"accuracy":5,"retrieval":4,"comment":"≤30字理由"}"""


def _ssl_ctx():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        c = ssl.create_default_context()
        c.check_hostname = False
        c.verify_mode = ssl.CERT_NONE
        return c


SSL_CTX = _ssl_ctx()


def http_json(url, payload, headers, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    kw = {"timeout": timeout}
    if url.startswith("https"):
        kw["context"] = SSL_CTX
    with urllib.request.urlopen(req, **kw) as r:
        return json.loads(r.read())


def list_models():
    d = json.loads(urllib.request.urlopen(C.BASE_URL + "/models", timeout=20).read())
    ids = [m["id"] for m in d["data"]]
    return [i for i in ids if not any(x in i.lower() for x in EXCLUDE) and ":" not in i]


def pick_turns(n):
    if os.path.exists(BENCH_TURNS):
        return json.load(open(BENCH_TURNS))
    turns = [json.loads(l) for l in open(C.TURNS_FILE)]
    turns = [t for t in turns if len(t["user"]) > 20 and len(t["assistant"]) > 200]
    turns.sort(key=lambda t: len(t["assistant"]))
    idx = [int(len(turns) * (i + 0.5) / n) for i in range(n)]  # 按长度分位取，覆盖短/中/长
    picked = [turns[i] for i in idx]
    json.dump(picked, open(BENCH_TURNS, "w"), ensure_ascii=False, indent=1)
    return picked


def lms_unload_all():
    try:
        subprocess.run(["lms", "unload", "--all"], capture_output=True, text=True, timeout=180)
    except Exception as e:
        print(f"  [warn] unload failed: {e}", flush=True)


def lms_load(model):
    lms_unload_all()  # 每次只留一个模型，避免内存堆满被 guardrail 拒绝加载
    t0 = time.time()
    p = subprocess.run(["lms", "load", model, "-c", "8192", "--parallel", "1",
                        "--ttl", "1200", "--gpu", "max", "-y"], capture_output=True, text=True, timeout=900)
    ok = p.returncode == 0
    return ok, time.time() - t0, (p.stdout + p.stderr)[-300:]


def call_model(model, msgs, max_tokens=400):
    """reasoning 模型（qwen3.5 等）默认会先把 max_tokens 全烧在 thinking 上，
    用 reasoning_effort=none 关掉；非 reasoning 模型可能报 400，则退回默认。"""
    t0 = time.time()
    payload = {"model": model, "messages": msgs, "temperature": 0.2,
               "max_tokens": max_tokens, "reasoning_effort": "none"}
    try:
        d = http_json(C.BASE_URL + "/chat/completions", payload,
                      {"Content-Type": "application/json"}, timeout=600)
    except urllib.error.HTTPError:
        payload.pop("reasoning_effort")
        d = http_json(C.BASE_URL + "/chat/completions", payload,
                      {"Content-Type": "application/json"}, timeout=600)
    el = time.time() - t0
    msg = d["choices"][0]["message"]
    u = d.get("usage", {})
    txt = msg.get("content") or ""
    if not txt.strip():  # thinking 吃光了额度 → 如实标记
        txt = ""
    return txt, el, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)


def judge(turn, label_text, api_key):
    msgs = [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content":
                "【原始对话】\n用户：" + S.trunc_mid(turn["user"], 400, 100) +
                "\n助手：" + S.trunc_mid(turn["assistant"], 700, 300) +
                "\n\n【待评审标签】\n" + label_text}]
    for attempt in range(3):
        d = http_json(JUDGE_URL, {"model": JUDGE_MODEL, "messages": msgs, "temperature": 0,
                                  "max_tokens": 1500},
                      {"Content-Type": "application/json", "Authorization": "Bearer " + api_key}, timeout=600)
        txt = d["choices"][0]["message"].get("content") or ""
        j = S.parse_json(txt)
        if j and isinstance(j.get("completeness"), (int, float)):
            break
        print(f"    [judge retry {attempt}] content={txt[:120]!r}", flush=True)
    if not j:
        j = {}
    return {k: j.get(k) for k in ("completeness", "self_contained", "accuracy", "retrieval", "comment")}, \
           d.get("usage", {})



def safe_name(model: str) -> str:
    """模型 id 里可能带 '/'（如 google/gemma-4-12b-qat），落盘时替换掉"""
    return model.replace("/", "__")


def model_from_file(path: str) -> str:
    return os.path.basename(path)[:-5].replace("__", "/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--models", default="")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--slow-threshold", type=float, default=25.0)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    os.makedirs(RAW_DIR, exist_ok=True)
    bench = pick_turns(args.n)
    by_id = {t["turn_id"]: t for t in (json.loads(l) for l in open(C.TURNS_FILE))}
    all_turns = list(by_id.values())
    prev_of = {t["turn_id"]: by_id.get(t["prev_turn_id"]) for t in bench}

    # 用一句话原文（前一轮）当上文上下文，保持与生产 prompt 一致
    msgs_list = []
    for t in bench:
        msgs_list.append(S.build_messages(t, prev_of[t["turn_id"]], None))
    print(f"bench turns: {len(bench)}")

    api_key = ""
    if not args.no_judge:
        api_key = json.load(open(os.path.expanduser("~/.pi/agent/auth.json")))["deepseek"]["key"]

    models = [m.strip() for m in args.models.split(",") if m.strip()] or list_models()
    print("models:", models, flush=True)

    result = {"judge_model": JUDGE_MODEL if not args.no_judge else None, "turns": [t["turn_id"] for t in bench],
              "models": []}
    if args.skip_existing:
        import glob
        done = {model_from_file(f) for f in glob.glob(os.path.join(RAW_DIR, "*.json"))}
        if os.path.exists(RESULT):
            result["models"] = [m for m in json.load(open(RESULT)).get("models", [])
                                if m.get("model") in done]
        models = [m for m in models if m not in done]
        print("skip existing, todo:", models, flush=True)
    judge_tokens = {"in": 0, "out": 0}

    for model in models:
        print(f"\n=== {model} ===", flush=True)
        rec = {"model": model, "ok": False, "load_s": None, "calls": []}
        ok, load_s, msg = lms_load(model)
        rec["load_s"] = round(load_s, 1)
        print(f"load ok={ok} {load_s:.0f}s {msg.strip()[-120:] if not ok else ''}", flush=True)
        if not ok:
            rec["error"] = msg.strip()[-300:]
            result["models"].append(rec)
            json.dump(result, open(RESULT, "w"), ensure_ascii=False, indent=1)
            continue

        raw = []
        for i, (t, msgs) in enumerate(zip(bench, msgs_list)):
            try:
                txt, el, pt, ct = call_model(model, msgs)
            except Exception as e:
                print(f"  turn{i} ERR {e}", flush=True)
                raw.append({"turn_id": t["turn_id"], "error": str(e)})
                continue
            j = S.parse_json(txt)
            raw.append({"turn_id": t["turn_id"], "latency_s": round(el, 1), "prompt_tokens": pt,
                        "completion_tokens": ct, "raw": txt, "parsed": j})
            print(f"  turn{i} {el:.1f}s pt={pt} ct={ct} parsed={'Y' if j else 'N'}", flush=True)
            if i == 1 and el > args.slow_threshold:
                print(f"  → 单条 {el:.0f}s > {args.slow_threshold}s，跳过剩余 turn（太慢不能用）", flush=True)
                rec["skipped_rest"] = True
                break

        good = [r for r in raw if r.get("parsed")]
        rec["ok"] = len(good) > 0
        rec["parse_rate"] = round(len(good) / len(raw), 2)
        if good:
            rec["avg_call_s"] = round(sum(r["latency_s"] for r in good) / len(good), 2)
            rec["tok_per_s"] = round(sum(r["completion_tokens"] for r in good) /
                                     max(sum(r["latency_s"] for r in good), 0.1), 1)
        json.dump(raw, open(os.path.join(RAW_DIR, safe_name(model) + ".json"), "w"), ensure_ascii=False, indent=1)

        if not args.no_judge and good:
            scores = []
            for r in good:
                t = by_id[r["turn_id"]]
                try:
                    j, usage = judge(t, r["raw"], api_key)
                except Exception as e:
                    print("  judge ERR", e, flush=True)
                    continue
                judge_tokens["in"] += usage.get("prompt_tokens", 0)
                judge_tokens["out"] += usage.get("completion_tokens", 0)
                scores.append(j)
                print(f"  judge {r['turn_id'][-8:]} {j}", flush=True)
            vs = [j for j in scores if isinstance(j.get("completeness"), (int, float))]
            if vs:
                for k in ("completeness", "self_contained", "accuracy", "retrieval"):
                    rec["judge_" + k] = round(sum(j[k] for j in vs if isinstance(j.get(k), (int, float))) / len(vs), 2)
                rec["judge_avg"] = round(sum(rec["judge_" + k] for k in
                                             ("completeness", "self_contained", "accuracy", "retrieval")) / 4, 2)
                rec["judge_n"] = len(vs)
        result["models"].append(rec)
        json.dump(result, open(RESULT, "w"), ensure_ascii=False, indent=1)
        lms_unload_all()  # 用完就卸，不占内存

    result["judge_tokens"] = judge_tokens
    json.dump(result, open(RESULT, "w"), ensure_ascii=False, indent=1)

    print("\n=== 汇总 ===", flush=True)
    print(f"{'model':44s} {'load':>6s} {'s/turn':>7s} {'tok/s':>6s} {'parse':>5s} {'judge':>6s}  dims")
    for r in result["models"]:
        print(f"{r['model'][:44]:44s} {str(r.get('load_s')):>6s} {str(r.get('avg_call_s')):>7s} "
              f"{str(r.get('tok_per_s')):>6s} {str(r.get('parse_rate')):>5s} {str(r.get('judge_avg')):>6s}  "
              f"{r.get('judge_completeness','-')}/{r.get('judge_self_contained','-')}/"
              f"{r.get('judge_accuracy','-')}/{r.get('judge_retrieval','-')}")
    print("judge tokens:", judge_tokens, flush=True)


if __name__ == "__main__":
    main()
