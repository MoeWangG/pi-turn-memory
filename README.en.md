# pi-turn-memory

**What you agreed on last week, it still knows this week.** Cross-session episodic memory for [pi](https://pi.dev) — every turn becomes a card, and when you ask something later, the relevant old conversations come back with it.

[中文](README.md) · English

<img src="assets/hero-en.svg" alt="Without it the agent has no idea what you agreed on; with it the answer comes with the date and project" width="100%" />

---

## After you install it

- **No more re-explaining.** Ask "what was that plan we picked?" in a brand-new window — it answers, with the date and the project it came from.
- **Remembering only the conclusion is enough.** Different wording, half-forgotten details — the summary card covers it.
- **You get a nudge before context rots.** The footer always shows `session 32 turns · ctx 88k/128k 69% · 24k to compact · ⚠ consider /new`.
- **Nothing to maintain.** No tagging, no notes, no manual saving. Cards go in automatically after every turn.
- **Out of your way.** Recall is silently injected into the system prompt: at most 2 storylines + 3 cards, ~1100 chars. Nothing relevant → nothing injected.

On 48 real questions: **the turn you meant showed up within the top 5 in 94% of cases, at rank 1 in 79%**. Recall takes < 100ms.

---

## What you're losing right now

| Pain | What it actually looks like |
|---|---|
| **Afraid to lose context** | Open a new session and half an hour of background just evaporates. Either repeat it, or stretch one session forever |
| **Wrong context poisons the answer** | Pull in an unrelated old topic and the answer drifts. We measured it: prefixing a question with 3 unrelated old turns (+569 tokens) made **57% of answers worse** |
| **Wasted time** | Ctrl+F can't find it → it doesn't exist. You don't remember the keyword or the date; 20 jsonl files to dig through |
| **Worse results** | Wrong context is worse than none — the model confidently invents ("dragged off by an old topic, made up an architecture rewrite") |
| **It isn't cheap either** | A real session averages **50k tokens of context per call**, half of it topics that were finished long ago |

`pi-memory` stores *semantic* memory (facts, preferences, decisions). pi-turn-memory stores *episodic* memory (what we talked about, where we left it). They coexist fine.

---

## How to use it

### Install (3 steps, about a minute)

```bash
git clone https://github.com/MoeWangG/pi-turn-memory.git
cd pi-turn-memory && ./install.sh     # symlink + self-check
```

Then type `/reload` in pi (or restart). **That's it.**

Requirements:
- `pi` in use (the extension goes to `~/.pi/agent/extensions/turn-memory.ts`)
- LM Studio running with `text-embedding-bge-m3` available (if it isn't loaded, the extension runs `lms load` for you)
- Summaries are written after each turn: by default via the deepseek key in `~/.pi/agent/auth.json` (~¥0.005 per turn).
  Want it free? Set `PTM_SUMMARY_BACKEND=lmstudio` (local model, slower) or `=off` (no summaries).

It starts working on new conversations immediately. To import your existing history:

```bash
./scripts/import_history.sh     # split turns → write summaries → embed → seed the store (local LM Studio = free)
```

### What you'll see

| You do | It does |
|---|---|
| Ask anything | Relevant old conversations are injected under `## 以往对话召回（pi-turn-memory）` — you don't notice |
| Say "look up what we discussed about X" | The agent calls `turn_memory_search` (cards + storylines) and `turn_memory_expand` (full text) |
| Type `/turnmemory` | Library stats: cards, storylines, session turns, context usage |
| Switch topic mid-session | Similarity < 0.45 to the last 3 prompts → a nudge suggesting `/new` |

### Knobs (env vars)

| Variable | Default | Meaning |
|---|---|---|
| `PTM_SUMMARY_BACKEND` | `auto` | `auto` (use deepseek key if present) / `deepseek` / `lmstudio` / `off` |
| `PTM_SUMMARY_MODEL` | `gemma-4-12b-coder-fable5-composer2.5` | local summary model |
| `PTM_STORE` | `~/.pi/turn-memory` | storage directory |
| `PTM_DRIFT_MIN_SIM` | `0.45` | topic-drift nudge threshold |
| `PTM_STATUS_OFF` | - | `1` disables the footer status line |

More in [docs/DESIGN.md](docs/DESIGN.md).

---

## The alternatives we tried (and how we got here)

Same corpus (935 real turns / 205 sessions), same 48 questions with known answers:

| Approach | Hit@1 | Hit@5 | Verdict |
|---|---|---|---|
| Embed **the summary only** | 0.71 | 0.92 | Third-person wording doesn't match how you ask |
| Embed **your original words only** | 0.56 | 0.79 | Collapses to 0.43 when you only remember the conclusion |
| **Original words + summary, concatenated** | **0.79** | **0.94** | ✅ shipped |
| Add an **LLM rerank** on top | 0.83 | 0.89 (@3) | ✗ no gain, extra latency |
| **Auto-prune old topics** from context | classifier accuracy 0.67 | — | ✗ below the 0.8 bar and wrong cuts are costly → manual `/new` + status line instead |

Other things the experiments changed our minds about:
- **The summarizer matters**: qwen3-4b → gemma-4-12b-coder lifted concat hit@1 from 0.83 to 0.89
- **Loading flags matter more**: default `lms load` does partial offload; `--gpu max` made the same model 3.4× faster (18.2s → 5.2s)
- **Auto-pruning is a nice idea that doesn't survive data**: only 4–15% of tokens would be saved anyway — the real weight is the current task's tool output

Full write-up, numbers and counter-examples: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) · model bake-off: [docs/MODELS.md](docs/MODELS.md)

---

## How it works (three lines)

1. After every turn → cut a **card**: your words + a self-contained summary (with bounded previous-turn context) → embed `words + summary`
2. On your next question → embed it with the same model → recall **storylines** (narrative across turns) and **cards** in parallel → inject the matching summaries into the system prompt
3. Need detail → the agent calls `turn_memory_expand` for the original text

Design details: [docs/DESIGN.md](docs/DESIGN.md) · experiment scripts: `phase0/`–`phase3/`

## Limits / not done

- Storylines are built offline; new cards don't auto-join a storyline (re-run `phase2/build_storylines.py` in batches)
- No automatic context pruning (rejected by experiment) — `/new` is yours to press
- Thresholds are calibrated on Chinese conversations; recalibrate if you change language or embedding model
- pi only

## License

MIT
