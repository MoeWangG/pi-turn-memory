# pi-turn-memory

**Open a new window — it still remembers what you talked about.**

A cross-session **episodic memory** extension for pi: every turn becomes a card (your own words + a self-contained summary), and on your next question the relevant old conversations are recalled and injected into the system prompt silently.

[中文](README.md) · English

<img src="assets/hero-en.svg?v=2" alt="Before: the agent has no context; after: it answers with the plan you agreed on last week" width="100%" />

---

## Before vs after

```text
# last week · one window, 40 turns deep
you ▸ let's go with plan A
pi  ▸ done, plan A it is

# today · a brand-new window
you ▸ what was that plan we picked before?
pi  ▸ last Wednesday, in the "pi-turn-memory" project: plan A — get it working first, then switch.
```

Without it, that second exchange ends with "which plan? I have no context here — please re-explain"; with it, the agent digs out last week's card on its own — date and project included.

With it:

- **New windows pick up where you left off** — ask about last week's decision, get the answer with date and project
- **Remembering only the conclusion is enough** — wording changed or half forgotten, "what was that plan again?" still finds it
- **Nothing to maintain** — no tagging, no notes; cards go in after every turn
- **Out of your way** — at most 2 storylines + 3 cards (~1100 chars) injected silently; nothing relevant → nothing injected
- **A nudge when a session drifts** — a permanent footer line: turns, context usage, how much room is left before compact

On 935 real turns (205 sessions) and 48 questions with known answers: **the turn you meant showed up within the top 5 in 94% of cases, at rank 1 in 79%**. Recall takes < 100ms.

> `pi-memory` stores *semantic* memory (facts / preferences / decisions). pi-turn-memory stores *episodic* memory (what we talked about, where we left it). They complement each other and coexist fine.

---

## Who it's for

- Your pi sessions span days and windows, and "the plan we agreed on last week" keeps needing a re-run
- You don't want to maintain tags or notes, and you're fine with one embedding model running locally
- Not for: one-off short tasks, or if you expect it to "prune context for you" — we tried that, it wasn't good enough, so it isn't here (see below)

---

## Install & use

```bash
git clone https://github.com/MoeWangG/pi-turn-memory.git
cd pi-turn-memory && ./install.sh     # symlink + self-check
```

Then type `/reload` in pi (or restart). **That's it.**

Requirements: `pi` in use; LM Studio able to serve `text-embedding-bge-m3` (if it isn't loaded, the extension runs `lms load` for you). Summaries go through the deepseek key in `~/.pi/agent/auth.json` (~¥0.005 per turn); want it free? Set `PTM_SUMMARY_BACKEND=lmstudio` (local model, slower) or `off` (no summaries).
Type `/turnmemory` — if you see card counts, you're wired up. New conversations are recorded from then on; to import the history you already have:

```bash
./scripts/import_history.sh     # split turns → write summaries → embed → seed the store (local LM Studio = free)
```

### What you'll see · commands & tools

| You do / type | It does |
|---|---|
| Ask a new question | Recalls relevant old conversations, injects them under `## 以往对话召回（pi-turn-memory）` — you don't notice |
| Switch topic mid-session | Similarity < 0.45 to the last 3 prompts → a nudge suggesting `/new` |
| `/turnmemory` | Library stats: cards, storylines, session turns, context usage |
| `turn_memory_search` | When you say "look up what we discussed about X", the agent searches cards / storylines |
| `turn_memory_expand` | Opens a hit to show the original words and details |

Permanent footer line: `session 32 turns · ctx 88k/128k 69% · 24k to compact · ⚠ consider /new`

### Knobs (env vars)

| Variable | Default | Meaning |
|---|---|---|
| `PTM_SUMMARY_BACKEND` | `auto` | `auto` (use deepseek key if present) / `deepseek` / `lmstudio` / `off` |
| `PTM_SUMMARY_MODEL` | `gemma-4-12b-coder-fable5-composer2.5` | local summary model |
| `PTM_STORE` | `~/.pi/turn-memory` | storage directory |
| `PTM_DRIFT_MIN_SIM` | `0.45` | topic-drift nudge threshold |
| `PTM_STATUS_OFF` | - | `1` disables the footer status line |

---

## Why it works this way: 5 approaches tried, 1 kept

First, the obvious question — why not just paste the old conversation back? Because it's actively worse: 3 unrelated old turns in front of the prompt (+569 tokens) made **57% of answers worse**; and pasting all of it means a real session averages **50k tokens of context per call**, half of it topics that were done long ago.

Same batch of 48 questions with known answers:

| Approach | Hit@1 | Hit@5 | Verdict |
|---|---|---|---|
| Embed **the summary only** | 0.71 | 0.92 | Third-person wording doesn't match how you ask |
| Embed **your original words only** | 0.56 | 0.79 | Collapses to 0.43 when you only remember the conclusion |
| **Original words + summary, concatenated** | **0.79** | **0.94** | ✅ shipped |
| Add an **LLM rerank** on top | 0.83 | 0.89 (@3) | ✗ no gain, extra latency |
| **Auto-prune old topics** from context | classifier accuracy 0.67 | — | ✗ below the 0.8 bar and wrong cuts are costly → manual `/new` + status line instead |

On the numbers: the 0.79 above is Hit@1 over all 48 questions; the 0.83 → 0.89 just below is the T1 batch alone (18 questions). Different question sets — don't compare them head-to-head.

Two more beliefs the experiments overturned:

- **The summarizer matters**: qwen3-4b → gemma-4-12b-coder lifted concat Hit@1 from 0.83 to 0.89
- **Auto-pruning doesn't pay off**: pruning saved at most 4–15% of tokens — the real weight is the current task's tool output

Full write-up, numbers and counter-examples: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) · model bake-off: [docs/MODELS.md](docs/MODELS.md)

## How it works (3 steps)

1. After every turn → cut a **card**: your words + a self-contained summary (with bounded previous-turn context) → embed `words + summary`
2. On your next question → embed it with the same model → recall **storylines** (narrative across turns) and **cards** in parallel → inject the matching summaries into the system prompt
3. Need detail → the agent calls `turn_memory_expand` for the original text

Design details: [docs/DESIGN.md](docs/DESIGN.md) · experiment scripts: `phase0/`–`phase3/`

## It's not infinite memory: limits / not done

- Storylines are built offline; new cards don't auto-join a storyline (re-run `phase2/build_storylines.py` in batches)
- No automatic context pruning (rejected by experiment) — `/new` is yours to press
- Thresholds are calibrated on Chinese conversations; recalibrate if you change language or embedding model
- pi only (no other agents supported)

## License

MIT
