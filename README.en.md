# pi-turn-memory

**Open a new window — it still knows where you just left off.**

Cross-session **episodic memory** for pi (the terminal tool where you talk to a coding agent): every turn becomes a card, and the next time you ask, it quietly pulls the related old conversations back in — whether that was five minutes ago or last week, tagged with when it happened ("5 minutes ago · project").

[中文](README.md) · English

<img src="assets/hero-en.svg?v=3" alt="Before: the new window has no context; after: it answers the plan you settled on 5 minutes ago" width="100%" />

## The window you just closed? The new one remembers

```text
# 15:20 · one window, just wrapped up
you ▸ let's go with plan B — get it working first, then switch.
pi  ▸ locked in: plan B, working first, switch after.

# 15:25 · brand-new window
you ▸ where were we?
pi  ▸ five minutes ago you settled on plan B: get it working first, then switch.

# three days later · another new window
you ▸ what was that plan we picked before?
pi  ▸ last Wednesday, in "pi-turn-memory": plan B — working first, then switch.
```

Without it, both questions come back as "which plan? I have no context here — please re-explain". With it, you never even say "last time" — just "where were we?" and it picks up the thread.

With it:

- **Pick up minutes later** — "where were we?" or "continue what we just discussed" pulls up your last session; say "yesterday" or "last Wednesday" and it narrows by time window
- **New windows pick up where you left off** — ask about last week's decision, get the answer with date and project
- **Remembering only the conclusion is enough** — wording changed or half forgotten, "what was that plan again?" still finds it
- **Nothing to maintain** — no tagging, no notes; even a bare "same as above" is expanded into a full sentence before it's stored
- **Out of your way** — at most 2 storylines + 3 cards (~1100 chars) injected silently; nothing relevant → nothing injected
- **A nudge when a session drifts** — switching topics pops up a nudge (suggesting `/new`); a separate permanent footer line shows turns / context usage

On 935 real turns (205 sessions) and 48 questions with known answers (the author's own eval set, built from real sessions): **the turn you meant showed up within the top 5 in 94% of cases, at rank 1 in 79%**. A separate time-type set: pure cosine **0/6** → **6/6** now, with the top hit for 18 topic questions unchanged. Recall takes < 100ms. Recall is silent, so that 94% is also a **6% miss rate** — and you get no notice when that happens; it just acts like it never had the memory. To check: type `/turnmemory` for status, or just say "look up what we discussed about X" to search it by hand.

> `pi-memory` stores *semantic* memory (facts / preferences / decisions). pi-turn-memory stores *episodic* memory (what we talked about, where we left it). They complement each other and coexist fine.

## Who it's for

- Your pi sessions span days and windows, and "the plan we agreed on last week" keeps needing a re-run
- You don't want to maintain tags or notes, and you're fine with one embedding model running locally
- Not for: one-off short tasks, or if you expect it to "prune context for you" — we tried that, it wasn't good enough, so it isn't here (see below)

## How to use it

> Straight up: this is a tool for people **already using pi** (pi is the terminal app where programmers talk to a coding agent). If you only ever use a web chat assistant, this page isn't for you yet — feel free to close it. Prerequisites: **pi is installed** (this only works with pi), plus two things:

- **LM Studio** (local model runner, recommended): `text-embedding-bge-m3`, about 0.6 GB — recall depends on it, **required**; for local summaries add `gemma-4-12b-coder-fable5-composer2.5` (about 6.7 GB, optional)
- **Models must be downloaded first** — `lms load` only loads a model into memory, it does not download (the installer pulls the embedding model for you and tells you how to do it by hand if that fails)

### Installed in 3 steps, no config to edit

**Type those two lines in your computer's terminal** (macOS: the "Terminal" app; Windows: PowerShell).

```bash
git clone https://github.com/MoeWangG/pi-turn-memory.git
cd pi-turn-memory && ./install.sh     # symlink + self-check
```

Then type `/reload` in pi (or restart). **It works right away — no config to edit, no API key to apply for first.**

`install.sh` checks everything and fills the gaps itself:

- No embedding model → downloads `text-embedding-bge-m3` for you
- DeepSeek key present → summaries go to the cloud (about **¥0.005 per turn**; every turn's conversation is sent there)
- No key → summaries use the local model; no local model either → no summaries, **everything else works as usual** — you can install and run it without a key, you just lose the summaries
- Don't want anything leaving your machine → set `PTM_SUMMARY_BACKEND=lmstudio` (local, free, slower) or `off` (no summaries)

Type `/turnmemory` when you're done — if you see card counts, you're wired up. New conversations are recorded from then on; to import the history you already have:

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

A separate permanent footer line reads `session 32 turns · ctx 88k/128k 69% · 24k to compact · ⚠ consider /new` — in plain words: 32 turns in, 69% of the context used, 24k of room left before auto-compaction, which is about when you should start a new window.

## How it works (3 steps)

1. After every turn → cut a **card**: your words + a self-contained summary (with bounded previous-turn context) → embed `words + summary`
2. On your next question → embed it with the same model → recall **storylines** (narrative across turns) and **cards** in parallel → inject the matching summaries into the system prompt; questions with "just now / last time / yesterday" also take a **recency-first lane**
3. Need detail → the agent calls `turn_memory_expand` for the original text

Design details: [docs/DESIGN.md](docs/DESIGN.md) · experiment scripts: `phase0/`–`phase3/`

## Why it works this way: 5 approaches tried, 1 kept

First, the obvious question — why not just paste the old conversation back? Because it's actively worse: 3 unrelated old turns in front of the prompt (+569 tokens) made **57% of answers worse**; and pasting all of it means a real session averages **50k tokens of context per call**, half of it topics that were done long ago.

Same batch of 48 questions (the author's own eval set, built from real sessions, with known answers):

| Approach | Hit@1 | Hit@5 | Verdict |
|---|---|---|---|
| Embed **the summary only** | 0.71 | 0.92 | Third-person wording doesn't match how you ask |
| Embed **your original words only** | 0.56 | 0.79 | Collapses to 0.43 when you only remember the conclusion |
| **Original words + summary, concatenated** | **0.79** | **0.94** | ✅ shipped |
| Add an **LLM rerank** on top | 0.83 | 0.89 (@3, not top 5) | ✗ no gain, extra latency |
| **Auto-prune old topics** from context | classifier accuracy 0.67 | — | ✗ below the 0.8 bar and wrong cuts are costly → manual `/new` + status line instead |

On the numbers: the 0.79 above is Hit@1 over all 48 questions; the 0.83 → 0.89 just below is the T1 batch alone (18 questions). Different question sets — don't compare them head-to-head.

Two more beliefs the experiments overturned: the summarizer matters (qwen3-4b → gemma-4-12b-coder lifted concat Hit@1 from 0.83 to 0.89), and auto-pruning doesn't pay off (pruning saved at most 4–15% of tokens — the real weight is the current task's tool output).

Full write-up, numbers and counter-examples: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) · model bake-off: [docs/MODELS.md](docs/MODELS.md)

## It's not infinite memory: limits / not done

- Storylines are built offline; new cards don't auto-join a storyline (re-run `phase2/build_storylines.py` in batches)
- No automatic context pruning (rejected by experiment) — `/new` is yours to press
- Thresholds are calibrated on Chinese conversations; recalibrate if you change language or embedding model
- pi only (no other agents supported)

## Uninstall / wipe

```bash
rm ~/.pi/agent/extensions/turn-memory.ts && rm -rf ~/.pi/turn-memory   # symlink + store
```

Then type `/reload` in pi (or restart) to take effect.

<details>
<summary>Knobs (env vars, only if you need them)</summary>

| Variable | Default | Meaning |
|---|---|---|
| `PTM_SUMMARY_BACKEND` | `auto` | `auto` (use deepseek key if present) / `deepseek` / `lmstudio` / `off` |
| `PTM_SUMMARY_MODEL` | `gemma-4-12b-coder-fable5-composer2.5` (a local model id inside LM Studio) | local summary model |
| `PTM_STORE` | `~/.pi/turn-memory` | storage directory |
| `PTM_DRIFT_MIN_SIM` | `0.45` | topic-drift nudge threshold |
| `PTM_STATUS_OFF` | - | `1` disables the footer status line |

</details>

## License

MIT
