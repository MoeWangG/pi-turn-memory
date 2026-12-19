/**
 * pi turn-memory：情景记忆（turn 级）——「我们以前聊过什么」那一层。
 *
 * 与 pi-memory 互补：
 *   pi-memory   = 语义记忆（fact / preference / decision，抽成一条条事实）
 *   turn-memory = 情景记忆（一轮问答一张卡：你的原话 + 摘要 + 向量）
 *
 * 能力：
 *   - agent_end        每轮结束把「用户提问 + 助手叙述文本」存成一张卡，算向量入库
 *   - before_agent_start  拿本轮 prompt 做向量召回，top3 摘要注入 system prompt
 *   - 工具 turn_memory_search / turn_memory_expand 供 agent 主动翻卡片
 *   - 命令 /turnmemory  看库状态
 *
 * 设计（Phase 0 实测结论）：
 *   - 索引文本 = 用户原话 + 摘要（concat）→ 纯摘要召回调不动（第三人称措辞错位）
 *   - 摘要异步生成，不阻塞；摘要没到先用原话向量顶上（后续用 concat 向量覆盖）
 *   - 不上 LLM rerank（实测无收益，白付延迟）
 *
 * 存储：~/.pi/turn-memory/  (PTM_STORE 可覆盖)
 *   turns.jsonl    一行一张卡（同一 id 多行时后者为准）
 *   vectors.jsonl  {"id","v":"<base64 float32>","kind":"user|concat"}
 *
 * 环境变量：
 *   PTM_STORE            存储目录（默认 ~/.pi/turn-memory）
 *   PTM_LM_BASE          本地 LM Studio（默认 http://127.0.0.1:1234/v1）
 *   PTM_EMBED_MODEL      向量模型（默认 text-embedding-bge-m3）
 *   PTM_SUMMARY_BACKEND  auto | deepseek | lmstudio | off（默认 auto：有 deepseek key 就用它）
 *   PTM_SUMMARY_MODEL    本地摘要模型（默认 gemma-4-12b-coder-fable5-composer2.5）
 *   PTM_DEEPSEEK_MODEL   云端摘要模型（默认 deepseek-flash）
 *
 * 安装：ln -s <repo>/extension/turn-memory.ts ~/.pi/agent/extensions/turn-memory.ts 然后 /reload
 */
import type { ExtensionAPI, AgentToolResult } from "@earendil-works/pi-coding-agent";
import { appendFile, mkdir, readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, join } from "node:path";
import { createHash } from "node:crypto";
import { execFile } from "node:child_process";
import { existsSync, statSync } from "node:fs";
import { promisify } from "node:util";

const pexecFile = promisify(execFile);
let lastEmbedLoadTry = 0;

/** 向量模型被挤掉时（lms load 新模型会卸载旧的），自动用 lms CLI 拉一次 */
async function tryLoadEmbedModel(): Promise<void> {
  if (Date.now() - lastEmbedLoadTry < 60_000) return; // 一分钟内只试一次
  lastEmbedLoadTry = Date.now();
  const candidates = ["lms", join(homedir(), ".lmstudio", "bin", "lms")].filter((p) =>
    p === "lms" || existsSync(p),
  );
  for (const bin of candidates) {
    try {
      await pexecFile(bin, ["load", EMBED_MODEL, "-y"], { timeout: 120_000 });
      return;
    } catch {}
  }
}

const STORE = process.env.PTM_STORE ?? join(homedir(), ".pi", "turn-memory");
const TURNS_FILE = join(STORE, "turns.jsonl");
const VECS_FILE = join(STORE, "vectors.jsonl");
const STORY_FILE = join(STORE, "storylines.jsonl");
const STORY_VECS_FILE = join(STORE, "storyline_vectors.jsonl");

const LM_BASE = process.env.PTM_LM_BASE ?? "http://127.0.0.1:1234/v1";
const EMBED_MODEL = process.env.PTM_EMBED_MODEL ?? "text-embedding-bge-m3";
const SUMMARY_BACKEND = process.env.PTM_SUMMARY_BACKEND ?? "auto";
const LM_SUMMARY_MODEL = process.env.PTM_SUMMARY_MODEL ?? "gemma-4-12b-coder-fable5-composer2.5";
const DS_MODEL = process.env.PTM_DEEPSEEK_MODEL ?? "deepseek-flash";
const AUTH_FILE = join(homedir(), ".pi", "agent", "auth.json");

const TOP_K = 3;            // 注入几条卡片
const MIN_SCORE = 0.60;     // 低于这个余弦相似度认为是噪声（Phase 0 命中位中位数 0.71，噪声中位 0.63）
const STORY_TOP_K = 2;      // 注入几条故事线
const STORY_MIN_SCORE = 0.55;

// A. 全局时间系数：score = 余弦 + ε·exp(-age/τ)。ε 取小值只做轻微加权，避免「翻旧账」被最近卡片挤掉
//    （18 条 eval 实测：ε=0.03 不改变 @1/@3/@5；ε≥0.10 开始掉 @1）
const RECENCY_ALPHA = Number(process.env.PTM_RECENCY_ALPHA ?? 0.03);
const RECENCY_TAU_DAYS = Number(process.env.PTM_RECENCY_TAU ?? 1);
// B. 时间意图通道：查询带「刚刚/继续/上次/昨天…」时额外走时间优先召回（见 timeLaneHits）
const TIME_TOP_K = 2;
const TIME_DAY_MIN_COS = 0.35; // 时间窗内放宽余弦门槛（「昨天聊了什么」本身余弦就低）

// Phase 3：session 内话题漂移检测（只提示，不自动改 context）
const DRIFT_OFF = process.env.PTM_DRIFT_OFF === "1";
const DRIFT_MIN_SIM = Number(process.env.PTM_DRIFT_MIN_SIM ?? 0.45); // 与前 3 轮 prompt 最高相似度低于它就提示
const DRIFT_MIN_CHARS = 10;   // 太短的消息(「?」「ok」)不算换话题
const DRIFT_WINDOW = 3;

// 会话健康度状态条（footer）：轮数 + context 占用 + 距 compact 还有多少
const STATUS_OFF = process.env.PTM_STATUS_OFF === "1";
const STATUS_WARN_PCT = Number(process.env.PTM_STATUS_WARN_PCT ?? 60);
const COMPACT_RESERVE = Number(process.env.PTM_COMPACT_RESERVE ?? 16384);
const RECALL_TIMEOUT_MS = 2000;  // before_agent_start 在关键路径上，超时就本轮不注入
const INJECT_MAX_CHARS = 1100;   // 注入文本预算
const SUMMARY_TIMEOUT_MS = 120_000;

type TurnRec = {
  id: string;
  session_id: string;
  ts: string;
  project: string;
  cwd?: string;
  user: string;
  assistant: string;
  tool_calls?: string[];
  summary?: string;
  subject?: string;
  question?: string;
  purpose?: string;
  claims?: string[];
  summary_model?: string;
  user_raw?: string; // 用户原话（user 可能被括号补全过指代）
};

type Hit = { rec: TurnRec; score: number; lane?: "recent" | "day" }; // lane=时间通道来的

type StoryRec = {
  id: string;
  project: string;
  title: string;
  abstract: string;
  card_ids: string[];
  ts_start: string;
  ts_end: string;
  n: number;
};

let turns: Map<string, TurnRec> | null = null;
let vecs: Map<string, Float32Array> | null = null;
let stories: Map<string, StoryRec> | null = null;
let storyVecs: Map<string, Float32Array> | null = null;
let seenKeys: Set<string> | null = null;
let loading: Promise<void> | null = null;
let deepseekKey: string | null | undefined; // undefined = 还没读

// ---------- 基础工具 ----------

function textResult(text: string): AgentToolResult<any> {
  return { content: [{ type: "text" as const, text }], details: {} };
}

function getText(content: unknown): string {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .filter((c) => c && typeof c === "object" && (c as any).type === "text")
      .map((c) => (c as any).text ?? "")
      .join("")
      .trim();
  }
  return "";
}

function sha1(s: string): string {
  return createHash("sha1").update(s).digest("hex");
}

function dupKey(sessionId: string, user: string, assistant: string): string {
  return sessionId + "|" + sha1(user.slice(0, 400) + "|" + assistant.slice(0, 400));
}

function b64encode(f: Float32Array): string {
  return Buffer.from(f.buffer, f.byteOffset, f.byteLength).toString("base64");
}

function b64decode(s: string): Float32Array {
  const buf = Buffer.from(s, "base64");
  // 复制一份保证对齐
  const ab = new ArrayBuffer(buf.byteLength);
  new Uint8Array(ab).set(buf);
  return new Float32Array(ab);
}

function normalize(v: Float32Array): Float32Array {
  let n = 0;
  for (let i = 0; i < v.length; i++) n += v[i] * v[i];
  n = Math.sqrt(n) || 1;
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / n;
  return out;
}

function dot(a: Float32Array, b: Float32Array): number {
  let s = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

async function withTimeout<T>(p: Promise<T>, ms: number, fallback: T): Promise<T> {
  let timer: any;
  const timeout = new Promise<T>((res) => {
    timer = setTimeout(() => res(fallback), ms);
  });
  try {
    return await Promise.race([p, timeout]);
  } finally {
    clearTimeout(timer);
  }
}

// ---------- 存储 ----------

let loadedSig = "";

/** 四个存储文件的 size+mtime 指纹：别的 pi 进程写过文件就变 → 触发重读（跨进程热共享） */
function filesSig(): string {
  return [TURNS_FILE, VECS_FILE, STORY_FILE, STORY_VECS_FILE]
    .map((f) => {
      try {
        const st = statSync(f);
        return `${st.size}:${st.mtimeMs}`;
      } catch {
        return "-";
      }
    })
    .join("|");
}

async function ensureLoaded(): Promise<void> {
  const sig = filesSig();
  if (sig !== loadedSig) {
    // 文件变了（可能是别的 pi 进程刚写的）：丢掉内存快照，重读
    turns = null;
    vecs = null;
    seenKeys = null;
    stories = null;
    storyVecs = null;
  }
  if (turns && vecs && seenKeys) return;
  if (loading) return loading;
  loading = (async () => {
    const t = new Map<string, TurnRec>();
    const v = new Map<string, Float32Array>();
    const k = new Set<string>();
    try {
      await mkdir(STORE, { recursive: true });
      const raw = await readFile(TURNS_FILE, "utf8");
      for (const line of raw.split("\n")) {
        if (!line.trim()) continue;
        try {
          const rec = JSON.parse(line) as TurnRec;
          if (!rec?.id) continue;
          t.set(rec.id, rec);
          if (rec.session_id && !rec.id.includes("#")) continue;
          k.add(dupKey(rec.session_id ?? "", rec.user ?? "", rec.assistant ?? ""));
        } catch {}
      }
    } catch {}
    try {
      const raw = await readFile(VECS_FILE, "utf8");
      for (const line of raw.split("\n")) {
        if (!line.trim()) continue;
        try {
          const d = JSON.parse(line);
          if (!d?.id || !d?.v) continue;
          v.set(d.id, normalize(b64decode(d.v))); // 后写覆盖前写
        } catch {}
      }
    } catch {}
    const st = new Map<string, StoryRec>();
    const sv = new Map<string, Float32Array>();
    try {
      const raw = await readFile(STORY_FILE, "utf8");
      for (const line of raw.split("\n")) {
        if (!line.trim()) continue;
        try {
          const rec = JSON.parse(line) as StoryRec;
          if (rec?.id) st.set(rec.id, rec);
        } catch {}
      }
    } catch {}
    try {
      const raw = await readFile(STORY_VECS_FILE, "utf8");
      for (const line of raw.split("\n")) {
        if (!line.trim()) continue;
        try {
          const d = JSON.parse(line);
          if (d?.id && d?.v) sv.set(d.id, normalize(b64decode(d.v)));
        } catch {}
      }
    } catch {}
    turns = t;
    vecs = v;
    seenKeys = k;
    stories = st;
    storyVecs = sv;
    const after = filesSig();
    loadedSig = after === sig ? sig : "";
  })();
  try {
    await loading;
  } finally {
    loading = null;
  }
}

async function appendTurn(rec: TurnRec): Promise<void> {
  await appendFile(TURNS_FILE, JSON.stringify(rec) + "\n");
  turns!.set(rec.id, rec);
  seenKeys!.add(dupKey(rec.session_id, rec.user, rec.assistant));
}

async function appendVector(id: string, vec: Float32Array, kind: "user" | "concat"): Promise<void> {
  const nv = normalize(vec);
  await appendFile(VECS_FILE, JSON.stringify({ id, v: b64encode(nv), kind, ts: Date.now() }) + "\n");
  vecs!.set(id, nv);
}

// ---------- embedding / 召回 ----------

async function embedOnce(texts: string[]): Promise<Response> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 8000);
  try {
    return await fetch(`${LM_BASE}/embeddings`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: EMBED_MODEL, input: texts }),
      signal: ctrl.signal,
    });
  } finally {
    clearTimeout(timer);
  }
}

async function embed(texts: string[]): Promise<Float32Array[]> {
  let r = await embedOnce(texts);
  if (!r.ok) {
    // 常见原因：向量模型被 lms load 挤掉了 → 自动拉起来再试一次
    await tryLoadEmbedModel();
    r = await embedOnce(texts);
  }
  if (!r.ok) throw new Error(`embeddings HTTP ${r.status}`);
  const d: any = await r.json();
  const data = (d.data ?? []).slice().sort((a: any, b: any) => a.index - b.index);
  return data.map((x: any) => Float32Array.from(x.embedding as number[]));
}

function concatText(rec: TurnRec): string {
  // 与 Phase 0 评测时的 concat 文本保持一致：user[:900] + "\n" + "summary question claims"
  const tail = [rec.summary ?? "", rec.question ?? "", (rec.claims ?? []).join(" ")].filter(Boolean).join(" ");
  return (rec.user.slice(0, 900) + "\n" + tail).trim();
}

async function recall(query: string, k = TOP_K): Promise<Array<{ rec: TurnRec; score: number }>> {
  await ensureLoaded();
  const [qv] = await embed([query.slice(0, 1500)]);
  return qv ? recallByVec(normalize(qv), k) : [];
}

// ---------- 时间：相对时间 + 时间意图 ----------

/** 当前时间；PTM_NOW 可覆盖（eval 回放冻结快照时用） */
function nowMs(): number {
  const v = process.env.PTM_NOW;
  const t = v ? Date.parse(v) : NaN;
  return Number.isFinite(t) ? t : Date.now();
}

function recencyBonus(ts: string): number {
  const t = Date.parse(ts);
  if (!Number.isFinite(t)) return 0;
  const ageDays = Math.max(0, (nowMs() - t) / 86_400_000);
  return Math.exp(-ageDays / RECENCY_TAU_DAYS);
}

/** C. 相对时间：刚刚 / 3 分钟前 / 2 小时前 / 昨天 / 5 天前 / 2026-12-01 */
function fmtRelTime(ts: string): string {
  const t = Date.parse(ts);
  const diff = nowMs() - t;
  if (!Number.isFinite(t) || diff < 0) return ts ? ts.slice(0, 10) : "";
  if (diff < 60_000) return "刚刚";
  if (diff < 3_600_000) return `${Math.floor(diff / 60_000)} 分钟前`;
  if (diff < 86_400_000) return `${Math.floor(diff / 3_600_000)} 小时前`;
  if (diff < 172_800_000) return "昨天";
  if (diff < 30 * 86_400_000) return `${Math.floor(diff / 86_400_000)} 天前`;
  return ts.slice(0, 10);
}

type TimeIntent = { kind: "resume" | "past" | "day"; label?: string; from?: number; to?: number };

const RESUME_RE = /刚刚|刚才|刚聊|刚说|刚问|接着聊|接着|继续聊|继续说|继续|聊到哪|说到哪|前面聊/;
const PAST_RE = /上次|上回|上一次|之前那次|最近一次/;

function dayStart(d: Date): number {
  const x = new Date(d);
  x.setHours(0, 0, 0, 0);
  return x.getTime();
}

/** B. 从查询里识别时间意图；不是时间型查询返回 null（保持纯余弦） */
function detectTimeIntent(q: string): TimeIntent | null {
  const s = q.trim();
  if (!s) return null;
  if (RESUME_RE.test(s)) return { kind: "resume", label: "刚刚/继续" };
  if (PAST_RE.test(s)) return { kind: "past", label: "上次" };
  const now = new Date(nowMs());
  const t0 = dayStart(now);
  const md = s.match(/(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]/);
  if (md) {
    const from = new Date(now.getFullYear(), Number(md[1]) - 1, Number(md[2])).getTime();
    return { kind: "day", label: `${md[1]}月${md[2]}日`, from, to: from + 86_400_000 };
  }
  if (/大前天/.test(s)) return { kind: "day", label: "大前天", from: t0 - 3 * 86_400_000, to: t0 - 2 * 86_400_000 };
  if (/前天/.test(s)) return { kind: "day", label: "前天", from: t0 - 2 * 86_400_000, to: t0 - 86_400_000 };
  if (/昨天|昨日/.test(s)) return { kind: "day", label: "昨天", from: t0 - 86_400_000, to: t0 };
  if (/今天|今日/.test(s)) return { kind: "day", label: "今天", from: t0, to: t0 + 86_400_000 };
  if (/上周|上星期/.test(s)) return { kind: "day", label: "上周", from: t0 - 7 * 86_400_000, to: t0 };
  if (/这周|本周/.test(s)) return { kind: "day", label: "本周", from: t0 - 6 * 86_400_000, to: t0 + 86_400_000 };
  if (/最近|前几天/.test(s)) return { kind: "day", label: "最近7天", from: t0 - 7 * 86_400_000, to: nowMs() + 86_400_000 };
  return null;
}

function recallByVec(nq: Float32Array, k = TOP_K, excludeSession?: string): Hit[] {
  if (!vecs || vecs.size === 0) return [];
  const out: Array<Hit & { adj: number }> = [];
  for (const [id, v] of vecs) {
    const rec = turns!.get(id);
    if (!rec) continue;
    if (excludeSession && rec.session_id === excludeSession) continue; // 本会话的卡已在上下文里
    const cos = dot(nq, v);
    out.push({ rec, score: cos, adj: cos + RECENCY_ALPHA * recencyBonus(rec.ts) });
  }
  out.sort((a, b) => b.adj - a.adj);
  return out
    .filter((x) => x.score >= MIN_SCORE)
    .slice(0, k)
    .map(({ rec, score }) => ({ rec, score }));
}

function recentCards(excludeSession: string | undefined, k: number): TurnRec[] {
  // 每个会话只取最新一张（「刚刚聊到哪里」想要的是上一段对话的结尾，不是同一段的两张）
  const seen = new Set<string>();
  const out: TurnRec[] = [];
  const sorted = [...(turns?.values() ?? [])]
    .filter((r) => r.session_id !== excludeSession)
    .sort((a, b) => (a.ts < b.ts ? 1 : -1));
  for (const r of sorted) {
    if (seen.has(r.session_id)) continue;
    seen.add(r.session_id);
    out.push(r);
    if (out.length >= k) break;
  }
  return out;
}

/** B. 时间通道：返回按时间优先召回的卡片 */
function timeLaneHits(nq: Float32Array, intent: TimeIntent, excludeSession: string | undefined, k = TIME_TOP_K): Hit[] {
  if (!turns) return [];
  const cosOf = (id: string) => {
    const v = vecs?.get(id);
    return v ? dot(nq, v) : 0;
  };
  if (intent.kind === "resume") {
    // 「刚刚/继续/聊到哪」：时间优先，直接取最近几张卡（余弦只用于展示，不参与筛选）
    return recentCards(excludeSession, k).map((rec) => ({ rec, score: cosOf(rec.id), lane: "recent" as const }));
  }
  if (intent.kind === "past") {
    // 「上次/上回」= 上一个会话：第 1 条固定给上一会话的最后一张卡（没主题词也对），
    // 剩余名额在最近 2 个会话里按余弦挑（「上次那个方案」能定位到具体那张）
    const recent = recentCards(excludeSession, 2);
    if (!recent.length) return [];
    const head = recent[0];
    const sessions = new Set(recent.map((r) => r.session_id));
    const rest = [...(turns.values() ?? [])]
      .filter((r) => sessions.has(r.session_id) && r.id !== head.id)
      .map((rec) => ({ rec, cos: cosOf(rec.id) }))
      .filter((x) => x.cos >= TIME_DAY_MIN_COS)
      .sort((a, b) => b.cos - a.cos)
      .slice(0, Math.max(0, k - 1))
      .map((x) => ({ rec: x.rec, score: x.cos, lane: "recent" as const }));
    return [{ rec: head, score: cosOf(head.id), lane: "recent" as const }, ...rest];
  }
  // 绝对时间窗（今天/昨天/上周/N月N日）：窗内按余弦排，窗内没主题词就按时间
  const from = intent.from ?? 0;
  const to = intent.to ?? nowMs() + 86_400_000;
  const inWin: Array<Hit & { adj: number }> = [];
  for (const [id, v] of vecs ?? []) {
    const rec = turns.get(id);
    if (!rec || rec.session_id === excludeSession) continue;
    const t = Date.parse(rec.ts);
    if (!(t >= from && t < to)) continue;
    const cos = dot(nq, v);
    if (cos < TIME_DAY_MIN_COS) continue;
    inWin.push({ rec, score: cos, lane: "day", adj: cos });
  }
  if (!inWin.length) {
    for (const rec of turns.values()) {
      if (rec.session_id === excludeSession) continue;
      const t = Date.parse(rec.ts);
      if (t >= from && t < to) inWin.push({ rec, score: cosOf(rec.id), lane: "day", adj: 0 });
    }
  }
  inWin.sort((a, b) => b.adj - a.adj || (a.rec.ts < b.rec.ts ? 1 : -1));
  return inWin.slice(0, k).map(({ rec, score, lane }) => ({ rec, score, lane }));
}

async function recallStories(query: string, k = STORY_TOP_K): Promise<Array<{ st: StoryRec; score: number }>> {
  await ensureLoaded();
  const [qv] = await embed([query.slice(0, 1500)]);
  return qv ? recallStoriesByVec(normalize(qv), k) : [];
}

function recallStoriesByVec(nq: Float32Array, k = STORY_TOP_K): Array<{ st: StoryRec; score: number }> {
  if (!storyVecs || storyVecs.size === 0) return [];
  const out: Array<{ st: StoryRec; score: number }> = [];
  for (const [id, v] of storyVecs) {
    const st = stories!.get(id);
    if (!st) continue;
    out.push({ st, score: dot(nq, v) });
  }
  out.sort((a, b) => b.score - a.score);
  return out.filter((x) => x.score >= STORY_MIN_SCORE).slice(0, k);
}

function fmtStory(st: StoryRec, score: number, idx?: number): string {
  const head = `${idx ? idx + ". " : ""}[故事线 · ${fmtDate(st.ts_start)}→${fmtRelTime(st.ts_end)} · ${st.n} 段 · ${st.project}] (${score.toFixed(2)}) id=${st.id} ${st.title}`;
  return `${head}\n   ${st.abstract.slice(0, 260)}`;
}

function fmtDate(ts: string): string {
  if (!ts) return "";
  return ts.slice(0, 10);
}

function fmtHit(rec: TurnRec, score: number, idx?: number, lane?: "recent" | "day"): string {
  const tag = lane === "recent" ? " · 时间优先" : lane === "day" ? " · 时间窗" : "";
  const head = `[${fmtRelTime(rec.ts)} · ${rec.project || "?"}] (${score.toFixed(2)}${tag}) id=${rec.id}`;
  const body = (rec.summary || rec.user.replace(/\s+/g, " ")).slice(0, 240);
  return `${idx ? idx + ". " : ""}${head}\n   ${body}`;
}

// ---------- Phase 3：session 内话题漂移 ----------

const sessBuf = new Map<string, Float32Array[]>(); // sessionId → 最近几轮 prompt 向量

function detectDrift(nq: Float32Array, prompt: string, ctx: any): void {
  try {
    const sid = ctx?.sessionManager?.getSessionId?.() ?? "unknown";
    const buf = sessBuf.get(sid) ?? [];
    const len = prompt.trim().length;
    if (buf.length >= DRIFT_WINDOW && len >= DRIFT_MIN_CHARS) {
      const mx = Math.max(...buf.slice(-DRIFT_WINDOW).map((v) => dot(nq, v)));
      if (mx < DRIFT_MIN_SIM && ctx?.hasUI !== false) {
        ctx?.ui?.notify?.(
          `↗ 话题好像换了：与本会话最近 ${DRIFT_WINDOW} 轮最高相似度 ${mx.toFixed(2)}。` +
            `如果这是新话题，建议 /new 开新会话，避免旧话题拖慢/污染上下文（可用 /turnmemory 看记忆库状态）。`,
          "warn",
        );
      }
    }
    buf.push(nq);
    if (buf.length > 12) buf.shift();
    sessBuf.set(sid, buf);
  } catch (e: any) {
    console.error("[turn-memory] drift:", e?.message ?? e);
  }
}

// ---------- 会话健康度（每轮更新 footer 状态） ----------

function sessionTurnCount(ctx: any): number {
  try {
    const entries = ctx?.sessionManager?.getBranch?.() ?? ctx?.sessionManager?.getEntries?.() ?? [];
    let n = 0;
    for (const e of entries) {
      if (e?.type === "message" && e.message?.role === "user") n++;
    }
    return n;
  } catch {
    return 0;
  }
}

function updateStatus(ctx: any): void {
  if (STATUS_OFF) return;
  try {
    const turns = sessionTurnCount(ctx);
    const u = ctx?.getContextUsage?.();
    const parts: string[] = [];
    parts.push(`会话 ${turns} 轮`);
    if (u && typeof u.tokens === "number") {
      const k = (x: number) => (x >= 1000 ? `${Math.round(x / 1000)}k` : String(x));
      const pct = typeof u.percent === "number" ? Math.round(u.percent) : null;
      parts.push(`ctx ${k(u.tokens)}/${k(u.contextWindow)}${pct !== null ? ` ${pct}%` : ""}`);
      const toCompact = u.contextWindow - COMPACT_RESERVE - u.tokens;
      parts.push(toCompact > 0 ? `距compact ${k(toCompact)}` : "即将compact");
      if (pct !== null && pct >= STATUS_WARN_PCT) parts.push("⚠ 考虑 /new");
    }
    ctx?.ui?.setStatus?.("turn-memory", parts.join(" · "));
  } catch (e: any) {
    console.error("[turn-memory] status:", e?.message ?? e);
  }
}

function formatInjectBlock(
  hits: Hit[],
  slHits: Array<{ st: StoryRec; score: number }> = [],
): string {
  const lanes = hits.filter((h) => h.lane);
  const lines: string[] = [
    "## 以往对话召回（pi-turn-memory）",
    "下面是检索到的、可能相关的历史记录。故事线是同一件事的多次对话汇总（先看这个）；卡片是单轮问答。方括号里是「多久以前 · 项目」。相关就拿来用；要原话/细节用 turn_memory_expand(id)；不相关直接忽略，别硬凑。" +
      (lanes.length
        ? `\n（本轮提问带时间指向，前 ${lanes.length} 条按时间优先召回：排最前的就是最近刚聊过的，可直接接上。）`
        : ""),
  ];
  let used = lines.join("\n").length;
  const covered = new Set<string>();
  slHits.forEach((h, i) => {
    const line = fmtStory(h.st, h.score, i + 1);
    for (const c of h.st.card_ids) covered.add(c);
    if (used + line.length > INJECT_MAX_CHARS) return;
    lines.push(line);
    used += line.length;
  });
  let ci = 1;
  hits.forEach((h) => {
    if (covered.has(h.rec.id)) return; // 已被故事线覆盖，不重复贴
    const line = fmtHit(h.rec, h.score, ci++, h.lane);
    if (used + line.length > INJECT_MAX_CHARS) return;
    lines.push(line);
    used += line.length;
  });
  return lines.join("\n");
}

// ---------- 摘要 ----------

const SUMMARY_SYSTEM = `你是对话切片标注器。给你「上一轮上下文」和「本轮对话」，给本轮打一个自包含的索引标签。
要求：
1. summary 必须自包含：不看原文也能懂，写清用户要做什么、得出什么结论/决定，60~120 字，陈述句。
   禁止「用户提问了X，助手回答了Y」这种空壳；要写内容和结论。
   **若本轮用户提问是指代/省略（「同上」「继续」「按这个来」「那个」「嗯」等），必须结合上一轮上下文把指代对象写全**，
   禁止在 summary / question 里出现未解释的「同上」「继续」「按上面说的」。
2. question 写用户真正想解决的问题；purpose 写他为什么要做（动机/目标）。
3. claims 是本轮的结论、论点或关键事实，0~3 条，每条≤40 字。
4. subject 是主体/项目/对象（≤20 字）。
5. expandable：本轮是否含具体细节（数字、方案、配置、路径、代码）值得日后展开原文。
6. topic_shift：本轮是否明显切换到新话题（与上一轮相比）。
只输出 JSON，不要任何解释。字段：
{"summary":"...","subject":"...","question":"...","purpose":"...","claims":["..."],"expandable":true,"topic_shift":false}`;

function summaryMessages(rec: TurnRec, prev?: TurnRec): Array<{ role: string; content: string }> {
  const ctx: string[] = [];
  if (prev?.user) ctx.push("上一轮用户提问：" + prev.user.slice(0, 300));
  if (prev?.summary) ctx.push("上一轮摘要：" + prev.summary);
  const cur = [
    "本轮用户提问：" + rec.user.slice(0, 800),
    "本轮助手回复：" + (rec.assistant.slice(0, 1800) || "（无叙述文本，仅工具调用：" + (rec.tool_calls ?? []).join(",") + "）"),
  ];
  return [
    { role: "system", content: SUMMARY_SYSTEM },
    { role: "user", content: [...ctx, "—— 本轮 ——", ...cur].join("\n\n") },
  ];
}

async function getDeepseekKey(): Promise<string | null> {
  if (deepseekKey !== undefined) return deepseekKey;
  try {
    const raw = await readFile(AUTH_FILE, "utf8");
    const d = JSON.parse(raw);
    deepseekKey = d?.deepseek?.key ?? null;
  } catch {
    deepseekKey = null;
  }
  return deepseekKey;
}

function parseLooseJson(txt: string): any | null {
  const t = txt.replace(/^```[a-zA-Z]*\n?/, "").replace(/\n?```$/, "").trim();
  const i = t.indexOf("{");
  const j = t.lastIndexOf("}");
  if (i < 0 || j < 0) return null;
  const blob = t.slice(i, j + 1);
  for (const s of [blob, blob.replace(/,\s*([}\]])/g, "$1")]) {
    try {
      return JSON.parse(s);
    } catch {}
  }
  // 退化：单个字段正则抠
  const out: any = {};
  for (const k of ["summary", "subject", "question", "purpose"]) {
    const m = blob.match(new RegExp(`"${k}"\\s*:\\s*"(.*?)"\\s*(?:,\\s*"[a-z_]+"\\s*:|})`, "s"));
    if (m) out[k] = m[1];
  }
  if (!out.summary) return null;
  return out;
}

async function summarize(rec: TurnRec, prev?: TurnRec): Promise<Partial<TurnRec> | null> {
  const backend = SUMMARY_BACKEND;
  let url = `${LM_BASE}/chat/completions`;
  let model = LM_SUMMARY_MODEL;
  let headers: Record<string, string> = { "Content-Type": "application/json" };

  if (backend === "off") return null;
  if (backend === "deepseek" || backend === "auto") {
    const key = await getDeepseekKey();
    if (key) {
      url = "https://api.deepseek.com/chat/completions";
      model = DS_MODEL;
      headers.Authorization = `Bearer ${key}`;
    } else if (backend === "deepseek") return null;
  }

  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), SUMMARY_TIMEOUT_MS);
  try {
    const r = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify({
        model,
        messages: summaryMessages(rec, prev),
        temperature: 0.2,
        max_tokens: 1500,
      }),
      signal: ctrl.signal,
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const d: any = await r.json();
    const txt: string = d?.choices?.[0]?.message?.content ?? "";
    const j = parseLooseJson(txt);
    if (!j?.summary) return null;
    return {
      summary: String(j.summary).trim(),
      subject: String(j.subject ?? "").trim(),
      question: String(j.question ?? "").trim(),
      purpose: String(j.purpose ?? "").trim(),
      claims: Array.isArray(j.claims) ? j.claims.slice(0, 3).map(String) : [],
      summary_model: model,
    };
  } catch (e: any) {
    console.error("[turn-memory] 摘要失败:", e?.message ?? e);
    return null;
  } finally {
    clearTimeout(timer);
  }
}

// ---------- 从 agent_end 的消息里切出本轮 turn ----------

function extractTurn(messages: readonly any[]): { user: string; assistant: string; toolCalls: string[] } | null {
  let li = -1;
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (m?.role === "user" && getText(m.content).trim()) {
      li = i;
      break;
    }
  }
  if (li < 0) return null;
  const user = getText(messages[li].content).trim();
  if (user.length < 2) return null;
  const parts: string[] = [];
  const toolCalls: string[] = [];
  for (let i = li + 1; i < messages.length; i++) {
    const m = messages[i];
    if (m?.role !== "assistant") continue;
    const t = getText(m.content);
    if (t) parts.push(t);
    if (Array.isArray(m.content)) {
      for (const c of m.content) {
        if (c && (c as any).type === "toolCall" && (c as any).name) toolCalls.push(String((c as any).name));
      }
    }
  }
  return { user, assistant: parts.join("\n").trim(), toolCalls };
}

// ---------- 卡片文本自包含（指代补全 / 内部 prompt 过滤） ----------

// pi 自己的工具 prompt（会话命名/摘要整理）不是用户对话，不入卡
const UTILITY_PROMPT_RE =
  /^(给下面这段对话起一个会话名|给这段对话起|把下面这段对话整理成|把这段对话整理成|把下面这段对话总结|总结下面这段对话|为下面这段对话)/;

const ANAPHORA_RE = /^(同上|如上|一样|同上所述|继续|接着|按这个|按上面|就这么办|照做|执行|好吧?|行|可以|嗯+|是的?|对|好|go|ok|okay)+[。.!！?？~…\s]*$/i;
const ANAPHORA_HEAD_RE = /^(同上|如上|那个|这个|它|上面那个|楼上|刚才那个|上一个)/;

function isAnaphoric(user: string): boolean {
  const s = user.trim();
  if (!s) return false;
  if (s.length <= 14 && ANAPHORA_RE.test(s)) return true;
  return s.length <= 30 && ANAPHORA_HEAD_RE.test(s);
}

/** 把「同上」「继续」这类指代补成自包含的索引文本：「同上（指：上一轮摘要）」 */
function expandUserText(user: string, prev?: TurnRec): string {
  if (!prev || !isAnaphoric(user)) return user;
  const ref = [prev.subject, prev.summary || prev.question || prev.user]
    .filter(Boolean)
    .join("：")
    .replace(/\s+/g, " ")
    .slice(0, 80);
  if (!ref) return user;
  return `${user.trim()}（指：${ref}）`;
}

function prevTurnOf(sessionId: string, beforeId: string): TurnRec | undefined {
  if (!turns) return undefined;
  const cands = [...turns.values()].filter((r) => r.session_id === sessionId && r.id !== beforeId);
  if (!cands.length) return undefined;
  cands.sort((a, b) => (a.ts < b.ts ? 1 : -1));
  return cands[0];
}

function nextTurnId(sessionId: string): string {
  let maxSeq = -1;
  for (const id of turns!.keys()) {
    if (!id.startsWith(sessionId + "#")) continue;
    const n = parseInt(id.slice(sessionId.length + 1), 10);
    if (!Number.isNaN(n) && n > maxSeq) maxSeq = n;
  }
  return `${sessionId}#${maxSeq + 1}`;
}

// ---------- 扩展入口 ----------

export default function turnMemoryExtension(pi: ExtensionAPI) {
  // 每轮提问：向量召回 → 注入 system prompt（带超时，绝不拖住会话）
  pi.on("before_agent_start", async (event, ctx) => {
    try {
      const prompt = (event.prompt ?? "").trim();
      updateStatus(ctx); // 只在轮次开始更新 footer，不在 agent_end 之后再触发重绘
      if (!prompt || prompt.startsWith("/")) return;
      await ensureLoaded();
      if (!vecs || vecs.size === 0) return;
      const res = await withTimeout(
        (async () => {
          await ensureLoaded();
          const [qv] = await embed([prompt.slice(0, 1500)]);
          if (!qv) return null;
          const nq = normalize(qv);
          const sid = ctx?.sessionManager?.getSessionId?.();
          const intent = detectTimeIntent(prompt);
          const lane = intent ? timeLaneHits(nq, intent, sid, TIME_TOP_K) : [];
          const cosine = recallByVec(nq, TOP_K, sid);
          const seen = new Set(lane.map((h) => h.rec.id));
          const hits: Hit[] = [...lane, ...cosine.filter((h) => !seen.has(h.rec.id))].slice(0, TOP_K);
          const slHits = recallStoriesByVec(nq, STORY_TOP_K);
          return { hits, slHits, nq };
        })(),
        RECALL_TIMEOUT_MS,
        null as null | { hits: Hit[]; slHits: Array<{ st: StoryRec; score: number }>; nq: Float32Array },
      );
      if (!res) return;
      // Phase 3：话题漂移检测（用同一个向量，零额外成本）
      if (!DRIFT_OFF) detectDrift(res.nq, prompt, ctx);
      if (!res.hits.length && !res.slHits.length) return;
      // 注入到本轮 user 消息之后（custom message），不改 system prompt，避免打断前缀缓存
      return { message: { customType: "pi-turn-memory-recall", content: formatInjectBlock(res.hits, res.slHits), display: false } };
    } catch (e: any) {
      console.error("[turn-memory] 召回异常:", e?.message ?? e);
    }
    return undefined;
  });

  // 每轮结束：存卡 + 入向量（摘要异步）
  pi.on("agent_end", async (event, ctx) => {
    try {
      await ensureLoaded();
      const t = extractTurn((event as any).messages ?? []);
      if (!t) return;
      if (UTILITY_PROMPT_RE.test(t.user)) return; // 内部工具 prompt 不入卡
      const sessionId = ctx.sessionManager?.getSessionId?.() ?? "unknown";
      const key = dupKey(sessionId, t.user, t.assistant);
      if (seenKeys!.has(key)) return; // 重试/重复触发

      const rec: TurnRec = {
        id: nextTurnId(sessionId),
        session_id: sessionId,
        ts: new Date().toISOString(),
        project: basename(ctx.cwd ?? ""),
        cwd: ctx.cwd,
        user: t.user.slice(0, 4000),
        assistant: t.assistant.slice(0, 12000),
        tool_calls: t.toolCalls,
      };
      const prev = prevTurnOf(sessionId, rec.id);
      // 指代补全：「同上」「继续」存成「同上（指：上一轮…）」，保证索引文本自包含
      const expanded = expandUserText(t.user, prev);
      if (expanded !== t.user) {
        rec.user_raw = t.user.slice(0, 4000);
        rec.user = expanded.slice(0, 4000);
      }
      await appendTurn(rec);

      // 先用原话向量顶上，保证立刻可召回
      try {
        const [v] = await embed([rec.user.slice(0, 900)]);
        if (v) await appendVector(rec.id, v, "user");
      } catch (e: any) {
        console.error("[turn-memory] 原话向量失败:", e?.message ?? e);
      }

      // 摘要 + concat 向量（后台，不阻塞本轮）
      void (async () => {
        const s = await summarize(rec, prev);
        if (!s) return;
        Object.assign(rec, s);
        try {
          await appendTurn(rec); // append-only，同 id 后写为准
          const [v] = await embed([concatText(rec)]);
          if (v) await appendVector(rec.id, v, "concat");
        } catch (e: any) {
          console.error("[turn-memory] concat 向量失败:", e?.message ?? e);
        }
      })();
    } catch (e: any) {
      console.error("[turn-memory] 存卡异常:", e?.message ?? e);
    }
  });

  // 主动检索
  pi.registerTool({
    name: "turn_memory_search",
    label: "检索历史对话卡片",
    description:
      "在「以前聊过什么」的情景记忆里检索历史对话卡片（一轮问答一张卡）。当用户说'之前/上次我们聊过…'而系统没自动带出来时调用。",
    promptSnippet: "用 turn_memory_search 翻以前聊过的对话卡片（含时间/项目/摘要）",
    promptGuidelines: [
      "当用户提到的往事没有出现在上下文里时，先用 turn_memory_search 检索，再用 turn_memory_expand 展开细节。",
    ],
    parameters: {
      type: "object",
      properties: {
        query: { type: "string", description: "想回忆的主题，用自然语言描述" },
        n: { type: "number", description: "返回条数，默认 5" },
      },
      required: ["query"],
    } as any,
    execute: async (_id, params, _signal, _onUpdate, execCtx) => {
      try {
        const q = String(params.query ?? "");
        const n = Number(params.n ?? 5) || 5;
        const sid = (execCtx as any)?.sessionManager?.getSessionId?.();
        const intent = detectTimeIntent(q);
        let hits: Hit[];
        if (intent) {
          const [qv] = await embed([q.slice(0, 1500)]);
          const nq = qv ? normalize(qv) : null;
          const lane = nq ? timeLaneHits(nq, intent, sid, Math.max(TIME_TOP_K, n)) : [];
          const cosine = nq ? recallByVec(nq, n, sid) : [];
          const seen = new Set(lane.map((h) => h.rec.id));
          hits = [...lane, ...cosine.filter((h) => !seen.has(h.rec.id))].slice(0, n);
        } else {
          hits = await recall(q, n);
        }
        const slHits = await recallStories(q, 2);
        if (!hits.length && !slHits.length) return textResult("没有找到相关的历史对话卡片。");
        const parts: string[] = [];
        if (slHits.length) parts.push("相关故事线：\n" + slHits.map((h, i) => fmtStory(h.st, h.score, i + 1)).join("\n"));
        if (hits.length) parts.push("相关历史对话卡片：\n" + hits.map((h, i) => fmtHit(h.rec, h.score, i + 1, h.lane)).join("\n"));
        return textResult(parts.join("\n\n"));
      } catch (e: any) {
        return textResult(`检索失败: ${e?.message ?? e}`);
      }
    },
  });

  // 展开某张卡片的原文
  pi.registerTool({
    name: "turn_memory_expand",
    label: "展开历史对话原文",
    description: "按 turn id 取出那张历史对话卡片的原文（用户提问 + 助手当时的回复摘录）。",
    parameters: {
      type: "object",
      properties: {
        id: { type: "string", description: "turn id（形如 019f7280-...#3）" },
        chars: { type: "number", description: "助手原文最多返回多少字符，默认 1500" },
      },
      required: ["id"],
    } as any,
    execute: async (_id, params) => {
      await ensureLoaded();
      const wid = String(params.id ?? "");
      const st = stories?.get(wid);
      if (st) {
        const lines = [`故事线 ${st.id} ${st.title}（${st.ts_start}→${st.ts_end}，${st.n} 段）`, st.abstract, "", "包含卡片："];
        for (const cid of st.card_ids) {
          const r = turns!.get(cid);
          lines.push(`- ${cid} ${fmtDate(r?.ts ?? "")} ${(r?.summary ?? r?.user ?? "").slice(0, 120)}`);
        }
        return textResult(lines.join("\n"));
      }
      const rec = turns!.get(wid);
      if (!rec) return textResult(`没找到卡片 ${params.id}`);
      const n = Number(params.chars ?? 1500) || 1500;
      const parts = [
        `id=${rec.id}  ${fmtRelTime(rec.ts)}  ${rec.project}`,
        rec.summary ? `摘要：${rec.summary}` : "",
        rec.user_raw && rec.user_raw !== rec.user
          ? `用户原话：${rec.user_raw.slice(0, 500)}\n（指代已补全：${rec.user.slice(0, 500)}）`
          : `用户：${rec.user.slice(0, 500)}`,
        `助手：${rec.assistant.slice(0, n)}`,
      ].filter(Boolean);
      return textResult(parts.join("\n\n"));
    },
  });

  // /turnmemory 状态
  pi.registerCommand("turnmemory", {
    description: "查看 turn-memory 情景记忆库状态",
    handler: async (_args, ctx) => {
      try {
        await ensureLoaded();
        const all = [...turns!.values()];
        const withSummary = all.filter((r) => r.summary).length;
        const u = (ctx as any)?.getContextUsage?.();
        const turnsN = sessionTurnCount(ctx);
        const ctxInfo = u && typeof u.tokens === "number"
          ? `会话 ${turnsN} 轮 · ctx ${Math.round(u.tokens / 1000)}k/${Math.round(u.contextWindow / 1000)}k (${Math.round(u.percent ?? 0)}%)`
          : `会话 ${turnsN} 轮`;
        ctx.ui.notify(
          `turn-memory: ${all.length} 张卡片（有摘要 ${withSummary}）· 向量 ${vecs!.size} 条 · ` +
          `故事线 ${stories?.size ?? 0} 条 · ${ctxInfo} · ${STORE}`,
          "info",
        );
      } catch (e: any) {
        ctx.ui.notify(`turn-memory 状态读取失败: ${e?.message ?? e}`, "error");
      }
    },
  });
}
