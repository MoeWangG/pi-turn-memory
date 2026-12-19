// 时间型召回 eval：对比「旧逻辑（纯余弦）」vs「新逻辑（扩展真实 before_agent_start）」
//
// 为什么用冻结快照：时间型查询的标准答案会随时间漂移（今天的「刚刚」≠ 明天的）。
// 所以固定在某个时刻的库上跑：
//   - 默认取 ~/.pi/turn-memory/*.bak（12-18 22:02 的快照，933 张卡）；
//     用 PTM_EVAL_SNAPSHOT=turns.jsonl,vectors.jsonl 可指定别的
//   - NOW = 快照里最新一张卡的时间（不是 Date.now()）
//   - 快照剔除内部 prompt 卡（会话命名/摘要整理），并清空故事线（避免「故事线已覆盖」导致注入块缺卡）
//
// 断言规则：
//   - 刚刚/继续/上次：top1 == 快照最新那张卡（相当于「上一段对话的结尾」）
//   - 今天/昨天/N月N日：top1 落在对应时间窗
//   - 主题型（phase0 的 18 条旧 eval）：新逻辑 top1 == 旧逻辑 top1（不能被时间通道误伤）
//
// 用法：node phase3/time_eval.mts        （只读真实库；需要 LM Studio + text-embedding-bge-m3）
import { readFileSync, writeFileSync, mkdirSync, rmSync, existsSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const REAL_STORE = process.env.PTM_STORE ?? join(homedir(), ".pi", "turn-memory");
const LM_BASE = process.env.PTM_LM_BASE ?? "http://127.0.0.1:1234/v1";
const EMBED_MODEL = process.env.PTM_EMBED_MODEL ?? "text-embedding-bge-m3";
const MIN_SCORE = 0.60;
const TOP_K = 3;

type TurnRec = { id: string; session_id: string; ts: string; project: string; user: string; summary?: string };
const UTILITY_PROMPT_RE =
  /^(给下面这段对话起一个会话名|给这段对话起|把下面这段对话整理成|把这段对话整理成|把下面这段对话总结|总结下面这段对话|为下面这段对话)/;

// ---------- 构造快照 store ----------
const snap = (process.env.PTM_EVAL_SNAPSHOT ?? "turns.jsonl.bak,vectors.jsonl.bak")
  .split(",")
  .map((f) => join(REAL_STORE, f.trim()));
const [turnsSrc, vecsSrc] = snap.every((f) => existsSync(f))
  ? snap
  : [join(REAL_STORE, "turns.jsonl"), join(REAL_STORE, "vectors.jsonl")];
const SNAP_STORE = join(tmpdir(), `ptm-time-eval-${process.pid}`);

const turns = new Map<string, TurnRec>();
for (const line of readFileSync(turnsSrc, "utf8").split("\n")) {
  if (!line.trim()) continue;
  try {
    const r = JSON.parse(line) as TurnRec;
    if (r?.id) turns.set(r.id, r);
  } catch {}
}
const junkIds = new Set([...turns.values()].filter((r) => UTILITY_PROMPT_RE.test(r.user ?? "")).map((r) => r.id));
for (const id of junkIds) turns.delete(id);

const vecLines: string[] = [];
for (const line of readFileSync(vecsSrc, "utf8").split("\n")) {
  if (!line.trim()) continue;
  try {
    const d = JSON.parse(line);
    if (d?.id && d?.v && !junkIds.has(d.id)) vecLines.push(line);
  } catch {}
}

const NOW = Math.max(...[...turns.values()].map((r) => Date.parse(r.ts)));
const sortedTurns = [...turns.values()].sort((a, b) => (a.ts < b.ts ? 1 : -1));
const latest = sortedTurns[0];

// 写入临时 store（扩展读这里），不动真实库
mkdirSync(SNAP_STORE, { recursive: true });
writeFileSync(join(SNAP_STORE, "turns.jsonl"), [...turns.values()].map((r) => JSON.stringify(r)).join("\n") + "\n");
writeFileSync(join(SNAP_STORE, "vectors.jsonl"), vecLines.join("\n") + "\n");
writeFileSync(join(SNAP_STORE, "storylines.jsonl"), "");
writeFileSync(join(SNAP_STORE, "storyline_vectors.jsonl"), "");
process.env.PTM_STORE = SNAP_STORE;
process.env.PTM_NOW = new Date(NOW).toISOString(); // 扩展里的「现在」也固定在快照时刻

// ---------- 旧逻辑：纯余弦 top3 + 阈值 0.60 ----------
const vecs = new Map<string, Float32Array>();
for (const line of vecLines) {
  const d = JSON.parse(line);
  const buf = Buffer.from(d.v, "base64");
  const ab = new ArrayBuffer(buf.byteLength);
  new Uint8Array(ab).set(buf);
  const v = new Float32Array(ab);
  let n = 0;
  for (let i = 0; i < v.length; i++) n += v[i] * v[i];
  n = Math.sqrt(n) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= n;
  vecs.set(d.id, v);
}
const dot = (a: Float32Array, b: Float32Array) => {
  let s = 0;
  for (let i = 0; i < Math.min(a.length, b.length); i++) s += a[i] * b[i];
  return s;
};
async function embed(q: string): Promise<Float32Array> {
  const r = await fetch(`${LM_BASE}/embeddings`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: EMBED_MODEL, input: [q.slice(0, 1500)] }),
  });
  if (!r.ok) throw new Error(`LM Studio embeddings HTTP ${r.status}（本地向量模型起了吗？）`);
  const d: any = await r.json();
  const v = Float32Array.from(d.data[0].embedding as number[]);
  let n = 0;
  for (let i = 0; i < v.length; i++) n += v[i] * v[i];
  n = Math.sqrt(n) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= n;
  return v;
}
function oldRecall(qv: Float32Array): Array<{ rec: TurnRec; score: number }> {
  const out: Array<{ rec: TurnRec; score: number }> = [];
  for (const [id, v] of vecs) {
    const rec = turns.get(id);
    if (!rec) continue;
    out.push({ rec, score: dot(qv, v) });
  }
  out.sort((a, b) => b.score - a.score);
  return out.filter((x) => x.score >= MIN_SCORE).slice(0, TOP_K);
}

// ---------- 新逻辑：调真实扩展 ----------
const mod = await import("../extension/turn-memory.ts");
const handlers: Record<string, any> = {};
mod.default({
  on: (n: string, f: any) => (handlers[n] = f),
  registerTool: () => {},
  registerCommand: () => {},
} as any);
const CTX = {
  sessionManager: { getSessionId: () => "EVAL-FRESH-SESSION", getBranch: () => [] },
  cwd: "/tmp",
  ui: { notify: () => {}, setStatus: () => {} },
  hasUI: false,
};
async function newRecall(q: string) {
  const r = await handlers.before_agent_start({ prompt: q }, CTX);
  const content: string = r?.message?.content ?? "";
  const hits: Array<{ rec?: TurnRec; id: string; lane: boolean }> = [];
  for (const m of content.matchAll(/\([0-9.]+([^)]*)\) id=([0-9a-f-]+#\d+)/g)) {
    hits.push({ rec: turns.get(m[2]), id: m[2], lane: m[1].includes("时间") });
  }
  return { hits, content };
}

// ---------- 断言 ----------
const dateOf = (t: number) => {
  const d = new Date(t);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
};
const ageDays = (ts: string) => (NOW - Date.parse(ts)) / 86_400_000;
const snippet = (r?: TurnRec) => (r ? (r.summary || r.user || "").replace(/\s+/g, " ").slice(0, 34) : "(无)");
const TODAY = dateOf(NOW);
const YESTERDAY = dateOf(NOW - 86_400_000);
const dayCount = new Map<string, number>();
for (const r of turns.values()) {
  const d = dateOf(Date.parse(r.ts));
  dayCount.set(d, (dayCount.get(d) ?? 0) + 1);
}
const DATE_DAY = [...dayCount.entries()]
  .filter(([d, n]) => d !== TODAY && d !== YESTERDAY && n >= 3)
  .sort((a, b) => (a[0] < b[0] ? 1 : -1))[0]?.[0];

type Case = { query: string; want: string; pass: (h: any) => boolean };
const isLatest = (h: any) => h?.id === latest?.id;
const inDay = (d: string) => (h: any) => !!h?.rec && dateOf(Date.parse(h.rec.ts)) === d;

const cases: Case[] = [
  { query: "我们刚刚聊到哪里了", want: "快照最新一张卡", pass: isLatest },
  { query: "接着刚才的说", want: "快照最新一张卡", pass: isLatest },
  { query: "继续聊", want: "快照最新一张卡", pass: isLatest },
  { query: "上次聊的", want: "快照最新一张卡", pass: isLatest },
];
// 当天/昨天没卡就不生成这两条（无标准答案）
if (dayCount.get(TODAY)) cases.push({ query: "今天上午我们聊了什么", want: `top1 在今天(${TODAY})`, pass: inDay(TODAY) });
if (dayCount.get(YESTERDAY)) cases.push({ query: "昨天我们聊了什么", want: `top1 在昨天(${YESTERDAY})`, pass: inDay(YESTERDAY) });
if (DATE_DAY)
  cases.push({
    query: `${Number(DATE_DAY.slice(5, 7))}月${Number(DATE_DAY.slice(8, 10))}日我们聊了什么`,
    want: `top1 在 ${DATE_DAY}`,
    pass: inDay(DATE_DAY),
  });

console.log(`快照：${turnsSrc.split("/").pop()}  卡片 ${turns.size} 张（已剔除 ${junkIds.size} 张内部 prompt 卡）`);
console.log(`NOW = 快照最新卡时间：${new Date(NOW).toISOString()}（本地 ${TODAY}）`);
console.log(`最新一张卡：${latest?.id}  ${snippet(latest)}\n`);
console.log(`=== 时间型查询：旧逻辑（纯余弦）vs 新逻辑（时间通道）===`);
let oldHit = 0;
let newHit = 0;
for (const c of cases) {
  const qv = await embed(c.query);
  const oldTop = oldRecall(qv)[0];
  const { hits } = await newRecall(c.query);
  const newTop = hits[0];
  const okOld = oldTop ? c.pass({ id: oldTop.rec.id, rec: oldTop.rec }) : false;
  const okNew = newTop ? c.pass(newTop) : false;
  if (okOld) oldHit++;
  if (okNew) newHit++;
  console.log(`\nQ: ${c.query}  [期望：${c.want}]`);
  console.log(
    `  旧 ${okOld ? "✓" : "✗"}  ${oldTop ? `${ageDays(oldTop.rec.ts).toFixed(1)}天前 before-now cos=${oldTop.score.toFixed(2)} ${oldTop.rec.id}  ${snippet(oldTop.rec)}` : "(无命中)"}`,
  );
  console.log(
    `  新 ${okNew ? "✓" : "✗"}  ${newTop ? `${ageDays(newTop.rec!.ts).toFixed(1)}天前 ${newTop.lane ? "[时间优先] " : ""}${newTop.id}  ${snippet(newTop.rec)}` : "(无命中)"}`,
  );
}
console.log(`\n时间型命中：旧 ${oldHit}/${cases.length} → 新 ${newHit}/${cases.length}`);

// ---------- 主题型回归 ----------
const evalPath = join(HERE, "..", "phase0", "eval_queries.json");
if (!existsSync(evalPath)) {
  console.log(`\n（跳过主题型回归：没找到 ${evalPath}）`);
  console.log(`\n主题型回归：跳过`);
  console.log(`时间型命中：旧 ${oldHit}/${cases.length} → 新 ${newHit}/${cases.length}`);
  rmSync(SNAP_STORE, { recursive: true, force: true });
  process.exit(0);
}
const themes: Array<{ query: string; expected_turn_ids: string[] }> = JSON.parse(readFileSync(evalPath, "utf8"));
console.log(`\n=== 主题型回归（${themes.length} 条旧 eval）：断言 top1 与旧逻辑一致 ===`);
let same = 0;
for (const t of themes) {
  const qv = await embed(t.query);
  const oldTop = oldRecall(qv)[0]?.rec.id;
  const { hits } = await newRecall(t.query);
  const newTop = hits[0]?.id;
  const ok = oldTop === newTop;
  if (ok) same++;
  else console.log(`  ✗ 变了: ${t.query.slice(0, 34)}\n      旧 ${oldTop}  新 ${newTop}`);
}
console.log(`主题型 top1 一致：${same}/${themes.length}`);

rmSync(SNAP_STORE, { recursive: true, force: true });
