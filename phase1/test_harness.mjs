// 干跑扩展：不需要 pi 运行时，直接 import 扩展入口，喂假 pi 对象看钩子行为
// 用法: node phase1/test_harness.mjs            （只测召回，写操作会在临时 store）
//       node phase1/test_harness.mjs --write     （连 agent_end 存卡一起测）
import { mkdtemp, cp } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const WRITE_TEST = process.argv.includes("--write");
if (WRITE_TEST) {
  const dir = await mkdtemp(join(tmpdir(), "ptm-test-"));
  await cp(join(process.env.HOME, ".pi/turn-memory/turns.jsonl"), join(dir, "turns.jsonl"));
  await cp(join(process.env.HOME, ".pi/turn-memory/vectors.jsonl"), join(dir, "vectors.jsonl"));
  process.env.PTM_STORE = dir;
  console.log("test store:", dir);
}

const mod = await import("../extension/turn-memory.ts");
const ext = mod.default;

const handlers = {};
const tools = {};
const commands = {};
const fakePi = {
  on: (name, fn) => (handlers[name] = fn),
  registerTool: (def) => (tools[def.name] = def),
  registerCommand: (name, def) => (commands[name] = def),
};
ext(fakePi);
console.log("registered:", Object.keys(handlers), Object.keys(tools), Object.keys(commands));

const ctx = {
  cwd: process.cwd(),
  sessionManager: { getSessionId: () => "test-session-0001" },
  ui: { notify: (m, t) => console.log(`[ui:${t}] ${m}`) },
};

const queries = [
  { q: "之前是不是聊过记忆系统要不要用 embedding 模型来着", expect: "01a04b7f-793d-75b2-8c14-f1a754ca6122#1" },
  { q: "opencode 连不上 omlx 是为什么", expect: "019f754d-12e4-705b-8c49-5df514d919c3#1" },
  { q: "我今天中午吃什么好", expect: null }, // 应该召回为空
];

for (const { q, expect } of queries) {
  const t0 = Date.now();
  const r = await handlers.before_agent_start({ prompt: q, systemPrompt: "BASE" }, ctx);
  const ms = Date.now() - t0;
  const inj = r?.systemPrompt ?? "";
  const hit = expect ? inj.includes(expect) : inj === "";
  console.log(`\nQ: ${q}  (${ms}ms)  ${hit ? "✅" : "❌"}`);
  console.log(inj ? inj.slice("BASE".length, 900) : "（无注入）");
}

// 主动检索工具
const sr = await tools.turn_memory_search.execute("id", { query: "逃离工厂去创业那段经历", n: 3 });
console.log("\nturn_memory_search:\n" + sr.content[0].text.slice(0, 600));

const ex = await tools.turn_memory_expand.execute("id", { id: "019f754d-12e4-705b-8c49-5df514d919c3#1", chars: 200 });
console.log("\nturn_memory_expand:\n" + ex.content[0].text.slice(0, 500));

await commands.turnmemory.handler("", ctx);

if (WRITE_TEST) {
  // 模拟一轮对话结束
  const ev = {
    messages: [
      { role: "user", content: [{ type: "text", text: "我们用 pi-turn-memory 这个插件测一下新存卡能不能被召回：记住暗号是蓝鲸42" }] },
      { role: "assistant", content: [{ type: "text", text: "好的，暗号是蓝鲸42，我已经记住了。" }] },
    ],
  };
  await handlers.agent_end(ev, ctx);
  console.log("\nagent_end 已写入，等摘要+concat向量 …");
  await new Promise((r) => setTimeout(r, 12000));
  const r2 = await handlers.before_agent_start({ prompt: "上次说的暗号是什么来着", systemPrompt: "BASE" }, ctx);
  const inj2 = r2?.systemPrompt ?? "";
  console.log("新卡能否召回:", inj2.includes("蓝鲸42") ? "✅" : "❌");
  console.log(inj2.slice("BASE".length, 700));
  await commands.turnmemory.handler("", ctx);
}
