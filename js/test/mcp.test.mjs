// The MCP server with a stand-in for the model.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { Readable } from "node:stream";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { Server, VERSIONS } from "../src/mcp.mjs";

const Q = { q: { type: "noul", instructions: "Is this spam?" } };
const model = { predictBatch: async (texts, asked) => texts.map((t) => ({
  usage: { truncated: t.length > 10 },
  answers: Object.fromEntries(Object.entries(asked).map(([k, q]) => [k, {
    noul: { type: "noul", noul: 0.91234, answer: true, confidence: 0.91234 },
    choice: { type: "choice", choice: "a", confidence: 0.7, probabilities: { a: 0.7, b: 0.25, c: 0.05 } },
    score: { type: "score", level: 1, confidence: 0.6, legend: { 0: "low", 1: "high" }, probabilities: { 0: 0.4, 1: 0.6 } },
  }[q.type]])) })) };
const ask = (s, method, params) => s.handle({ jsonrpc: "2.0", id: 1, method, params });
const call = async (s, name, args) => (await ask(s, "tools/call", { name, arguments: args })).result;

test("handshake", async () => {
  const s = new Server(async () => model);
  for (const v of VERSIONS) assert.equal((await ask(s, "initialize", { protocolVersion: v })).result.protocolVersion, v);
  assert.equal((await ask(s, "initialize", { protocolVersion: "1999-01-01" })).result.protocolVersion, VERSIONS[0]);
  assert.deepEqual((await ask(s, "ping")).result, {});
  assert.equal((await ask(s, "nothing")).error.code, -32601);
  assert.deepEqual((await ask(s, "tools/list")).result.tools.map((t) => t.name), ["decide", "decide_many"]);
  for (const quiet of [{ jsonrpc: "2.0", method: "notifications/initialized" }, { id: 3, result: {} }]) assert.equal(await s.handle(quiet), undefined);
  for (const bad of [[1], null, "x", { id: 1 }]) assert.equal((await s.handle(bad)).error.code, -32600);
});

test("answers are short", async () => {
  const s = new Server(async () => model);
  const asked = { ...Q, c: { type: "choice", instructions: "?", criteria: {} }, l: { type: "score", instructions: "?", criteria: [] } };
  const want = { q: { answer: true, confidence: 0.912 }, c: { answer: "a", confidence: 0.7, others: { b: 0.25 } },
    l: { answer: 1, confidence: 0.6, meaning: "high", others: { 0: 0.4 } } };
  const one = await call(s, "decide", { text: "hi", questions: asked });
  assert.deepEqual([one.structuredContent, JSON.parse(one.content[0].text), one.content.length], [want, want, 1]);
  const many = await call(s, "decide_many", { texts: ["hi", "much too long"], questions: Q, ready_made: "email" });
  assert.deepEqual(Object.keys(many.structuredContent.results[1]), ["spam", "phishing", "kind", "needs_reply", "q"]);
  assert.match(many.content[1].text, /text 2/);
});

test("mistakes are explained", async () => {
  const s = new Server(async () => model);
  for (const [name, args, words] of [["decide", { text: "x" }, /ready_made/], ["decide", { text: "", questions: Q }, /text/],
    ["decide", { text: 3, questions: Q }, /text/], ["decide_many", { texts: [], questions: Q }, /texts/], ["decide_many", { texts: "x", questions: Q }, /texts/],
    ["decide_many", { texts: Array(51).fill("x"), questions: Q }, /50/], ["decide", { text: "x", questions: [1] }, /object/],
    ["decide", { text: "x", ready_made: "no" }, /email/], ["open_file", {}, /open_file/]]) {
    const r = await call(s, name, args);
    assert.equal(r.isError, true);
    assert.match(r.content[0].text, words);
  }
});

test("a slow or broken model does not silence the server", async () => {
  const slow = new Server((told) => (told({ loaded: 5e6, total: 45e7 }), new Promise(() => {})), { patience: 20 });
  assert.deepEqual((await ask(slow, "ping")).result, {});
  assert.match((await call(slow, "decide", { text: "x", questions: Q })).content[0].text, /5 of 450 MB/);
  const broken = new Server(async () => { throw new Error("no connection"); });
  assert.match((await call(broken, "decide", { text: "x", questions: Q })).content[0].text, /no connection/);
});

test("lines in, lines out", async () => {
  const out = [];
  await new Server(async () => model).run(Readable.from(['{"jsonrpc":"2.0","id":1,"method":"ping"}\n\nnot json\n', '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"decide","arguments":{"text":"é","ready_made":"guard"}}}\n']), (t) => out.push(JSON.parse(t)));
  assert.deepEqual(out.map((r) => r.id).sort(), [1, 2, null].sort());
});

test("the command starts, answers and stops", async () => {
  const cli = fileURLToPath(new URL("../src/cli.mjs", import.meta.url)), p = spawn(process.execPath, [cli, "mcp", "./no/such/model/folder"]);
  let out = "";
  p.stdout.on("data", (d) => (out += d));
  p.stdin.end('{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"decide","arguments":{"text":"x","ready_made":"guard"}}}\n');
  assert.equal(await new Promise((r) => p.on("close", r)), 0);
  assert.match(JSON.parse(out).result.content[0].text, /could not be loaded/);
  const wrong = spawn(process.execPath, [cli, "nonsense"]);
  assert.equal(await new Promise((r) => wrong.on("close", r)), 2);
});

test("the registry entry fits the package", () => {
  const json = (f) => JSON.parse(readFileSync(new URL(`../${f}`, import.meta.url), "utf8")), entry = json("server.json"), pkg = json("package.json");
  assert.deepEqual([entry.name, entry.version, entry.packages[0].version, entry.packages[0].identifier], [pkg.mcpName, pkg.version, pkg.version, pkg.name]);
});
