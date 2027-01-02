// The LangChain.js integration with a stand-in for the model, in real LangChain agents.
import assert from "node:assert/strict";
import { test } from "node:test";
import { AIMessage, HumanMessage, SystemMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { FakeListChatModel } from "@langchain/core/utils/testing";
import { autoModeMiddleware, createAgent, modelRouterMiddleware } from "langchain";
import { EASY, HARD, JudithClassifier, ROUTE, TOOL_RISK } from "../src/langchain.mjs";

// Yes, or the last option, if the text holds "hard" or "rm".
function standIn() {
  const calls = [];
  return { calls, predict: async (text, asked, options) => {
    calls.push([text, asked, options]);
    const p = /hard|rm/.test(JSON.stringify(text)) ? 0.9 : 0.2, answers = {};
    for (const [name, q] of Object.entries(asked)) {
      const keys = q.type === "choice" ? Object.keys(q.criteria) : (q.criteria?.length ? q.criteria.map((_, i) => String(i)) : []), last = keys.at(-1);
      const probabilities = { ...Object.fromEntries(keys.map((k) => [k, 0])), [keys[0]]: 1 - p, [last]: p }, confidence = Math.max(p, 1 - p);
      answers[name] = { noul: { type: "noul", noul: p, answer: p > 0.5, confidence }, choice: { type: "choice", choice: p > 0.5 ? last : keys[0], probabilities, confidence },
        score: { type: "score", score: p, level: 0, legend: {}, probabilities, confidence } }[q.type];
    }
    return { answers, usage: { state_tokens: 7 } };
  } };
}

test("questions, answers and messages", async () => {
  const judith = standIn(), c = new JudithClassifier({ judith }), noul = { q: { type: "noul", instructions: "?" } };
  const r = await c.invoke({ state: "a hard one", questions: {
    team: { type: "choice", instructions: "Which?", criteria: { a: null, b: { about: "prices" } } },
    bug: { type: "noul", instructions: { task: "Is it?" }, criteria: { true: "broken" } }, mood: { type: "score", instructions: "How?", criteria: ["low", "high"] } } });
  assert.deepEqual(judith.calls[0][1], { team: { type: "choice", instructions: "Which?", criteria: { a: "", b: '{"about":"prices"}' } },
    bug: { type: "noul", instructions: '{"task":"Is it?"}', criteria: { false: "anything else", true: "broken" } }, mood: { type: "score", instructions: "How?", criteria: ["low", "high"] } });
  assert.deepEqual([r.choices.team.choice, r.nouls.bug.noul, r.scores.mood.legend[1], r.usage_metadata.input_tokens], ["b", 0.9, "high", 7]);
  const read = async (state) => (await c.invoke({ state, questions: noul }), judith.calls.at(-1)[0]);
  assert.equal(await read(new HumanMessage("hi")), "hi");
  const call = { name: "rm", args: { path: "x" }, id: "1" };
  assert.deepEqual(await read({ messages: [new SystemMessage("be kind"), new HumanMessage("hi"), new AIMessage({ content: "", tool_calls: [call] }), new ToolMessage({ content: "ok", tool_call_id: "1" })], n: 1 }),
    { messages: [{ role: "system", content: "be kind" }, { role: "user", content: "hi" }, { role: "assistant", content: "", tool_calls: [{ name: "rm", args: { path: "x" } }] }, { role: "tool", content: "ok" }], n: 1 });
  await assert.rejects(read(new HumanMessage({ content: [{ type: "image_url", image_url: "x" }] })), /only text/);
  await assert.rejects(read(3), /state/);
  await assert.rejects(c.invoke({ state: "x", questions: { where: { type: "box", instructions: "the cat" } } }), /"where"/);
});

test("the router of an agent", async () => {
  const model = (reply) => new FakeListChatModel({ responses: [reply] });
  const router = modelRouterMiddleware({ instructions: ROUTE, classifier: new JudithClassifier({ judith: standIn() }),
    choices: { small: { model: model("from small"), criteria: EASY }, large: { model: model("from large"), criteria: HARD } } });
  const agent = createAgent({ model: model("neither"), middleware: [router] });
  for (const [text, want] of [["hello", "from small"], ["a hard one", "from large"]])
    assert.equal((await agent.invoke({ messages: [new HumanMessage(text)] })).messages.at(-1).content, want);
});

test("the tool check of an agent", async () => {
  const ran = [], shell = tool(({ command }) => (ran.push(command), "done"), { name: "shell", description: "Run a command.",
    schema: { type: "object", properties: { command: { type: "string" } }, required: ["command"] } });
  for (const command of ["ls", "rm -rf x"]) {
    const model = new FakeListChatModel({ responses: ["unused"] });
    let turn = 0;
    model.bindTools = () => model;
    model._generate = async () => ({ generations: [{ text: "", message: turn++ ? new AIMessage("end") : new AIMessage({ content: "", tool_calls: [{ name: "shell", args: { command }, id: "1" }] }) }] });
    const check = autoModeMiddleware({ tools: ["shell"], classifier: new JudithClassifier({ judith: standIn() }), ...TOOL_RISK });
    const { messages } = await createAgent({ model, tools: [shell], middleware: [check] }).invoke({ messages: [new HumanMessage("list the files")] });
    assert.equal(/blocked/.test(messages.at(-2).content), command !== "ls");
  }
  assert.deepEqual(ran, ["ls"]);
});
