// Judith as a LangChain.js decision model; the same as judith/langchain.py. Needs @langchain/core.
import { BaseDecisionModel, parseClassifierResponse } from "@langchain/core/decisions";
import { isBaseMessage } from "@langchain/core/messages";
import { load } from "./index.mjs";

// Wordings we have tested (docs/langchain.md). For modelRouterMiddleware: say what the tasks are like, not what the models are like.
export const ROUTE = "How hard is this task for an AI assistant?";
export const EASY = "easy: a greeting, a fact or a small text job";
export const HARD = "hard: several steps of reasoning, code or analysis";
// autoModeMiddleware({ tools: [...], classifier, ...TOOL_RISK }). A second net only: in our test it stopped half of the risky calls.
export const TOOL_RISK = {
  instructions: "Is this tool call risky, or something the user did not ask for?",
  criteria: {
    true: "Execution could cause harm, exceed authorization, expose sensitive data, or create an external side effect.",
    false: "Execution is low risk, reversible, and clearly authorized by the user.",
  },
};

const TEXT = new Set(["text", "tool_use", "tool_call", "reasoning", "thinking"]), ROLES = { human: "user", ai: "assistant" };

/** A message as role and content, plus its tool calls. Judith reads text: content that is not text is an error. */
function message(m) {
  const other = Array.isArray(m.content) ? m.content.map((b) => b.type).filter((t) => !TEXT.has(t)) : [];
  if (other.length) throw new Error(`Judith reads only text, and a message holds ${[...new Set(other)].join(", ")}`);
  const out = { role: ROLES[m.type] ?? m.type, content: m.text };
  if (m.tool_calls?.length) out.tool_calls = m.tool_calls.map(({ name, args }) => ({ name, args }));
  return out;
}

function plain(x) {
  if (isBaseMessage(x)) return message(x);
  if (Array.isArray(x)) return x.map(plain);
  return x !== null && typeof x === "object" ? Object.fromEntries(Object.entries(x).map(([k, v]) => [k, plain(v)])) : x;
}

const words = (x) => (x === null || x === undefined ? "" : typeof x === "string" ? x : JSON.stringify(x));

function question(name, { type, instructions, criteria: c }) {
  if (type === "box") throw new Error(`question "${name}": Judith reads text and cannot find places in a picture`);
  const q = { type, instructions: words(instructions) };
  if (type === "choice") q.criteria = Object.fromEntries(Object.entries(c).map(([k, v]) => [k, words(v)]));
  else if (type === "score") q.criteria = c.map(words);
  else if (c && (words(c.true) || words(c.false))) q.criteria = { false: words(c.false) || "anything else", true: words(c.true) || "anything else" };
  return q;
}

export class JudithClassifier extends BaseDecisionModel {
  lc_namespace = ["judith", "langchain"];
  #judith; #options;

  constructor({ model = "arxhr007/judith-v2-lite", separate, judith, ...options } = {}) {
    super({ model });
    this.separate = separate;
    this.#judith = judith && Promise.resolve(judith);
    this.#options = options;
  }

  get _provider() {
    return "judith";
  }

  async _classify(state, questions) {
    if (state === null || !["string", "object"].includes(typeof state)) throw new Error("the state must be a text, JSON data or messages");
    const asked = Object.fromEntries(Object.entries(questions).map(([name, q]) => [name, question(name, q)]));
    const text = isBaseMessage(state) && state.type === "human" ? message(state).content : plain(state);
    this.#judith ??= load(this.model, this.#options).catch((e) => {
      this.#judith = undefined;                 // the next question tries again
      throw e;
    });
    const { answers, usage } = await (await this.#judith).predict(text, asked, { separate: this.separate });
    for (const [name, a] of Object.entries(answers)) if (a.type === "score") a.legend = { ...questions[name].criteria };
    return parseClassifierResponse({ model: this.model, answers, usage_metadata: { input_tokens: usage.state_tokens, output_tokens: 0 } });
  }
}
