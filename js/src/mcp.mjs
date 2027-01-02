// An MCP server (Model Context Protocol, over standard input and output): lets AI assistants ask Judith. The same tools as
// judith/mcp.py, without the ones that open files.
import fs from "node:fs";
import { createInterface } from "node:readline";
import PRESETS from "./presets.mjs";
import { load, questions } from "./index.mjs";

const VERSION = JSON.parse(fs.readFileSync(new URL("../package.json", import.meta.url), "utf8")).version;
export const VERSIONS = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];      // of the protocol; the newest first
const MAX_TEXTS = 50;
const PATIENCE = 40_000;        // ms to wait for the model before saying how far it is: assistants give up after about a minute
const ABOUT = "Judith is a small local model for quick decisions about text: sorting, filtering, yes/no checks, urgency. It answers only " +
  "from the text, does not reason, and gives a confidence with every answer; treat answers below about 0.7 as unsure.";
const QUESTIONS = {
  questions: {
    type: "object",
    description: 'Your own questions, {name: question}. Type "choice" picks one option (criteria: {option: short description}), ' +
      '"noul" is yes/no (criteria optional), "score" picks a level (criteria: list of levels, lowest first). Write them in English.',
    additionalProperties: {
      type: "object", required: ["type", "instructions"],
      properties: {
        type: { type: "string", enum: ["choice", "noul", "score"] },
        instructions: { type: "string", description: "the question" },
        criteria: { description: "the options or levels", type: ["object", "array"] },
      },
    },
  },
  ready_made: {
    type: "string", enum: Object.keys(PRESETS),
    description: "A ready-made set instead of, or together with, your own: " +
      Object.entries(PRESETS).map(([name, qs]) => `${name} (${Object.keys(qs).join(", ")})`).join("; "),
  },
};
const tool = (name, title, description, field, schema) => ({
  name, title, description: `${description} ${ABOUT}`,
  inputSchema: { type: "object", properties: { [field]: schema, ...QUESTIONS }, required: [field] },
  annotations: { readOnlyHint: true, openWorldHint: false },
});
const TOOLS = [
  tool("decide", "Decide about a text", "Answer typed questions about one text.", "text", { type: "string" }),
  tool("decide_many", "Decide about many texts", `Answer the same questions about up to ${MAX_TEXTS} texts in one call.`, "texts",
    { type: "array", items: { type: "string" }, minItems: 1, maxItems: MAX_TEXTS }),
];

/** An answer, how sure it is, and the other options that are still possible: what an assistant needs to read. */
function brief({ answers }) {
  const round = (x) => Math.round(x * 1000) / 1000, out = {};
  for (const [name, a] of Object.entries(answers)) {
    const answer = { noul: a.answer, choice: a.choice, score: a.level }[a.type];
    out[name] = { answer, confidence: round(a.confidence) };
    if (a.type === "score") out[name].meaning = a.legend[answer];
    const others = Object.entries(a.probabilities ?? {}).filter(([k, p]) => p >= 0.1 && k !== String(answer));
    if (others.length) out[name].others = Object.fromEntries(others.map(([k, p]) => [k, round(p)]));
  }
  return out;
}

export class Server {
  #model; #progress;

  /** getModel(onProgress) is called once, in the background: assistants give up on a server that is silent while a model loads. */
  constructor(getModel, { patience = PATIENCE } = {}) {
    this.patience = patience;
    this.#model = getModel((p) => (this.#progress = p));
    this.#model.catch(() => {});                // told to the assistant on its first question
  }

  async #ready() {
    let timer;
    const late = new Promise((_, reject) => {
      timer = setTimeout(() => {
        const p = this.#progress, mb = (x) => Math.round(x / 1e6);
        const how = p && p.loaded < p.total ? `is still being downloaded (${mb(p.loaded)} of ${mb(p.total)} MB, only needed once)` : "is still being loaded";
        reject(new Error(`the model ${how}; ask again in a minute`));
      }, this.patience);
    });
    try {
      return await Promise.race([this.#model.catch((e) => { throw new Error(`the model could not be loaded: ${e.message}`); }), late]);
    } finally {
      clearTimeout(timer);
    }
  }

  async call(name, args) {
    if (!TOOLS.some((t) => t.name === name)) throw new Error(`there is no tool called ${JSON.stringify(name)}`);
    const own = args.questions ?? {};
    if (typeof own !== "object" || Array.isArray(own)) throw new Error('"questions" must be an object {name: question}');
    const asked = { ...(args.ready_made ? questions(args.ready_made) : {}), ...own };
    if (!Object.keys(asked).length) throw new Error('give "questions", "ready_made" or both');
    const many = name === "decide_many", texts = many ? args.texts : [args.text];
    if (!Array.isArray(texts) || !texts.length || texts.length > MAX_TEXTS || !texts.every((t) => typeof t === "string") || (!many && !args.text))
      throw new Error(many ? `"texts" must be a list of 1 to ${MAX_TEXTS} strings` : '"text" is missing or empty');
    const results = await (await this.#ready()).predictBatch(texts, asked);
    const cut = results.flatMap((r, i) => (r.usage.truncated ? [many ? `text ${i + 1}` : "the text"] : []));
    return { out: many ? { results: results.map(brief) } : brief(results[0]), note: cut.length ? `Too long, only the beginning was read: ${cut.join(", ")}.` : "" };
  }

  /** The reply to one message, or undefined if it wants none. */
  async handle(message) {
    const isObject = message !== null && typeof message === "object" && !Array.isArray(message);
    if (!isObject || typeof message.method !== "string") {
      if (isObject && !("method" in message) && ("result" in message || "error" in message)) return undefined;
      return { jsonrpc: "2.0", id: null, error: { code: -32600, message: "not a request" } };
    }
    if (!("id" in message)) return undefined;
    const { id, method } = message, params = message.params ?? {}, reply = (result) => ({ jsonrpc: "2.0", id, result });
    if (method === "initialize")
      return reply({
        protocolVersion: VERSIONS.includes(params.protocolVersion) ? params.protocolVersion : VERSIONS[0],
        capabilities: { tools: {} }, serverInfo: { name: "judith", version: VERSION }, instructions: ABOUT,
      });
    if (method === "ping") return reply({});
    if (method === "tools/list") return reply({ tools: TOOLS });
    if (method === "tools/call") {
      try {
        const { out, note } = await this.call(params.name, params.arguments ?? {});
        return reply({ content: [out, ...(note ? [note] : [])].map((x) => ({ type: "text", text: typeof x === "string" ? x : JSON.stringify(x) })), structuredContent: out });
      } catch (e) {                              // the assistant reads the message and can correct itself
        return reply({ content: [{ type: "text", text: `${e.name}: ${e.message}` }], isError: true });
      }
    }
    return { jsonrpc: "2.0", id, error: { code: -32601, message: `unknown method ${method}` } };
  }

  /** Answer messages, one per line, until the input ends. */
  async run(input, write) {
    const open = new Set();
    for await (const line of createInterface({ input })) {
      if (!line.trim()) continue;
      let message;
      try {
        message = JSON.parse(line);
      } catch {
        write(JSON.stringify({ jsonrpc: "2.0", id: null, error: { code: -32700, message: "not valid JSON" } }) + "\n");
        continue;
      }
      const job = this.handle(message).then((reply) => reply && write(JSON.stringify(reply) + "\n")).finally(() => open.delete(job));
      open.add(job);
    }
    await Promise.all(open);
  }
}

/** judith mcp [MODEL]. Returns when the assistant closes the connection. */
export async function serve(model) {
  for (const f of ["log", "info", "debug"]) console[f] = console.error;          // only replies may reach standard output
  await new Server((onProgress) => load(model, { onProgress })).run(process.stdin, (text) => process.stdout.write(text));
}
