// Judith for Node.js. See index.d.ts for every option.
//
//   import { load, questions } from "judith";
//   const model = await load("arxhr007/judith-v2-lite");
//   const { answers } = await model.predict("My card was charged twice.", questions("support"));
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Tokenizer } from "@huggingface/tokenizers";
import * as ort from "onnxruntime-node";
import { download, FILES } from "./download.mjs";
import { answerOf, isBlank, layout, masks, probabilities, readNpz, rowsOf, scores, textOf } from "./model.mjs";
import PRESETS from "./presets.mjs";

const own = (o, k) => Object.prototype.hasOwnProperty.call(o, k);

/** A copy of one set of ready-made questions. */
export function questions(name) {
  if (!own(PRESETS, name)) throw new RangeError(`no ready-made questions called "${name}"; there are: ${Object.keys(PRESETS).join(", ")}`);
  return structuredClone(PRESETS[name]);
}

export class Judith {
  #session; #cfg; #meta; #head; #tokenizer;

  /** Use load() instead. */
  constructor(parts) {
    ({ session: this.#session, cfg: this.#cfg, meta: this.#meta, head: this.#head, tokenizer: this.#tokenizer } = parts);
    this.name = this.#cfg.name ?? "judith";
  }

  #encode = (text) => (text ? this.#tokenizer.encode(text, { add_special_tokens: false }).ids : []);

  async #read(rows, state) {
    const built = layout(rows, state, this.#encode, this.#cfg, this.#meta), n = built.ids.length;
    const { full, near } = masks(built, this.#meta.window);
    const ints = (a) => new ort.Tensor("int64", BigInt64Array.from(a, BigInt), [1, n]);
    const mask = (m) => new ort.Tensor("bool", m, [1, 1, n, n]);
    const { hidden } = await this.#session.run({ ids: ints(built.ids), pos: ints(built.pos), full: mask(full), near: mask(near) });
    const z = scores(hidden.data, hidden.dims[2], built, this.#head, this.#meta.ln_eps);
    return { p: z.map((x, i) => probabilities(x, rows[i].type, this.#cfg, built.tokens)), dropped: built.dropped };
  }

  async predict(text, questions, { separate = false, minConfidence } = {}) {
    const rows = rowsOf(questions), state = this.#encode(textOf(text)), empty = isBlank(text);
    let p = [], dropped = 0;
    if (empty) p = rows.map((r) => r.names.map(() => 1 / r.names.length));
    else
      for (const part of separate ? rows.map((r) => [r]) : rows.length ? [rows] : []) {
        const got = await this.#read(part, state);
        p.push(...got.p);
        dropped = Math.max(dropped, got.dropped);
      }
    const usage = { state_tokens: state.length, state_tokens_dropped: dropped, truncated: dropped > 0 };
    if (empty) usage.empty = true;
    if (separate && rows.length > 1) usage.separate = true;
    return { model: "judith", answers: Object.fromEntries(rows.map((r, i) => [r.id, answerOf(r, p[i], minConfidence)])), usage };
  }

  async predictBatch(texts, questions, options) {
    if (!Array.isArray(texts)) throw new TypeError("predictBatch takes a list of texts");
    rowsOf(questions);                          // what is wrong with a question or a text is said before the work starts
    texts.forEach(textOf);
    const out = [];
    for (const text of texts) out.push(await this.predict(text, questions, options));
    return out;
  }

  /** Free the model's memory. */
  async close() {
    await this.#session.release();
  }
}

/** Load a lite model: a Hugging Face model id (downloaded once, then kept) or a local folder. */
export async function load(model = "arxhr007/judith-v2-lite", { cacheDir, revision, onProgress, threads, sessionOptions } = {}) {
  let dir = model;
  if (!fs.existsSync(model)) {
    if (!/^[\w.-]+\/[\w.-]+$/.test(model)) throw new Error(`there is no folder ${model}, and it is not a Hugging Face model id`);
    const root = cacheDir ?? process.env.JUDITH_CACHE ?? path.join(process.env.XDG_CACHE_HOME ?? path.join(os.homedir(), ".cache"), "judith");
    dir = await download(model, { root, revision, onProgress });
  }
  const missing = FILES.find((f) => !fs.existsSync(path.join(dir, f)));
  if (missing) throw new Error(`${dir} has no ${missing}: this package runs the lite models, such as arxhr007/judith-v2-lite`);
  const json = (f) => JSON.parse(fs.readFileSync(path.join(dir, f), "utf8"));
  const cfg = json("judith.json"), meta = json("onnx/meta.json");
  if (cfg.format_version !== 2 || meta.onnx_format !== 2) throw new Error(`${dir} has a format this version of the package cannot read`);
  const npz = fs.readFileSync(path.join(dir, "onnx/head.npz"));
  const session = await ort.InferenceSession.create(path.join(dir, "onnx/encoder.onnx"), {
    executionProviders: ["cpu"], logSeverityLevel: 3, ...(threads ? { intraOpNumThreads: threads } : {}), ...sessionOptions,
  });
  const head = readNpz(npz.buffer.slice(npz.byteOffset, npz.byteOffset + npz.length));
  return new Judith({ session, cfg, meta, head, tokenizer: new Tokenizer(json("tokenizer/tokenizer.json"), json("tokenizer/tokenizer_config.json")) });
}
