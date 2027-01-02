// What judith/layout.py and judith/onnx_backend.py do in Python, for one text at a time. The encoder runs on
// ONNX Runtime (index.mjs); this file builds its input and turns its output into answers.

/** The arrays of head.npz, a zip file whose members are stored without compression. */
export function readNpz(buffer) {
  const view = new DataView(buffer), bytes = new Uint8Array(buffer), out = {};
  let end = buffer.byteLength - 22;
  while (end >= 0 && view.getUint32(end, true) !== 0x06054b50) end--;
  if (end < 0) throw new Error("head.npz is not a zip file");
  let at = view.getUint32(end + 16, true);
  for (let i = view.getUint16(end + 10, true); i > 0; i--) {
    const name = new TextDecoder().decode(bytes.subarray(at + 46, at + 46 + view.getUint16(at + 28, true)));
    if (view.getUint16(at + 10, true) !== 0) throw new Error(`${name} is compressed`);
    const local = view.getUint32(at + 42, true);
    const npy = local + 30 + view.getUint16(local + 26, true) + view.getUint16(local + 28, true);
    const two = bytes[npy + 6] > 1;
    const size = two ? view.getUint32(npy + 8, true) : view.getUint16(npy + 8, true);
    const start = npy + (two ? 12 : 10) + size;
    const header = new TextDecoder().decode(bytes.subarray(start - size, start));
    if (!header.includes("'<f4'") || header.includes("True")) throw new Error(`${name} is not a plain float32 array`);
    const shape = header.match(/'shape': \(([^)]*)\)/)[1].split(",").filter((x) => x.trim()).map(Number);
    const length = shape.reduce((a, b) => a * b, 1);
    out[name.replace(/\.npy$/, "")] = new Float32Array(buffer.slice(start, start + length * 4));
    at += 46 + view.getUint16(at + 28, true) + view.getUint16(at + 30, true) + view.getUint16(at + 32, true);
  }
  return out;
}

// ---- what the caller gives ----
const isObject = (x) => x !== null && typeof x === "object" && !Array.isArray(x);

/** JSON as Python writes it, with a space after commas and colons: what the model saw in training. */
function json(x) {
  if (Array.isArray(x)) return `[${x.map((v) => json(v ?? null)).join(", ")}]`;
  if (isObject(x) && typeof x.toJSON !== "function")
    return `{${Object.entries(x).filter(([, v]) => v !== undefined).map(([k, v]) => `${JSON.stringify(k)}: ${json(v)}`).join(", ")}}`;
  const s = JSON.stringify(x);
  if (s === undefined) throw new TypeError(`a ${typeof x} is not JSON data`);
  return s;
}

/** The text as the model reads it. */
export function textOf(state) {
  if (state === null || state === undefined) throw new TypeError(`there is no text: it is ${state}`);
  return typeof state === "string" ? state : json(state);
}

/** Whether there is nothing to read: no text, only spaces, or fields that are all empty. */
export function isBlank(state) {
  if (state === null || state === undefined) return true;
  if (typeof state === "string") return !state.trim();
  if (Array.isArray(state)) return state.every(isBlank);
  return isObject(state) && typeof state.toJSON !== "function" && Object.values(state).every(isBlank);
}

/** The questions as rows: { id, type, instructions, names, texts }. A TypeError says what is wrong with one. */
export function rowsOf(questions) {
  if (!isObject(questions)) throw new TypeError("questions are an object { name: question }");
  return Object.entries(questions).map(([id, q]) => {
    const wrong = (why) => new TypeError(`question "${id}": ${why}`);
    if (!isObject(q)) throw wrong('a question is an object such as { type: "noul", instructions: "..." }');
    const { type, instructions, criteria: c } = q;
    if (!["choice", "noul", "score"].includes(type)) throw wrong(`unknown question type ${JSON.stringify(type)}; use choice, noul or score`);
    if (typeof instructions !== "string" || !instructions.trim()) throw wrong('"instructions" are missing: the question in words');
    const row = { id, type, instructions };
    if (type === "choice") {
      const names = Array.isArray(c) ? c.map((x) => String(x ?? "")) : isObject(c) ? Object.keys(c) : [];
      if (!names.length || names.some((x) => !x.trim())) throw wrong("a choice question needs criteria: { option: description }, or a list of options");
      if (new Set(names).size < names.length) throw wrong("a choice question names an option twice");
      return { ...row, names, texts: names.map((k) => (!Array.isArray(c) && c[k] ? `${k}: ${c[k]}` : k)) };
    }
    if (type === "noul") {
      if (c && !(isObject(c) && "false" in c && "true" in c))
        throw wrong('a yes/no question takes criteria for both answers, { false: "...", true: "..." }, or none');
      return { ...row, names: ["no", "yes"], texts: c ? [`no: ${c.false}`, `yes: ${c.true}`] : ["no", "yes"] };
    }
    if (!Array.isArray(c) || !c.length) throw wrong("a score question needs criteria: a list of level descriptions");
    return { ...row, names: c.map((_, i) => String(i)), levels: [...c], texts: c.map((x, i) => `level ${i} of ${c.length - 1}: ${x}`) };
  });
}

// ---- the encoder's input ----
// Python's order of strings: by character, where JavaScript compares half characters.
function compare(a, b) {
  const x = [...a], y = [...b];
  for (let i = 0; i < Math.min(x.length, y.length); i++)
    if (x[i] !== y[i]) return x[i].codePointAt(0) - y[i].codePointAt(0);
  return x.length - y.length;
}

/** All questions, then the text: token ids, positions, and who may see whom. */
export function layout(rows, state, encode, cfg, meta) {
  const m = cfg.markers;
  const ids = [meta.bos], pos = [0], opt = [0], ask = [-1], spans = [], marks = [];
  let end = 1, next = 1;
  const add = (tokens, start, option, question) => {
    for (let i = 0; i < tokens.length; i++) ids.push(tokens[i]), pos.push(start + i), opt.push(option), ask.push(question);
  };
  rows.forEach((r, qi) => {
    const question = [m["[Q]"], ...encode(r.instructions)];
    marks.push(ids.length);
    add(question, 1, 0, qi);
    const start = 1 + question.length, at = [];
    const order = r.texts.map((_, i) => i);
    if (r.type === "choice" && cfg.sort_options) order.sort((a, b) => compare(r.texts[a], r.texts[b]));
    let longest = 0;
    for (const i of order) {
      const t = [m["[O]"], ...encode(r.texts[i])];
      at[i] = ids.length;
      add(t, start, next++, qi);
      longest = Math.max(longest, t.length);
    }
    add([m["[SEP_SCHEMA]"]], start + longest, 0, qi);
    spans.push(at);
    end = Math.max(end, start + longest + 1);
  });
  const room = cfg.max_len - ids.length - 2;
  if (room <= 64) throw new RangeError("the questions alone fill the context window; ask fewer at once");
  const from = ids.length;
  add([m["[SEG_user]"], ...state.slice(0, room), meta.eos], end, 0, -1);
  return { ids, pos, opt, ask, spans, marks, state: [from, ids.length - 1], tokens: Math.min(state.length, room), dropped: Math.max(0, state.length - room) };
}

/** The two attention masks. Options do not see each other, and neither do questions; the text sees and is seen by all. */
export function masks({ pos, opt, ask }, window) {
  const n = pos.length, full = new Uint8Array(n * n), near = new Uint8Array(n * n);
  for (let a = 0; a < n; a++)
    for (let b = 0; b < n; b++) {
      const sees = ask[a] < 0 || ask[b] < 0 || (ask[a] === ask[b] && (opt[a] === 0 || opt[b] === 0 || opt[a] === opt[b]));
      if (!sees) continue;
      full[a * n + b] = 1;
      if (Math.abs(pos[a] - pos[b]) <= window) near[a * n + b] = 1;
    }
  return { full, near };
}

// ---- the encoder's output ----
function linear(head, name, x) {
  const w = head[`${name}.weight`], b = head[`${name}.bias`], n = x.length;
  return Float32Array.from(b, (bias, i) => {
    let s = bias;
    for (let j = 0; j < n; j++) s += w[i * n + j] * x[j];
    return s;
  });
}
function norm(head, x, eps) {
  let mean = 0, v = 0;
  for (const a of x) mean += a / x.length;
  for (const a of x) v += (a - mean) ** 2 / x.length;
  const d = Math.sqrt(v + eps), w = head["norm.weight"], b = head["norm.bias"];
  return x.map((a, i) => ((a - mean) / d) * w[i] + b[i]);
}
function unit(x) {
  const n = Math.max(Math.sqrt(x.reduce((s, a) => s + a * a, 0)), 1e-12);
  return x.map((a) => a / n);
}

/** One score per option of each question, from the encoder's output (one vector per token). */
export function scores(hidden, size, built, head, eps) {
  const row = (i) => hidden.slice(i * size, (i + 1) * size);
  const text = new Float64Array(size), [a, b] = built.state;
  for (let i = a; i < b; i++) for (let j = 0; j < size; j++) text[j] += hidden[i * size + j] / (b - a);
  const v = unit(linear(head, "w_p", norm(head, Float32Array.from(text), eps))), tau = Math.exp(head.log_tau[0]);
  return built.spans.map((at, qi) => {
    const q = linear(head, "w_q", norm(head, row(built.marks[qi]), eps));
    return at.map((i) => {
      const o = row(i);
      const u = unit(linear(head, "w_o", norm(head, o, eps)).map((x, k) => x + q[k]));
      const extra = linear(head, "cls_mlp.3", linear(head, "cls_mlp.0", o).map((x) => Math.max(x, 0)))[0];
      return u.reduce((s, x, k) => s + x * v[k], 0) / tau + extra;
    });
  });
}

/** Calibrated probabilities of one question. tokens: how much of the text was read. */
export function probabilities(z, type, cfg, tokens) {
  let t = cfg.temperatures[type];
  if (type === "choice") t *= (z.length / 4) ** (cfg.options_exponent ?? 0);
  if (type === "noul" && cfg.yes_shift) {
    const c = cfg.yes_shift, a = Math.min(1, Math.max(0, (tokens - c.tokens / 3) / ((c.tokens * 2) / 3)));
    z = [z[0], z[1] + t * ((1 - a) * c.short + a * c.long)];
  }
  const top = Math.max(...z), e = z.map((x) => Math.exp((x - top) / t)), sum = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / sum);
}

/** An answer in the same form as in Python. */
export function answerOf(row, p, minConfidence) {
  const round = (x) => Math.round(x * 1e4) / 1e4, best = p.indexOf(Math.max(...p));
  const a = { type: row.type, confidence: round(p[best]) };
  const each = () => Object.fromEntries(row.names.map((k, i) => [k, round(p[i])]));
  if (row.type === "noul") Object.assign(a, { noul: round(p[1]), answer: best === 1 });
  else if (row.type === "choice") Object.assign(a, { choice: row.names[best], probabilities: each() });
  else Object.assign(a, { score: round(p.reduce((s, x, i) => s + i * x, 0)), level: best, legend: Object.fromEntries(row.levels.map((c, i) => [i, c])), probabilities: each() });
  if (minConfidence !== undefined) a.abstain = p[best] < minConfidence;
  return a;
}
