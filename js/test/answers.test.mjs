// The same answers as Python. Needs the lite models: JUDITH_MODELS=FOLDER_WITH_BOTH_LITE_MODELS npm test
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { Tokenizer } from "@huggingface/tokenizers";
import { load, questions } from "../src/index.mjs";
import { layout, masks, rowsOf, textOf } from "../src/model.mjs";

const folder = process.env.JUDITH_MODELS, cases = JSON.parse(fs.readFileSync(new URL("python.json", import.meta.url), "utf8"));
// The input must be the same to the last bit. The answers differ a little between versions of ONNX Runtime and kinds of processor.
const near = (a, b, where) => {
  if (typeof b === "number") assert.ok(Math.abs(a - b) < 0.1, `${where}: ${a}, Python ${b}`);
  else if (b !== null && typeof b === "object") {
    assert.deepEqual(Object.keys(a).sort(), Object.keys(b).sort(), where);
    for (const k of Object.keys(b)) near(a[k], b[k], `${where}.${k}`);
  } else assert.equal(a, b, where);
};

const inputHash = (dir, text, asked) => {
  const json = (f) => JSON.parse(fs.readFileSync(path.join(dir, f), "utf8")), meta = json("onnx/meta.json");
  const tokenizer = new Tokenizer(json("tokenizer/tokenizer.json"), json("tokenizer/tokenizer_config.json"));
  const encode = (t) => (t ? tokenizer.encode(t, { add_special_tokens: false }).ids : []);
  const built = layout(rowsOf(asked), encode(textOf(text)), encode, json("judith.json"), meta), { full, near } = masks(built, meta.window);
  const h = createHash("sha256");
  for (const a of [Int32Array.from(built.ids), Int32Array.from(built.pos), full, near]) h.update(new Uint8Array(a.buffer));
  return h.digest("hex");
};

for (const name of ["judith-v2-lite", "judith-ml-v2-lite"])
  test(`${name} answers as in Python`, { skip: !folder && "JUDITH_MODELS is not set" }, async () => {
    const model = await load(path.join(folder, name));
    for (const [i, c] of cases.filter((x) => x.model === name).entries()) {
      const asked = typeof c.questions === "string" ? questions(c.questions) : c.questions;
      const options = { separate: c.options.separate, minConfidence: c.options.min_confidence };
      const { answers, usage } = await model.predict(c.text, asked, options);
      assert.equal(inputHash(path.join(folder, name), c.text, asked), c.input, `case ${i}: another input than in Python`);
      near(answers, c.answers, `case ${i}`);
      if (c.options.separate)
        for (const k of Object.keys(asked)) assert.deepEqual((await model.predict(c.text, { [k]: asked[k] })).answers[k], answers[k]);
      assert.deepEqual(usage, c.usage);
    }
    await assert.rejects(model.predict(null, questions("email")), /no text/);
    await assert.rejects(model.predictBatch(["a", null], questions("email")), /no text/);
    const both = await Promise.all(["Hello", "I want my money back!"].map((t) => model.predict(t, questions("support"))));
    assert.deepEqual(await model.predictBatch(["Hello", "I want my money back!"], questions("support")), both);
    assert.deepEqual((await model.predict("x", {})).answers, {});
    await model.close();
  });
