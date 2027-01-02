// What needs no model.
import assert from "node:assert/strict";
import { test } from "node:test";
import { questions } from "../src/index.mjs";
import { isBlank, rowsOf, textOf } from "../src/model.mjs";

test("JSON is written as Python writes it", () => {
  assert.equal(textOf({ a: "x\n\"y\" é 😀", b: [1, null, true], c: {}, d: [] }), '{"a": "x\\n\\"y\\" é 😀", "b": [1, null, true], "c": {}, "d": []}');
  assert.equal(textOf("as it is"), "as it is");
  assert.equal(textOf({ at: new Date(0), no: undefined }), '{"at": "1970-01-01T00:00:00.000Z"}');
  for (const bad of [null, undefined, () => 1]) assert.throws(() => textOf(bad), TypeError);
});

test("what counts as nothing to read", () => {
  for (const x of ["", " \n", {}, [], { subject: "", body: null }, { a: [" "] }]) assert.equal(isBlank(x), true);
  for (const x of ["a", "👍", 0, false, { subject: "", n: 0 }, new Date(0)]) assert.equal(isBlank(x), false);
});

test("options can be a list", () => {
  const q = (criteria) => rowsOf({ q: { type: "choice", instructions: "x", criteria } })[0];
  assert.deepEqual(q(["a", "b"]), q({ a: "", b: "" }));
  assert.deepEqual(q({ a: "one", b: "" }).texts, ["a: one", "b"]);
});

test("a wrong question is named", () => {
  const ok = { type: "choice", instructions: "x" };
  for (const q of ["spam?", null, { instructions: "x" }, { ...ok, type: "rank" }, ok, { ...ok, criteria: "a, b" }, { ...ok, criteria: [] },
    { ...ok, criteria: ["a", "a"] }, { ...ok, criteria: ["a", null] }, { type: "noul" }, { type: "noul", instructions: " " },
    { type: "noul", instructions: "x", criteria: ["a", "b"] }, { type: "noul", instructions: "x", criteria: { true: "a" } },
    { type: "score", instructions: "x", criteria: { a: "b" } }])
    assert.throws(() => rowsOf({ mine: q }), { name: "TypeError", message: /^question "mine": / });
  assert.throws(() => rowsOf([ok]), TypeError);
});

test("ready-made questions are copies", () => {
  const q = questions("email");
  q.spam.instructions = "changed";
  assert.notEqual(questions("email").spam.instructions, "changed");
  assert.throws(() => questions("nothing"), /email, support/);
  assert.throws(() => questions("toString"), RangeError);
});
