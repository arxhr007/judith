// A model from Hugging Face, once: into ROOT/NAME/COMMIT, checked against the checksum in its judith.json.
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";

const HOST = "https://huggingface.co";
export const FILES = ["judith.json", "onnx/meta.json", "onnx/head.npz", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json", "onnx/encoder.onnx"];

async function get(url) {
  let r;
  try {
    r = await fetch(url);
  } catch (e) {
    throw new Error(`no connection to ${HOST}`, { cause: e });
  }
  if (!r.ok) throw new Error(`Hugging Face answered ${r.status} for ${url}`);
  return r;
}

export async function download(model, { root, revision = "main", onProgress }) {
  const home = path.join(root, model.replace("/", "--")), ref = path.join(home, `${encodeURIComponent(revision)}.ref`);
  let info;
  try {
    info = await (await get(`${HOST}/api/models/${model}/revision/${encodeURIComponent(revision)}?blobs=true`)).json();
  } catch (e) {                                 // offline: what was downloaded before still works
    const last = fs.existsSync(ref) && path.join(home, fs.readFileSync(ref, "utf8"));
    if (last && fs.existsSync(last)) return last;
    throw new Error(`cannot download ${model}: ${e.message}`, { cause: e });
  }
  if (!/^[0-9a-f]{40}$/.test(info.sha)) throw new Error("Hugging Face gave no commit for this model");
  const dir = path.join(home, info.sha), sizes = Object.fromEntries(info.siblings.map((f) => [f.rfilename, f.size ?? 0]));
  const done = () => (fs.writeFileSync(ref, info.sha), dir);
  if (fs.existsSync(dir)) return done();
  const missing = FILES.find((f) => !(f in sizes));
  if (missing) throw new Error(`${model} has no ${missing}: this package runs the lite models, such as arxhr007/judith-v2-lite`);
  const total = FILES.reduce((s, f) => s + sizes[f], 0);
  fs.mkdirSync(home, { recursive: true });
  const part = fs.mkdtempSync(path.join(home, "part-"));          // under its own name until it is complete
  try {
    let loaded = 0;
    for (const f of FILES) {
      const r = await get(`${HOST}/${model}/resolve/${info.sha}/${f}`), to = path.join(part, f);
      fs.mkdirSync(path.dirname(to), { recursive: true });
      const out = await fs.promises.open(to, "w");
      try {
        for await (const chunk of r.body) {
          await out.writeFile(chunk);
          onProgress?.({ loaded: (loaded += chunk.length), total });
        }
      } finally {
        await out.close();
      }
      if (sizes[f] && fs.statSync(to).size !== sizes[f]) throw new Error(`the download of ${f} stopped early; try again`);
    }
    const all = createHash("sha256");
    for (const f of ["onnx/encoder.onnx", "onnx/head.npz"]) for await (const chunk of fs.createReadStream(path.join(part, f))) all.update(chunk);
    if (all.digest("hex") !== JSON.parse(fs.readFileSync(path.join(part, "judith.json"), "utf8")).weights_sha256)
      throw new Error("the downloaded model does not match its checksum; try again");
    try {
      fs.renameSync(part, dir);
    } catch (e) {
      if (!fs.existsSync(dir)) throw e;         // another process was faster
    }
    return done();
  } finally {
    fs.rmSync(part, { recursive: true, force: true });
  }
}
