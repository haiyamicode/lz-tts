// The gpu-render engine's child process (src/api/gpu_render.py):
//
//   node render.mjs --check [gpu]     which way Chrome draws on the card here, as one JSON line
//   node render.mjs <job.json>        { kind: "map" | "three", request, dir, way, gpu, pages }
//
// A job writes a JSON line for each step ({ stage, done, total }), then { path } or
// { error, input }: `input` when what was asked for is at fault. SIGTERM cancels it.
import fs from "node:fs";
import { check } from "./chrome.mjs";
import { InputError } from "./frames.mjs";
import { renderMap } from "./map.mjs";
import { renderThree } from "./three.mjs";

const say = (line) => fs.writeSync(1, `${JSON.stringify(line)}\n`);
const [, , first, second] = process.argv;

if (first === "--check") {
  try {
    say(await check(second));
  } catch (error) {
    say({ way: null, said: { chrome: error.message } });
  }
  process.exit(0);
}

const abort = new AbortController();
process.on("SIGTERM", () => abort.abort(new Error("cancelled")));
const { kind, request, dir, ...options } = JSON.parse(fs.readFileSync(first, "utf8"));
const RENDER = { map: renderMap, three: renderThree };
let last = 0;
const report = (stage, done, total) => {
  if (done < total && Date.now() - last < 500) return;
  last = Date.now();
  say({ stage, done, total });
};
try {
  const path = await RENDER[kind](request, dir, { ...options, signal: abort.signal, report });
  say({ path });
  process.exit(0);
} catch (error) {
  say({ error: String(error.message).slice(0, 2000), input: error instanceof InputError });
  process.exit(1);
}
