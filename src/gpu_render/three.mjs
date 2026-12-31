// A three.js scene to video. One page takes every frame in order, so a scene may carry something
// (physics, particles) from one frame to the next.
import fs from "node:fs";
import path from "node:path";
import { openBrowser } from "./chrome.mjs";
import { encode, FPS, getFrameFile, InputError, inside, openPage, serve, takeFrame } from "./frames.mjs";

const DIR = import.meta.dirname;
const THREE_DIR = path.join(DIR, "node_modules/three");
const PAGE_DIR = path.join(DIR, "pages/three");

/** `request.files` maps the names the script knows its files by to where they are on disk. */
export async function renderThree(request, dir, { way, gpu, signal, report }) {
  const { width, height, seconds, files = {} } = request;
  const total = Math.max(1, Math.round(seconds * FPS));
  const script = path.join(dir, "scene.js");
  await fs.promises.writeFile(script, request.script);
  const frames = path.join(dir, "frames");
  await fs.promises.mkdir(frames, { recursive: true });

  const own = {
    "index.html": path.join(PAGE_DIR, "index.html"),
    "stage.js": path.join(PAGE_DIR, "stage.js"),
    "scene.js": script,
    "DMSans.woff2": path.join(DIR, "fonts/DMSans.woff2"),
  };
  const find = (name) => {
    if (Object.hasOwn(own, name)) return own[name];
    if (name.startsWith("files/")) {
      const file = name.slice("files/".length);
      return Object.hasOwn(files, file) ? files[file] : undefined;
    }
    return name.startsWith("three/") ? inside(THREE_DIR, name.slice("three/".length)) : undefined;
  };
  const browser = await openBrowser({ way, gpu, signal });
  try {
    const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 1 });
    await serve(context, find);
    const late = (message) => new InputError(`The scene failed: ${message}`);
    const assertDrawn = async (page) => {
      const problems = await page.evaluate(() => window.problems);
      if (problems.length) throw new InputError(`The scene failed: ${problems[0]}`);
    };
    const urls = Object.fromEntries(
      Object.keys(files).map((name) => [name, `./files/${encodeURIComponent(name)}`]),
    );
    const page = await openPage(context, { data: { width, height, seconds, fps: FPS, files: urls }, late });
    await assertDrawn(page);
    for (let frame = 0; frame < total; frame++) {
      await takeFrame(page, frame / FPS, getFrameFile(frames, frame), { assertDrawn, late });
      report("rendering", frame + 1, total);
    }
  } finally {
    await browser.close().catch(() => {});
  }
  signal?.throwIfAborted();
  return await encode(frames, path.join(dir, "video.mp4"), signal);
}
