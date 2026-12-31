// What both kinds share: pages answered from a fixed list, their frames taken, and the video made.
import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { promisify } from "node:util";

export const FPS = 30;
/** Where a page is served from, inside the browser only. */
export const PAGE_ORIGIN = "http://frames.localhost";
const LOAD_TIMEOUT_MS = 90_000;
const FRAME_TIMEOUT_MS = 60_000;
const JPEG_QUALITY = 95;

/** Something about what was asked for, not the machine: told to whoever asked, never retried. */
export class InputError extends Error {}

const CONTENT_TYPE = {
  ".html": "text/html",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".css": "text/css",
  ".json": "application/json",
  ".wasm": "application/wasm",
  ".woff2": "font/woff2",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".svg": "image/svg+xml",
};

/**
 * Answers a page's requests: `find` gives the file at a path of its own, `other` whatever else it
 * may have; everything else is refused.
 */
export async function serve(context, find, other) {
  await context.route("**/*", async (route) => {
    const url = new URL(route.request().url());
    if (url.protocol === "blob:" || url.protocol === "data:") return await route.continue();
    if (url.origin === PAGE_ORIGIN) {
      const file = find(decodeURIComponent(url.pathname.slice(1)));
      const body = file && (await fs.promises.readFile(file).catch(() => undefined));
      if (!body) return await route.fulfill({ status: 404, body: "" });
      const contentType = CONTENT_TYPE[path.extname(file).toLowerCase()] ?? "application/octet-stream";
      return await route.fulfill({ status: 200, body, contentType });
    }
    if (other && (await other(route, url))) return;
    await route.abort();
  });
}

/** `root/name`, or undefined when that is not inside `root`. */
export function inside(root, name) {
  const file = path.resolve(root, name);
  return file.startsWith(`${root}${path.sep}`) ? file : undefined;
}

/** `work`, given up after `ms`: timed here, as a page that is stuck runs no timers of its own. */
async function within(work, ms, error) {
  let timer;
  const late = new Promise((_, reject) => {
    timer = setTimeout(() => reject(error), ms);
  });
  work.catch(() => {});
  return await Promise.race([work, late]).finally(() => clearTimeout(timer));
}

/**
 * Opens a page and waits until it can draw. A page sets `window.ready` once it can, draws a moment
 * with `window.seek(seconds)`, and puts what went wrong in `window.problems`.
 */
export async function openPage(context, { data, late }) {
  await context.addInitScript((data) => Object.assign(window, { job: data, problems: [] }), data);
  const page = await context.newPage();
  await page.goto(`${PAGE_ORIGIN}/index.html`, { timeout: LOAD_TIMEOUT_MS });
  const ready = page.waitForFunction(() => window.ready || window.problems.length > 0, null, { timeout: 0 });
  await within(ready, LOAD_TIMEOUT_MS, late("It took too long to load"));
  return page;
}

/**
 * Draws the moment `time` and keeps it as `file`; `assertDrawn` throws when it is no good. With
 * `transparent`, what the page leaves empty is see-through (a PNG).
 */
export async function takeFrame(page, time, file, { assertDrawn, late, transparent }) {
  const error = late(`The frame at ${time.toFixed(2)} s took too long to draw`);
  await within(page.evaluate((time) => window.seek(time), time), FRAME_TIMEOUT_MS, error);
  await assertDrawn(page);
  const look = transparent ? { type: "png", omitBackground: true } : { type: "jpeg", quality: JPEG_QUALITY };
  const shot = page.screenshot({ path: file, ...look, timeout: 0 });
  await within(shot, FRAME_TIMEOUT_MS, error);
}

export const getFrameFile = (dir, frame, extension = "jpg") =>
  path.join(dir, `${String(frame).padStart(5, "0")}.${extension}`);

/** The frames in `dir` as an H.264 MP4 without sound. */
export async function encode(dir, output, signal) {
  await promisify(execFile)(
    "ffmpeg",
    [
      ["-nostdin", "-v", "error", "-y"],
      ["-framerate", String(FPS), "-i", path.join(dir, "%05d.jpg")],
      ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"],
      ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"],
      ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-threads", "8"],
      ["-movflags", "+faststart", output],
    ].flat(),
    { signal },
  );
  return output;
}

/** The PNG frames in `dir` as a VP9 WebM without sound that keeps what is see-through. */
export async function encodeTransparent(dir, output, signal) {
  await promisify(execFile)(
    "ffmpeg",
    [
      ["-nostdin", "-v", "error", "-y"],
      ["-framerate", String(FPS), "-i", path.join(dir, "%05d.png")],
      ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuva420p"],
      ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"],
      ["-c:v", "libvpx-vp9", "-crf", "22", "-b:v", "0", "-deadline", "good", "-cpu-used", "4"],
      ["-row-mt", "1", "-tile-columns", "2", "-threads", "8", "-auto-alt-ref", "0"],
      ["-metadata:s:v:0", "alpha_mode=1", output],
    ].flat(),
    { signal },
  );
  return output;
}
