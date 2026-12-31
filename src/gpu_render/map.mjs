// Map animations: MapLibre draws OpenStreetMap's data, as OpenFreeMap serves it, a frame at a time.
// Each frame is taken once everything in it has loaded, so a slow answer makes a render slower, never
// a hole in the map; one that never comes fails the render.
import fs from "node:fs";
import path from "node:path";
import { openBrowser } from "./chrome.mjs";
import { encode, FPS, getFrameFile, openPage, serve, takeFrame } from "./frames.mjs";

const DIR = import.meta.dirname;
const PAGE_DIR = path.join(DIR, "pages/map");
const MAPLIBRE_DIR = path.join(DIR, "node_modules/maplibre-gl/dist");
const TILES_ORIGIN = "https://tiles.openfreemap.org";
const TILES_URL = `${TILES_ORIGIN}/planet`;
/** The credit the map's data is used under (openfreemap.org, openstreetmap.org/copyright). */
const MAP_CREDIT = "OpenFreeMap © OpenMapTiles · Data from OpenStreetMap";
/** Map files fetched at once, and tries at each. */
const PARALLEL_FETCHES = 8;
const FETCH_TRIES = 4;
const FETCH_TIMEOUT_MS = 20_000;
/** The map files kept while a render goes on: its pages ask for the same ones. */
const CACHE_BYTES = 256 * 1024 * 1024;

/** The map service's files, each fetched once however many pages ask for it, the latest kept. */
class MapFiles {
  files = new Map();
  loading = new Map();
  waiting = [];
  bytes = 0;
  active = 0;

  async get(url) {
    const kept = this.files.get(url);
    if (kept) {
      // Read again: the last to go.
      this.files.delete(url);
      this.files.set(url, kept);
      return kept;
    }
    const loading = this.loading.get(url) ?? this.load(url);
    this.loading.set(url, loading);
    return await loading;
  }

  async load(url) {
    try {
      if (this.active >= PARALLEL_FETCHES) {
        await new Promise((resolve) => this.waiting.push(resolve));
      } else this.active++;
      try {
        const file = await fetchMapFile(url);
        this.keep(url, file);
        return file;
      } finally {
        const next = this.waiting.shift();
        if (next) next();
        else this.active--;
      }
    } finally {
      this.loading.delete(url);
    }
  }

  keep(url, file) {
    this.bytes += file.body.length - (this.files.get(url)?.body.length ?? 0);
    this.files.delete(url);
    this.files.set(url, file);
    for (const [oldest, { body }] of this.files) {
      if (this.bytes <= CACHE_BYTES) break;
      this.files.delete(oldest);
      this.bytes -= body.length;
    }
  }
}

const mapFiles = new MapFiles();

async function fetchMapFile(url) {
  for (let attempt = 1; ; attempt++) {
    try {
      const response = await fetch(url, { signal: AbortSignal.timeout(FETCH_TIMEOUT_MS) });
      // Open sea and the like: a tile with nothing in it.
      const empty = response.status === 204 || response.status === 404;
      if (!response.ok && !empty) throw new Error(`answered ${response.status}`);
      return {
        body: empty ? Buffer.alloc(0) : Buffer.from(await response.arrayBuffer()),
        contentType: response.headers.get("content-type") ?? "application/octet-stream",
      };
    } catch (error) {
      if (attempt >= FETCH_TRIES) {
        throw new Error(`The map file ${url} could not be fetched: ${error.message}`);
      }
      await new Promise((resolve) => setTimeout(resolve, 500 * 2 ** attempt));
    }
  }
}

const FILES = {
  "index.html": PAGE_DIR,
  "scene.js": PAGE_DIR,
  "maplibre-gl.mjs": MAPLIBRE_DIR,
  "maplibre-gl-worker.mjs": MAPLIBRE_DIR,
  "maplibre-gl.css": MAPLIBRE_DIR,
  "DMSans.woff2": path.join(DIR, "fonts"),
};
const find = (name) => (Object.hasOwn(FILES, name) ? path.join(FILES[name], name) : undefined);

/** `pages`: browsers taking frames side by side, each its own stretch of the video. */
export async function renderMap(request, dir, { way, gpu, pages = 2, signal, report }) {
  const { width, height } = request;
  const total = Math.round(request.seconds * FPS);
  const frames = path.join(dir, "frames");
  await fs.promises.mkdir(frames, { recursive: true });
  // Stretches short enough that no page is left with the slow half of the video to itself.
  const stretch = Math.max(10, Math.ceil(total / (pages * 4)));
  const starts = Array.from({ length: Math.ceil(total / stretch) }, (_, i) => i * stretch);
  const stop = new AbortController();
  const stopped = signal ? AbortSignal.any([signal, stop.signal]) : stop.signal;
  let failure;
  let done = 0;
  const late = (message) => failure ?? new Error(message);
  const assertDrawn = async (page) => {
    if (failure) throw failure;
    const problems = await page.evaluate(() => window.problems);
    if (problems.length) throw new Error(`The map could not be drawn: ${problems[0]}`);
  };
  const fromMapService = async (route, url) => {
    if (url.origin !== TILES_ORIGIN) return false;
    try {
      const { body, contentType } = await mapFiles.get(url.href);
      const headers = { "access-control-allow-origin": "*" };
      await route.fulfill({ status: 200, body, contentType, headers });
    } catch (error) {
      failure ??= error;
      await route.abort().catch(() => {});
    }
    return true;
  };
  /** One page, in a browser of its own: the pages of one browser all wait on its one GPU process. */
  const takeFrames = async () => {
    const browser = await openBrowser({ way, gpu, signal: stopped });
    try {
      const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 1 });
      await serve(context, find, fromMapService);
      const data = { ...request, credit: MAP_CREDIT, smoothEdges: true, tiles: TILES_URL };
      const page = await openPage(context, { data, late });
      await assertDrawn(page);
      for (let start = starts.shift(); start !== undefined; start = starts.shift()) {
        for (let frame = start; frame < Math.min(total, start + stretch); frame++) {
          await takeFrame(page, frame / FPS, getFrameFile(frames, frame), { assertDrawn, late });
          report("rendering", ++done, total);
        }
      }
    } finally {
      await browser.close().catch(() => {});
    }
  };
  // Every page is waited for, so none is left opening a browser behind one that failed.
  await Promise.all(
    Array.from({ length: Math.min(pages, starts.length) }, () =>
      takeFrames().catch((error) => {
        failure ??= error;
        starts.length = 0;
        stop.abort();
      }),
    ),
  );
  signal?.throwIfAborted();
  if (failure) throw failure;
  return await encode(frames, path.join(dir, "video.mp4"), signal);
}
