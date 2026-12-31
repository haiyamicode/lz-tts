// Headless Chrome on the graphics card, shut in by chrome.sh. Which way of reaching the card works
// depends on the machine, so each is tried (render.mjs --check) and the first that draws on it kept.
import { execFile, execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { chromium } from "playwright-core";

const DIR = import.meta.dirname;
const EGL_VENDORS = ["/usr/share/glvnd/egl_vendor.d", "/etc/glvnd/egl_vendor.d"];
const NVIDIA_EGL_FILE = path.join(DIR, "10_nvidia.json");
const ON_EGL = ["--use-gl=angle", "--use-angle=gl-egl"];
const COMMON = [
  "--ignore-gpu-blocklist",
  "--enable-gpu",
  "--disable-software-rasterizer",
  // Pages reach nothing by themselves: every request is answered by render.mjs. The sandbox has no
  // network either; these hold where there is no bubblewrap.
  "--host-resolver-rules=MAP * ~NOTFOUND",
  "--proxy-server=127.0.0.1:9",
  "--proxy-bypass-list=<-loopback>",
  "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
];

const vendor = (name) =>
  EGL_VENDORS.map((dir) => path.join(dir, name)).find((file) => fs.existsSync(file));

/** The ways to the card, best first. */
export const WAYS = {
  // NVIDIA's own driver: a Linux host.
  nvidia: () => ({
    args: ON_EGL,
    env: { __EGL_VENDOR_LIBRARY_FILENAMES: vendor("10_nvidia.json") ?? NVIDIA_EGL_FILE },
  }),
  // Windows' driver through Mesa: a container in WSL2, where the card is /dev/dxg.
  d3d12: () => ({
    args: ON_EGL,
    env: {
      __EGL_VENDOR_LIBRARY_FILENAMES: vendor("50_mesa.json") ?? "",
      GALLIUM_DRIVER: "d3d12",
      MESA_D3D12_DEFAULT_ADAPTER_NAME: "NVIDIA",
      LD_LIBRARY_PATH: "/usr/lib/wsl/lib",
    },
  }),
  vulkan: () => ({ args: ["--use-angle=vulkan", "--enable-features=Vulkan"], env: {} }),
};

export function findChrome() {
  const root = path.join(DIR, ".chrome/chrome-headless-shell");
  const [version] = fs.existsSync(root) ? fs.readdirSync(root) : [];
  if (!version) throw new Error("Chrome is not installed: npm run chrome in src/gpu_render");
  return path.join(root, version, "chrome-headless-shell-linux64/chrome-headless-shell");
}

/** The device files of the card to draw on: `gpu` is its PCI-order index (or UUID), as in CUDA. */
function findDevices(gpu) {
  const shared = ["/dev/nvidiactl", "/dev/nvidia-modeset", "/dev/dxg"];
  try {
    const args = ["--query-gpu=pci.bus_id", "--format=csv,noheader", ...(gpu ? ["-i", gpu] : [])];
    const [bus] = execFileSync("nvidia-smi", args, { encoding: "utf8" }).trim().split("\n");
    // nvidia-smi writes the PCI domain in eight digits, /proc in four.
    const id = bus.trim().toLowerCase().replace(/^0000(?=[0-9a-f]{4}:)/, "");
    const card = fs.readFileSync(`/proc/driver/nvidia/gpus/${id}/information`, "utf8");
    const minor = /Device Minor:\s*(\d+)/.exec(card)?.[1];
    if (minor !== undefined) return [`/dev/nvidia${minor}`, ...shared];
  } catch {
    // WSL2 has no /proc/driver/nvidia: its one device is /dev/dxg.
  }
  return shared;
}

/** "bwrap" where this machine lets us make namespaces, else "user" (root only), else an error. */
function findSandbox() {
  try {
    const probe = ["--unshare-all", "--ro-bind", "/", "/", "--proc", "/proc", "true"];
    execFileSync("bwrap", probe, { stdio: "pipe" });
    return "bwrap";
  } catch (error) {
    if (process.getuid() === 0) return "user";
    throw new Error(`No sandbox to run Chrome in: bwrap failed: ${error.stderr || error.message}`);
  }
}

let machine;
const describeMachine = (gpu) => {
  machine ??= { sandbox: findSandbox(), devices: findDevices(gpu), chrome: findChrome() };
  return machine;
};

/** Opens a browser that draws the `way` it is told; closed when `signal` aborts. */
export async function openBrowser({ way, gpu, signal }) {
  const { args, env } = WAYS[way]();
  const { sandbox, devices, chrome } = describeMachine(gpu);
  signal?.throwIfAborted();
  const browser = await chromium.launch({
    executablePath: path.join(DIR, "chrome.sh"),
    args: [...COMMON, ...args],
    env: {
      PATH: process.env.PATH,
      ...env,
      GPU_RENDER_CHROME: chrome,
      GPU_RENDER_SANDBOX: sandbox,
      GPU_RENDER_DEVICES: devices.join(" "),
    },
    timeout: 30_000,
  });
  const close = () => void browser.close().catch(() => {});
  signal?.addEventListener("abort", close, { once: true });
  if (signal?.aborted) close();
  return browser;
}

/** What Chrome says draws its 3D on this page. */
const readCard = (page) =>
  page.evaluate(() => {
    const gl = document.createElement("canvas").getContext("webgl2");
    const info = gl?.getExtension("WEBGL_debug_renderer_info");
    return info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : null;
  });

/** Finds the way that draws on the card: `{ way, card, sandbox }`, or what each one said instead. */
export async function check(gpu) {
  const said = {};
  for (const way of Object.keys(WAYS)) {
    let browser;
    try {
      browser = await openBrowser({ way, gpu });
      const page = await browser.newPage();
      const card = await readCard(page);
      if (card && /NVIDIA|D3D12/i.test(card) && !/SwiftShader|llvmpipe|Basic Render/i.test(card)) {
        return { way, card, sandbox: machine.sandbox };
      }
      said[way] = card ?? "no WebGL";
    } catch (error) {
      said[way] = String(error.message).replace(/\s+/g, " ").slice(0, 600);
    } finally {
      await browser?.close().catch(() => {});
    }
  }
  return { way: null, said, machine: await describe() };
}

/** What a machine that cannot draw has, for its log. */
async function describe() {
  const script =
    "id -u; uname -r; ls /dev | grep -E 'nvidia|dxg|dri' | tr '\\n' ' '; echo; " +
    "ls /usr/lib/wsl/lib /usr/lib/wsl/drivers 2>&1 | tr '\\n' ' ' | cut -c1-600; echo; " +
    "ldconfig -p | grep -oE 'lib(EGL_nvidia|EGL_mesa|GLX_nvidia|d3d12|d3d12core|dxcore|nvidia-[a-z-]+)[^ ]*' | sort -u | tr '\\n' ' '; echo; " +
    "find / -xdev -name 'libnvwgf2umx*' -o -xdev -name 'libd3d12*' 2>/dev/null | head -5; mount | grep -iE 'wsl|dxg|nvidia' | cut -c1-160 | head -10";
  return await new Promise((resolve) =>
    execFile("sh", ["-c", script], { timeout: 20_000 }, (_, out) => resolve(out.trim())),
  );
}
