// A three.js scene's page (../../three.mjs). The scene is a module, `scene.js`, whose default export
// is given the renderer and answers with the function that draws a moment of it.
import * as THREE from "three";

const { width, height, seconds, fps, files, transparent } = window.job;
const fail = (error) => {
  const said = error instanceof Error ? `${error.name}: ${error.message}` : String(error?.message ?? error);
  window.problems.push(said.slice(0, 1000));
};
window.addEventListener("error", (event) => fail(event.error ?? event.message ?? "It could not be loaded"));
window.addEventListener("unhandledrejection", (event) => fail(event.reason));

try {
  if (transparent) document.documentElement.classList.add("transparent");
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, alpha: transparent });
  renderer.setPixelRatio(1);
  renderer.setSize(width, height);
  document.body.append(renderer.domElement);
  renderer.domElement.addEventListener("webglcontextlost", () =>
    fail("The scene needs more graphics memory than there is"),
  );
  renderer.debug.onShaderError = (gl, program, vertex, fragment) =>
    fail(`A shader did not compile: ${gl.getShaderInfoLog(fragment) || gl.getShaderInfoLog(vertex) || gl.getProgramInfoLog(program)}`);

  await document.fonts.load('16px "DM Sans"').catch(() => {});
  const { default: build } = await import("./scene.js");
  if (typeof build !== "function") throw new Error("The script has to export a function as its default");
  const draw = await build({ THREE, renderer, width, height, seconds, fps, files });
  if (typeof draw !== "function") throw new Error("The script's function has to return the function that draws a frame");
  const gl = renderer.getContext();
  window.seek = async (time) => {
    try {
      await draw(time);
      // Drawn, not only asked for: the picture is taken next.
      gl.finish();
    } catch (error) {
      fail(error);
    }
  };
  window.ready = true;
} catch (error) {
  fail(error);
}
