// A map animation's page (../../map.mjs): draws `window.job` at any moment it
// is asked for with `window.seek(seconds)`, the same picture every time, so frames can be taken
// in any order and by several pages at once.
import * as maplibre from "./maplibre-gl.mjs";

maplibre.setWorkerUrl(new URL("./maplibre-gl-worker.mjs", location.href).href);

const {
  stops,
  seconds,
  width,
  height,
  style: styleName,
  color,
  route,
  credit,
  tiles,
  smoothEdges,
} = window.job;

const THEMES = {
  dark: {
    space: "radial-gradient(circle at 50% 50%, #12305a 0, #081428 48%, #040914 100%)",
    land: "#2a4d7c",
    nature: "#2c5285",
    ice: "#5f83b5",
    water: "#0a1a33",
    minor: "#35557f",
    major: "#4a74a8",
    motorway: "#d9973a",
    border: "#7fa6d6",
    buildings: ["#2c4a73", "#4c79b3", "#8fc0f5"],
    text: "#ffffff",
    halo: "0 2px 10px #000a",
    credit: "#ffffffc4",
    creditHalo: "0 1px 3px #000",
  },
  light: {
    space: "radial-gradient(circle at 50% 50%, #ffffff 0, #dbe9f6 55%, #b9d2ea 100%)",
    land: "#f4f1ea",
    nature: "#dcebd0",
    ice: "#ffffff",
    water: "#a9d3ee",
    minor: "#ffffff",
    major: "#ffe9b8",
    motorway: "#f7b955",
    border: "#9a8fa8",
    buildings: ["#e4ddd0", "#d3c9ba", "#bfb4a5"],
    text: "#16202e",
    halo: "0 0 6px #fff, 0 0 12px #fff",
    credit: "#16202ed0",
    creditHalo: "0 0 4px #fff",
  },
};
const theme = THEMES[styleName];

/** Everything is drawn for a 720p frame and scaled to the one asked for. */
const scale = Math.min(width, height) / 720;
const scaleZoom = Math.log2(scale);
const RAD = Math.PI / 180;
const clamp = (x, low = 0, high = 1) => Math.min(high, Math.max(low, x));
const mix = (a, b, k) => a + (b - a) * k;
const ease = (x) => (x < 0.5 ? 4 * x ** 3 : 1 - (-2 * x + 2) ** 3 / 2);
const smooth = (x) => x * x * (3 - 2 * x);

// --- Where the route goes: the great circle of each leg, its longitudes unbroken over the 180th ---

const toVector = ([lng, lat]) => [
  Math.cos(lat * RAD) * Math.cos(lng * RAD),
  Math.cos(lat * RAD) * Math.sin(lng * RAD),
  Math.sin(lat * RAD),
];
const angle = (a, b) => {
  const [p, q] = [toVector(a), toVector(b)];
  return Math.acos(clamp(p[0] * q[0] + p[1] * q[1] + p[2] * q[2], -1, 1));
};
const near = (lng, reference) => lng + 360 * Math.round((reference - lng) / 360);

const points = [];
for (const { lng, lat } of stops) {
  points.push([points.length ? near(lng, points[points.length - 1][0]) : lng, lat]);
}
const LEG_POINTS = 128;
const legs = points.slice(1).map((to, i) => {
  const from = points[i];
  const distance = angle(from, to);
  const [p, q] = [toVector(from), toVector(to)];
  const at = (k) => {
    // Two points as good as together, or opposite each other, have no one great circle.
    if (distance < 1e-6 || Math.PI - distance < 1e-3) {
      return [mix(from[0], to[0], k), mix(from[1], to[1], k)];
    }
    const a = Math.sin((1 - k) * distance) / Math.sin(distance);
    const b = Math.sin(k * distance) / Math.sin(distance);
    const [x, y, z] = p.map((v, n) => v * a + q[n] * b);
    const lng = near(Math.atan2(y, x) / RAD, mix(from[0], to[0], k));
    return [lng, Math.asin(clamp(z, -1, 1)) / RAD];
  };
  return { distance, at };
});
const legLine = (leg, k) => ({
  type: "Feature",
  properties: {},
  geometry: {
    type: "LineString",
    coordinates: Array.from({ length: LEG_POINTS + 1 }, (_, n) => leg.at((k * n) / LEG_POINTS)),
  },
});

// --- The camera's moves, cut to the video's length ---

/** The whole globe in view. */
const GLOBE_ZOOM = 2.5;
/** Zooms are kept as seen from the equator: the same number is the same height at any latitude. */
const toHeight = (zoom, lat) => zoom - Math.log2(Math.cos(clamp(lat, -85, 85) * RAD));
const legZoom = (leg) => {
  const degrees = Math.max(leg.distance / RAD, 0.002);
  const shape = Math.min(width, height * 1.4) / Math.min(width, height);
  return clamp(Math.log2((360 * 720 * shape) / (512 * degrees * 2.1)), GLOBE_ZOOM - 0.2, 15);
};

const moves = [];
let zoom = GLOBE_ZOOM;
const add = (weight, move) => {
  moves.push({ weight, from: zoom, to: zoom, stop: 0, ...move });
  zoom = moves[moves.length - 1].to;
};
const zoomWeight = (to) => 0.4 + 0.34 * Math.abs(to - zoom);
add(1.1, { kind: "hold", stop: 0 });
legs.forEach((leg, i) => {
  const travel = legZoom(leg);
  if (Math.abs(travel - zoom) > 1.5) add(zoomWeight(travel), { kind: "zoom", stop: i, to: travel });
  add(3 + Math.min(1.5, leg.distance), { kind: "leg", stop: i, leg: i, to: travel });
  const asked = stops[i + 1].zoom;
  if (i + 1 < legs.length) {
    if (asked === undefined) return add(0.35, { kind: "hold", stop: i + 1 });
    const to = toHeight(asked, stops[i + 1].lat);
    add(zoomWeight(to), { kind: "zoom", stop: i + 1, to });
    add(1.2, { kind: "stay", stop: i + 1 });
  }
});
const lastStop = stops.length - 1;
const lastZoom = toHeight(stops[lastStop].zoom ?? 15, stops[lastStop].lat);
add(zoomWeight(lastZoom), { kind: "zoom", stop: lastStop, to: lastZoom, final: true });
add(2, { kind: "stay", stop: lastStop, final: true });
const unit = seconds / moves.reduce((sum, move) => sum + move.weight, 0);
let clock = 0;
let bearing = 0;
/** Degrees a second the camera circles a place it has come down to, and how long it takes to start. */
const ORBIT = 7;
const ORBIT_START = 0.8;
const orbited = (s) => ORBIT * (s < ORBIT_START ? s ** 2 / (2 * ORBIT_START) : s - ORBIT_START / 2);
for (const move of moves) {
  move.start = clock;
  move.length = move.weight * unit;
  clock += move.length;
  move.bearing = bearing;
  if (move.kind === "stay" && move.from > 8) bearing += orbited(move.length);
  else if (move.kind === "zoom") bearing = move.to > 8 ? 30 : 0;
  move.bearingEnd = bearing;
}
/** When each stop is reached: its pin shows from then on. */
const reached = stops.map((_, i) => {
  if (i === 0) return 0.25;
  const move = moves.find(({ leg }) => leg === i - 1);
  return move.start + move.length * 0.9;
});

function getCamera(time) {
  const move = moves.findLast(({ start }) => start <= time) ?? moves[0];
  const passed = clamp(time - move.start, 0, move.length);
  const k = ease(move.length ? passed / move.length : 1);
  const center = move.leg === undefined ? points[move.stop] : legs[move.leg].at(k);
  const height = mix(move.from, move.to, k);
  return {
    move,
    center,
    height,
    // How much of each leg is drawn.
    drawn: legs.map((_, i) => {
      const leg = moves.find((other) => other.leg === i);
      return time < leg.start ? 0 : move === leg ? k : 1;
    }),
    zoom: height + Math.log2(Math.cos(clamp(center[1], -85, 85) * RAD)) + scaleZoom,
    pitch: 60 * smooth(clamp((height - 9.5) / 5)),
    bearing:
      move.kind === "stay" && move.from > 8
        ? move.bearing + orbited(passed)
        : mix(move.bearing, move.bearingEnd, k),
  };
}

// --- What the map looks like ---

const wide = (...zooms) => [
  "interpolate",
  ["exponential", 1.5],
  ["zoom"],
  ...zooms.flatMap(([at, size]) => [at + scaleZoom, size * scale]),
];
const vector = (id, type, layer, paint, more = {}) => ({
  id,
  type,
  source: "world",
  "source-layer": layer,
  paint,
  ...more,
});
const roads = (classes) => ["match", ["get", "class"], classes, true, false];
const heightOf = (name, fallback) => ["coalesce", ["get", name], fallback];
const rising = (value) => [
  "interpolate",
  ["linear"],
  ["zoom"],
  13.2 + scaleZoom,
  0,
  14.6 + scaleZoom,
  value,
];
const round = { "line-cap": "round", "line-join": "round" };

const style = {
  version: 8,
  projection: { type: "globe" },
  sky: { "atmosphere-blend": ["interpolate", ["linear"], ["zoom"], 0, 1, 5, 0.8, 7, 0] },
  sources: {
    world: { type: "vector", url: tiles },
    route: { type: "geojson", data: { type: "FeatureCollection", features: [] }, tolerance: 0 },
  },
  layers: [
    { id: "land", type: "background", paint: { "background-color": theme.land } },
    vector(
      "ice",
      "fill",
      "landcover",
      { "fill-color": theme.ice },
      {
        filter: ["==", ["get", "class"], "ice"],
      },
    ),
    vector(
      "nature",
      "fill",
      "landcover",
      { "fill-color": theme.nature },
      {
        filter: ["match", ["get", "class"], ["wood", "grass"], true, false],
      },
    ),
    vector("parks", "fill", "park", { "fill-color": theme.nature }, { minzoom: 9 }),
    vector(
      "water",
      "fill",
      "water",
      { "fill-color": theme.water },
      {
        filter: ["!=", ["get", "brunnel"], "tunnel"],
      },
    ),
    vector(
      "rivers",
      "line",
      "waterway",
      { "line-color": theme.water, "line-width": wide([8, 0.6], [16, 6]) },
      {
        minzoom: 7,
        layout: round,
      },
    ),
    vector(
      "minor",
      "line",
      "transportation",
      { "line-color": theme.minor, "line-width": wide([12, 0.5], [15, 4], [18, 18]) },
      {
        minzoom: 12,
        layout: round,
        filter: roads(["minor", "service", "tertiary"]),
      },
    ),
    vector(
      "major",
      "line",
      "transportation",
      { "line-color": theme.major, "line-width": wide([7, 0.5], [12, 2], [15, 8], [18, 28]) },
      {
        minzoom: 7,
        layout: round,
        filter: roads(["primary", "secondary", "trunk"]),
      },
    ),
    vector(
      "motorway",
      "line",
      "transportation",
      { "line-color": theme.motorway, "line-width": wide([5, 0.6], [9, 2], [15, 11], [18, 34]) },
      {
        minzoom: 5,
        layout: round,
        filter: roads(["motorway"]),
      },
    ),
    vector(
      "borders",
      "line",
      "boundary",
      { "line-color": theme.border, "line-width": wide([1, 0.7], [6, 1.6], [12, 3]) },
      {
        layout: round,
        filter: ["all", ["==", ["get", "admin_level"], 2], ["!=", ["get", "maritime"], 1]],
      },
    ),
    {
      id: "route-glow",
      type: "line",
      source: "route",
      layout: round,
      paint: { "line-color": color, "line-width": 16 * scale, "line-blur": 14 * scale },
    },
    {
      id: "route",
      type: "line",
      source: "route",
      layout: round,
      paint: { "line-color": color, "line-width": 4.5 * scale },
    },
    vector(
      "buildings",
      "fill-extrusion",
      "building",
      {
        "fill-extrusion-color": [
          "interpolate",
          ["linear"],
          heightOf("render_height", 5),
          0,
          theme.buildings[0],
          60,
          theme.buildings[1],
          200,
          theme.buildings[2],
        ],
        "fill-extrusion-height": rising(heightOf("render_height", 5)),
        "fill-extrusion-base": rising(heightOf("render_min_height", 0)),
        "fill-extrusion-opacity": 0.95,
      },
      { minzoom: 13, filter: ["!=", ["get", "hide_3d"], true] },
    ),
  ],
};

// --- The page ---

const isBeyondLatin = (char) => {
  const code = char.codePointAt(0);
  return code > 0x17f && (code < 0x2000 || code > 0x206f);
};
const stage = document.getElementById("stage");
stage.style.background = theme.space;
const creditLine = document.getElementById("credit");
creditLine.textContent = credit;
Object.assign(creditLine.style, {
  right: `${12 * scale}px`,
  bottom: `${10 * scale}px`,
  fontSize: `${13 * scale}px`,
  color: theme.credit,
  textShadow: theme.creditHalo,
});
const pins = stops.map(({ label }) => {
  const pin = document.createElement("div");
  pin.className = "pin";
  const dot = document.createElement("i");
  Object.assign(dot.style, {
    width: `${15 * scale}px`,
    height: `${15 * scale}px`,
    background: color,
    boxShadow: `0 0 0 ${5 * scale}px ${color}55, 0 0 ${22 * scale}px ${color}`,
  });
  pin.append(dot);
  if (label) {
    const text = document.createElement("span");
    text.textContent = label;
    // DM Sans has no Vietnamese, Greek or Cyrillic: a label it can't write whole is written in
    // another font whole, never in two.
    if ([...label].some(isBeyondLatin)) {
      text.style.fontFamily = '"Liberation Sans", "Noto Sans", sans-serif';
    }
    Object.assign(text.style, {
      left: `${20 * scale}px`,
      fontSize: `${26 * scale}px`,
      color: theme.text,
      textShadow: theme.halo,
    });
    pin.append(text);
  }
  stage.append(pin);
  return pin;
});

const first = getCamera(0);
const map = new maplibre.Map({
  container: "map",
  style,
  center: first.center,
  zoom: first.zoom,
  interactive: false,
  attributionControl: false,
  fadeDuration: 0,
  maxPitch: 75,
  pixelRatio: 1,
  // For the buildings' edges alone: lines and fills are smoothed by the map itself.
  canvasContextAttributes: { antialias: smoothEdges },
  // The camera never goes back over its way: what it has passed is only memory.
  maxTileCacheSize: 20,
});
window.problems = [];
map.on("error", ({ error }) => window.problems.push(String(error?.message ?? error)));

/** What the route last was: setting it again draws the whole map again. */
let routeDrawn = "";
let routeShown = -1;

/** Fails the frame being drawn: Chrome's graphics process has died, and nothing more is drawn. */
let failFrame = () => {};
map.on("webglcontextlost", () => {
  const error = new Error("The map lost its graphics");
  window.problems.push(error.message);
  failFrame(error);
});

window.seek = (time) =>
  new Promise((resolve, reject) => {
    failFrame = reject;
    const camera = getCamera(time);
    const { center, height, move } = camera;
    map.jumpTo({ center, zoom: camera.zoom, pitch: camera.pitch, bearing: camera.bearing });
    if (route) {
      if (routeDrawn !== String(camera.drawn)) {
        routeDrawn = String(camera.drawn);
        map.getSource("route").setData({
          type: "FeatureCollection",
          features: legs.flatMap((leg, i) =>
            camera.drawn[i] > 0 ? [legLine(leg, Math.max(camera.drawn[i], 1e-4))] : [],
          ),
        });
      }
      // The line leaves the picture as the camera comes down to a place.
      const away =
        move.kind === "leg" || !legs.length
          ? 0
          : height - legZoom(legs[Math.max(0, Math.min(move.stop, legs.length) - 1)]);
      const shown = 1 - smooth(clamp((away - 4) / 2));
      if (routeShown !== shown) {
        routeShown = shown;
        map.setPaintProperty("route", "line-opacity", shown);
        map.setPaintProperty("route-glow", "line-opacity", shown * 0.6);
      }
    }
    map.once("idle", () => {
      points.forEach((point, i) => {
        const at = map.project(point);
        // On the globe, a place on its far side is out of sight.
        const hidden = height < 6 && angle(center, point) > 72 * RAD;
        pins[i].style.transform = `translate(${at.x}px, ${at.y}px)`;
        pins[i].style.opacity = hidden ? 0 : smooth(clamp((time - reached[i]) / 0.4));
      });
      requestAnimationFrame(() => requestAnimationFrame(resolve));
    });
    map.triggerRepaint();
  });

map.once("idle", async () => {
  await document.fonts.ready;
  window.ready = true;
});
