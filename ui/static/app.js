import { particles } from "./particles.js";
import { benchmarks } from "./benchmarks.js";

const byId = id => document.getElementById(id);
const labels = {
  serial: "Serial all-pairs", "omp-static": "OpenMP static", "omp-dynamic": "OpenMP dynamic",
  "omp-guided": "OpenMP guided", "mpi-allgather": "MPI Allgather",
  "cuda-tiled": "CUDA tiled", "barnes-hut": "Barnes–Hut",
  "barnes-hut-omp": "Barnes–Hut OpenMP",
};
const form = byId("settings");
const live = byId("live");
const field = name => form.elements.namedItem(name);
const play = byId("play");
const reset = byId("reset");
let socket;
let playing = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
let pending = false;
let lastFrameTime = 0;
let fps = 0;
let renderer;

function status(text, active = false) {
  byId("run-status").textContent = text;
  byId("status-dot").dataset.live = active;
}

function fail(text) {
  byId("simulation-error").textContent = text;
  byId("simulation-error").hidden = false;
  play.disabled = true;
  status("Offline");
}

function setPlaying(active) {
  playing = active;
  play.textContent = active ? "Pause" : "Play";
  if (socket?.readyState === WebSocket.OPEN && !play.disabled) {
    status(active ? "Running" : "Paused", active);
  }
  if (!active) {
    byId("fps").textContent = "—";
    lastFrameTime = 0;
    fps = 0;
  }
  queueNext();
}

function queueNext() {
  if (!playing || live.hidden || pending || socket?.readyState !== WebSocket.OPEN) return;
  const current = socket;
  pending = true;
  requestAnimationFrame(() => {
    if (socket !== current) return;
    if (playing && !live.hidden && current.readyState === WebSocket.OPEN) current.send("next");
    else pending = false;
  });
}

function updateOptions() {
  const backend = field("backend").value;
  const mpi = backend.startsWith("mpi-");
  field("theta").disabled = !backend.startsWith("barnes-hut");
  field("workers").disabled = !mpi && !backend.startsWith("omp-") && backend !== "barnes-hut-omp";
  byId("theta-field").hidden = field("theta").disabled;
  byId("workers-field").hidden = field("workers").disabled;
  byId("advanced-options").hidden = field("theta").disabled && field("workers").disabled;
  byId("workers-label").textContent = mpi ? "MPI ranks" : "Threads";
}

function connect() {
  if (!renderer || !form.reportValidity()) return;
  const settings = {backend: field("backend").value, scenario: field("scenario").value,
    n: Number(field("n").value), dt: Number(field("dt").value), theta: Number(field("theta").value),
    workers: Number(field("workers").value)};
  socket?.close();
  const protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const current = new WebSocket(`${protocol}//${location.host}/ws/simulation`);
  socket = current;
  current.binaryType = "arraybuffer";
  pending = true;
  lastFrameTime = 0;
  fps = 0;
  play.disabled = true;
  byId("simulation-error").hidden = true;
  byId("step").textContent = "0";
  for (const name of ["fps", "step-time", "drift", "active-backend"]) byId(name).textContent = "—";
  byId("scene-label").textContent = field("scenario").selectedOptions[0].textContent;
  byId("energy-label").textContent = settings.n > 4096 ? "Energy drift (sampled)" : "Energy drift";
  status("Connecting");
  current.onopen = () => current.send(JSON.stringify(settings));
  current.onmessage = event => {
    if (current !== socket) return;
    if (typeof event.data === "string") {
      fail(JSON.parse(event.data).error);
      return;
    }
    const frame = new DataView(event.data);
    if (frame.byteLength !== 40 + 12 * settings.n ||
      frame.getUint32(0, true) !== 0x3130424e || frame.getUint32(4, true) !== settings.n) {
      fail("The browser received an invalid frame.");
      current.close();
      return;
    }
    const step = frame.getBigUint64(8, true);
    const when = performance.now();
    if (playing && lastFrameTime && when > lastFrameTime) {
      const rate = 1000 / (when - lastFrameTime);
      fps = fps ? .85 * fps + .15 * rate : rate;
      byId("fps").textContent = fps.toFixed(1);
    }
    if (playing) lastFrameTime = when;
    pending = false;
    renderer.draw(new Float32Array(event.data, 40));
    byId("step").textContent = step.toLocaleString();
    byId("step-time").textContent = step ? frame.getFloat64(16, true).toFixed(2) : "—";
    const drift = 100 * frame.getFloat64(32, true);
    byId("drift").textContent = drift === 0 ? "0.00%" : `${drift.toExponential(2)}%`;
    byId("drift").title = `Total energy ${frame.getFloat64(24, true).toPrecision(6)}`;
    byId("active-backend").textContent = labels[settings.backend] || settings.backend;
    if (play.disabled) {
      play.disabled = false;
      setPlaying(playing);
    } else {
      queueNext();
    }
  };
  current.onerror = () => { if (current === socket) fail("The frame connection failed. Select Reset to reconnect."); };
  current.onclose = () => {
    if (current === socket && byId("simulation-error").hidden) fail("The connection closed. Select Reset to reconnect.");
  };
}

const dashboard = benchmarks(labels);
function showView(showLive) {
  live.hidden = !showLive;
  byId("bench").hidden = showLive;
  byId("live-tab").setAttribute("aria-pressed", String(showLive));
  byId("bench-tab").setAttribute("aria-pressed", String(!showLive));
  if (showLive) {
    lastFrameTime = 0;
    queueNext();
  } else {
    dashboard.load();
  }
}

byId("live-tab").onclick = () => showView(true);
byId("bench-tab").onclick = () => showView(false);
play.onclick = () => setPlaying(!playing);
form.addEventListener("submit", event => {
  event.preventDefault();
  connect();
});
field("backend").addEventListener("change", updateOptions);

async function start() {
  try {
    renderer = particles(byId("particles"));
    byId("zoom-in").onclick = () => renderer.zoom(.85);
    byId("zoom-out").onclick = () => renderer.zoom(1.17);
    const response = await fetch("/api/backends");
    if (!response.ok) throw new Error("Could not load the list of backends.");
    const data = await response.json();
    if (data.error) throw new Error(data.error);
    for (const entry of data.backends.filter(entry => entry.available)) {
      field("backend").append(new Option(labels[entry.name] || entry.name, entry.name));
    }
    field("backend").value = [...field("backend").options].some(option => option.value === "omp-static")
      ? "omp-static" : "serial";
    field("workers").max = data.max_workers;
    field("workers").value = Math.min(4, data.max_workers);
    reset.disabled = false;
    updateOptions();
    connect();
  } catch (error) {
    fail(error.message);
  }
}

start();
