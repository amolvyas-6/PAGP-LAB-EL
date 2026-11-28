const byId = id => document.getElementById(id);
const colors = ["#455e29", "#a64222", "#713963", "#966615", "#397165", "#564652",
  "#687b27", "#9b453f"];
const metrics = {
  comparison: {sweep: "size", x: "n", y: "median_ms", xLabel: "Particles (log scale)", yLabel: "Step time (ms, log scale)"},
  speedup: {sweep: "strong", x: "workers", y: "strong_speedup", xLabel: "Workers", yLabel: "Speedup"},
  efficiency: {sweep: "strong", x: "workers", y: "efficiency", xLabel: "Workers", yLabel: "Efficiency"},
  strong: {sweep: "strong", x: "workers", y: "median_ms", xLabel: "Workers at fixed N", yLabel: "Step time (ms, log scale)"},
  weak: {sweep: "weak", x: "workers", y: "weak_efficiency", xLabel: "Workers at fixed work per worker", yLabel: "Weak efficiency"},
};

function fmt(value, digits = 2) {
  return value !== "" && value != null && Number.isFinite(+value) ? Number(value).toFixed(digits) : "—";
}

export function benchmarks(labels) {
  const canvas = byId("chart");
  const ctx = canvas.getContext("2d");
  const metric = byId("metric");
  const backend = byId("bench-backend");
  const message = byId("bench-message");
  const tooltip = byId("chart-tooltip");
  const exportButton = byId("export-chart");
  let data = [];
  let points = [];
  let status = "";
  let busy = false;
  let rows = [];

  function setMessage(text) {
    message.textContent = text;
    message.hidden = !text;
  }

  function drawChart() {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    const config = metrics[metric.value];
    ctx.fillStyle = "#fcfcf6";
    ctx.fillRect(0, 0, w, h);
    points = [];
    setMessage(status || (rows.length ? "" : "No measurements for this selection."));
    exportButton.disabled = !rows.length;
    if (!rows.length) return;

    const allBackends = [...new Set(data.map(row => row.backend))];
    const groups = new Map();
    for (const row of rows) {
      if (!groups.has(row.backend)) groups.set(row.backend, []);
      groups.get(row.backend).push(row);
    }
    const left = 57, right = w - 24, bottom = h - 58;
    let legendX = left;
    let legendY = 22;
    ctx.font = "12px system-ui";
    for (const name of groups.keys()) {
      const label = labels[name] || name;
      const width = ctx.measureText(label).width + 28;
      if (legendX + width > right && legendX > left) { legendX = left; legendY += 18; }
      ctx.fillStyle = colors[allBackends.indexOf(name) % colors.length];
      ctx.fillRect(legendX, legendY - 8, 10, 2);
      ctx.fillStyle = "#262b1e";
      ctx.fillText(label, legendX + 15, legendY - 3);
      legendX += width;
    }

    const top = legendY + 13;
    const axisValue = config.x === "n" ? Math.log10 : Number;
    const xValues = [...new Set(rows.map(row => Number(row[config.x])))].sort((a,b) => a-b);
    const xMin = axisValue(xValues[0]);
    const xMax = axisValue(xValues.at(-1));
    const logTime = config.y === "median_ms";
    const yAxis = logTime ? Math.log10 : Number;
    const yValues = rows.map(row => yAxis(row[config.y]));
    const yMin = logTime ? Math.min(...yValues) - .1 : 0;
    const yMax = logTime ? Math.max(...yValues) + .1 : Math.max(...yValues, 1e-10) * 1.08;
    const pointX = n => left + (right - left) * (xMin === xMax ? .5 : (axisValue(n) - xMin) / (xMax - xMin));
    const pointY = n => bottom - (bottom - top) * (n - yMin) / (yMax - yMin);
    ctx.font = "11px ui-monospace, monospace";
    for (let tick = 0; tick <= 4; tick++) {
      const value = yMin + (yMax - yMin) * tick / 4;
      const y = pointY(value);
      ctx.strokeStyle = "#d6dac9";
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(right, y);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillStyle = "#575e4a";
      ctx.fillText(Number((logTime ? 10 ** value : value).toPrecision(2)), left - 7, y + 4);
    }
    ctx.textAlign = "center";
    const tickEvery = Math.max(1, Math.ceil(xValues.length / Math.max(2, (right-left) / 53)));
    for (const [i, x] of xValues.entries()) {
      if (i % tickEvery === 0) ctx.fillText(x.toLocaleString(), pointX(x), bottom + 17);
    }
    ctx.font = "12px system-ui";
    ctx.fillText(config.xLabel, (left + right) / 2, bottom + 39);
    ctx.save();
    ctx.translate(14, (top + bottom) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(config.yLabel, 0, 0);
    ctx.restore();
    ctx.textAlign = "start";

    for (const [name, values] of groups) {
      const color = colors[allBackends.indexOf(name) % colors.length];
      const position = values.sort((a,b) => a[config.x] - b[config.x]).map(
        row => ({x: pointX(row[config.x]), y: pointY(yAxis(row[config.y])), row}),
      );
      points.push(...position);
      ctx.strokeStyle = ctx.fillStyle = color;
      ctx.lineWidth = 1.7;
      ctx.beginPath();
      for (const [i, point] of position.entries()) {
        if (i) ctx.lineTo(point.x, point.y);
        else ctx.moveTo(point.x, point.y);
      }
      ctx.stroke();
      for (const {x, y} of position) {
        ctx.beginPath();
        ctx.arc(x, y, 3.4, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
  }

  function draw() {
    const config = metrics[metric.value];
    rows = data.filter(row => row.sweep === config.sweep && row[config.y] &&
      Number.isFinite(+row[config.y]) && (config.y !== "median_ms" || +row[config.y] > 0) &&
      (!backend.value || row.backend === backend.value));
    tooltip.hidden = true;
    const allRows = rows.map(row => {
      const tr = document.createElement("tr");
      const speedup = config.sweep === "strong" ? row.strong_speedup : row.serial_speedup;
      const efficiency = config.sweep === "weak" ? row.weak_efficiency : row.efficiency;
      const cells = [labels[row.backend] || row.backend, Number(row.n).toLocaleString(), row.workers, row.precision,
        fmt(row.median_ms, 3), fmt(speedup), fmt(efficiency), Number(row.energy_drift).toExponential(2)];
      for (const result of cells) {
        const td = document.createElement("td");
        td.textContent = result;
        tr.append(td);
      }
      return tr;
    });
    byId("bench-caption").textContent = `${rows.length} measured configurations`;
    byId("benchmark-rows").replaceChildren(...allRows);
    drawChart();
  }

  async function load() {
    if (busy) return;
    busy = true;
    status = data.length ? "" : "Loading measurements…";
    draw();
    try {
      const response = await fetch("/api/benchmarks", {cache: "no-cache"});
      if (!response.ok) {
        status = response.status === 404 ? "Run make bench to generate measurements." : "Could not load measurements.";
        return;
      }
      data = (await response.json()).filter(row => Object.hasOwn(labels, row.backend));
      const selected = backend.value;
      backend.replaceChildren(new Option("All backends", ""));
      for (const name of new Set(data.map(row => row.backend))) {
        backend.append(new Option(labels[name] || name, name));
      }
      backend.value = [...backend.options].some(option => option.value === selected) ? selected : "";
      const sample = data[0];
      if (sample) {
        const profile = [sample.cpu, sample.available_cpus && `${sample.available_cpus} logical CPUs`,
          sample.run_utc && sample.run_utc.slice(0, 10)].filter(Boolean);
        byId("bench-machine").textContent = profile.join(" · ");
      }
      byId("bench-machine").hidden = !sample;
      byId("csv-link").hidden = !sample;
      status = "";
    } catch {
      status = "Could not load measurements.";
    } finally {
      busy = false;
      draw();
    }
  }

  metric.onchange = draw;
  backend.onchange = draw;
  new ResizeObserver(drawChart).observe(canvas);
  canvas.onpointermove = event => {
    const nearest = points.find(point => Math.hypot(point.x - event.offsetX, point.y - event.offsetY) < 12);
    tooltip.hidden = !nearest;
    if (!nearest) return;
    const {row} = nearest;
    const config = metrics[metric.value];
    const unit = config.y === "median_ms" ? " ms" : config.y === "strong_speedup" ? "×" : "";
    tooltip.textContent = `${labels[row.backend] || row.backend} · ${row[config.x]} · ${fmt(row[config.y], 3)}${unit}`;
    tooltip.style.left = `${Math.max(3, Math.min(nearest.x + 10, canvas.clientWidth - tooltip.offsetWidth - 4))}px`;
    tooltip.style.top = `${Math.max(4, nearest.y - tooltip.offsetHeight - 10)}px`;
  };
  canvas.onpointerleave = () => { tooltip.hidden = true; };
  exportButton.onclick = () => {
    const link = document.createElement("a");
    link.download = `gravity-lab-${metric.value}.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
  };
  return {load};
}
