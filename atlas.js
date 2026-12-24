"use strict";
const $ = (id) => document.getElementById(id),
  META = JSON.parse($("meta").textContent),
  D = META.domains,
  N = 256,
  L = 63,
  C = N * L,
  A = (window.atlas = { ready: false });
const st = (A.state = {
  page: "map",
  kind: "gap",
  scope: "all",
  section: "all",
  range: "all",
  minimum: "0",
  noLang: false,
  noPri: false,
  noCon: false,
  cut: "100",
  changeFilter: "all",
  a: D.indexOf("agentic_tool_use"),
  b: D.indexOf("contrast_fiction"),
  l: 22,
  e: 193,
  metric: "diff",
  scheme: "v3_385",
  base: "tokw",
  tab: "domains",
  band: "all",
  w7arm: "A",
  w7pair: "CA",
  rank: "desc",
  drank: "share",
  weak: true,
  lock: false,
});
const languages = {
  ar: "Arabic",
  de: "German",
  fa: "Persian",
  fr: "French",
  ja: "Japanese",
  ko: "Korean",
  ru: "Russian",
  zh: "Chinese",
  cs: "Czech",
  da: "Danish",
  el: "Greek",
  es: "Spanish",
  fi: "Finnish",
  hi: "Hindi",
  hu: "Hungarian",
  id: "Indonesian",
  it: "Italian",
  nl: "Dutch",
  no: "Norwegian",
  pl: "Polish",
  pt: "Portuguese",
  sv: "Swedish",
  th: "Thai",
  tr: "Turkish",
  uk: "Ukrainian",
  vi: "Vietnamese",
};
const special = {
  cuda_gpu: "CUDA GPU",
  cuda_kernels: "CUDA kernels",
  cpp: "C++",
  hdl: "HDL",
  pcb_design: "PCB design",
  fpga: "FPGA",
  dsp_rf: "DSP / RF",
  linux_hpc: "Linux HPC",
  hardware_ctf: "Hardware CTF",
  rtos: "RTOS",
  omp: "OMP",
  rea: "REA",
  riscv: "RISC-V",
  lowlevel: "Low-level systems",
  nemotron_math: "Math",
  nemotron_stem: "STEM",
  linux_drivers: "Linux drivers",
  tv: "TV",
};
const labels = D.map((d) => {
  const x = d.replace(/^contrast_/, "");
  return (
    special[x] ||
    languages[x.startsWith("lang_") ? x.slice(5) : ""] ||
    x.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase())
  );
});
const pages = {
  map: [
    "Atlas",
    "Which experts activate?",
    "Compare routing across 90 domains. Select a cell to see what else activates that expert.",
  ],
  outliers: [
    "Outliers",
    "Which experts stand out?",
    "Explore exceptional top-eight selection rates, then compare them with experts that activate evenly across domains.",
  ],
  matrix: [
    "Domain matrix",
    "Which workloads route alike?",
    "Each square compares two domains across the same experts. Select a pair to inspect its depth profile.",
  ],
  depth: [
    "Depth",
    "Where do routes diverge?",
    "Follow a domain pair from the first routed layer to the last. Select a point to change the layer.",
  ],
  evidence: [
    "Precision",
    "Where do the bits matter?",
    "Compare the three Wave 7 builds, and see which experts each width scheme changes.",
  ],
  methods: ["Methods", "Reading the atlas", "Data, definitions, limitations and reproducibility notes."],
};
const metrics = {
  diff: "Difference · A − B",
  share: "Gate share · A",
  dual: "Side by side · A and B",
  count: "Route rate · A",
  lift: "Lift · log₂(A / baseline)",
  ratio: "Ratio · log₂(A / B)",
  eff: "Effective domains",
  tool: "Tool share · pooled",
  width_u: "Up projection bits",
  width_d: "Down projection bits",
  change: "Bit change vs Hawk",
  w7err: "Wave 7 build error · down",
  w7ratio: "Wave 7 error ratio · log₂",
};
const arms = { A: "Arm A · mul1 codebook", B: "Arm B · A’s widths, new codebook", C: "Hawk-Match (Arm C) · Hawk 3.08 v2 widths" },
  armPairs = { CA: "C vs A · widths", BA: "B vs A · codebook", CB: "C vs B · both" },
  armWidths = (k) => A.w[k === "C" ? "hawk_308v2" : "arm2"];
const bands = { all: [1, 63], early: [1, 15], mid: [16, 31], late: [32, 47], end: [48, 63] };
const list = (n) => Array.from({ length: n }, (_, i) => i),
  ls = list(L),
  es = list(N),
  ds = list(90),
  num = (x) => x.toLocaleString("en-US"),
  pct = (x) =>
    Number.isFinite(x)
      ? x > 0 && x < 0.000005
        ? "<0.001%"
        : (100 * x).toFixed(Math.abs(x) < 0.001 ? 3 : 2) + "%"
      : "—",
  signed = (x) => (x > 0 ? "+" : "") + x.toFixed(2),
  pp = (x) => signed(x * 100) + " pp";
const cell = () => st.l * N + st.e,
  css = (v) =>
    getComputedStyle(document.documentElement)
      .getPropertyValue("--" + v)
      .trim(),
  tag = (s, c = "") => '<span class="' + c + '">' + s + "</span>",
  label = (v, k) => "<dt>" + v + "</dt><dd>" + k + "</dd>",
  option = (v, n) => '<option value="' + v + '">' + n + "</option>",
  options = (o) =>
    Object.entries(o)
      .map((x) => option(...x))
      .join("");
const fmt = (x, m = st.metric) =>
  !Number.isFinite(x)
    ? "—"
    : m === "diff"
      ? pp(x)
      : m === "change"
        ? signed(x) + " b"
          : m === "w7err"
            ? x.toPrecision(3)
          : ["lift", "ratio", "w7ratio"].includes(m)
            ? signed(x) + " log₂"
            : m === "eff"
                ? x.toFixed(1)
                : m.startsWith("width")
                    ? x + " b"
                    : pct(x);
const ratio = (x, y) => (x > 0 && y > 0 ? Math.log2(x / y) : NaN),
  share = (a, c) => A.share[a * C + c],
  hits = (a, c) => A.counts[a * C + c],
  rate = (a, c) => hits(a, c) / META.tokens[a],
  base = (c, b = st.base) => (b === "uniform" ? 1 / 256 : A[b][c]);
function val(m, a, b, c, k = "tokw") {
  const x = share(a, c),
    y = share(b, c),
    w = A.w[st.scheme],
    h = A.w.hawk_308v2;
  switch (m) {
    case "share":
    case "dual":
      return x;
    case "count":
      return rate(a, c);
    case "diff":
      return x - y;
    case "ratio":
      return ratio(x, y);
    case "lift":
      return ratio(x, base(c, k));
    case "eff":
      return A.eff[c];
    case "tool":
      return A.tool[c];
    case "width_u":
      return w.u[c];
    case "width_d":
      return w.d[c];
    case "change":
      return w.u[c] + w.d[c] - h.u[c] - h.d[c];
    case "w7err":
      return A.w7[st.w7arm][c];
    case "w7ratio":
      return Math.log2(A.w7[st.w7pair[0]][c] / A.w7[st.w7pair[1]][c]);
  }
}
function visible(c) {
  if (
    st.weak &&
    ["lift", "ratio"].includes(st.metric) &&
    (hits(st.a, c) < 10 || (st.metric === "ratio" && hits(st.b, c) < 10))
  )
    return NaN;
  return val(st.metric, st.a, st.b, c, st.base);
}
A.value = (m, a, b, l, e, k) => val(m, D.indexOf(a), D.indexOf(b), (l - 1) * N + e, k);
A.detail = (a, b, l, e) => {
  let c = (l - 1) * N + e;
  a = D.indexOf(a);
  b = D.indexOf(b);
  return {
    shareA: share(a, c),
    shareB: share(b, c),
    countA: rate(a, c),
    base_tokw: A.tokw[c],
    base_eq: A.eq[c],
    lift_tokw: share(a, c) / A.tokw[c],
    diff: share(a, c) - share(b, c),
    eff_domains: A.eff[c],
    tool_share: A.tool[c],
    u_hawk_308v2: A.w.hawk_308v2.u[c],
    d_arm2: A.w.arm2.d[c],
    pinned: !!A.pins[c],
  };
};
const layerStats = (a, l) => {
  let v = es.map((e) => share(a, l * N + e)).sort((x, y) => y - x);
  return {
    eff_experts: Math.exp(-v.reduce((t, x) => (x ? t + x * Math.log(x) : t), 0)),
    top8: v.slice(0, 8).reduce((x, y) => x + y, 0),
  };
};
A.layerStats = (a, l) => layerStats(D.indexOf(a), l - 1);
function js(a, b, l) {
  if (a === b) return 0;
  if (a > b) [a, b] = [b, a];
  return A.pairs[((a * (179 - a)) / 2 + b - a - 1) * 63 + l];
}
function overlap(a, b, l) {
  let top = (d) =>
      es
        .slice()
        .sort((x, y) => share(d, l * N + y) - share(d, l * N + x))
        .slice(0, 32),
    s = new Set(top(a));
  return top(b).filter((i) => s.has(i)).length;
}
const dark = () => document.documentElement.classList.contains("dark");
function theme(d) {
  document.documentElement.classList.toggle("dark", d);
  $("theme").textContent = d ? "☼" : "◐";
}
theme(matchMedia("(prefers-color-scheme:dark)").matches);
async function load() {
  const bin = Uint8Array.from(atob($("blob").textContent), (c) => c.charCodeAt(0));
  const buf = await new Response(
    new Blob([bin]).stream().pipeThrough(new DecompressionStream("gzip")),
  ).arrayBuffer();
  let i = 0;
  for (let [key, f, n] of META.layout) {
    let t = { f8: Float64Array, u4: Uint32Array, u1: Uint8Array, f4: Float32Array }[f];
    A[key] = new t(buf, i, n);
    i += n * t.BYTES_PER_ELEMENT;
  }
  if (i !== buf.byteLength) throw Error("Unexpected payload length");
  A.eq = new Float64Array(C);
  A.eff = new Float64Array(C);
  for (let c = 0; c < C; c++) {
    let t = 0,
      h = 0;
    for (let a = 0; a < 90; a++) {
      let x = share(a, c);
      t += x;
      if (x) h += x * Math.log(x);
    }
    A.eq[c] = t / 90;
    A.eff[c] = t ? Math.exp(Math.log(t) - h / t) : NaN;
  }
  A.w = {};
  for (let k in META.widths) A.w[k] = { u: A["u" + k], d: A["d" + k] };
  A.w7 = { A: A.w7A, B: A.w7B, C: A.w7C };
}
/* OUTLIERS */
const defaults = { ...st };
function hash() {
  let q = new URLSearchParams();
  for (let k in st) {
    let v = st[k];
    q.set(k, k === "a" || k === "b" ? D[v] : k === "l" ? v + 1 : v);
  }
  return "#" + q;
}
function restore() {
  let q = new URLSearchParams(location.hash.slice(1));
  Object.assign(st, defaults);
  for (let [k, v] of q) {
    if (!Object.hasOwn(st, k)) continue;
    if (k === "a" || k === "b") {
      if (D.includes(v)) st[k] = D.indexOf(v);
    } else if (k === "l" || k === "e") {
      if (/^\d+$/.test(v)) st[k] = Math.max(0, Math.min(k === "l" ? 62 : 255, +v - (k === "l" ? 1 : 0)));
    } else if (typeof st[k] === "boolean") st[k] = v === "true";
    else if (
      k === "page"
        ? Object.hasOwn(pages, v)
        : k === "tab"
          ? ["domains", "stats", "bits"].includes(v)
          : Array.from($(k)?.options || []).some((o) => o.value === v)
    )
      st[k] = v;
  }
}
function save() {
  if (location.hash !== hash())
    try {
      history.replaceState(null, "", hash());
    } catch {}
}
function toast(t) {
  $("toast").textContent = t;
  $("toast").hidden = false;
  clearTimeout(toast.t);
  toast.t = setTimeout(() => ($("toast").hidden = true), 2200);
}
function tip(ev, html) {
  let el = $("tooltip");
  el.hidden = false;
  el.innerHTML = html;
  el.style.left = Math.max(2, Math.min(innerWidth - el.offsetWidth - 6, ev.clientX + 14)) + "px";
  el.style.top = Math.max(2, Math.min(innerHeight - el.offsetHeight - 4, ev.clientY + 16)) + "px";
}
function untip() {
  $("tooltip").hidden = true;
}

const seqLight = ["#f3f6f0", "#bce2d4", "#62bfb0", "#118b86", "#105269", "#16294e"],
  seqDark = ["#16232e", "#17445a", "#146668", "#11a595", "#72dbc3", "#f5fbc5"];
const divLight = ["#a3380d", "#e99158", "#f0f2ec", "#51b6ac", "#005b65"],
  divDark = ["#ffb881", "#d46536", "#202d35", "#188983", "#7ff4cf"];
function ramp(stops, v) {
  let n = Math.max(0, Math.min(0.999999, v)) * (stops.length - 1),
    i = Math.floor(n),
    f = n - i;
  return (
    "rgb(" +
    [1, 3, 5]
      .map((j) =>
        Math.round(
          (1 - f) * parseInt(stops[i].slice(j, j + 2), 16) + f * parseInt(stops[i + 1].slice(j, j + 2), 16),
        ),
      )
      .join(",") +
    ")"
  );
}
const colors = (a) => list(257).map((i) => ramp(a, i / 256));
function scale(values) {
  let m = st.metric,
    sign = ["lift", "ratio", "diff", "change", "w7ratio"].includes(m),
    steps = m.startsWith("width"),
    stops = sign ? (dark() ? divDark : divLight) : dark() ? seqDark : seqLight;
  let fin = values
    .filter(Number.isFinite)
    .map(Math.abs)
    .sort((x, y) => x - y);
  let max = fin[Math.floor(0.99 * (fin.length - 1))] || fin.at(-1) || 1;
  if (st.lock)
    max =
      {
        share: 0.04,
        dual: 0.04,
        count: 0.24,
        diff: 0.03,
        lift: 5,
        ratio: 8,
        tool: 0.04,
        w7err: 0.002,
        w7ratio: 2,
      }[m] || max;
  if (m === "eff") max = 90;
  if (m === "change") max = 4;
  const min = sign ? -max : 0,
    pal = colors(stops);
  let color = (x) =>
    steps
      ? pal[30 + (x - 2) * 110]
      : pal[Math.max(0, Math.min(256, Math.round(((x - min) * 256) / (max - min))))];
  let legend = steps
    ? [2, 3, 4]
        .map((x) => '<span><i class="key" style="background:' + color(x) + '"></i>' + x + " bits</span>")
        .join("")
    : fmt(min) +
      ' <span class="ramp" style="background:linear-gradient(90deg,' +
      stops.join(",") +
      ')"></span> ' +
      fmt(max);
  let clipped = steps ? 0 : fin.filter((x) => x > max).length;
  let direction =
    m === "diff"
      ? " ← B · A → "
      : m === "ratio"
        ? " ← B · A → "
          : m === "change"
            ? " ← fewer · more → "
            : m === "lift"
              ? " ← below · above → "
              : m === "w7ratio"
                ? " ← " + st.w7pair[0] + " lower error · higher → "
                : "";
  $("legend").innerHTML =
    legend +
    '<span class="legendtext">' +
    (sign ? direction + " · 0 at center " : "") +
    (clipped ? " · " + num(clipped) + " clipped " : "") +
    (values.length - fin.length
      ? '<i class="key hatch"></i>' + num(values.length - fin.length) + " unavailable or hidden"
      : "") +
    "</span>";
  return color;
}
function context(cv, w, h) {
  let d = Math.min(2, devicePixelRatio || 1);
  cv.width = Math.round(w * d);
  cv.height = Math.round(h * d);
  cv.style.width = w + "px";
  cv.style.height = h + "px";
  let g = cv.getContext("2d");
  g.scale(d, d);
  g.font = "11px Consolas, monospace";
  g.fillStyle = css("mut");
  return g;
}
function mark(g, x, y, w, h) {
  g.strokeStyle = css("ink");
  g.lineWidth = 2;
  g.strokeRect(x - 1, y - 1, w + 2, h + 2);
  g.strokeStyle = css("panel");
  g.lineWidth = 1;
  g.strokeRect(x - 2.5, y - 2.5, w + 5, h + 5);
}
function hitplot(cv, values, color, b) {
  const small = innerWidth < 680,
    w = Math.max(302, cv.parentElement.clientWidth),
    h = small ? 367 : Math.round(Math.min(528, Math.max(406, w * 0.51)));
  let g = context(cv, w, h),
    ox = 36,
    oy = 32,
    dx = (w - ox - 6) / 256,
    dy = (h - oy - 6) / 63;
  g.fillText("ID", 4, 14);
  g.textAlign = "center";
  for (let e of w < 490 ? [0, 64, 128, 192, 255] : [0, 32, 64, 96, 128, 160, 192, 224, 255])
    g.fillText(e, Math.min(w - 12, ox + (e + 0.5) * dx), 14);
  g.textAlign = "right";
  g.fillStyle = css("mut");
  for (let l of [1, 8, 16, 24, 32, 40, 48, 56, 63]) g.fillText("L" + l, 29, oy + (l - 0.5) * dy + 3);
  let missing = css("line"),
    paper = css("panel");
  for (let i = 0; i < C; i++) {
    let l = i >> 8,
      e = i % 256,
      x = Math.round(ox + e * dx),
      y = Math.round(oy + l * dy),
      ww = Math.round(ox + (e + 1) * dx) - x,
      hh = Math.round(oy + (l + 1) * dy) - y;
    let v = values[i];
    g.fillStyle = Number.isFinite(v) ? color(v) : missing;
    g.fillRect(x, y, ww, hh);
    if (!Number.isFinite(v)) {
      g.fillStyle = paper;
      for (let j = 0; j < hh; j++) g.fillRect(x + (j % ww), y + j, 1, 1);
    }
  }
  for (let l of [15, 31, 47]) {
    g.fillStyle = css("panel");
    g.fillRect(ox, Math.round(oy + l * dy), w - ox, 1);
  }
  let X = ox + dx * st.e,
    Y = oy + dy * st.l;
  g.fillStyle = css("ink");
  g.fillRect(X - 1, oy - 7, dx + 2, 5);
  g.fillRect(ox - 6, Y, 4, dy);
  g.strokeStyle = css("ink");
  g.globalAlpha = 0.48;
  g.strokeRect(ox, Y, w - ox - 6, dy);
  g.globalAlpha = 1;
  mark(g, X, Y, dx, dy);
  const target = (ev) => {
    let r = cv.getBoundingClientRect(),
      e = Math.floor((ev.clientX - r.left - ox) / dx),
      l = Math.floor((ev.clientY - r.top - oy) / dy);
    return e < 0 || e > 255 || l < 0 || l >= 63 ? -1 : l * 256 + e;
  };
  cv.onpointermove = (ev) => {
    let i = target(ev);
    if (i < 0) return untip();
    tip(ev, tooltip(i, values[i], b));
  };
  cv.onpointerleave = untip;
  cv.onclick = (ev) => {
    let i = target(ev);
    if (i >= 0) select(i >> 8, i % 256);
  };
  cv.onkeydown = (ev) => arrows(ev);
  cv.setAttribute(
    "aria-label",
    "Layer " +
      (st.l + 1) +
      " expert " +
      st.e +
      " · " +
      metrics[st.metric] +
      " " +
      fmt(values[cell()]) +
      ". Arrow keys select a cell.",
  );
  if (focusCell) cv.parentElement.scrollLeft = X - cv.parentElement.clientWidth / 2;
}
let focusCell = true;
function tooltip(i, v, b) {
  return (
    "<b>L" +
    (1 + (i >> 8)) +
    " · e" +
    (i % 256) +
    " &nbsp; " +
    fmt(v) +
    "</b><br>" +
    (st.metric.startsWith("w7")
      ? Object.keys(A.w7)
          .map((k) => "Arm " + k + " · " + armWidths(k).u[i] + "/" + armWidths(k).d[i] + " bits · " + fmt(A.w7[k][i], "w7err"))
          .join("<br>")
      : [st.a, st.b]
          .map((d) => labels[d] + " " + pct(share(d, i)) + " · " + num(hits(d, i)) + " hits")
          .join("<br>") + (sparse(i) ? "<br>Low support" : ""))
  );
}
function sparse(c) {
  return hits(st.a, c) < 10 || hits(st.b, c) < 10;
}
function arrows(ev) {
  let step = ev.shiftKey ? 8 : 1,
    m = { ArrowLeft: [0, -step], ArrowRight: [0, step], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[ev.key];
  if (m) {
    ev.preventDefault();
    select(st.l + m[0], st.e + m[1]);
  }
}
function select(l, e) {
  st.l = Math.max(0, Math.min(62, l));
  st.e = Math.max(0, Math.min(255, e));
  focusCell = true;
  draw();
}
function strip(vals, color) {
  let cv = $("strip"),
    g = context(cv, 2560, 43);
  for (let e of es) {
    let v = vals[st.l * 256 + e];
    g.fillStyle = Number.isFinite(v) ? color(v) : css("line");
    g.fillRect(10 * e, 3, 9, 20);
    if (!Number.isFinite(v)) {
      g.fillStyle = css("panel");
      g.fillText("/", 10 * e + 1, 17);
    }
    if (e % 8 === 0) {
      g.fillStyle = css("mut");
      g.fillText(e, e * 10, 39);
    }
  }
  mark(g, st.e * 10, 3, 9, 20);
  $("stripTitle").innerHTML =
    "<b>L" +
    (st.l + 1) +
    " · Expert " +
    st.e +
    " &nbsp; " +
    fmt(vals[cell()]) +
    "</b> Magnified row" +
    (st.metric === "dual" ? " · A" : "");
  if (focusCell) $("stripwrap").scrollLeft = 10 * st.e - $("stripwrap").clientWidth / 2;
  const at = (ev) =>
    Math.min(255, Math.max(0, Math.floor((ev.clientX - cv.getBoundingClientRect().left) / 10)));
  cv.onclick = (ev) => select(st.l, at(ev));
  cv.onpointerleave = untip;
  cv.onpointermove = (ev) => {
    let i = st.l * 256 + at(ev);
    tip(ev, tooltip(i, vals[i]));
  };
}
function mapPage() {
  let v = list(C).map(visible),
    dual = st.metric === "dual",
    v2 = dual ? list(C).map((i) => share(st.b, i)) : [];
  let color = scale(v.concat(v2));
  $("maps").classList.toggle("dual", dual);
  $("plot2").hidden = $("aname").hidden = !dual;
  $("aname").textContent = labels[st.a];
  $("bname").textContent = labels[st.b];
  $("mapTitle").textContent = metrics[st.metric];
  $("uniformMap").textContent =
    {
      diff: "Uniform gap · 0 pp",
      count: "Random selection · 8/256 = 3.125% of tokens per expert",
      share: "Uniform gate share · 1/256 = 0.390625%",
      dual: "Uniform share · 0.390625% in both domains",
      tool: "Uniform tool share · 0.390625%",
      eff: "Even coverage across all domains · 90",
      ratio: "Identical shares · log₂ ratio 0",
      lift: "Equal to baseline · log₂ lift 0",
      w7err: "Encoder’s own error estimate for the down projection · all 16,128 experts · not output KL",
      w7ratio: "Identical error · log₂ ratio 0 · down projection only",
    }[st.metric] || "";
  $("mapSub").textContent = "Rows · layers 1–63    /    Columns · expert IDs 0–255, local to each layer";
  hitplot($("heat"), v, color, false);
  if (dual) hitplot($("heatB"), v2, color, true);
  strip(v, color);
  focusCell = false;
  let c = cell(),
    a = st.a,
    b = st.b;
  let sorted = es.filter((e) => Number.isFinite(v[st.l * 256 + e]));
  const key = (e) => {
    let i = st.l * 256 + e;
    return { asc: -v[i], desc: v[i], abs: Math.abs(v[i]), a: share(a, i), b: share(b, i) }[st.rank];
  };
  sorted.sort((p, q) => key(q) - key(p));
  $("top").tBodies[0].innerHTML =
    sorted
      .slice(0, 12)
      .map((e) => {
        let i = st.l * 256 + e;
        return (
          '<tr class="' +
          (e === st.e ? "active" : "") +
          '"><td><button data-e="' +
          e +
          '">e' +
          e +
          "</button></td><td>" +
          fmt(v[i]) +
          "</td><td>" +
          pct(share(a, i)) +
          "</td><td>" +
          pct(share(b, i)) +
          "</td><td>" +
          num(hits(a, i)) +
          "</td></tr>"
        );
      })
      .join("") || '<tr><td colspan="5">No supported values in this layer.</td></tr>';
  $("summary").innerHTML =
    '<div class="eyebrow">Selected expert ' +
    (A.pins[c] ? '<span class="badge">Pinned</span>' : "") +
    '</div><h2 id="selt">Layer ' +
    (st.l + 1) +
    ", expert " +
    st.e +
    '</h2><div class="stat"><span class="sub">' +
    metrics[st.metric] +
    '</span><span class="big">' +
    fmt(v[c]) +
    '</span></div><div class="comparison">' +
    [a, b]
      .map(
        (d, j) =>
          '<div><span class="' +
          (j ? "b" : "a") +
          '">' +
          labels[d] +
          "</span><b>" +
          pct(share(d, c)) +
          "</b><span>" +
          num(hits(d, c)) +
          " hits · " +
          pct(rate(d, c)) +
          " routed</span></div>",
      )
      .join("") +
    '</div><p class="note">Gate share · ' +
    num(META.tokens[a]) +
    " A tokens and " +
    num(META.tokens[b]) +
    " B tokens.</p>" +
    '<p class="note">A selects this expert <b>' +
    (rate(a, c) * 32).toFixed(2) +
    "×</b> the uniform 3.125% rate.</p>" +
    (sparse(c)
      ? '<p class="warning">Fewer than ten selections in at least one domain. Treat the contrast cautiously.</p>'
      : "");
  const orderVal = (d) =>
    st.drank === "count" ? rate(d, c) : st.drank === "lift" ? share(d, c) / base(c) : share(d, c);
  let order = ds.slice().sort((x, y) => orderVal(y) - orderVal(x));
  $("reverse").innerHTML =
    order
      .slice(0, 8)
      .map((d) =>
        rankButton(
          d,
          orderVal(d) / orderVal(order[0]),
          st.drank === "lift" ? orderVal(d).toFixed(1) + "×" : pct(orderVal(d)),
          num(hits(d, c)) + " hits · " + num(META.tokens[d]) + " tokens",
          hits(d, c) < 10,
        ),
      )
      .join("") +
    '<details><summary>Show remaining 82 domains</summary><div class="allRanks">' +
    order
      .slice(8)
      .map((d) =>
        rankButton(
          d,
          orderVal(d) / orderVal(order[0]),
          st.drank === "lift" ? orderVal(d).toFixed(2) + "×" : pct(orderVal(d)),
          num(hits(d, c)) + " hits",
          hits(d, c) < 10,
        ),
      )
      .join("") +
    '</div></details><p class="note">Select a domain to make it A. * Fewer than ten hits. Lift uses the ' +
    (st.base === "uniform" ? "uniform" : st.base === "eq" ? "equal-domain" : "token-weighted") +
    " baseline.</p>";
  let w = A.w;
  $("bits").innerHTML =
    "<dl>" +
    Object.keys(w)
      .map((k) => label(META.widths[k] + " · up / down", w[k].u[c] + " / " + w[k].d[c]))
      .join("") +
    "</dl><h3>Wave 7 builds</h3><table><thead><tr><th>Arm</th><th>Up / down</th><th>Down error</th><th>vs A</th></tr></thead><tbody>" +
    Object.keys(A.w7)
      .map(
        (k) =>
          "<tr><td>" +
          k +
          "</td><td>" +
          armWidths(k).u[c] +
          " / " +
          armWidths(k).d[c] +
          "</td><td>" +
          fmt(A.w7[k][c], "w7err") +
          "</td><td>" +
          (k === "A" ? "—" : (A.w7[k][c] / A.w7.A[c]).toFixed(2) + "×") +
          "</td></tr>",
      )
      .join("") +
    '</tbody></table><button data-page="evidence">Compare allocations →</button>';
  $("stats").innerHTML =
    "<dl>" +
    label("A route rate", pct(rate(a, c))) +
    label("B route rate", pct(rate(b, c))) +
    label("A − B", pp(share(a, c) - share(b, c))) +
    label("Equal-domain baseline", pct(A.eq[c])) +
    label("Token-weighted baseline", pct(A.tokw[c])) +
    label(
      "A lift · " + (st.base === "uniform" ? "uniform" : st.base === "eq" ? "equal" : "token"),
      (share(a, c) / base(c)).toFixed(2) + "×",
    ) +
    label("Effective domains", A.eff[c].toFixed(1)) +
    label("Pooled tool share", pct(A.tool[c])) +
    "</dl>";
  tabs();
}
function tabs() {
  for (let b of document.querySelectorAll("[data-tab]")) {
    let on = st.tab === b.dataset.tab;
    b.classList.toggle("active", on);
    b.setAttribute("aria-pressed", on);
    $(b.dataset.tab).hidden = !on;
  }
}
function rankButton(d, width, value, hint = "", low = false) {
  return (
    '<button class="rankrow" title="' +
    hint +
    '" data-domain="' +
    d +
    '"><span>' +
    labels[d] +
    (low ? " *" : "") +
    '</span><span class="track"><i style="width:' +
    100 * width +
    '%"></i></span><b>' +
    value +
    "</b></button>"
  );
}

const title = (s, sub = "") =>
  '<div class="head"><div><h2>' + s + '</h2><div class="sub">' + sub + "</div></div></div>";
const box = (body) => '<article class="card">' + body + "</article>";
function legend(series) {
  return (
    '<div class="linekey">' +
    series
      .map((t) => '<span style="color:var(--' + t[2] + ')">' + (t[3] ? "┄" : "━") + " " + t[0] + "</span>")
      .join("") +
    "</div>"
  );
}
function plot(series, limit, units, click = true) {
  const W = innerWidth < 600 ? 360 : 730,
    H = 246,
    x = (i) => 43 + ((W - 61) * i) / 62,
    y = (v) => 213 - (191 * v) / limit;
  let svg =
    '<svg class="chart ' +
    (click ? "click" : "") +
    '" viewBox="0 0 ' +
    W +
    " " +
    H +
    '" role="img" aria-label="' +
    units +
    ' across 63 layers" data-width="' +
    W +
    '"><rect x="' +
    x(47) +
    '" y="16" width="' +
    (x(62) - x(47)) +
    '" height="198" fill="var(--shade)"/>';
  for (let t of [0, 0.25, 0.5, 0.75, 1])
    svg +=
      '<path d="M43 ' +
      y(t * limit) +
      "H" +
      x(62) +
      '" stroke="var(--line)"/><text x="35" y="' +
      (y(t * limit) + 4) +
      '" text-anchor="end">' +
      Number((limit * t).toFixed(3)) +
      "</text>";
  for (let i of [0, 15, 31, 47, 62])
    svg += '<text x="' + x(i) + '" y="235" text-anchor="middle">L' + (i + 1) + "</text>";
  svg += '<path d="M' + x(st.l) + ' 18V214" stroke="var(--mut)" stroke-dasharray="3 4"/>';
  for (let [n, v, col, dash] of series) {
    svg +=
      '<polyline fill="none" stroke="var(--' +
      col +
      ')" stroke-width="' +
      (dash ? 1.6 : 2.6) +
      '" ' +
      (dash ? 'stroke-dasharray="4 4" opacity=".65"' : "") +
      ' stroke-linejoin="round" points="' +
      v.map((t, i) => x(i) + "," + y(t)).join(" ") +
      '"/><circle cx="' +
      x(st.l) +
      '" cy="' +
      y(v[st.l]) +
      '" r="4.3" fill="var(--' +
      col +
      ')" stroke="var(--panel)"/>';
  }
  return (
    legend(series) +
    svg +
    '</svg><div class="note"><b>L' +
    (st.l + 1) +
    "</b> · " +
    series.map(([n, v]) => n + " " + Number(v[st.l].toFixed(4))).join(" &nbsp; / &nbsp; ") +
    " " +
    units +
    "</div>"
  );
}
function depthPage() {
  const a = st.a,
    b = st.b,
    j = ls.map((l) => js(a, b, l)),
    m = j.indexOf(Math.max(...j)),
    k = ls.map((l) => overlap(a, b, l)),
    data = META.depth;
  const both = (key, f) =>
    [a, b].map((d, i) => [labels[d], ls.map((l) => layerStats(d, l)[key] * f), i ? "b" : "a"]);
  const gap = (a, b) => (a > 0 ? Math.max(0.1, Math.ceil(a * 10) / 10) : b);
  $("depthPage").innerHTML =
    '<div class="card"><div class="head"><h2>' +
    labels[a] +
    ' <span class="sub">vs</span> ' +
    labels[b] +
    '</h2><button data-page="map">Inspect L' +
    (st.l + 1) +
    ' →</button></div><label>Layer <input aria-label="Selected layer" type="range" min="1" max="63" value="' +
    (st.l + 1) +
    '" id="lrange"> ' +
    (st.l + 1) +
    "</label> &nbsp; " +
    (a === b
      ? "Same domain."
      : 'Largest separation <button id="peak">L' + (m + 1) + " · " + j[m].toFixed(3) + " nats</button>") +
    '</div><div class="two">' +
    box(
      title("Routing divergence", "Jensen–Shannon divergence · higher means less similar") +
        plot(
          [
            ["A vs B", j, "a"],
            ["Random ≈", ls.map(() => jsNull(a, b)), "mut", true],
          ],
          gap(Math.max(...j), 0.1),
          "nats",
        ) +
        '<p class="note">' +
        nullNote(a, b) +
        "</p>",
    ) +
    box(
      title("Shared top experts", "Intersection of the two top-32 sets · ties by lower ID") +
        plot(
          [
            ["Overlap", k, "b"],
            ["Random", ls.map(() => 4), "mut", true],
          ],
          32,
          "of 32",
        ),
    ) +
    box(
      title("Effective experts", "Gate-mass entropy transformed to an equivalent count") +
        plot([...both("eff_experts", 1), ["Uniform", ls.map(() => 256), "mut", true]], 256, "experts"),
    ) +
    box(
      title("Top-eight concentration", "Mass on each domain’s eight leading experts per layer") +
        plot([...both("top8", 100), ["Uniform", ls.map(() => 3.125), "mut", true]], 100, "%"),
    ) +
    "</div>" +
    box(
      '<div class="eyebrow">Across the corpus · independent of A and B</div><h2 class="story">Language-labeled domains separate late</h2><p>In the pooled corpus, 276 of 325 language pairs reach their largest routing divergence in the last 16 layers. Among pairs of the other 64 domains, just 34 of 2,016 do. The pattern persists on the within-fit holdout.</p>' +
        plot(
          [
            ["Language pairs", data.pooled.languages.curve, "b"],
            ["Other pairs", data.pooled.other.curve, "a"],
            ["Language holdout", data.holdout.languages.curve, "b", 1],
            ["Other holdout", data.holdout.other.curve, "a", 1],
          ],
          0.5,
          "nats",
        ) +
        "<p>Median pairwise divergence, with the last 16 layers shaded. Solid lines pool both splits. Dashed lines show the holdout alone. Domain pairs share inputs and are not independent.</p><table><thead><tr><th>Pairs peaking L48–63</th><th>Fit</th><th>Holdout</th><th>Pooled</th></tr></thead><tbody>" +
        [
          ["languages", "Language × language"],
          ["latin", "Latin-script subset"],
          ["other", "Other × other"],
          ["cross", "Language × other"],
          ["sizeLang", "Language · similar sizes"],
          ["sizeOther", "Other · similar sizes"],
        ]
          .map(
            ([key, name]) =>
              "<tr><td>" +
              name +
              "</td>" +
              ["fit", "holdout", "pooled"]
                .map((s) => "<td>" + data[s][key].late + " / " + num(data[s][key].n) + "</td>")
                .join("") +
              "</tr>",
          )
          .join("") +
        '</tbody></table><p class="note">Similar sizes restricts pairs to a pooled token-count ratio ≤ 1.5. Language labels come from the corpus. Script, dataset, task and token frequency can all contribute. No causal role is assigned to any layer.</p>',
    ) +
    box(
      title(
        "Domain specialization is strongest in the middle",
        "Median divergence of each domain from pooled traffic, by layer",
      ) +
        plot(
          [
            ["All 90 domains", data.pooled.pool, "a"],
            ["Within-fit holdout", data.holdout.pool, "b", 1],
          ],
          0.4,
          "nats",
        ) +
        "<p>The average of layer medians is highest in L32–47 in each split. This domain-to-pool measure answers a different question from pairwise divergence.</p>",
    );
  $("lrange").onchange = (ev) => {
    select(+ev.target.value - 1, st.e);
    $("lrange").focus({ preventScroll: true });
  };
  if ($("peak")) $("peak").onclick = () => select(m, st.e);
}
function bindLines() {
  for (let el of document.querySelectorAll("section:not([hidden]) svg.click")) {
    const at = (ev) =>
      Math.min(
        62,
        Math.max(
          0,
          Math.round(
            ((((ev.clientX - el.getBoundingClientRect().left) * +el.dataset.width) /
              el.getBoundingClientRect().width -
              43) *
              62) /
              (+el.dataset.width - 61),
          ),
        ),
      );
    el.onclick = (ev) => select(at(ev), st.e);
    el.onpointermove = (ev) => tip(ev, "Select L" + (at(ev) + 1));
    el.onpointerleave = untip;
  }
}
function dist(a, b) {
  if (st.band === "one") return js(a, b, st.l);
  let [lo, hi] = bands[st.band],
    sum = 0;
  for (let i = lo - 1; i < hi; i++) sum += js(a, b, i);
  return sum / (hi - lo + 1);
}
function matrixPage() {
  const a = st.a,
    b = st.b;
  const order = META.groups.find((g) => g.name === st.section)?.ids || ordered;
  const zoom = order.length < 90;
  const nearest = order.filter((d) => d !== a).sort((u, v) => dist(u, a) - dist(v, a));
  $("matrixPage").innerHTML =
    '<div class="workspace">' +
    box(
      title(
        zoom ? st.section + " · " + order.length + " domains" : "Domain × domain",
        "Mean Jensen–Shannon divergence in nats · smaller values indicate more similar routing.",
      ) +
        '<div class="linekey"><span>Similar · 0</span><span class="ramp" id="mramp"></span><span>ln 2 · different</span></div><div class="scroll"><canvas id="matrix" tabindex="0" aria-label="90 by 90 domain matrix. Use arrows to change A and B. Enter for depth."></canvas></div><p class="note">Within each section, adjacent domains have similar routing across all 63 layers. Order stays fixed as you change depth. Hover or select a pair.</p>',
    ) +
    '<aside class="card"><div class="eyebrow">Row A · Column B</div><h2>' +
    labels[a] +
    " / " +
    labels[b] +
    '</h2><div class="big">' +
    dist(a, b).toFixed(4) +
    ' <small>nats</small></div><div class="presets"><button data-page="depth">Depth profile →</button><button data-page="map">Expert map →</button></div>' +
    (st.band === "one"
      ? '<label>Layer <input id="ml" type="range" min="1" max="63" value="' +
        (st.l + 1) +
        '"> L' +
        (st.l + 1) +
        "</label>"
      : "") +
    '<p class="note">' +
    nullNote(a, b) +
    "</p><h3>Nearest to " +
    labels[a] +
    '</h3><p class="note">Select to set B. Bar length shows 1 − JSD / ln 2.</p>' +
    nearest
      .slice(0, 14)
      .map((d) => rankButton(d, 1 - dist(a, d) / Math.LN2, dist(a, d).toFixed(4)))
      .join("") +
    "<p>Median fit–holdout correlation of A’s layer shares: " +
    META.depth.stability.byDomain[a].toFixed(3) +
    ".</p></aside></div>";
  const cv = $("matrix"),
    w = Math.max(
      zoom ? Math.min(660, 128 + order.length * 15) : 293,
      Math.min(915, cv.parentElement.clientWidth),
    ),
    g = context(cv, w, w),
    o = zoom ? 124 : 77,
    size = (w - o - 8) / order.length;
  cv.setAttribute(
    "aria-label",
    order.length +
      " by " +
      order.length +
      " matrix, " +
      labels[a] +
      " vs " +
      labels[b] +
      ". Use arrows to select and Enter for depth.",
  );
  let stops = dark() ? seqDark : seqLight,
    pal = colors(stops);
  $("mramp").style.background = "linear-gradient(90deg," + stops.slice().reverse().join(",") + ")";
  for (let i = 0; i < order.length; i++)
    for (let j = 0; j < order.length; j++) {
      let xx = Math.round(o + j * size),
        yy = Math.round(o + i * size);
      g.fillStyle = pal[Math.round(256 * (1 - dist(order[i], order[j]) / Math.LN2))];
      g.fillRect(xx, yy, Math.round(o + (j + 1) * size) - xx, Math.round(o + (i + 1) * size) - yy);
    }
  g.fillStyle = css("ink");
  g.textAlign = "center";
  if (zoom) {
    g.font = "11px Segoe UI, sans-serif";
    g.textAlign = "right";
    for (let i = 0; i < order.length; i++) {
      let pos = o + (i + 0.5) * size;
      g.fillStyle = css(order[i] === a ? "b" : "ink");
      g.fillText(labels[order[i]], o - 6, pos + 4, o - 10);
      g.save();
      g.translate(pos + 4, o - 6);
      g.rotate(-Math.PI / 2);
      g.textAlign = "left";
      g.fillStyle = css(order[i] === b ? "b" : "ink");
      g.fillText(labels[order[i]], 0, 0, o - 10);
      g.restore();
    }
  } else
    for (let [a0, a1, name] of [
      [0, 30, "Priority"],
      [30, 64, "Contrast"],
      [64, 90, "Languages"],
    ]) {
      let mid = o + ((a0 + a1) * size) / 2;
      g.fillText(name, mid, 17);
      g.save();
      g.translate(14, mid);
      g.rotate(-Math.PI / 2);
      g.fillText(name, 0, 0);
      g.restore();
      if (a0) {
        g.fillStyle = css("panel");
        g.fillRect(o + size * a0, o, 1, w - o);
        g.fillRect(o, o + size * a0, w - o, 1);
        g.fillStyle = css("ink");
      }
    }
  const x = o + order.indexOf(b) * size,
    y = o + order.indexOf(a) * size;
  g.strokeStyle = css("b");
  g.strokeRect(o, y, w - o - 8, size);
  g.strokeRect(x, o, size, w - o - 8);
  mark(g, x, y, size, size);
  if (!zoom) g.fillText("B", x + size / 2, 60);
  if (!zoom) g.fillText("A", 52, y + size / 2 + 4);
  const at = (ev) => {
    let r = cv.getBoundingClientRect();
    return [ev.clientY - r.top, ev.clientX - r.left].map((n) => order[Math.floor((n - o) / size)]);
  };
  cv.onpointermove = (ev) => {
    let [u, v] = at(ev);
    if (u === undefined || v === undefined) return untip();
    tip(ev, labels[u] + " / " + labels[v] + "<br>" + dist(u, v).toFixed(4) + " nats");
  };
  cv.onpointerleave = untip;
  cv.onclick = (ev) => {
    let [u, v] = at(ev);
    if (u !== undefined && v !== undefined) {
      st.a = u;
      st.b = v;
      st.metric = "diff";
      draw();
    }
  };
  cv.onkeydown = (ev) => {
    if (ev.key === "Enter") return page("depth");
    let mv = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[ev.key];
    if (!mv) return;
    ev.preventDefault();
    st.a = order[order.indexOf(a) + mv[0]] ?? a;
    st.b = order[order.indexOf(b) + mv[1]] ?? b;
    draw();
    $("matrix").focus({ preventScroll: true });
  };
  if ($("ml")) $("ml").onchange = (ev) => select(+ev.target.value - 1, st.e);
}

function policy(k) {
  const w = A.w[k],
    h = A.w.hawk_308v2;
  return ls.map((l) => {
    let up = 0,
      down = 0,
      change = 0,
      bytes = 0,
      touch = 0,
      touchB = 0,
      swaps = 0;
    for (let e = 0; e < 256; e++) {
      let c = l * 256 + e,
        u = w.u[c] - h.u[c],
        d = w.d[c] - h.d[c];
      bytes += (w.u[c] + w.d[c]) / 256;
      change += (u + d) / 256;
      if (u || d) {
        touch += share(st.a, c);
        touchB += share(st.b, c);
        if (u + d > 0) up++;
        else if (u + d < 0) down++;
        else swaps++;
      }
    }
    return { layer: l + 1, up, down, swaps, bytes, change, touch, touchB };
  });
}
const total = (r, k) => r.reduce((t, v) => t + v[k], 0);
function allocation() {
  const k = st.scheme === "hawk_308v2" ? "v3_385" : st.scheme;
  const rows = policy(k),
    w = rows[st.l],
    name = META.widths[k];
  return box(
    '<div class="head"><h2>Which experts changed?</h2><button id="openDelta">Show on atlas →</button></div><p>' +
      name +
      " compared with Hawk 3.08 v2. All shares use the same 3.25 routing. Hovering or selecting a layer does not simulate a new router.</p>" +
      '<div class="tabs">' +
      ["v3_385", "arm2"]
        .map(
          (key) =>
            '<button data-policy="' +
            key +
            '" class="' +
            (key === k ? "active" : "") +
            '">' +
            META.widths[key] +
            "</button>",
        )
        .join("") +
      "</div>" +
      '<div class="call"><b>' +
      total(rows, "bytes").toFixed(3) +
      " GiB routed</b> · " +
      num(total(rows, "up")) +
      " experts gained bits · " +
      num(total(rows, "down")) +
      " lost bits · " +
      num(total(rows, "swaps")) +
      " changed orientation at equal width</div>" +
      plot(
        [
          [labels[st.a], rows.map((t) => 100 * t.touch), "a"],
          [labels[st.b], rows.map((t) => 100 * t.touchB), "b"],
        ],
        100,
        "% affected gate mass",
      ) +
      "<p><b>L" +
      w.layer +
      "</b> · " +
      w.up +
      " gained, " +
      w.down +
      " lost, " +
      w.swaps +
      " reshuffled · " +
      signed(w.change * 1024) +
      " MiB</p>" +
      '<div class="scroll"><table><thead><tr><th>Layers</th><th>Hawk GiB</th><th>' +
      name +
      " GiB</th><th>Δ GiB</th><th>A affected</th><th>B affected</th></tr></thead><tbody>" +
      Object.values(bands)
        .map(([l, h]) => {
          let r = rows.slice(l - 1, h),
            c = total(r, "change"),
            b = total(r, "bytes");
          return (
            "<tr><td>" +
            l +
            "–" +
            h +
            "</td><td>" +
            (b - c).toFixed(2) +
            "</td><td>" +
            b.toFixed(2) +
            "</td><td>" +
            signed(c) +
            "</td><td>" +
            pct(total(r, "touch") / r.length) +
            "</td><td>" +
            pct(total(r, "touchB") / r.length) +
            "</td></tr>"
          );
        })
        .join("") +
      '</tbody></table></div><p class="note">Only routed trellises. Affected share averages layers equally and includes equal-size changes. A 1-bit change in one projection is 4 MiB.</p>',
  );
}
const median = (v) => {
  const s = v.slice().sort((x, y) => x - y),
    m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const order7 = ["A", "B", "C", "hawk"];
const interval = ([v, lo, hi]) => {
  const p = (x) => signed(100 * x) + "%",
    s = p(v) + " [" + p(lo) + ", " + p(hi) + "]";
  return lo > 0 || hi < 0 ? "<b>" + s + "</b>" : s;
};
function wave7Changes() {
  const cells = list(C),
    delta = cells.map((c) => A.w.hawk_308v2.d[c] - A.w.arm2.d[c]);
  return [
    ["B vs A", "New codebook, same widths", "BA", cells],
    ["C vs A", "Down projection one bit narrower", "CA", cells.filter((c) => delta[c] === -1)],
    ["C vs A", "Down width unchanged", "CA", cells.filter((c) => delta[c] === 0)],
    ["C vs A", "Down projection one bit wider", "CA", cells.filter((c) => delta[c] === 1)],
  ].map(([pair, what, key, ids]) => {
    const q = ids.map((c) => A.w7[key[0]][c] / A.w7[key[1]][c]);
    return { pair, what, n: ids.length, median: median(q), lower: q.filter((x) => x < 1).length / q.length };
  });
}
A.wave7Changes = wave7Changes;
function wave7() {
  const W = META.wave7,
    head = order7.map((k) => "<th>" + W.names[k] + "</th>").join(""),
    results = (metric) =>
      '<div class="scroll"><table class="w7res"><thead><tr><th>' +
      (metric === "kl" ? "KL vs BF16" : "Top-1 disagreement") +
      "</th><th>Tokens</th>" +
      head +
      "</tr></thead><tbody>" +
      W.results
        .map((r) => {
          const best = Math.min(...order7.map((k) => r[metric][k]));
          return (
            "<tr><td>" +
            r.slice +
            "</td><td>" +
            num(r.tokens) +
            "</td>" +
            order7
              .map((k) => {
                const s = metric === "kl" ? r.kl[k].toFixed(6) : pct(r.dis[k]);
                return "<td>" + (r[metric][k] === best ? "<b>" + s + "</b>" : s) + "</td>";
              })
              .join("") +
            "</tr>"
          );
        })
        .join("") +
      "</tbody></table></div>",
    paired = (rows, first, name) =>
      '<div class="scroll"><table><thead><tr><th>' +
      first +
      "</th><th>KL change [95% CI]</th><th>Disagreement change [95% CI]</th></tr></thead><tbody>" +
      rows
        .map((p) => "<tr><td>" + name(p) + "</td><td>" + interval(p.kl) + "</td><td>" + interval(p.dis) + "</td></tr>")
        .join("") +
      "</tbody></table></div>",
    pairName = (p) => W.names[p.cand] + " vs " + W.names[p.ref],
    all = W.pairs.filter((p) => p.slice === W.results[0].slice),
    drift = ["A", "B", "C"].map((k, i) => [k === "C" ? "Hawk-Match (Arm C)" : "Arm " + k, W.drift[k].router_kl_asst, ["a", "b", "ink"][i], i === 2]),
    top = Math.max(...drift.flatMap((d) => d[1]));
  return (
    box(
      title("Wave 7 · three builds on one pipeline", "Development set · 89 families · lower is better · bold marks the lowest") +
        "<p>All three are the same total size, about 409.7 GiB on disk each. Arm B keeps Arm A’s widths and changes the codebook. Hawk-Match (Arm C) uses the Hawk 3.08 v2 widths with A’s codebook. They split the space differently: A and B give " +
        W.routed_gib.A.toFixed(1) +
        " GiB to routed experts and 6 bits to every dense projection, while C gives " +
        W.routed_gib.C.toFixed(1) +
        " GiB to routed experts and drops dense projections to 5 bits from layer 7. So C vs A is an equal-size test that cannot separate the dense bits from the choice of experts.</p>" +
        results("kl") +
        results("dis") +
        "<h3>Paired differences · assistant tokens</h3>" +
        paired(all, "Comparison", pairName) +
        "<p><b>Bold</b> intervals exclude zero. Hawk-Match (Arm C) has higher KL than A and than B. B and A are not separated overall. The last row compares identical widths built by different pipelines.</p>" +
        "<details><summary>Every slice</summary>" +
        paired(W.pairs, "Slice and comparison", (p) => p.slice + " · " + pairName(p)) +
        "</details>" +
        '<p class="note">Paired bootstrap over families, 30,000 draws. Many comparisons on one development set, with no correction for multiplicity. Only ten families contribute tool calls and seven contribute reasoning.</p>',
    ) +
    '<div class="two">' +
    box(
      title("What each change did to individual experts", "Median ratio of the encoder’s down-projection error · below 1 is lower") +
        '<div class="scroll"><table id="w7changes"><thead><tr><th>Comparison</th><th>Experts</th><th>Median ratio</th><th>Share lower</th></tr></thead><tbody>' +
        wave7Changes()
          .map(
            (r) =>
              "<tr><td>" + r.pair + " · " + r.what + "</td><td>" + num(r.n) + "</td><td>" + r.median.toFixed(2) + "×</td><td>" + +(100 * r.lower).toFixed(1) + "%</td></tr>",
          )
          .join("") +
        '</tbody></table></div><p>Down-projection width dominates this measure. The new codebook lowers it for most experts by a few percent, and that gain does not appear in output KL.</p><button data-w7show="CA">Map C vs A →</button> <button data-w7show="BA">Map B vs A →</button><p class="note">Each build measures error on its own quantized activations. It says nothing about the up projection and is not output fidelity.</p>',
    ) +
    box(
      title("Router drift by layer", "KL between BF16 and quantized router choices · assistant tokens · lower is better") +
        plot(drift, Math.ceil(top * 500) / 500, "nats") +
        '<p class="note">Teacher-forced development pass. The three builds nearly coincide at every depth. Layer 0 is dense and has no router.</p>',
    ) +
    "</div>"
  );
}
function evidencePage() {
  $("evidencePage").innerHTML = wave7() + allocation();
  $("openDelta").onclick = () => {
    if (st.scheme === "hawk_308v2") st.scheme = "v3_385";
    st.metric = "change";
    page("map");
  };
}
function methodsPage() {
  $("methodsPage").innerHTML =
    '<div class="two">' +
    [
      [
        "Random versus uniform",
        "If every expert has equal selection probability, a token picks a given expert with probability 8/256 = 3.125%. With exchangeable weights the expected gate share is 1/256 = 0.390625%. Two independently ranked sets of 32 experts share four on average.",
        "Perfectly uniform traffic has 256 effective experts, 3.125% mass on any eight, and zero divergence. Finite samples fluctuate. Random divergence is a second-order approximation for independent tokens selecting eight distinct experts with equal weights. Real tokens are correlated and gates unequal. This is a scale reference, not a significance test.",
      ],
      [
        "Outlier rankings",
        "Each hit is one token selecting an expert. Compare a domain’s rate with the arithmetic mean over the other 89 domains. The largest percentage-point gap highlights specialization. Evenness uses the standard deviation of all 90 rates. Typicality uses RMS distance to 3.125%.",
        "These are observed rates from one quantized router. A high rate can reflect source formatting or repeated context and does not imply the expert is dedicated to the domain.",
      ],
      [
        "What was routed?",
        "The HawkBearPig 3.25 bpw quantized checkpoint routed 5.5 million tokens through its own residual stream. The fit corpus includes 4,319,573 fit tokens and 1,180,427 within-fit holdout tokens. The atlas pools them. No sealed test data appear here.",
        "Layer 0 is dense. Each of 63 routed layers chooses 8 of 256 experts per token. Expert IDs are local to a layer. Selecting a precision scheme changes the overlay only.",
      ],
      [
        "How often versus how much?",
        "Hits count routed tokens. Route rate divides hits by domain tokens and sums to eight over the experts. Gate share divides the routing weight received by total gate mass in that layer and domain. It sums to one.",
        "A − B is in percentage points (pp). Lift and ratio use log₂, so +1 means twice the baseline or B. Hatching marks undefined or filtered cells. Sparse means fewer than ten hits. Clipping affects color only.",
      ],
      [
        "What counts as specialized?",
        "Effective domains = exp(entropy) of the 90 shares normalized across domains, weighting domains equally. Effective experts uses the 256 shares within one domain and layer. Top-eight concentration sums the eight largest shares across the domain.",
        "Tool share pools 56,204 tool tokens over all domains. It does not follow the A/B selectors. Squared gate mass was not saved for the 90-domain table.",
      ],
      [
        "How similar are two domains?",
        "Jensen–Shannon divergence uses natural logs and ranges from zero to ln 2. Matrix band values average the layer divergences. Within priority, contrast and languages, average-linkage clustering uses the mean divergence across all layers. Neighboring leaves are ordered to minimize total adjacent distance. This compares routing profiles, not simultaneous token-level activations.",
        "Fit–holdout stability is the Pearson correlation of the two 256-entry share vectors. Median across 5,670 domain and layer combinations: " +
          META.depth.stability.median.toFixed(3) +
          ". Shorter samples can increase divergence.",
      ],
      [
        "Pins and widths",
        "The 843 pins are workload specialists.",
        "Precision views show file widths, not resident GPU bytes. The study is exploratory and does not establish causal specialization.",
      ],
    ]
      .concat([
        [
          "Wave 7 builds",
          "Three complete builds of the same 63 routed layers, all the same total size. Arm A: per-expert widths with the standard mul1 codebook. Arm B: the same widths with a CPTC E2M5 Q6 L16 codebook. Hawk-Match (Arm C): Hawk 3.08 v2 widths with mul1. Dense projections are 6 bits in A and B, and 6 bits for layers 0–6 then 5 bits in C.",
          "Build error is the value the encoder reports for each down projection, weighted by that build’s calibration activations. Inputs differ between builds because each calibrates on its own quantized upstream layers. Compare the sizes of effects, and use the development-set KL for fidelity.",
        ],
      ])
      .map(([h, p, q]) => box("<h2>" + h + "</h2><p>" + p + "</p><p>" + q + "</p>"))
      .join("") +
    "</div>";
}

function csv() {
  const name = st.metric,
    aa = D[st.a],
    bb = D[st.b],
    rows = [
      [
        "layer",
        "expert",
        "view_" + name + (name === "w7err" ? "_" + st.w7arm : name === "w7ratio" ? "_" + st.w7pair : ""),
        "share_" + aa + "_A",
        "share_" + bb + "_B",
        "hits_A",
        "hits_B",
        "rate_A",
        "rate_B",
        "tokens_A",
        "tokens_B",
        "token_base",
        "equal_base",
        "effective_domains",
        "tool_share",
        "pinned",
        "hawk_u",
        "hawk_d",
        "v3_u",
        "v3_d",
        "arms_ab_u",
        "arms_ab_d",
        "metric",
        "baseline",
        "scheme",
        "split",
        "version",
        "uniform_rate",
        "uniform_share",
        "rate_A_over_uniform",
        "sparse_filter",
        "units",
        "w7_down_error_A",
        "w7_down_error_B",
        "w7_down_error_C",
      ],
    ];
  const unit =
    {
      diff: "share_difference",
      lift: "log2",
      ratio: "log2",
      eff: "domains",
      change: "bits_up_plus_down_delta",
      width_u: "bits",
      width_d: "bits",
      w7err: "encoder_error",
      w7ratio: "log2",
    }[name] || "fraction";
  for (let i = 0; i < C; i++) {
    let v = visible(i);
    rows.push([
      (i >> 8) + 1,
      i % 256,
      Number.isFinite(v) ? v : "",
      share(st.a, i),
      share(st.b, i),
      hits(st.a, i),
      hits(st.b, i),
      rate(st.a, i),
      rate(st.b, i),
      META.tokens[st.a],
      META.tokens[st.b],
      A.tokw[i],
      A.eq[i],
      A.eff[i],
      A.tool[i],
      A.pins[i],
      ...Object.values(A.w).flatMap((w) => [w.u[i], w.d[i]]),
      name,
      st.base,
      st.scheme,
      "pooled",
      "1.0-rc7",
      uniformRate,
      uniformShare,
      rate(st.a, i) / uniformRate,
      st.weak,
      unit,
      A.w7.A[i],
      A.w7.B[i],
      A.w7.C[i],
    ]);
  }
  return rows.map((r) => r.join(",")).join("\n");
}
A.csv = csv;
function exportData() {
  let data,
    fn = st.page + "_" + D[st.a] + "_" + D[st.b];
  if (st.page === "outliers") {
    data = outCSV();
    fn =
      "outliers_" +
      st.kind +
      "_" +
      st.scope +
      "_" +
      st.cut +
      (st.noPri ? "_no_priority" : "") +
      (st.noCon ? "_no_contrast" : "") +
      (st.noLang ? "_no_languages" : "") +
      "_" +
      st.changeFilter;
  } else if (st.page === "matrix") {
    data = ["domain_A,domain_B,depth,js_nats,random_js_approx"];
    const ids = META.groups.find((g) => g.name === st.section)?.ids || ordered;
    fn += "_" + st.section;
    for (let [ix, a] of ids.entries())
      for (let b of ids.slice(ix + 1))
        data.push(
          [D[a], D[b], st.band === "one" ? "L" + (st.l + 1) : st.band, dist(a, b), jsNull(a, b)].join(","),
        );
    data = data.join("\n");
  } else if (st.page === "depth") {
    data = [
      "layer,domain_A,domain_B,js_nats,shared_top32,effective_A,effective_B,top8_A,top8_B,median_language_pairs,median_other_pairs,random_js_approx,random_shared32,uniform_effective,uniform_mass8",
      ...ls.map((l) => {
        let a = layerStats(st.a, l),
          b = layerStats(st.b, l);
        return [
          l + 1,
          D[st.a],
          D[st.b],
          js(st.a, st.b, l),
          overlap(st.a, st.b, l),
          a.eff_experts,
          b.eff_experts,
          a.top8,
          b.top8,
          META.depth.pooled.languages.curve[l],
          META.depth.pooled.other.curve[l],
          jsNull(st.a, st.b),
          4,
          256,
          0.03125,
        ].join(",");
      }),
    ].join("\n");
  } else if (st.page === "evidence") {
    let k = st.scheme === "hawk_308v2" ? "v3_385" : st.scheme;
    data = [
      "layer,gained,lost,swapped,routed_GiB,delta_GiB,affected_" +
        D[st.a] +
        "_A,affected_" +
        D[st.b] +
        "_B,scheme",
      ...policy(k).map((row) => [...Object.values(row), k].join(",")),
    ].join("\n");
  } else {
    data = csv();
    fn += "_" + st.metric;
  }
  let url = URL.createObjectURL(new Blob([data], { type: "text/csv;charset=utf-8" })),
    link = document.createElement("a");
  link.href = url;
  link.download = "ergo_" + fn + ".csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}
function page(p) {
  st.page = p;
  focusCell = true;
  draw();
  window.scrollTo(0, 0);
}
function draw() {
  untip();
  const p = st.page,
    m = st.metric,
    def = pages[p];
  $("headline").textContent = def[1];
  $("intro").textContent = def[2];
  $("kicker").textContent =
    "Ergo 1.1T   /   " +
    def[0] +
    "   ·   " +
    (p === "map" ? "63 layers × 256 experts" : p === "matrix" ? "4,005 pairs" : "Routing study");
  for (let k of Object.keys(pages)) $(k + "Page").hidden = k !== p;
  for (let b of document.querySelectorAll("nav button")) {
    b.classList.toggle("active", b.dataset.page === p);
    b.setAttribute("aria-current", b.dataset.page === p ? "page" : "false");
  }
  $("pairBox").hidden = p === "outliers" || p === "methods";
  $("csv").hidden = p === "methods";
  $("metbox").hidden = p !== "map";
  $("bandbox").hidden = $("sectionBox").hidden = p !== "matrix";
  if (p === "matrix") {
    let ids = META.groups.find((g) => g.name === st.section)?.ids;
    if (ids && (!ids.includes(st.a) || !ids.includes(st.b))) st.section = "all";
    $("section").value = st.section;
  }
  $("basebox").hidden = p !== "map" || (m !== "lift" && st.drank !== "lift");
  $("schemebox").hidden = p !== "map" || !["width_u", "width_d", "change"].includes(m);
  $("armbox").hidden = p !== "map" || m !== "w7err";
  $("vsbox").hidden = p !== "map" || m !== "w7ratio";
  $("weakbox").hidden = !["ratio", "lift"].includes(m);
  $("lock").parentElement.hidden = ["width_u", "width_d", "change", "eff"].includes(m);
  for (let id of ["da", "db"])
    for (let o of $(id).options) {
      let i = +o.value,
        t = labels[i] + (innerWidth < 650 ? "" : " · " + num(META.tokens[i]) + " tokens");
      if (o.textContent !== t) o.textContent = t;
    }
  for (let id of [
    "metric",
    "scheme",
    "base",
    "w7arm",
    "w7pair",
    "band",
    "rank",
    "drank",
    "kind",
    "range",
    "scope",
    "minimum",
    "cut",
    "changeFilter",
  ])
    $(id).value = st[id];
  $("da").value = st.a;
  $("db").value = st.b;
  for (let [id, key] of [
    ["weak", "weak"],
    ["lock", "lock"],
  ])
    $(id).checked = st[key];
  for (let b of $("presets").children) {
    let [a1, b1] = META.presets[+b.dataset.idx];
    b.classList.toggle("active", D[st.a] === a1 && D[st.b] === b1);
  }
  ({
    map: mapPage,
    outliers: outliersPage,
    matrix: matrixPage,
    depth: depthPage,
    evidence: evidencePage,
    methods: methodsPage,
  })[p]();
  bindLines();
  save();
}
async function init() {
  await load();
  $("nav").innerHTML = Object.entries(pages)
    .map(([k, v]) => '<button data-page="' + k + '">' + v[0] + "</button>")
    .join("");
  for (let id of ["da", "db"]) $(id).innerHTML = grouped((d) => option(d, labels[d]));
  $("section").onchange = (ev) => {
    st.section = ev.target.value;
    let ids = META.groups.find((g) => g.name === st.section)?.ids;
    if (ids) {
      if (!ids.includes(st.a)) st.a = ids[0];
      if (!ids.includes(st.b) || st.b === st.a)
        st.b = ids.filter((i) => i !== st.a).sort((u, v) => dist(st.a, u) - dist(st.a, v))[0];
    }
    draw();
  };
  scopeOptions();
  for (let id of ["noPri", "noCon", "noLang"])
    $(id).onchange = () => {
      st[id] = $(id).checked;
      scopeOptions();
      resetLeader();
    };
  $("range").innerHTML = options({
    all: "All 63 layers",
    early: "L1–15",
    mid: "L16–31",
    late: "L32–47",
    end: "L48–63",
  });
  for (let id of ["kind", "scope", "range", "minimum", "cut", "changeFilter"])
    $(id).onchange = () => {
      st[id] = $(id).value;
      shown = 15;
      if (["typical", "broad"].includes(st.kind)) {
        st.scope = "all";
        st.minimum = "0";
      }
      resetLeader();
    };
  $("metric").innerHTML = options(metrics);
  $("scheme").innerHTML = options(META.widths);
  $("w7arm").innerHTML = options(arms);
  $("w7pair").innerHTML = options(armPairs);
  $("band").innerHTML = options({
    all: "All 63 layers",
    early: "L1–15",
    mid: "L16–31",
    late: "L32–47",
    end: "L48–63",
    one: "Selected layer",
  });
  $("presets").innerHTML = META.presets
    .map((x, i) => '<button data-idx="' + i + '">' + x[2] + "</button>")
    .join("");
  document.addEventListener("click", (ev) => {
    let b = ev.target.closest("button");
    if (!b) return;
    let d = b.dataset;
    if (d.page === "outliers") {
      makeProfiles();
      let v = findRank()[0];
      if (v) {
        st.a = v.d;
        st.l = v.i >> 8;
        st.e = v.i % 256;
      }
    }
    if (d.w7show) {
      st.metric = "w7ratio";
      st.w7pair = d.w7show;
      return page("map");
    }
    if (d.page) return page(d.page);
    if (st.page === "outliers") return expertClick(d);
    if (d.idx !== undefined) {
      let v = META.presets[+d.idx];
      st.a = D.indexOf(v[0]);
      st.b = D.indexOf(v[1]);
      st.metric = "diff";
      st.l = ls.reduce((best, l) => (js(st.a, st.b, l) > js(st.a, st.b, best) ? l : best), 0);
      st.e = es.reduce(
        (best, e) =>
          val("diff", st.a, st.b, st.l * N + e) > val("diff", st.a, st.b, st.l * N + best) ? e : best,
        0,
      );
      focusCell = true;
      draw();
    }
    if (d.e !== undefined) select(st.l, +d.e);
    if (d.tab) {
      st.tab = d.tab;
      tabs();
      save();
    }
    if (d.domain !== undefined) {
      st[st.page === "matrix" ? "b" : "a"] = +d.domain;
      draw();
    }
    if (d.policy) {
      st.scheme = d.policy;
      draw();
    }
  });
  for (let id of ["metric", "scheme", "band", "base", "rank", "drank", "w7arm", "w7pair"])
    $(id).onchange = () => {
      st[id] = $(id).value;
      draw();
    };
  for (let [id, key] of [
    ["weak", "weak"],
    ["lock", "lock"],
  ])
    $(id).onchange = () => {
      st[key] = $(id).checked;
      draw();
    };
  $("da").onchange = () => {
    st.a = +$("da").value;
    draw();
  };
  $("db").onchange = () => {
    st.b = +$("db").value;
    draw();
  };
  $("swap").onclick = () => {
    [st.a, st.b] = [st.b, st.a];
    draw();
  };
  $("search").onsubmit = (e) => {
    e.preventDefault();
    let m = $("find")
      .value.trim()
      .match(/^L?(\d+)\s*[, /:eE]+\s*(\d+)$/i);
    if (!m || +m[1] < 1 || +m[1] > 63 || +m[2] > 255) return toast("Enter L1–63 and e0–255");
    select(+m[1] - 1, +m[2]);
    $("find").value = "";
    $("heat").focus({ preventScroll: true });
  };
  $("csv").onclick = exportData;
  $("theme").onclick = () => {
    theme(!dark());
    draw();
  };
  $("copy").onclick = async () => {
    let frag = hash(),
      online = location.protocol.startsWith("http");
    try {
      await navigator.clipboard.writeText(online ? location.href.split("#")[0] + frag : frag);
      toast(online ? "View URL copied" : "Fragment copied · append to atlas.html");
    } catch {
      $("frag").value = frag;
      $("linkbox").showModal();
      $("frag").select();
    }
  };
  $("close").onclick = () => $("linkbox").close();
  $("app").hidden = false;
  $("loading").hidden = true;
  let timer;
  window.onresize = () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      focusCell = true;
      draw();
    }, 100);
  };
  window.onhashchange = () => {
    restore();
    draw();
  };
  restore();
  draw();
  A.ready = true;
  document.body.dataset.ready = "1";
}
init().catch((e) => {
  A.error = String(e);
  $("loading").hidden = false;
  $("loading").textContent = "Atlas could not open. " + e;
});
