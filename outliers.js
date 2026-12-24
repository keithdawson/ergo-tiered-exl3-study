// These rate statistics use top-eight selection counts, distinct from normalized gate mass.
const ordered = META.groups.flatMap((g) => g.ids);
const grouped = (fn) =>
  META.groups
    .map(
      (g) =>
        '<optgroup label="' + g.name + " · " + g.ids.length + '">' + g.ids.map(fn).join("") + "</optgroup>",
    )
    .join("");
const uniformRate = 8 / 256,
  uniformShare = 1 / 256;
function jsNull(a, b) {
  return a === b ? 0 : ((256 - 8) / (8 * 8)) * (1 / META.tokens[a] + 1 / META.tokens[b]);
}
function nullNote(a, b) {
  return a === b
    ? "The two selections are identical. Divergence is zero by construction."
    : "Uniform routing gives 0 nats in the population. For these sample sizes, independent equal-weight top-eight draws give about " +
        jsNull(a, b).toFixed(6) +
        " nats of sampling divergence.";
}
let profiles,
  ranking = [],
  shown = 15;
function makeProfiles() {
  if (profiles) return;
  profiles = list(C).map((i) => {
    let peak = 0,
      sum = 0,
      sq = 0,
      err = 0;
    for (let d of ds) {
      const v = rate(d, i);
      if (v > rate(peak, i)) peak = d;
      sum += v;
      sq += v * v;
      err += (v - uniformRate) ** 2;
    }
    return {
      i,
      peak,
      sum,
      mean: sum / 90,
      sd: Math.sqrt(Math.max(0, sq / 90 - (sum / 90) ** 2)),
      rms: Math.sqrt(err / 90),
    };
  });
}
function outRow(i, d) {
  const p = profiles[i],
    v = rate(d, i),
    elsewhere = (p.sum - v) / 89;
  return { ...p, d, v, elsewhere, gap: v - elsewhere };
}
const hideKeys = { Priority: "noPri", Contrast: "noCon", Languages: "noLang" },
  sectionOf = {};
for (let g of META.groups) for (let d of g.ids) sectionOf[d] = g.name;
const hiddenGroup = (name) => st[hideKeys[name]],
  hidden = (d) => hiddenGroup(sectionOf[d]),
  anyHidden = () => Object.values(hideKeys).some((k) => st[k]),
  visibleGroups = () => META.groups.filter((g) => !hiddenGroup(g.name));
function scopeOptions() {
  // At least one section must stay visible.
  if (Object.values(hideKeys).every((k) => st[k])) st.noLang = false;
  if (st.scope !== "all" && hidden(D.indexOf(st.scope))) st.scope = "all";
  const on = Object.values(hideKeys).filter((k) => st[k]).length;
  for (let k of Object.values(hideKeys)) {
    $(k).checked = st[k];
    $(k).disabled = on === 2 && !st[k];
  }
  const shownCount = visibleGroups().reduce((t, g) => t + g.ids.length, 0);
  $("scope").innerHTML =
    option("all", anyHidden() ? "Visible peaks · " + shownCount + " domains" : "All 90 domains") +
    visibleGroups()
      .map(
        (g) =>
          '<optgroup label="' +
          g.name +
          " · " +
          g.ids.length +
          '">' +
          g.ids.map((d) => option(D[d], labels[d])).join("") +
          "</optgroup>",
      )
      .join("");
  $("scope").value = st.scope;
}
function resetLeader() {
  shown = 15;
  let r = findRank()[0];
  if (r) {
    st.a = r.d;
    st.l = r.i >> 8;
    st.e = r.i % 256;
  }
  draw();
}
function delta(k, i) {
  const h = A.w.hawk_308v2,
    w = A.w[k];
  return w.u[i] + w.d[i] - h.u[i] - h.d[i];
}
function swapOnly(k, i) {
  return delta(k, i) === 0 && A.w[k].u[i] !== A.w.hawk_308v2.u[i];
}
function widths(k, i) {
  const w = A.w[k];
  return w.u[i] + "/" + w.d[i];
}
function badge(k, i) {
  const d = delta(k, i),
    s = swapOnly(k, i);
  return (
    '<span class="widthTag ' +
    (d < 0 ? "loss" : d > 0 ? "gain" : s ? "shift" : "") +
    '">' +
    widths(k, i) +
    (d ? " <strong>" + (d > 0 ? "+" : "−") + Math.abs(d) + "</strong>" : s ? " ⇄" : "") +
    "</span>"
  );
}
function compareProfile(i) {
  return (
    '<h3>Projection widths · up / down</h3><dl class="profileBits">' +
    ["hawk_308v2", "v3_385", "arm2"].map((k) => label(META.widths[k], badge(k, i))).join("") +
    "</dl>"
  );
}
let matched = 0,
  cohort = [];
function countBits(k) {
  const cut = cohort.filter((r) => delta(k, r.i) < 0).length,
    gain = cohort.filter((r) => delta(k, r.i) > 0).length,
    swap = cohort.filter((r) => swapOnly(k, r.i)).length;
  return (
    '<div class="countBits"><b>' +
    META.widths[k] +
    '</b><span class="b"><strong>' +
    num(cut) +
    "</strong> demoted" +
    (cohort.length ? " (" + pct(cut / cohort.length) + ")" : "") +
    '</span><span class="a">' +
    num(gain) +
    " promoted</span><span>" +
    num(cohort.length - cut - gain - swap) +
    " unchanged</span><span>" +
    num(swap) +
    " swaps</span></div>"
  );
}
function compareSummary() {
  $("bitSummary").innerHTML =
    '<article class="card"><div class="head"><h2>Compared with Hawk 3.08 v2</h2><b id="cohortCount">' +
    num(cohort.length) +
    " ranked experts · " +
    num(matched) +
    " eligible</b></div>" +
    countBits("v3_385") +
    countBits("arm2") +
    '<p class="note">Demoted means fewer total up + down bits. A swap moves bits between projections at equal size. Counts use the rank cutoff before filtering changes. The table shows up / down and the signed change in their sum.' +
    (anyHidden()
      ? " Rows led by " +
        META.groups
          .filter((g) => hiddenGroup(g.name))
          .map((g) => g.name.toLowerCase() + " domains")
          .join(" and ") +
        " are hidden from the all-domain ranking. The other-domain mean still uses all 89 peers."
      : "") +
    "</p></article>";
}
function findRank() {
  const [lo, hi] = bands[st.range],
    all = st.scope === "all",
    any = st.kind === "broad" || st.kind === "typical";
  let rows = profiles
    .slice((lo - 1) * 256, hi * 256)
    .map((p) => outRow(p.i, all || any ? p.peak : D.indexOf(st.scope)));
  const score = (r) =>
    st.kind === "gap" ? r.gap : st.kind === "rate" ? r.v : st.kind === "broad" ? -r.sd : -r.rms;
  rows = rows
    .filter((r) => !hidden(r.d) && (any || r.v >= Number(st.minimum) / 100))
    .sort((a, b) => score(b) - score(a) || a.i - b.i);
  matched = rows.length;
  cohort = rows.slice(0, st.cut === "all" ? matched : +st.cut);
  return cohort
    .map((r, idx) => ({ ...r, rank: idx + 1 }))
    .filter((r) => {
      const v = delta("v3_385", r.i),
        a = delta("arm2", r.i);
      switch (st.changeFilter) {
        case "either":
          return Math.min(v, a) < 0;
        case "both":
          return Math.max(v, a) < 0;
        case "arm2":
          return a < 0;
        case "v3_385":
          return v < 0;
        case "up":
          return Math.max(v, a) > 0;
        case "swap":
          return swapOnly("arm2", r.i) || swapOnly("v3_385", r.i);
        default:
          return true;
      }
    });
}
function locationId(i) {
  return "L" + (1 + (i >> 8)) + " · e" + (i % 256);
}
function feature(r, name, kind) {
  return (
    '<button data-feature="' +
    r.i +
    '" data-d="' +
    r.d +
    '" data-kind="' +
    kind +
    '"><span class="eyebrow">' +
    name +
    '</span><span class="featureNumber">' +
    pct(r.v) +
    "</span><b>" +
    locationId(r.i) +
    '</b><span class="sub">' +
    (kind === "typical" ? "Peak · " : "") +
    labels[r.d] +
    " vs " +
    pct(r.elsewhere) +
    " elsewhere</span></button>"
  );
}
function profile(r) {
  const i = r.i,
    d = r.d;
  const domains = ordered
    .filter((j) => !hidden(j))
    .map((j) => ({ j, v: rate(j, i) }))
    .sort((a, b) => b.v - a.v);
  const mx = Math.max(uniformRate, domains[0].v);
  return (
    '<div class="eyebrow">Expert profile</div><h2 id="profileName">' +
    locationId(i) +
    '</h2><div class="comparison"><div><span class="a">' +
    labels[d] +
    "</span><b>" +
    pct(r.v) +
    "</b><span>" +
    num(hits(d, i)) +
    " / " +
    num(META.tokens[d]) +
    " tokens</span></div><div><span>Other 89 · mean</span><b>" +
    pct(r.elsewhere) +
    "</b><span>" +
    pp(r.gap) +
    " gap</span></div></div>" +
    '<div class="call">Uniform top-eight routing would select this expert for <b>3.125%</b> of tokens, or about ' +
    num(Math.round(META.tokens[d] / 32)) +
    " here. Observed rate: <b>" +
    (r.v * 32).toFixed(1) +
    "×</b> that reference.</div>" +
    compareProfile(i) +
    '<button data-open="' +
    i +
    '" data-d="' +
    d +
    '">Locate in atlas ↗</button><dl>' +
    label("Mean rate · 90 domains", pct(r.mean)) +
    label("Rate spread · SD", (100 * r.sd).toFixed(2) + " pp") +
    label("Gate share · " + labels[d], pct(share(d, i))) +
    label("Effective domains · gate mass", A.eff[i].toFixed(1) + " / 90") +
    "</dl>" +
    '<h3>Activation across domains</h3><p class="note">Top eight by selection rate among visible domains. Vertical ticks mark 3.125%. Select a domain to rank its experts.</p>' +
    domains
      .slice(0, 8)
      .map(
        ({ j, v }) =>
          '<button class="rankrow" data-scope="' +
          j +
          '" title="' +
          num(hits(j, i)) +
          ' hits"><span>' +
          labels[j] +
          '</span><span class="track" style="position:relative"><i style="width:' +
          (100 * v) / mx +
          '%"></i><span style="position:absolute;top:0;bottom:0;border-left:2px solid var(--b);left:calc(' +
          (100 * uniformRate) / mx +
          '% - 1px)"></span></span><b>' +
          pct(v) +
          "</b></button>",
      )
      .join("")
  );
}
function outTable() {
  const top = ranking.slice(0, shown),
    broad = ["broad", "typical"].includes(st.kind);
  $("leaderRows").innerHTML = top
    .map(
      (r, k) =>
        '<tr class="' +
        (r.i === cell() && r.d === st.a ? "active" : "") +
        '"><td>' +
        r.rank +
        '</td><td><button data-pick="' +
        k +
        '">' +
        locationId(r.i) +
        "</button></td><td>" +
        labels[r.d] +
        "</td><td><b>" +
        pct(r.v) +
        "</b></td><td>" +
        pct(r.elsewhere) +
        "</td><td>" +
        (broad ? (100 * (st.kind === "broad" ? r.sd : r.rms)).toFixed(3) + " pp" : pp(r.gap)) +
        "</td><td>" +
        widths("hawk_308v2", r.i) +
        "</td><td>" +
        badge("v3_385", r.i) +
        "</td><td>" +
        badge("arm2", r.i) +
        "</td><td>" +
        num(hits(r.d, r.i)) +
        "</td></tr>",
    )
    .join("");
  $("more").hidden = shown >= ranking.length;
  $("numrows").textContent = top.length + " of " + num(ranking.length);
}
function outliersPage() {
  makeProfiles();
  scopeOptions();
  const most = (name) => {
    let d = D.indexOf(name);
    return profiles.map((p) => outRow(p.i, d)).reduce((a, b) => (a.gap >= b.gap ? a : b));
  };
  const typ = profiles.filter((p) => !hidden(p.peak)).reduce((a, b) => (a.rms < b.rms ? a : b));
  // The first two visible highlights, in a fixed order so the default view is unchanged.
  const picks = ["rust_embedded", "contrast_lang_hu", "cuda_kernels", "contrast_cooking", "contrast_fiction"]
    .filter((name) => !hidden(D.indexOf(name)))
    .slice(0, 2);
  $("features").innerHTML =
    picks.map((name) => feature(most(name), labels[D.indexOf(name)], "gap")).join("") +
    feature(outRow(typ.i, typ.peak), "Near uniform", "typical");
  const broad = ["broad", "typical"].includes(st.kind);
  $("scope").disabled = $("minimum").disabled = broad;
  ranking = findRank();
  compareSummary();
  const descriptions = {
    gap: "Rate in the chosen domain minus its mean in the other 89. Each domain counts equally.",
    rate: "Selection rate alone. A frequent expert may also be common across many domains.",
    broad: "Smallest standard deviation of selection rates across 90 domains. Rare experts can also be even.",
    typical:
      "Smallest root mean square distance from 3.125% across 90 domains. This favors even experts with typical traffic.",
  };
  let active = ranking.find((r) => r.i === cell() && r.d === st.a) || ranking[0];
  if (active) {
    st.l = active.i >> 8;
    st.e = active.i % 256;
    st.a = active.d;
  }
  $("outbody").innerHTML =
    '<div class="workspace"><article class="card">' +
    title($("kind").selectedOptions[0].textContent, descriptions[st.kind]) +
    '<p class="note">' +
    (broad || st.scope === "all"
      ? "One row per expert, showing its highest-rate domain. "
      : "One row per expert. ") +
    'A hit means selection among eight experts. These are corpus categories, not labels for individual token types.</p><div class="scroll"><table class="leaders"><thead><tr><th>#</th><th>Expert</th><th>' +
    (broad || st.scope === "all" ? "Peak domain" : "Domain") +
    "</th><th>Rate</th><th>Elsewhere</th><th>" +
    (broad ? (st.kind === "broad" ? "SD" : "RMS gap") : "Gap") +
    '</th><th>Hawk</th><th>v3-385</th><th>Arms A, B</th><th>Hits</th></tr></thead><tbody id="leaderRows"></tbody></table></div><div class="head"><span id="numrows" class="note"></span><button id="more">Show 25 more</button></div></article><aside class="card" id="outprofile">' +
    (active
      ? profile(active)
      : "No results. Clear the change filter, lower the minimum rate or broaden the rank cutoff.") +
    "</aside></div>";
  outTable();
  $("more").onclick = () => {
    shown += 25;
    outTable();
  };
}
function expertClick(d) {
  if (d.open !== undefined) {
    st.a = +d.d;
    st.l = +d.open >> 8;
    st.e = +d.open % 256;
    st.metric = "count";
    st.drank = "count";
    st.tab = "domains";
    page("map");
    return;
  }
  if (d.pick !== undefined) {
    const r = ranking[+d.pick];
    st.l = r.i >> 8;
    st.e = r.i % 256;
    st.a = r.d;
    $("outprofile").innerHTML = profile(r);
    for (let row of $("leaderRows").children) row.classList.toggle("active", row.rowIndex === +d.pick + 1);
    save();
    if (innerWidth < 851) $("outprofile").scrollIntoView({ block: "start" });
    return;
  }
  if (d.feature !== undefined || d.scope !== undefined) {
    st.kind = d.kind || "gap";
    st.scope = d.kind === "typical" ? "all" : D[+(d.d ?? d.scope)];
    st.minimum = "0";
    st.range = "all";
    shown = 15;
    st.changeFilter = "all";
    const r = findRank()[0];
    st.a = r.d;
    st.l = r.i >> 8;
    st.e = r.i % 256;
    draw();
    $("filters").scrollIntoView({ block: "start" });
    return;
  }
}
function outCSV() {
  return [
    "layer,expert,domain,hits,tokens,selection_rate,mean_other_rate,gap_fraction,uniform_rate,times_uniform,mean_90,sd_90,rms_to_uniform,gate_share,ranking,scope,layer_range,rank,rank_cutoff,hide_priority,hide_contrast,hide_languages,change_filter,hawk_up,hawk_down,v3_up,v3_down,v3_delta_bits,v3_swap,arms_ab_up,arms_ab_down,arms_ab_delta_bits,arms_ab_swap",
    ...ranking.map((r) =>
      [
        1 + (r.i >> 8),
        r.i % 256,
        D[r.d],
        hits(r.d, r.i),
        META.tokens[r.d],
        r.v,
        r.elsewhere,
        r.gap,
        uniformRate,
        r.v * 32,
        r.mean,
        r.sd,
        r.rms,
        share(r.d, r.i),
        st.kind,
        st.scope,
        st.range,
        r.rank,
        st.cut,
        st.noPri,
        st.noCon,
        st.noLang,
        st.changeFilter,
        A.w.hawk_308v2.u[r.i],
        A.w.hawk_308v2.d[r.i],
        ...["v3_385", "arm2"].flatMap((k) => [A.w[k].u[r.i], A.w[k].d[r.i], delta(k, r.i), swapOnly(k, r.i)]),
      ].join(","),
    ),
  ].join("\n");
}
