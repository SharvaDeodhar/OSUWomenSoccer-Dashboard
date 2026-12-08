// OSU non-conference schedule optimizer: dashboard logic.
// Every field in the input bar, plus locked / excluded teams, is sent to /api/optimize when
// "Run optimizer" is clicked. The server runs the solver and the season simulation and returns the results.

const S = { teams: [], byName: {}, byId: {}, locked: [], excluded: [], last: null, games: [], results: {}, conf: null };
const STORE = "osuOptimizerInputs";
const API_VERSION = 3;   // must match API_VERSION in app.py; a mismatch means the server needs a restart
const $ = (id) => document.getElementById(id);
const form = $("constraints");
const NUM_FIELDS = ["slots", "min_home", "min_away", "max_away", "min_top50", "min_top25", "max_top25", "max_per_conf",
                    "max_budget", "max_flights", "max_miles", "max_hours"];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => (x == null ? "–" : Math.round(x * 100) + "%");
const money = (x) => "$" + Math.round(x || 0).toLocaleString("en-US");
const miles = (x) => Math.round(x || 0).toLocaleString("en-US") + " mi";
const hrs = (x) => (Math.round((x || 0) * 10) / 10) + " hrs";
const short = (n) => String(n).replace(/^The /, "").replace(/^University of /, "").replace(/ University$/, "").replace(/^University /, "");

// Expected record as whole games, W - T - L, adding up to the games played. Each count starts at its floor and the
// leftover games go to the counts with the largest decimals, so every count is within 1 of its prediction.
function wholeParts(W, T, L) {
  const exp = [W, T, L], n = Math.round(W + T + L), r = exp.map(Math.floor);
  let left = n - r.reduce((a, b) => a + b, 0);
  exp.map((v, i) => [v - Math.floor(v), i]).sort((a, b) => b[0] - a[0]).forEach(([, i]) => { if (left > 0) { r[i]++; left--; } });
  return r;
}
// Non-conference + Big Ten must add up to the full season. Try every whole record for the two parts within 1 game of
// the prediction and keep the pair whose parts and total are closest to the predicted numbers overall.
function seasonRecords(nc, bt) {
  // Non-conference keeps its own nearest whole record; the Big Ten record is then chosen (within 1 game of its
  // prediction) so that the full season adds up and stays as close as possible to the full-season prediction.
  const err = (r, e) => r.reduce((s, v, i) => s + Math.abs(v - e[i]), 0);
  const a = wholeParts(...nc), full = nc.map((v, i) => v + bt[i]);
  const n = Math.round(bt[0] + bt[1] + bt[2]);
  let best = null;
  for (let w = Math.floor(bt[0]); w <= Math.ceil(bt[0]); w++)
    for (let t = Math.floor(bt[1]); t <= Math.ceil(bt[1]); t++) {
      const l = n - w - t; if (l < 0 || Math.abs(l - bt[2]) >= 1) continue;
      const b = [w, t, l], f = a.map((v, i) => v + b[i]), score = err(b, bt) + err(f, full);
      if (!best || score < best.score - 1e-9) best = { score, nc: a, bt: b, full: f };
    }
  if (!best) { const b = wholeParts(...bt); best = { nc: a, bt: b, full: a.map((v, i) => v + b[i]) }; }
  return best;
}
const fmt = (r) => r.join(" - ");
function wholeRecord(W, T, L) { return fmt(wholeParts(W, T, L)); }
const tenths = (W, T, L) => `${W.toFixed(1)} - ${T.toFixed(1)} - ${L.toFixed(1)}`;

// ------------------------------------------------------------------ setup
async function init() {
  let r;
  try { r = await (await fetch("/api/setup")).json(); }
  catch (e) { showMsg("Could not reach the optimizer server. Is app.py running?"); return; }
  if (r.api_version !== API_VERSION) {
    showMsg("The dashboard server is running an older version than this page. Stop it (Ctrl+C in the Terminal) and start it again, then reload this page.");
    return;
  }
  S.teams = r.teams;
  S.teams.forEach((t) => { S.byName[t.name.toLowerCase()] = t; S.byId[t.team_id] = t; });
  $("teamList").innerHTML = S.teams.map((t) => `<option value="${esc(t.name)}">${esc(t.conference)} · pred. #${t.pred_rank}</option>`).join("");
  // No default limits: a box left blank means "no limit". What a coach typed is kept in this browser, so a refresh
  // brings back their own values, never someone else's defaults.
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(STORE) || "{}"); } catch (e) { saved = {}; }
  for (const k of [...NUM_FIELDS, "owed_text"]) if (saved[k] != null && form.elements[k]) form.elements[k].value = saved[k];
  const b = $("runBtn"); b.disabled = false; b.textContent = "Run optimizer";
  if (form.slots.value.trim()) { $("runNote").textContent = "Ready"; b.click(); }
  else $("runNote").textContent = "Enter your limits (at least the number of non-conference slots) and click Run optimizer.";
}
function saveInputs() {
  const v = {};
  for (const k of [...NUM_FIELDS, "owed_text"]) v[k] = form.elements[k].value;
  try { localStorage.setItem(STORE, JSON.stringify(v)); } catch (e) { /* private browsing: nothing to keep */ }
}
form.addEventListener("input", saveInputs);

function gather() {
  const x = {};
  for (const k of NUM_FIELDS) { const v = form.elements[k].value.trim(); x[k] = v === "" ? null : Number(v); }
  x.owed_text = form.owed_text.value;
  x.locked = S.locked.map((g) => ({ team_id: g.team_id, location: g.location }));
  x.excluded = S.excluded.slice();
  x.conf = S.conf;
  return x;
}

function findTeam(text) {
  const q = (text || "").trim().toLowerCase();
  if (S.byName[q]) return S.byName[q];
  const hits = S.teams.filter((x) => x.name.toLowerCase().includes(q));
  return q && hits.length === 1 ? hits[0] : null;
}

// ------------------------------------------------------------------ locked / excluded
function chips() {
  $("chips").innerHTML =
    S.locked.map((g, i) => `<span class="chip lock">${g.location === "Either" ? "Schedule" : "Locked"}: ${esc(short(S.byId[g.team_id]?.name || g.team_id))} · ${g.location === "Either" ? "home or away" : g.location}<button type="button" aria-label="Unlock" data-unlock="${i}">×</button></span>`).join("") +
    S.excluded.map((id, i) => `<span class="chip">Never: ${esc(short(S.byId[id]?.name || id))}<button type="button" aria-label="Remove" data-unex="${i}">×</button></span>`).join("");
}
document.addEventListener("click", (e) => {
  const u = e.target.dataset;
  if (u.unlock !== undefined) { S.locked.splice(+u.unlock, 1); chips(); markCards(); }
  if (u.unex !== undefined) { S.excluded.splice(+u.unex, 1); chips(); markCards(); }
});
function exclude() {
  const t = findTeam($("exTeam").value);
  if (!t) return showMsg("Pick a team from the list to exclude.", true);
  S.locked = S.locked.filter((g) => g.team_id !== t.team_id);
  if (!S.excluded.includes(t.team_id)) S.excluded.push(t.team_id);
  $("exTeam").value = ""; chips(); markCards(); hideMsg();
}
$("exAdd").onclick = exclude;
// "Schedule" box: the coach wants this team on the slate. Works like Lock; "Home or away" lets the optimizer pick the site.
function include() {
  const t = findTeam($("inTeam").value);
  if (!t) return showMsg("Pick a team from the list to schedule.", true);
  S.excluded = S.excluded.filter((x) => x !== t.team_id);
  S.locked = S.locked.filter((g) => g.team_id !== t.team_id);
  S.locked.push({ team_id: t.team_id, location: $("inSite").value });
  $("inTeam").value = ""; $("inSite").value = "Either"; chips(); markCards(); hideMsg();
}
$("inAdd").onclick = include;
$("inTeam").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); include(); } });
$("exTeam").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); exclude(); } });

// ------------------------------------------------------------------ run
$("runBtn").onclick = async () => {
  if (!form.slots.value.trim()) { showMsg("Enter the number of non-conference slots to schedule."); form.slots.focus(); return; }
  saveInputs();
  const b = $("runBtn"); b.disabled = true; b.textContent = "Solving…";
  $("runNote").textContent = "Comparing the 12 best schedules on all three goals (about 10–20 s)";
  hideMsg();
  try {
    const res = await (await fetch("/api/optimize", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(gather()) })).json();
    if (!res.ok) { showMsg(res.error); $("runNote").textContent = "No schedule found"; }
    else {
      S.last = res; S.games = res.games.map((g) => ({ team_id: g.team_id, location: g.location }));
      if (!S.conf) S.conf = res.summary.big_ten.slate.map((g) => ({ team_id: g.team_id, location: g.location }));
      const ids = new Set(S.games.map((g) => g.team_id));
      const conf = new Set(S.conf.map((g) => g.team_id));
      for (const k of Object.keys(S.results)) if (!ids.has(k) && !conf.has(k) && !k.startsWith("T:")) delete S.results[k];
      render(res);
      if (Object.keys(S.results).length) { b.disabled = false; await refresh(); }   // keep the coach's entered results
    }
  } catch (e) { showMsg("The request failed: " + e); }
  b.disabled = false; markCards();
};

// Re-score the current schedule without re-optimizing: after a home/away switch on a card, or results entered
// in the Full season table. Breaking a limit is allowed; the page says which limit and scrolls up to the message.
async function refresh(fromSwitch) {
  if (!S.games.length) return;
  $("runNote").textContent = "Updating…";
  try {
    const res = await (await fetch("/api/evaluate", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ inputs: gather(), games: S.games, results: S.results, conf: S.conf }) })).json();
    if (!res.ok) { showMsg(res.error); $("runNote").textContent = ""; return; }
    S.last = res; render(res); markCards();
    if (res.violations?.length) {
      const m = $("message");
      m.innerHTML = `<b>This schedule breaks ${res.violations.length > 1 ? "these limits" : "this limit"}:</b><ul>${res.violations.map((v) => `<li>${esc(v)}</li>`).join("")}</ul>` +
        "The numbers below show the schedule anyway. Switch the game back, change the limits, or run the optimizer again.";
      m.classList.remove("hidden", "warn");
      if (fromSwitch) window.scrollTo({ top: 0, behavior: "smooth" });
    } else if (fromSwitch) hideMsg();
    const n = res.summary.results_entered;
    $("runNote").textContent = "Showing your changes (not re-optimized)" + (n ? ` · ${n} result${n > 1 ? "s" : ""} entered` : "");
  } catch (e) { showMsg("The update failed: " + e); }
}

function render(res) {
  const s = res.summary;
  if (res.warnings?.length) showMsg(res.warnings.join(" "), true);
  $("kRank").textContent = "#" + s.predicted_rank;
  $("kRankSub").textContent = `${pct(s.p_within_5)} chance within 5 spots`;
  $("kBid").textContent = pct(s.p_at_large);
  $("kSeed").textContent = pct(s.p_top16_seed);
  const bu = s.big_ten.used;
  const rec = seasonRecords([s.exp_wins, s.exp_ties, s.exp_losses], [bu.W, bu.T, bu.L]);
  $("kRec").textContent = fmt(rec.nc);
  $("kRecSub").textContent = (Object.keys(S.results).length ? "With your results " : "Predicted ") + tenths(s.exp_wins, s.exp_ties, s.exp_losses);
  lands(s, res.at_large_cutoff_rpi);
  cumulative(s);
  // keep the cards in the same order after a switch or entered result, so a card never jumps
  const order = new Map(S.games.map((g, i) => [g.team_id, i]));
  if (order.size === res.games.length) res.games.sort((a, b) => order.get(a.team_id) - order.get(b.team_id));
  $("games").innerHTML = res.games.map(gameCard).join("");
  S.lastRec = rec;
  season(res, rec);
  records(s, rec);
  const t = s.travel;
  $("tCost").textContent = money(t.cost); $("tTrips").textContent = `${t.trips} / ${t.flights}`;
  $("tMiles").textContent = miles(t.miles); $("tHours").textContent = hrs(t.hours);
  const tr = s.travel_rates;
  $("tEst").innerHTML = tr.source === "staff"
    ? `<b>Using your travel costs</b> (saved ${esc(tr.saved_at)}): bus $${tr.bus_per_mile.toFixed(2)}/mile + ${money(tr.bus_fixed)} per trip, flights ${money(tr.airfare)} per person.`
    : `<b>Travel costs are estimates</b> (bus $${tr.bus_per_mile.toFixed(2)}/mile, flights ${money(tr.airfare)} per person, ${tr.party} people). Enter your own for exact numbers.`;
  const flown = res.games.filter((g) => g.travel_mode === "Fly").map((g) => short(g.name));
  $("tNote").textContent = "Non-conference only" + (flown.length ? ` · flight${flown.length > 1 ? "s" : ""} to ${flown.join(", ")}` : "") +
    ". Trips of 400+ road miles fly; shorter trips go by bus.";
  if (S.travelSaved) { S.travelSaved = false; showMsg("Your travel costs are saved. This schedule was built with them.", true); }
  const sv = res.solver;
  $("runNote").textContent = `Solved in ${sv.engine} · best of ${sv.schedules_compared} schedules · ${sv.total_seconds}s`;
}

// ------------------------------------------------------------------ charts
function lands(s, cut) {
  const h = s.rpi_hist, LO = h.lo, HI = h.hi;
  const pos = (v) => (Math.max(0, Math.min(1, (v - LO) / (HI - LO))) * 100).toFixed(2) + "%";
  const max = Math.max(...h.p);
  const [lo, hi] = s.rpi_range, v = s.expected_rpi;
  const ticks = [0.50, 0.55, 0.60, 0.65, 0.70].map((t) => `<span style="left:${pos(t)}">${t.toFixed(2).slice(1)}</span>`);
  // range ends in red, unless they sit on top of a scale tick
  const extra = [lo, hi].filter((r) => r > LO + 0.012 && r < HI - 0.012 && [0.55, 0.60, 0.65].every((t) => Math.abs(t - r) > 0.008))
    .map((r) => `<span class="r" style="left:${pos(r)}">${r.toFixed(3).slice(1)}</span>`);
  $("lands").innerHTML =
    `<div class="hist">${h.p.map((p) => `<i style="height:${(p / max * 100).toFixed(1)}%"></i>`).join("")}</div>
     <div class="cutlab" style="left:${pos(cut)}">at-large cutoff ${cut.toFixed(4).slice(1)}</div>
     <div class="cut" style="left:${pos(cut)}"></div>
     <div class="track" style="background:linear-gradient(90deg,#E6E6E3 0 ${pos(cut)},#F3D3D3 ${pos(cut)} 100%)"></div>
     <div class="ci" style="left:${pos(lo)};width:calc(${pos(hi)} - ${pos(lo)})"></div>
     <div class="pt" style="left:${pos(v)}" title="This schedule ${v.toFixed(4)}"></div>
     <div class="val" style="left:${pos(v)}"><b>${v.toFixed(4)}</b><span>predicted RPI</span></div>
     <div class="ticks">${ticks.slice(0, 1).join("")}${ticks.slice(1, -1).join("")}${extra.join("")}${ticks.slice(-1).join("")}</div>`;
  $("lOpt").textContent = v.toFixed(4);
  const width = hi - lo, word = width < 0.07 ? "Fairly certain" : width < 0.11 ? "Moderately certain" : "Uncertain";
  $("certainty").innerHTML = `<b>${word}:</b> 8 in 10 simulated seasons finish between ${lo.toFixed(3).slice(1)} and ${hi.toFixed(3).slice(1)}, ` +
    `and ${pct(s.p_above_cutoff)} clear the at-large cutoff.`;
}

function cumulative(s) {
  // highlight the first band that contains OSU's predicted rank (e.g. #57 -> Top 60)
  const key = (s.rank_cumulative.find((d) => d.top >= s.predicted_rank) || {}).top;
  $("cumNote").textContent = key ? `Highlighted: Top ${key}, the band that includes OSU's predicted rank (#${s.predicted_rank}). Top 16 = seed line.`
    : `OSU's predicted rank (#${s.predicted_rank}) is outside the top 60. Top 16 = seed line.`;
  $("cum").innerHTML = s.rank_cumulative.map((d) =>
    `<div class="cumrow${d.top === key ? " key" : ""}"><span class="lab">Top ${d.top}</span>
      <div class="track"><div class="fill" style="width:${d.p * 100}%"></div><span class="v">${pct(d.p)}</span></div></div>`).join("");
}

function gameCard(g) {
  const tag = g.location === "Away"
    ? `<button type="button" class="sitebtn" data-act="mode" title="Switch to ${g.travel_mode === "Fly" ? "bus" : "flying"}">${g.travel_mode} ⇄</button>`
    : (g.owed ? "Owed" : "");
  return `<article class="game ${g.location === "Away" ? "away" : "home"}" data-team="${g.team_id}" data-loc="${g.location}" data-owed="${g.owed ? 1 : ""}">
    <div class="stub"><div class="stubtop"><button type="button" class="sitebtn" data-act="site" title="Switch to ${g.location === "Home" ? "away" : "home"}">${g.location} ⇄</button><span>${tag}</span></div>${g.location === "Away" ? `<div class="logi">${hrs(g.hours)} · ${money(g.cost)}</div>` : ""}</div>
    <div class="body">
      <div class="name">${esc(short(g.name))}</div>
      <div class="meta">${esc(g.conference)} · predicted #${g.pred_rank}</div>
      <div class="win">${pct(g.p_win)}<small> win</small></div>
      <div class="wtl" role="img" aria-label="Win ${pct(g.p_win)}, tie ${pct(g.p_tie)}, loss ${pct(g.p_loss)}">
        <i style="width:${g.p_win * 100}%"></i><i style="width:${g.p_tie * 100}%"></i><i style="width:${g.p_loss * 100}%"></i></div>
      <div class="rpi-if" title="OSU's expected season RPI if this game ends this way and every other game stays as it is now">
        <span>RPI if win</span><b>${g.rpi_if_win.toFixed(4)}</b><span>if tie</span><span>${g.rpi_if_tie.toFixed(4)}</span><span>if loss</span><span>${g.rpi_if_loss.toFixed(4)}</span></div>
      <div class="acts"><button type="button" data-act="lock">Lock</button><button type="button" data-act="ex">Exclude</button></div>
    </div></article>`;
}

function sbar(site, p) {
  const c = site === "Home" ? "var(--red)" : site === "Away" ? "var(--away)" : "var(--neutral)";
  return `<div class="sbar"><span class="site" style="color:${c}">${site}</span><div class="t"><i style="width:${p * 100}%;background:${c}"></i></div><span class="p">${pct(p)}</span></div>`;
}
function block(title, note, rows) {
  return `<div><div class="block-head"><b>${title}</b><span>${note}</span></div><div class="block-rows">${rows.join("")}</div></div>`;
}
function resultCell(key, cur, pick) {
  const opt = (v, label) => `<button type="button" class="seg${cur === v ? " on" : ""}" data-res="${v}" data-key="${key}" aria-pressed="${cur === v}">${label}</button>`;
  return `<div class="segs" role="group" aria-label="Result">${opt("", `Pred. ${pick || ""}`.trim())}${opt("W", "W")}${opt("T", "T")}${opt("L", "L")}</div>`;
}
// Our predicted result for each game, chosen so the picks add up to the whole-game record shown in the Expected
// record box: the games with the highest loss chance are the predicted losses, then the highest tie chance are the
// predicted ties, and the rest are predicted wins. Games with an entered result count as that result.
function predPicks(games, rec) {
  const left = { W: rec[0], T: rec[1], L: rec[2] }, picks = {};
  games.forEach((g) => { if (g.entered) left[g.entered]--; });
  let open = games.filter((g) => !g.entered);
  for (const [k, p] of [["L", "p_loss"], ["T", "p_tie"]]) {
    [...open].sort((a, b) => b[p] - a[p]).slice(0, Math.max(0, left[k])).forEach((g) => { picks[g.key] = k; });
    open = open.filter((g) => !picks[g.key]);
  }
  open.forEach((g) => { picks[g.key] = "W"; });
  return picks;
}
const wtlBar = (w, t, l, faded) => `<div class="wtl small${faded ? " faded" : ""}" role="img" aria-label="Win ${pct(w)}, tie ${pct(t)}, loss ${pct(l)}"><i style="width:${w * 100}%"></i><i style="width:${t * 100}%"></i><i style="width:${l * 100}%"></i></div>`;
const pctLine = (w, t, l) => `<span class="pcts">W ${pct(w)} · T ${pct(t)} · L ${pct(l)}</span>`;
// Big Ten rows keep both lines (home and away); the line for the game's current site is the strong one
const twoLines = (g) => ["Home", "Away"].map((site) => {
  const p = site === "Home" ? g.home : g.away, on = g.location === site;
  return `<div class="hl${on ? " on" : ""}"><span class="hlab ${site.toLowerCase()}">${site}</span>${wtlBar(p.w, p.t, p.l, !on)}${pctLine(p.w, p.t, p.l)}</div>`;
}).join("");
const siteBtn = (g, scope) => `<button type="button" class="sitetag ${g.location.toLowerCase()} as-btn" data-act="bt-site" data-scope="${scope}" data-team="${g.team_id}"
  title="Switch to ${g.location === "Home" ? "away" : "home"}">${g.location} ⇄</button>`;

function season(res, rec) {
  const s = res.summary, bt = s.big_ten, n = res.games.length;
  const siteTag = (loc) => `<span class="sitetag ${loc.toLowerCase()}">${loc}</span>`;
  const pick = { ...predPicks(res.games.map((g) => ({ ...g, key: g.team_id })), rec.nc),
                 ...predPicks([...bt.slate, ...bt.tournament_games], rec.bt) };
  const nonconf = res.games.map((g) => `<tr><td class="gname">${esc(short(g.name))}<span class="sub">${esc(g.conference)} · pred. #${g.pred_rank}</span></td>
      <td>${siteTag(g.location)}</td><td>${wtlBar(g.p_win, g.p_tie, g.p_loss)}${pctLine(g.p_win, g.p_tie, g.p_loss)}</td><td>${resultCell(g.team_id, g.entered || "", pick[g.team_id])}</td></tr>`).join("");
  const conf = bt.slate.map((g) => `<tr><td class="gname">${esc(g.name)}<span class="sub">Big Ten · pred. #${g.pred_rank}</span></td>
      <td>${siteBtn(g, "slate")}</td><td>${twoLines(g)}</td>
      <td><div class="rescell">${resultCell(g.key, g.entered || "", pick[g.key])}<button type="button" class="small swap" data-act="bt-remove" data-team="${g.team_id}" title="Take this game off the schedule">Remove</button></div></td></tr>`).join("");
  const tourn = bt.tournament_games.map((g) => `<tr><td class="gname">Big Ten tournament<span class="sub">vs ${esc(g.name)} (as in ${bt.template_season}) · pred. #${g.pred_rank}</span></td>
      <td>${siteTag("Neutral")}</td><td>${wtlBar(g.p_win, g.p_tie, g.p_loss)}${pctLine(g.p_win, g.p_tie, g.p_loss)}</td><td>${resultCell(g.key, g.entered || "", pick[g.key])}</td></tr>`).join("");
  const benchSite = S.benchSite || (S.benchSite = {});
  const bench = bt.bench.map((g0) => { const g = { ...g0, location: benchSite[g0.team_id] || g0.location };
    return `<tr class="benchrow"><td class="gname">${esc(g.name)}<span class="sub">Big Ten · pred. #${g.pred_rank}</span></td>
      <td>${siteBtn(g, "bench")}</td><td>${twoLines(g)}</td>
      <td><button type="button" class="small swap add" data-act="bt-add" data-team="${g.team_id}" title="Put this game on the schedule">Add to schedule</button></td></tr>`; }).join("");
  const nEntered = Object.keys(S.results).length;
  $("season").innerHTML = `
    <table class="season-table">
      <thead><tr><th>Game</th><th>Site</th><th>Win · tie · loss chance</th>
        <th class="rescol" title="Pred. shows our predicted result; the picks add up to the Expected record">Result <button type="button" class="small reset" id="resetResults" ${nEntered ? "" : "disabled"}>Reset to our predictions</button></th></tr></thead>
      <tbody>
        <tr class="grp"><td colspan="4">Non-conference · ${n} games (optimized)</td></tr>
        ${nonconf}
        <tr class="grp"><td colspan="4">Big Ten regular season · ${bt.regular_season} games
          <span class="sub">${bt.schedule_released ? "" : `2027 schedule not released: ${bt.is_template ? `assumed to match ${bt.template_season} (same opponents and sites)` : "your edited slate"}. Switch sites or swap teams to match the real schedule.`}</span></td></tr>
        ${conf}
        ${bt.tournament ? `<tr class="grp"><td colspan="4">Big Ten tournament · ${bt.tournament} game assumed</td></tr>${tourn}` : ""}
      </tbody>
      <tfoot><tr><td>Full season · ${n + bt.games} games</td><td></td><td>Record ${fmt(rec.full)}</td>
        <td class="fullrpi">RPI <b>${s.expected_rpi.toFixed(4)}</b> · Rank <b>#${s.predicted_rank}</b></td></tr></tfoot>
    </table>
    <table class="season-table bench">
      <thead><tr><th colspan="4">Big Ten teams not on the schedule · ${bt.bench.length}
        <span class="sub">To swap a team in: add it here, then remove a game above.</span></th></tr></thead>
      <tbody>${bench}</tbody>
    </table>`;
}
$("season").addEventListener("click", (e) => {
  if (e.target.id === "resetResults") { S.results = {}; refresh(); return; }
  const b = e.target.closest("button"); if (!b) return;
  if (b.classList.contains("seg")) {
    if (b.dataset.res) S.results[b.dataset.key] = b.dataset.res; else delete S.results[b.dataset.key];
    return refresh();
  }
  const act = b.dataset.act, id = b.dataset.team;
  if (act === "bt-site" && b.dataset.scope === "slate") {
    S.conf = S.conf.map((g) => (g.team_id === id ? { ...g, location: g.location === "Home" ? "Away" : "Home" } : g));
    return refresh(true);
  }
  if (act === "bt-site" && b.dataset.scope === "bench") {          // only sets where it would be played if added
    const cur = S.benchSite[id] || "Home";
    S.benchSite[id] = cur === "Home" ? "Away" : "Home";
    return season(S.last, S.lastRec);
  }
  if (act === "bt-remove") { S.conf = S.conf.filter((g) => g.team_id !== id); delete S.results[id]; return refresh(true); }
  if (act === "bt-add") {
    S.conf = [...S.conf, { team_id: id, location: (S.benchSite || {})[id] || "Home" }]; return refresh(true);
  }
});

function records(s, rec) {
  const b = s.big_ten, bu = b.used, n = Math.round(s.exp_wins + s.exp_ties + s.exp_losses);
  const W = s.exp_wins + bu.W, T = s.exp_ties + bu.T, L = s.exp_losses + bu.L;
  const entered = s.results_entered > 0;
  const row = (cls, l, sub, r, w, t, lo) => `<div class="rrow ${cls}"><div><div class="l">${l}</div><div class="s">${sub}</div></div>
    <div><div class="v">${fmt(r)}</div><div class="s" style="text-align:right">${entered ? "Expected" : "Predicted"} ${tenths(w, t, lo)}</div></div></div>`;
  $("records").innerHTML =
    row("main", "Full season", `${n + b.games} regular-season games` + (b.tournament ? ` + ${b.tournament} tournament` : ""), rec.full, W, T, L) +
    row("", "Non-conference", `${n} optimized games`, rec.nc, s.exp_wins, s.exp_ties, s.exp_losses) +
    row("", "Big Ten", `${b.regular_season} regular-season games` + (b.tournament ? ` + ${b.tournament} tournament` : ""), rec.bt, bu.W, bu.T, bu.L) +
    `<div class="s" style="font-size:12px;color:#6B6B6B">${entered ? "Includes the results you entered. " : ""}Whole-game records are the closest ones to the predictions that add up across the rows.</div>`;
}

// ------------------------------------------------------------------ lock / exclude on the cards
function markCards() {
  document.querySelectorAll("#games .game").forEach((card) => {
    const id = card.dataset.team, loc = card.dataset.loc, owed = !!card.dataset.owed;
    const lk = owed || S.locked.some((g) => g.team_id === id && (g.location === loc || g.location === "Either")), ex = !owed && S.excluded.includes(id);
    card.classList.toggle("locked", lk); card.classList.toggle("excluded", ex);
    const [bl, be] = card.querySelectorAll(".acts button");
    bl.textContent = owed ? "Owed" : (lk ? "Locked" : "Lock"); bl.classList.toggle("on", lk); bl.setAttribute("aria-pressed", lk);
    be.textContent = ex ? "Undo" : "Exclude"; be.setAttribute("aria-pressed", ex);
    bl.disabled = be.disabled = owed;
    if (owed) bl.title = be.title = "Owed return game: remove it from the Owed return games box to change it";
  });
  const pending = S.excluded.length || S.locked.length;
  if (!$("runBtn").disabled) $("runBtn").textContent = pending ? "Re-run optimizer" : "Run optimizer";
}
$("games").addEventListener("click", (e) => {
  const act = e.target.dataset.act; if (!act) return;
  const card = e.target.closest(".game"), id = card.dataset.team, loc = card.dataset.loc;
  if (act === "mode") {
    const cur = S.last.games.find((g) => g.team_id === id)?.travel_mode;
    S.games = S.games.map((g) => (g.team_id === id ? { ...g, mode: cur === "Fly" ? "Bus" : "Fly" } : g));
    refresh(true); return;
  }
  if (act === "site") {
    const to = loc === "Home" ? "Away" : "Home";
    S.games = S.games.map((g) => (g.team_id === id ? { team_id: g.team_id, location: to } : g));   // a new site starts with the usual travel mode
    S.locked = S.locked.map((g) => (g.team_id === id && g.location !== "Either" ? { ...g, location: to } : g));   // a locked game stays locked at its new site
    chips(); refresh(true); return;
  }
  if (act === "lock") {
    if (S.locked.some((g) => g.team_id === id && g.location === loc)) S.locked = S.locked.filter((g) => g.team_id !== id);
    else { S.excluded = S.excluded.filter((x) => x !== id); S.locked = S.locked.filter((g) => g.team_id !== id); S.locked.push({ team_id: id, location: loc }); }
  } else {
    if (S.excluded.includes(id)) S.excluded = S.excluded.filter((x) => x !== id);
    else { S.locked = S.locked.filter((g) => g.team_id !== id); S.excluded.push(id); }
  }
  chips(); markCards();
  $("runNote").textContent = "Excluded games are replaced on the next run; locked games stay.";
});

function showMsg(text, warn) { const m = $("message"); m.textContent = text; m.classList.remove("hidden"); m.classList.toggle("warn", !!warn); }
function hideMsg() { $("message").classList.add("hidden"); }

chips(); init();
if (new URLSearchParams(location.search).get("travel") === "saved") { S.travelSaved = true; history.replaceState(null, "", "/"); }
