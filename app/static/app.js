// OSU non-conference schedule optimizer: dashboard logic.
// Every field in the input bar, plus locked / excluded teams, is sent to /api/optimize when
// "Run optimizer" is clicked. The server runs the solver and the season simulation and returns the results.

const S = { teams: [], byName: {}, byId: {}, locked: [], excluded: [], last: null };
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
  const opts = (e) => {
    const n = Math.round(e[0] + e[1] + e[2]), out = [];
    for (let w = Math.floor(e[0]); w <= Math.ceil(e[0]); w++)
      for (let t = Math.floor(e[1]); t <= Math.ceil(e[1]); t++) { const l = n - w - t; if (l >= 0 && Math.abs(l - e[2]) < 1) out.push([w, t, l]); }
    return out.length ? out : [wholeParts(...e)];
  };
  const err = (r, e) => r.reduce((s, v, i) => s + Math.abs(v - e[i]), 0);
  const full = nc.map((v, i) => v + bt[i]);
  let best = null;
  for (const a of opts(nc)) for (const b of opts(bt)) {
    const f = a.map((v, i) => v + b[i]);
    const score = err(a, nc) + err(b, bt) + err(f, full);
    if (!best || score < best.score - 1e-9) best = { score, nc: a, bt: b, full: f };
  }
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
  S.teams = r.teams;
  S.teams.forEach((t) => { S.byName[t.name.toLowerCase()] = t; S.byId[t.team_id] = t; });
  $("teamList").innerHTML = S.teams.map((t) => `<option value="${esc(t.name)}">${esc(t.conference)} · pred. #${t.pred_rank}</option>`).join("");
  for (const [k, v] of Object.entries(r.defaults)) { const el = form.elements[k]; if (el && el.type !== "checkbox") el.value = v ?? ""; }
  const b = $("runBtn"); b.disabled = false; b.textContent = "Run optimizer";
  $("runNote").textContent = "Ready";
  b.click();   // show the default schedule straight away
}

function gather() {
  const x = {};
  for (const k of NUM_FIELDS) { const v = form.elements[k].value.trim(); x[k] = v === "" ? null : Number(v); }
  x.owed_text = form.owed_text.value;
  x.locked = S.locked.map((g) => ({ team_id: g.team_id, location: g.location }));
  x.excluded = S.excluded.slice();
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
    S.locked.map((g, i) => `<span class="chip lock">Locked: ${esc(short(S.byId[g.team_id]?.name || g.team_id))} · ${g.location}<button type="button" aria-label="Unlock" data-unlock="${i}">×</button></span>`).join("") +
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
$("exTeam").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); exclude(); } });

// ------------------------------------------------------------------ run
$("runBtn").onclick = async () => {
  const b = $("runBtn"); b.disabled = true; b.textContent = "Solving…";
  $("runNote").textContent = "Comparing the 12 best schedules on all three goals (about 10–20 s)";
  hideMsg();
  try {
    const res = await (await fetch("/api/optimize", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(gather()) })).json();
    if (!res.ok) { showMsg(res.error); $("runNote").textContent = "No schedule found"; }
    else { S.last = res; render(res); }
  } catch (e) { showMsg("The request failed: " + e); }
  b.disabled = false; markCards();
};

function render(res) {
  const s = res.summary;
  if (res.warnings?.length) showMsg(res.warnings.join(" "), true);
  $("kRank").textContent = "#" + s.predicted_rank;
  $("kRankSub").textContent = `${pct(s.p_within_5)} chance within 5 spots`;
  $("kBid").textContent = pct(s.p_at_large);
  $("kSeed").textContent = pct(s.p_top16_seed);
  const rec = seasonRecords([s.exp_wins, s.exp_ties, s.exp_losses], [s.big_ten.exp_wins, s.big_ten.exp_ties, s.big_ten.exp_losses]);
  $("kRec").textContent = fmt(rec.nc);
  $("kRecSub").textContent = "Predicted " + tenths(s.exp_wins, s.exp_ties, s.exp_losses);
  lands(s, res.at_large_cutoff_rpi);
  cumulative(s);
  $("games").innerHTML = res.games.map(gameCard).join("");
  season(res);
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
  const extra = [lo, hi].filter((r) => [0.55, 0.60, 0.65].every((t) => Math.abs(t - r) > 0.008))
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
  $("cum").innerHTML = s.rank_cumulative.map((d) =>
    `<div class="cumrow${d.top === 16 ? " key" : ""}"><span class="lab">Top ${d.top}</span>
      <div class="track"><div class="fill" style="width:${d.p * 100}%"></div><span class="v">${pct(d.p)}</span></div></div>`).join("");
}

function gameCard(g) {
  const tag = g.owed ? "Owed" : (g.travel_mode === "Fly" ? "Fly" : (g.travel_mode === "Bus" ? "Bus" : ""));
  return `<article class="game ${g.location === "Away" ? "away" : "home"}" data-team="${g.team_id}" data-loc="${g.location}" data-owed="${g.owed ? 1 : ""}">
    <div class="stub"><div class="stubtop"><span>${g.location}</span><span>${tag}</span></div>${g.location === "Away" ? `<div class="logi">${hrs(g.hours)} · ${money(g.cost)}</div>` : ""}</div>
    <div class="body">
      <div class="name">${esc(short(g.name))}</div>
      <div class="meta">${esc(g.conference)} · predicted #${g.pred_rank}</div>
      <div class="win">${pct(g.p_win)}<small> win</small></div>
      <div class="wtl" role="img" aria-label="Win ${pct(g.p_win)}, tie ${pct(g.p_tie)}, loss ${pct(g.p_loss)}">
        <i style="width:${g.p_win * 100}%"></i><i style="width:${g.p_tie * 100}%"></i><i style="width:${g.p_loss * 100}%"></i></div>
      <div class="rpi-if" title="OSU's expected season RPI if this game ends this way and every other game goes as predicted">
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
function season(res) {
  const bt = res.summary.big_ten, n = res.games.length;
  const nonconf = res.games.map((g) => `<div class="srow"><span class="n">${esc(short(g.name))}</span><div class="bars">${sbar(g.location, g.p_win)}</div></div>`);
  const conf = bt.opponents.map((o) => `<div class="srow"><span class="n">${esc(o.name)}</span><div class="bars">${sbar("Home", o.p_win_home)}${sbar("Away", o.p_win_away)}</div></div>`);
  const tourn = [`<div class="srow"><span class="n">B1G tournament</span><div class="bars">${sbar("Neutral", bt.p_win_tournament)}</div></div>`];
  $("season").innerHTML =
    block(`Non-conference · ${n} games (optimized)`, "Recommended above", nonconf) +
    block(`Big Ten regular season · ${bt.regular_season} games`,
      bt.schedule_released ? "" : `2027 schedule not released: ${bt.regular_season} of these ${bt.opponents.length} opponents, ${bt.regular_season / 2} home and ${bt.regular_season / 2} away`, conf) +
    block(`Big Ten tournament · ${bt.tournament} game assumed`, "Opponent unknown; neutral site; average Big Ten opponent", tourn);
}
function records(s, rec) {
  const b = s.big_ten, n = Math.round(s.exp_wins + s.exp_ties + s.exp_losses);
  const W = s.exp_wins + b.exp_wins, T = s.exp_ties + b.exp_ties, L = s.exp_losses + b.exp_losses;
  const row = (cls, l, sub, r, w, t, lo) => `<div class="rrow ${cls}"><div><div class="l">${l}</div><div class="s">${sub}</div></div>
    <div><div class="v">${fmt(r)}</div><div class="s" style="text-align:right">Predicted ${tenths(w, t, lo)}</div></div></div>`;
  $("records").innerHTML =
    row("main", "Full season", `${n + b.games} games · ${n + b.regular_season} regular season + ${b.tournament} tournament`, rec.full, W, T, L) +
    row("", "Non-conference", `${n} optimized games`, rec.nc, s.exp_wins, s.exp_ties, s.exp_losses) +
    row("", "Big Ten", `${b.regular_season} regular season + ${b.tournament} tournament`, rec.bt, b.exp_wins, b.exp_ties, b.exp_losses) +
    `<div class="s" style="font-size:12px;color:#6B6B6B">Whole-game records are the closest ones to the predictions that add up across the rows.</div>`;
}

// ------------------------------------------------------------------ lock / exclude on the cards
function markCards() {
  document.querySelectorAll("#games .game").forEach((card) => {
    const id = card.dataset.team, loc = card.dataset.loc, owed = !!card.dataset.owed;
    const lk = owed || S.locked.some((g) => g.team_id === id && g.location === loc), ex = !owed && S.excluded.includes(id);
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
