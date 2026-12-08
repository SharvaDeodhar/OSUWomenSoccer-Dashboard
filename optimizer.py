"""Non-conference schedule optimizer for Ohio State women's soccer.

Used by 02_optimizer.ipynb and by the dashboard (app/app.py): every number a coach types in the dashboard
arrives here as one dict of inputs, and `optimize(inputs)` returns everything the dashboard shows.

How it works
1. Candidate games come from the stored predictions (outputs/game_predictions.csv, prediction model v3):
   every eligible opponent at home and away (neutral sites are off for now), with OSU's win / tie / loss chances and `rpi_value`.
2. Gurobi lists the best schedules (HiGHS, the free solver in scipy, is used instead if gurobipy is missing or has no valid
   license; it finds the same exact optimum). Expected RPI is linear in the games picked:
       E[RPI] = (Big Ten RPI total + sum of rpi_value of picked games) / (Big Ten games + slots)
   so maximising the sum of rpi_value finds the exact best schedule under the coaches' constraints.
3. Gurobi's best 12 schedules by expected RPI are each simulated (1,500 whole Division I seasons) and ranked
   on all three goals: expected RPI, at-large chance and top-16 seed chance. The schedule with the best total
   rank is returned and simulated again with 4,000 seasons for the numbers the dashboard shows.
Game dates / order are not modeled: the final RPI uses full-season records, so the week a game is played does
not change it (see 02_optimizer.ipynb, "Does the order of games matter?").
"""
from __future__ import annotations

import json, re, time, unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import rpi_core as rc

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
WB = ROOT / "data" / "RPI_Model_Data_v2.xlsx"

# Default inputs: what the dashboard shows before a coach changes anything.
# Every coach input. There are no default limits: a limit the coach leaves blank (None) is simply not applied,
# so the optimizer only uses what the coach typed. Only "slots" is required.
INPUT_KEYS = {
    "slots": None,                 # non-conference games to schedule (locked and owed games count toward this)
    "min_home": None, "min_away": None,
    "max_away": None,              # away games = road trips (one trip per away game)
    "min_top50": None,             # games vs teams predicted top 50 in 2027 (at least)
    "min_top25": None,             # games vs teams predicted top 25 in 2027 (at least)
    "max_top25": None,             # games vs teams predicted top 25 in 2027 (at most)
    "max_200plus": None,           # games vs teams predicted 200th or worse (not on the dashboard; usable from code)
    "max_per_conf": None,          # games vs any one conference
    "max_budget": None, "max_flights": None, "max_miles": None, "max_hours": None,
    "locked": [],                  # [{"team_id": "D038", "location": "Away"}]; location "Either" = this team, home or away
    "excluded": [],                # ["D259", ...]
    "owed_text": "",               # one game per line, e.g. "UNC Wilmington - Home"; each line becomes a locked game
}
# Fixed assumptions (not coach inputs; listed on the workbook's Assumptions to Check tab)
SCENARIO = "Base"                  # OSU strength going into 2027
SITES = ("Home", "Away")           # no neutral-site games for now
TRAVEL = {"party": 30, "bus_rate": 3.50, "airfare": 450}   # estimates: bus = round-trip road miles x rate; fly = party x airfare
# Staff can replace the estimates on the dashboard's "Travel costs" page; their values are saved here.
TRAVEL_FILE = ROOT / "data" / "travel_settings.json"
# Typical highway MPG for a 45-ft motorcoach, by model (approximate; staff can type their bus's real MPG instead).
BUS_MODELS = {"MCI J4500": 7.0, "Prevost H3-45": 6.5, "Van Hool CX45": 6.5, "Setra S 417": 7.0, "Temsa TS 45": 7.0}
DIESEL_PRICE = 5.94   # $/gal, EIA U.S. on-highway diesel average, week ending Nov 16, 2026 (staff can change it)


def travel_settings() -> dict | None:
    """The staff's saved travel values, or None if they have not entered any (then the estimates are used)."""
    try:
        return json.loads(TRAVEL_FILE.read_text())
    except (FileNotFoundError, ValueError):
        return None


def travel_rates() -> dict:
    """Rates every trip cost is built from. Bus trip = fixed cost per trip + round-trip miles x $/mile;
    flight trip = travel party x flight cost per person. $/mile for a staff bus = diesel $/gal / MPG + other $/mile."""
    t = travel_settings()
    if not t:
        return {"source": "estimate", "party": TRAVEL["party"], "bus_fixed": 0.0, "bus_per_mile": TRAVEL["bus_rate"],
                "airfare": TRAVEL["airfare"]}
    per_mile = t["fuel_price"] / t["mpg"] + t.get("other_per_mile", 0.0)
    return {"source": "staff", "party": t["party"], "bus_fixed": t["bus_fixed"], "bus_per_mile": round(per_mile, 3),
            "airfare": t["airfare"], "bus_model": t.get("bus_model"), "mpg": t["mpg"], "fuel_price": t["fuel_price"],
            "other_per_mile": t.get("other_per_mile", 0.0), "saved_at": t.get("saved_at")}


def save_travel_settings(raw: dict) -> dict:
    """Check and save the staff's travel values. Returns the saved values (raises ValueError on bad input)."""
    def num(k, lo, hi, default=None):
        v = raw.get(k, default)
        if v in (None, ""):
            raise ValueError(f"Please fill in {k.replace('_', ' ')}.")
        v = float(v)
        if not lo <= v <= hi:
            raise ValueError(f"{k.replace('_', ' ').capitalize()} must be between {lo:g} and {hi:g}.")
        return v
    model = raw.get("bus_model") or "Other"
    mpg = BUS_MODELS.get(model) if raw.get("mpg") in (None, "") else None
    t = {"party": int(num("party", 1, 100)), "bus_fixed": num("bus_fixed", 0, 50000, 0), "bus_model": model,
         "mpg": mpg if mpg else num("mpg", 2, 20), "fuel_price": num("fuel_price", 1, 15, DIESEL_PRICE),
         "other_per_mile": num("other_per_mile", 0, 20, 0), "airfare": num("airfare", 0, 5000),
         "saved_at": time.strftime("%Y-%m-%d %H:%M")}
    TRAVEL_FILE.write_text(json.dumps(t, indent=2))
    return t


def reset_travel_settings():
    TRAVEL_FILE.unlink(missing_ok=True)
RULE_TOP50_NO_HOME = False         # off: OSU has hosted 2026-style top-50 teams (Brown, Kansas, Memphis, ...), so this is not a real rule
RULE_LOW_HOME_ONLY = False         # off: OSU has played teams ranked below 150 away (Montana, Navy, UNC Wilmington)
GOALS = ("rpi_mean", "p_at_large", "p_top16_seed")   # the schedule is chosen on all three
AT_LARGE_CUTOFF_RPI = 0.5275       # median lowest at-large RPI, 2022-2024 (our calculation; display only)
TOP_SEED_RANK = 16
N_SIMS_FINAL, N_SIMS_SCREEN, POOL = 4000, 1500, 12
REFERENCE_2026 = [("D038", "Away"), ("D258", "Home"), ("D259", "Home"), ("D159", "Home"), ("D268", "Home")]


# ---------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def data():
    P = json.load(open(OUT / "model_params.json"))
    pred = pd.read_csv(OUT / "game_predictions.csv")
    teams = pd.read_excel(WB, "Teams", header=3)
    names = teams.set_index("team_id").team_name
    rank_sum = pd.read_csv(OUT / "rank_summary_2027.csv").set_index("team_id")
    rank_probs = pd.read_csv(OUT / "rank_probabilities_2027.csv")
    opp = pd.read_csv(OUT / "opponent_2027_projection.csv").set_index("team_id")
    d = rc.load_inputs(str(WB))
    return {"P": P, "pred": pred, "teams": teams, "names": names, "rank_sum": rank_sum, "rank_probs": rank_probs,
            "opp": opp, "d": d, "bands": pd.DataFrame(P["selection_bands"])}


@lru_cache(maxsize=4)
def league(scenario: str):
    D = data(); P = D["P"]
    st = D["opp"].strength_2027.copy()
    st[rc.OSU_ID] = P["scenarios"][scenario]["osu_strength"]
    return rc.build_2027_league_v2(D["d"], st)


def theta():
    w = data()["P"]["weights"]
    return (1.0, w["home_edge_h"], w["tie_band_c"], 0.0)


# ---------------------------------------------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------------------------------------------
def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().replace("&", " and ")
    s = re.sub(r"\bst\.?(?=\s|$)", "state", s)
    s = re.sub(r"\b(university|univ|the|of|at)\b", " ", s)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


@lru_cache(maxsize=1)
def name_index():
    """normalised name -> team_id for every way we know a Division I team's name."""
    D = data(); idx = {}
    for _, t in D["teams"][D["teams"].team_id.str.startswith("D")].iterrows():
        for n in [t.team_name] + str(t.other_names).split(";"):
            if n.strip() and n.strip() != "nan":
                idx.setdefault(_norm(n), set()).add(t.team_id)
    sites = ROOT / "scrapers" / "team_sites.csv"
    if sites.exists():
        for _, r in pd.read_csv(sites).iterrows():
            if isinstance(r.get("stats_ncaa_name"), str):
                idx.setdefault(_norm(r.stats_ncaa_name), set()).add(r.team_id)
    extra = {"unc wilmington": "D285", "uncw": "D285", "unc": "D286", "north carolina": "D286", "ucla": "D235", "usc": "D307",
             "byu": "D020", "tcu": "D207", "lsu": "D113", "smu": "D184", "ucf": "D226", "penn state": "D154", "ole miss": "D272"}
    for k, v in extra.items():
        idx[k] = {v}
    return {k: next(iter(v)) for k, v in idx.items() if len(v) == 1}


def find_team(text: str):
    """Best team_id for a typed name, or None."""
    from rapidfuzz import process, fuzz
    k = _norm(text)
    idx = name_index()
    if k in idx:
        return idx[k]
    m = process.extractOne(k, list(idx), scorer=fuzz.WRatio)
    return idx[m[0]] if m and m[1] >= 88 else None


def parse_owed(text: str):
    """Owed return games box: one game per line, 'Team name - Home/Away/Neutral' (Home if no site is given)."""
    games, problems = [], []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        loc = "Home"
        m = re.search(r"\b(home|away|neutral)\b", line, re.I)
        if m:
            loc = m.group(1).capitalize()
            line = (line[:m.start()] + line[m.end():])
        name = re.sub(r"[-–—,:()@]|\b(at|vs\.?|versus)\b", " ", line, flags=re.I).strip()
        tid = find_team(name)
        if tid:
            games.append({"team_id": tid, "location": loc, "source": "owed"})
        else:
            problems.append(f"Owed games: could not find a team for “{raw.strip()}”.")
    return games, problems


def clean_inputs(raw: dict):
    x = {**INPUT_KEYS, **{k: v for k, v in (raw or {}).items() if k in INPUT_KEYS}}
    for k in ["slots", "min_home", "min_away", "max_away", "min_top50", "min_top25", "max_top25", "max_200plus", "max_per_conf", "max_flights"]:
        x[k] = None if x[k] in (None, "") else int(float(x[k]))
    for k in ["max_budget", "max_miles", "max_hours"]:
        x[k] = None if x[k] in (None, "") else float(x[k])
    x["locked"] = [g for g in (x["locked"] or []) if g.get("location") in SITES + ("Either",)]
    x["excluded"] = list(x["excluded"] or []); x["owed_text"] = x["owed_text"] or ""
    x["scenario"] = SCENARIO
    return x


# ---------------------------------------------------------------------------------------------------------------
# candidate games
# ---------------------------------------------------------------------------------------------------------------
def candidates(x: dict) -> pd.DataFrame:
    D = data()
    c = D["pred"][(D["pred"].scenario == x["scenario"]) & D["pred"].location.isin(SITES)].copy()
    c["rank_2026"] = pd.to_numeric(c.rank_2026, errors="coerce")
    c["pred_rank"] = c.opp_pred_rank_2027
    away = c.location != "Home"
    c["fly"] = (away & (c.travel_mode == "Fly")).astype(int)
    tr = travel_rates()
    c["trip_cost"] = np.where(~away, 0.0, np.where(c.fly == 1, tr["party"] * tr["airfare"],
                                                   tr["bus_fixed"] + c.road_miles_round_trip * tr["bus_per_mile"]))
    c["trip_miles"] = c.road_miles_round_trip.fillna(0)
    c["trip_hours"] = c.travel_hours_round_trip.fillna(0)
    ok = pd.Series(True, index=c.index)
    if RULE_TOP50_NO_HOME:
        ok &= ~((c.rank_2026 <= 50) & (c.location == "Home"))
    if RULE_LOW_HOME_ONLY:
        ok &= ~((c.rank_2026 > 150) & (c.location != "Home"))
    c["rule_ok"] = ok
    return c


# ---------------------------------------------------------------------------------------------------------------
# Gurobi model
# ---------------------------------------------------------------------------------------------------------------
LABELS = {
    "slots": "Open non-conference slots", "min_home": "Min home games", "min_away": "Min away games", "max_away": "Max away trips",
    "min_top50": "Min games vs predicted top 50", "min_top25": "Min games vs predicted top 25", "max_top25": "Max games vs predicted top 25",
    "max_200plus": "Max games vs teams predicted 200+", "conf": "Max games vs one conference",
    "budget": "Travel budget", "flights": "Max flights", "miles": "Max road miles", "hours": "Max travel hours",
    "lock": "Locked / owed game", "one": "One game per opponent",
}


def build_rows(c: pd.DataFrame, x: dict, locked: list, excluded: set):
    """The model as plain rows, so either solver can take it: objective, and named constraints
    (name, coefficient vector, lower bound, upper bound)."""
    lk = {(g["team_id"], g["location"]) for g in locked}
    use = c[(~c.team_id.isin(excluded)) & (c.rule_ok | c.set_index(["team_id", "location"]).index.isin(lk))].reset_index(drop=True)
    n = len(use); rows = []
    add = lambda name, coef, lo, hi: rows.append((name, np.asarray(coef, float), lo, hi))
    ones = np.ones(n)
    for t, idx in use.groupby("team_id").groups.items():
        v = np.zeros(n); v[list(idx)] = 1; add(f"one[{t}]", v, -np.inf, 1)
    add("slots", ones, x["slots"], x["slots"])
    if x["min_home"] is not None:    add("min_home", use.location == "Home", x["min_home"], np.inf)
    if x["min_away"] is not None:    add("min_away", use.location == "Away", x["min_away"], np.inf)
    if x["max_away"] is not None:    add("max_away", use.location == "Away", -np.inf, x["max_away"])
    if x["min_top50"] is not None:   add("min_top50", use.pred_rank <= 50, x["min_top50"], np.inf)
    if x["min_top25"] is not None:   add("min_top25", use.pred_rank <= 25, x["min_top25"], np.inf)
    if x["max_top25"] is not None:   add("max_top25", use.pred_rank <= 25, -np.inf, x["max_top25"])
    if x["max_200plus"] is not None: add("max_200plus", use.pred_rank >= 200, -np.inf, x["max_200plus"])
    if x["max_per_conf"] is not None:
        for conf, idx in use.groupby("conference").groups.items():
            if use.team_id[idx].nunique() > x["max_per_conf"]:
                v = np.zeros(n); v[list(idx)] = 1; add(f"conf[{conf}]", v, -np.inf, x["max_per_conf"])
    if x["max_budget"] is not None:  add("budget", use.trip_cost, -np.inf, x["max_budget"])
    if x["max_flights"] is not None: add("flights", use.fly, -np.inf, x["max_flights"])
    if x["max_miles"] is not None:   add("miles", use.trip_miles, -np.inf, x["max_miles"])
    if x["max_hours"] is not None:   add("hours", use.trip_hours, -np.inf, x["max_hours"])
    key = list(zip(use.team_id, use.location))
    for g in locked:
        k = (g["team_id"], g["location"])
        if g["location"] == "Either":                  # "Schedule" box: this team must be on the slate, home or away
            v = (use.team_id == k[0]).values.astype(float)
            if v.any():
                add(f"lock[{k[0]},home or away]", v, 1, 1)
        elif k in key:
            v = np.zeros(n); v[key.index(k)] = 1; add(f"lock[{k[0]},{k[1]}]", v, 1, 1)
    return use, use.rpi_value.values.astype(float), rows


def _label(name):
    base = name.split("[")[0]; lab = LABELS.get(base, base)
    return lab + (" (" + name.split("[", 1)[1].rstrip("]") + ")" if base in ("lock", "conf") else "")


def _gurobi_ok():
    try:
        import gurobipy as gp
        m = gp.Model(); m.dispose()
        return True
    except Exception:
        return False


SOLVER = None   # decided on first use: "gurobipy" if installed and licensed, otherwise "HiGHS (scipy)"


def _solve_gurobi(obj, rows, n_solutions):
    import gurobipy as gp
    from gurobipy import GRB
    m = gp.Model("osu_nonconference"); m.Params.OutputFlag = 0
    X = m.addMVar(len(obj), vtype=GRB.BINARY)
    m.setObjective(obj @ X, GRB.MAXIMIZE)
    cons = []
    for name, v, lo, hi in rows:
        nz = np.flatnonzero(v); expr = gp.quicksum(v[i] * X[i] for i in nz)
        if lo == hi:            cons.append(m.addConstr(expr == lo, name=name))
        else:
            if np.isfinite(lo): cons.append(m.addConstr(expr >= lo, name=name))
            if np.isfinite(hi): cons.append(m.addConstr(expr <= hi, name=name))
    if n_solutions > 1:
        m.Params.PoolSearchMode = 2; m.Params.PoolSolutions = n_solutions
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        if m.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
            m.computeIIS()
            return None, list(dict.fromkeys(_label(c.ConstrName) for c in m.getConstrs() if c.IISConstr))
        return None, [f"Gurobi status {m.Status}"]
    sols = []
    for k in range(m.SolCount):
        m.Params.SolutionNumber = k
        sols.append(np.flatnonzero(X.Xn > 0.5))
    return sols, []


def _highs_once(obj, rows, cuts=()):
    from scipy.optimize import milp, LinearConstraint, Bounds
    A = [v for _, v, _, _ in rows] + [c[0] for c in cuts]
    lo = [l for _, _, l, _ in rows] + [-np.inf for _ in cuts]
    hi = [h for _, _, _, h in rows] + [c[1] for c in cuts]
    r = milp(-obj, constraints=LinearConstraint(np.vstack(A), lo, hi), integrality=np.ones(len(obj)), bounds=Bounds(0, 1))
    return np.flatnonzero(r.x > 0.5) if r.status == 0 else None


def _solve_highs(obj, rows, n_solutions):
    sols, cuts = [], []
    for _ in range(n_solutions):                      # next-best schedules: forbid each one found so far
        pick = _highs_once(obj, rows, cuts)
        if pick is None:
            break
        sols.append(pick)
        v = np.zeros(len(obj)); v[pick] = 1; cuts.append((v, len(pick) - 1))
    if sols:
        return sols, []
    # infeasible: drop limits one group at a time; the ones that cannot be dropped are the conflict
    groups = list(dict.fromkeys(r[0].split("[")[0] if not r[0].startswith(("lock", "conf")) else r[0] for r in rows))
    keep = [g for g in groups if g != "one" and not g.startswith("one")]
    for g in list(keep):
        trial = [g2 for g2 in keep if g2 != g]
        sub = [r for r in rows if (r[0].split("[")[0] if not r[0].startswith(("lock", "conf")) else r[0]) in trial or r[0].startswith("one")]
        if _highs_once(obj, sub) is None:
            keep = trial
    return None, [_label(g) for g in keep]


def solve(c, x, locked, excluded, n_solutions=1):
    global SOLVER
    if SOLVER is None:
        SOLVER = "gurobipy" if _gurobi_ok() else "HiGHS (scipy)"
    use, obj, rows = build_rows(c, x, locked, excluded)
    t0 = time.time()
    picks, conflict = (_solve_gurobi if SOLVER == "gurobipy" else _solve_highs)(obj, rows, n_solutions)
    secs = time.time() - t0
    if picks is None:
        return None, conflict, secs, use
    return [use.iloc[p].copy() for p in picks], [], secs, use


# ---------------------------------------------------------------------------------------------------------------
# simulation of one schedule
# ---------------------------------------------------------------------------------------------------------------
_SIM_CACHE: dict = {}


@lru_cache(maxsize=4)
def league_without_osu(scenario: str):
    return league(scenario).without_team_games(rc.OSU_ID, keep_opponents=[])


def simulate(schedule, scenario, n_sims=N_SIMS_FINAL, seed=21, cache=False, conf: tuple | None = None):
    """Simulate whole seasons with this non-conference schedule. conf = the Big Ten regular-season games if a coach
    changed them (None = the assumed 2026 slate). cache=True keeps the result so entered results (see with_results)
    can be applied without simulating again."""
    conf = None if is_template(conf) else tuple(sorted(conf))
    key = (tuple(sorted(schedule)), scenario, n_sims, seed, conf)
    if cache and key in _SIM_CACHE:
        return _SIM_CACHE[key]
    D = data(); P = D["P"]
    if conf is None and INCLUDE_TOURNAMENT:
        base, games = league(scenario), list(schedule)
    else:
        regular = conf_template()[0] if conf is None else conf
        base, games = league_without_osu(scenario), list(regular) + list(conf_template()[1]) + list(schedule)
    ev = rc.evaluate_schedule(base, games, theta(), D["bands"], n_sims=n_sims,
                              drift_sd=P["drift_sd"], rank_sd=P["rank_sd"], seed=seed)
    ev["_seed"] = seed
    _finish(ev)
    if cache:
        if len(_SIM_CACHE) >= 12:
            _SIM_CACHE.pop(next(iter(_SIM_CACHE)))
        _SIM_CACHE[key] = ev
    return ev


def _finish(ev):
    """Rank-based numbers shown on the dashboard, from OSU's simulated ranks."""
    P = data()["P"]; seed = ev["_seed"]
    r = ev["_rank"]
    rng = np.random.default_rng(seed + 5)
    official = np.clip(np.round(r + rng.normal(0, P["rank_sd"], len(r))), 1, None)
    ev["p_top16_seed"] = float(np.mean(official <= TOP_SEED_RANK))
    ev["p_top10"] = float(np.mean(r <= 10))
    summ = rc.rank_summary(r, ev["rank_point"])
    dist = rc.rank_distribution(r)
    ev["rank_summary"] = summ
    edges = [(1, 5), (6, 10), (11, 16), (17, 25), (26, 40), (41, 60), (61, 9999)]
    ev["rank_buckets"] = [{"label": f"{a}–{b}" if b < 9999 else f"{a}+", "p": round(float(np.mean((r >= a) & (r <= b))), 4)} for a, b in edges]
    ev["rank_cumulative"] = [{"top": k, "p": round(float(np.mean(r <= k)), 4)} for k in (5, 10, 16, 25, 40, 60)]
    ev["rank_probs"] = [{"rank": int(a), "p": round(float(b), 4), "p_or_better": round(float(cb), 4)}
                        for a, b, cb in zip(dist["rank"], dist.probability, dist.p_this_or_better)]
    return ev


def with_results(ev, delta):
    """The same simulated seasons, with OSU's RPI moved by `delta` (from results a coach entered), and OSU
    re-ranked against every other team in each season. Other teams' seasons are left as simulated."""
    if abs(delta) < 1e-12:
        return ev
    D = data(); P = D["P"]; seed = ev["_seed"]
    i = ev["_osu_index"]
    league_rpi = ev["_league_rpi"].copy()
    rpi = ev["_rpi"] + delta
    league_rpi[:, i] = rpi
    rank = (league_rpi > rpi[:, None]).sum(1) + 1
    mean_rpi = league_rpi.mean(0)
    pal = rc.p_at_large(rank, D["bands"], rank_sd=P["rank_sd"], rng=np.random.default_rng(seed + 1))
    out = {**ev, "_rpi": rpi, "_rank": rank, "_league_rpi": league_rpi,
           "rpi_mean": float(rpi.mean()), "rpi_p10": float(np.percentile(rpi, 10)), "rpi_p90": float(np.percentile(rpi, 90)),
           "rank_point": int((mean_rpi > mean_rpi[i]).sum() + 1), "rank_median": float(np.median(rank)),
           "p_at_large": float(pal.mean()), "p_rank_top25": float(np.mean(rank <= 25)), "p_rank_top50": float(np.mean(rank <= 50))}
    return _finish(out)


def pick_best(evals):
    """Choose among candidate schedules on all three goals at once: rank the candidates on expected RPI,
    at-large chance and top-16 seed chance; the lowest total rank wins (ties go to higher expected RPI)."""
    tbl = pd.DataFrame([{g: ev[g] for g in GOALS} for ev in evals])
    total = sum(tbl[g].rank(ascending=False) for g in GOALS)
    tbl["total_rank"] = total
    return int(tbl.sort_values(["total_rank", "rpi_mean"], ascending=[True, False]).index[0]), tbl


# ---------------------------------------------------------------------------------------------------------------
# the one call the dashboard makes
# ---------------------------------------------------------------------------------------------------------------
WP_OF = {"W": 1.0, "T": 1 / 3, "L": 0.0}     # what one result adds to winning percentage (a tie counts 1/3 in the RPI)


def n_conf(regular: tuple) -> int:
    return len(regular) + len(conf_template()[1])


def results_delta(sched_df: pd.DataFrame, results: dict | None, regular: tuple, scenario: str = SCENARIO) -> float:
    """How much entered results move OSU's expected RPI. RPI is a sum over games, and a result only changes the
    WP part (0.25 x WP) of its own game: delta = 0.25 x sum(entered WP - expected WP) / total games."""
    results = results or {}
    n = n_conf(regular) + len(sched_df)
    d = 0.0
    for g in sched_df.itertuples():
        r = results.get(g.team_id)
        if r in WP_OF:
            d += WP_OF[r] - g.exp_wp_points
    tb = big_ten_table(scenario)
    for key, (t, l) in [(t, (t, l)) for t, l in regular] + [("T:" + t, (t, l)) for t, l in conf_template()[1]]:
        r = results.get(key)
        if r in WP_OF:
            d += WP_OF[r] - tb.at[t, f"wp_{l}"]
    return 0.25 * d / n


def describe(sched_df: pd.DataFrame, locked_keys: set, owed_keys: set, scenario: str = SCENARIO,
             results: dict | None = None, delta: float = 0.0, regular: tuple | None = None):
    """One row per game. rpi_if_win / _tie / _loss = OSU's expected season RPI if that game ends that way and every
    other game stays as it is now (expected value, or the result a coach entered):
    E[RPI] + 0.25 x (result WP - this game's current WP) / total games."""
    D = data(); rs = D["rank_sum"]; P = D["P"]["scenarios"][scenario]
    regular = conf_template()[0] if regular is None else regular
    n_games = n_conf(regular) + len(sched_df)
    e_rpi = (conf_total(regular, scenario) + sched_df.rpi_value.sum()) / n_games + delta
    results = results or {}
    rows = []
    for _, g in sched_df.sort_values("rpi_value", ascending=False).iterrows():
        k = (g.team_id, g.location)
        rows.append({
            "team_id": g.team_id, "name": g.team_name, "conference": g.conference, "location": g.location,
            "pred_rank": int(g.pred_rank), "rank_2026": None if pd.isna(g.rank_2026) else int(g.rank_2026),
            "opp_p_top25": float(rs.loc[g.team_id, "p_within_10"]) if False else None,
            "p_win": round(float(g.p_win), 3), "p_tie": round(float(g.p_tie), 3), "p_loss": round(float(g.p_loss), 3),
            "rpi_value": round(float(g.rpi_value), 4),
            **{f"rpi_if_{res}": round(float(e_rpi + 0.25 * (wp - WP_OF.get(results.get(g.team_id), g.exp_wp_points)) / n_games), 4)
               for res, wp in (("win", 1.0), ("tie", 1 / 3), ("loss", 0.0))},
            "entered": results.get(g.team_id),
            "travel_mode": "Home" if g.location == "Home" else ("Fly" if g.fly else "Bus"),
            "miles": round(float(g.trip_miles)), "hours": round(float(g.trip_hours), 1), "cost": round(float(g.trip_cost)),
            "locked": k in locked_keys, "owed": k in owed_keys,
        })
    return rows


def summary(ev, sched_df, x, results: dict | None = None, regular: tuple | None = None, delta: float = 0.0):
    regular = conf_template()[0] if regular is None else regular
    G = n_conf(regular)
    lin = (conf_total(regular, x["scenario"]) + sched_df.rpi_value.sum()) / (G + len(sched_df)) + delta
    results = results or {}
    fixed = sched_df.team_id.map(results)
    used = lambda col, r: float(np.where(fixed.isin(list(WP_OF)), (fixed == r).astype(float), sched_df[col]).sum())
    bt = big_ten_block(regular, results, x["scenario"])
    s = ev["rank_summary"]
    return {
        "expected_rpi": round(float(lin), 4), "simulated_rpi": round(ev["rpi_mean"], 4),
        "rpi_range": [round(ev["rpi_p10"], 4), round(ev["rpi_p90"], 4)],
        "predicted_rank": int(ev["rank_point"]), "most_likely_rank": s["most_likely_rank"],
        "p_within_5": round(s["p_within_5"], 3), "p_top10": round(ev["p_top10"], 3), "p_top25": round(ev["p_rank_top25"], 3),
        "p_top50": round(ev["p_rank_top50"], 3), "p_at_large": round(ev["p_at_large"], 3), "p_top16_seed": round(ev["p_top16_seed"], 3),
        "rank_probs": ev["rank_probs"], "rank_buckets": ev["rank_buckets"], "rank_cumulative": ev["rank_cumulative"], "median_rank": int(np.median(ev["_rank"])),
        "exp_wins": round(used("p_win", "W"), 2), "exp_ties": round(used("p_tie", "T"), 2), "exp_losses": round(used("p_loss", "L"), 2),
        "pred_wins": round(float(sched_df.p_win.sum()), 2), "pred_ties": round(float(sched_df.p_tie.sum()), 2),
        "pred_losses": round(float(sched_df.p_loss.sum()), 2), "results_entered": int(fixed.isin(list(WP_OF)).sum()) + bt["results_entered"],
        "travel": {"cost": round(float(sched_df.trip_cost.sum())), "miles": round(float(sched_df.trip_miles.sum())),
                   "hours": round(float(sched_df.trip_hours.sum()), 1), "trips": int((sched_df.location != "Home").sum()),
                   "flights": int(sched_df.fly.sum())},
        "games_total": int(G + len(sched_df)), "big_ten_games": int(G),
        "rpi_hist": rpi_hist(ev["_rpi"]), "p_above_cutoff": round(float(np.mean(ev["_rpi"] >= AT_LARGE_CUTOFF_RPI)), 3),
        "big_ten": bt, "travel_rates": travel_rates(),
    }


HIST_LO, HIST_HI, HIST_STEP = 0.50, 0.70, 0.01   # same scale as the dashboard's RPI line


def rpi_hist(rpi):
    """Share of simulated seasons in each 0.01 RPI bin from 0.50 to 0.70 (ends clipped into the first/last bin)."""
    edges = np.round(np.arange(HIST_LO, HIST_HI + HIST_STEP / 2, HIST_STEP), 3)
    counts, _ = np.histogram(np.clip(rpi, HIST_LO, HIST_HI - 1e-9), bins=edges)
    return {"lo": HIST_LO, "hi": HIST_HI, "step": HIST_STEP, "p": [round(float(v), 4) for v in counts / len(rpi)]}


BIG_TEN_SHORT = {"Michigan State University": "Michigan State", "University of California, Los Angeles": "UCLA",
                 "Purdue University": "Purdue", "Pennsylvania State University": "Penn State", "University of Michigan": "Michigan",
                 "University of Washington": "Washington", "University of Wisconsin-Madison": "Wisconsin", "University of Iowa": "Iowa",
                 "University of Illinois Urbana-Champaign": "Illinois", "University of Minnesota, Twin Cities": "Minnesota",
                 "University of Nebraska-Lincoln": "Nebraska", "Rutgers, The State University of New Jersey, New Brunswick": "Rutgers",
                 "University of Maryland, College Park": "Maryland", "University of Southern California": "USC",
                 "Northwestern University": "Northwestern", "Indiana University, Bloomington": "Indiana", "University of Oregon": "Oregon"}


BUS_MPH = 55.0                  # bus trip hours = road miles / 55 (as in the workbook's travel table)
FLIGHT_FIXED_HOURS, FLIGHT_MPH = 2.5, 540.0   # flight hours = 2.5 h at airports + miles / 540 (same table)


INCLUDE_TOURNAMENT = False   # the Big Ten tournament game is left out of the season (record, table, RPI and rank)


@lru_cache(maxsize=1)
def conf_template():
    """OSU's Big Ten games the model assumes for 2027: the 12 regular-season games, plus the Big Ten tournament game
    only if INCLUDE_TOURNAMENT. Returns (regular-season games, tournament games) as tuples of (team_id, site)."""
    regular, tourn = conf_2026()
    return regular, (tourn if INCLUDE_TOURNAMENT else ())


@lru_cache(maxsize=1)
def conf_2026():
    """OSU's 2026 Big Ten games, which stand in for 2027 because the 2027 schedule is not out: same opponents and
    sites. Returns (12 regular-season games, the Big Ten tournament game), each a tuple of (team_id, site)."""
    D = data(); g = D["d"]["games"]
    conf = D["d"]["opp_proj"].set_index("team_id")["conference_2026"]
    o = g[(g.season == 2026) & ((g.home_id == rc.OSU_ID) | (g.away_id == rc.OSU_ID)) & (g.counts_for_rpi == "Yes")]
    regular, tourn = [], []
    for r in o.sort_values("date").itertuples():
        opp = r.away_id if r.home_id == rc.OSU_ID else r.home_id
        if conf.get(opp) != "Big Ten":
            continue
        if r.neutral_site == "Yes":
            tourn.append((opp, "Neutral"))
        else:
            regular.append((opp, "Home" if r.home_id == rc.OSU_ID else "Away"))
    return tuple(regular), tuple(tourn)


@lru_cache(maxsize=4)
def big_ten_table(scenario: str = SCENARIO) -> pd.DataFrame:
    """Every Big Ten opponent with OSU's win / tie / loss chance, expected WP points and RPI value at home, away and
    neutral, from the same model and formula as the non-conference games (notebook 1, section 9)."""
    D = data(); P = D["P"]; opp = D["opp"]
    conf = D["d"]["opp_proj"].set_index("team_id")["conference_2026"]
    ids = [t for t in opp.index if conf.get(t) == "Big Ten" and t != rc.OSU_ID]
    o = opp.loc[ids]
    t = pd.DataFrame({"name": [BIG_TEN_SHORT.get(D["names"].get(i, i), D["names"].get(i, i)) for i in ids],
                      "pred_rank": o.pred_rank_2027.astype(int).values}, index=ids)
    s_osu = P["scenarios"][scenario]["osu_strength"]
    for loc, code in (("Home", 1), ("Away", -1), ("Neutral", 0)):
        p = rc.outcome_probs_marginal(theta(), s_osu - o.strength_2027.values, code, 0, P["drift_sd"])
        t[f"p_win_{loc}"], t[f"p_tie_{loc}"], t[f"p_loss_{loc}"] = p[:, 0], p[:, 1], p[:, 2]
        t[f"wp_{loc}"] = p[:, 0] + p[:, 1] / 3
        t[f"rpi_value_{loc}"] = 0.25 * t[f"wp_{loc}"] + 0.5 * o.exp_win_pct_2027.values + 0.25 * o.exp_owp_2027.values
    return t.sort_values("pred_rank")


def is_template(regular) -> bool:
    return regular is None or set(regular) == set(conf_template()[0])


def conf_slate(raw_conf) -> tuple:
    """The 12 Big Ten regular-season games a coach set on the dashboard (or the assumed 2026 slate if none)."""
    if not raw_conf:
        return conf_template()[0]
    ok = set(big_ten_table().index)
    out, seen = [], set()
    for g in raw_conf:
        t, l = g.get("team_id"), g.get("location")
        if t in ok and l in SITES and t not in seen:
            out.append((t, l)); seen.add(t)
    return tuple(out)


def conf_total(regular: tuple, scenario: str = SCENARIO) -> float:
    """Sum of the Big Ten games' RPI values (12 regular season + tournament). For the assumed 2026 slate this is the
    simulated total; any change adds the difference in the games' RPI values."""
    P = data()["P"]["scenarios"][scenario]
    tb = big_ten_table(scenario)
    val = lambda games: sum(tb.at[t, f"rpi_value_{l}"] for t, l in games)
    # the simulated total covers the 2026 slate with its tournament game; adjust for any change, and for leaving
    # the tournament game out
    total = P["conf_rpi_total"] - (0 if INCLUDE_TOURNAMENT else val(conf_2026()[1]))
    return total if is_template(regular) else total + val(regular) - val(conf_template()[0])


def big_ten_block(regular: tuple, results: dict | None = None, scenario: str = SCENARIO) -> dict:
    """The Big Ten part of the season for the dashboard: the 12 regular-season games, the tournament game, the
    Big Ten teams not on the slate, every game's win / tie / loss chance (home and away), and the expected record.
    Result keys: team_id for regular-season games, 'T:' + team_id for the tournament game."""
    tb = big_ten_table(scenario); results = results or {}
    r3 = lambda v: round(float(v), 3)

    def row(tid, loc, key, kind):
        r = tb.loc[tid]
        return {"team_id": tid, "key": key, "kind": kind, "name": r["name"], "pred_rank": int(r.pred_rank), "location": loc,
                "p_win": r3(r[f"p_win_{loc}"]), "p_tie": r3(r[f"p_tie_{loc}"]), "p_loss": r3(r[f"p_loss_{loc}"]),
                "home": {"w": r3(r.p_win_Home), "t": r3(r.p_tie_Home), "l": r3(r.p_loss_Home)},
                "away": {"w": r3(r.p_win_Away), "t": r3(r.p_tie_Away), "l": r3(r.p_loss_Away)},
                "rpi_value": round(float(r[f"rpi_value_{loc}"]), 4), "entered": results.get(key)}
    slate = [row(t, l, t, "regular") for t, l in regular]
    tour = [row(t, "Neutral", "T:" + t, "tournament") for t, _ in conf_template()[1]]
    on = {t for t, _ in regular}
    bench = [row(t, "Home", t, "bench") for t in tb.index if t not in on]
    games = slate + tour
    pred = {k: round(sum(g[f"p_{n}"] for g in games), 2) for k, n in (("W", "win"), ("T", "tie"), ("L", "loss"))}
    used = {k: round(sum((1.0 if g["entered"] == k else 0.0) if g["entered"] in WP_OF else g[f"p_{n}"] for g in games), 2)
            for k, n in (("W", "win"), ("T", "tie"), ("L", "loss"))}
    return {"games": len(games), "regular_season": len(slate), "tournament": len(tour), "slate": slate,
            "tournament_games": tour, "bench": bench, "exp_wins": pred["W"], "exp_ties": pred["T"], "exp_losses": pred["L"],
            "used": used, "results_entered": sum(g["entered"] in WP_OF for g in games),
            "is_template": is_template(regular), "schedule_released": False, "template_season": 2026}


@lru_cache(maxsize=16)
def _reference(scenario):
    x = clean_inputs({})
    c = candidates(x).set_index(["team_id", "location"])
    ref = c.loc[REFERENCE_2026].reset_index()
    ev = simulate(REFERENCE_2026, scenario)
    return summary(ev, ref, x), describe(ref, set(), set())


def optimize(raw_inputs: dict, include_reference: bool = False) -> dict:
    t0 = time.time()
    x = clean_inputs(raw_inputs)
    if not x["slots"]:
        return {"ok": False, "error": "Enter the number of non-conference slots to schedule."}
    warnings = []
    owed, problems = parse_owed(x["owed_text"])
    warnings += problems
    locked = [{"team_id": g["team_id"], "location": g["location"]} for g in x["locked"]] + owed
    seen, uniq = set(), []
    for g in locked:                                   # one lock per team; the first one wins
        if g["team_id"] not in seen:
            uniq.append(g); seen.add(g["team_id"])
    locked = uniq
    excluded = set(x["excluded"]) - {g["team_id"] for g in locked}
    c = candidates(x)
    known = set(zip(c.team_id, c.location))
    known_teams = set(c.team_id)
    for g in list(locked):
        if g["location"] == "Either":
            if g["team_id"] not in known_teams:
                warnings.append(f"{data()['names'].get(g['team_id'], g['team_id'])} is not an eligible non-conference opponent "
                                "(Big Ten team, or not Division I), so it was not scheduled.")
                locked.remove(g)
            continue
        if g["location"] not in SITES:
            warnings.append(f"{data()['names'].get(g['team_id'], g['team_id'])}: neutral-site games are off for now, so it was not locked. "
                            "Enter it as Home or Away.")
            locked.remove(g); continue
        if (g["team_id"], g["location"]) not in known:
            warnings.append(f"{data()['names'].get(g['team_id'], g['team_id'])} ({g['location']}) is not an eligible non-conference game "
                            "(Big Ten team, or not Division I), so it was not locked.")
            locked.remove(g)
    lk_keys = {(g["team_id"], l) for g in locked for l in (SITES if g["location"] == "Either" else (g["location"],))}
    ow_keys = {(g["team_id"], g["location"]) for g in owed}

    sols, infeasible, secs, use = solve(c, x, locked, excluded, POOL)
    if sols is None:
        return {"ok": False, "inputs": x, "warnings": warnings,
                "error": "No schedule meets all of these limits at once. These inputs conflict: " + "; ".join(infeasible) + ".",
                "conflicts": infeasible}

    regular = conf_slate((raw_inputs or {}).get("conf"))
    screened = [simulate(list(zip(s.team_id, s.location)), x["scenario"], n_sims=N_SIMS_SCREEN, seed=100 + k, conf=regular)
                for k, s in enumerate(sols)] if len(sols) > 1 else []
    best = pick_best(screened)[0] if screened else 0
    sched = sols[best]
    ev = simulate(list(zip(sched.team_id, sched.location)), x["scenario"], cache=True, conf=regular)
    reference = None
    if include_reference:
        ref_sum, ref_rows = _reference(x["scenario"])
        reference = {"label": "2026 non-conference slate", "summary": ref_sum, "games": ref_rows}
    return {
        "ok": True, "inputs": x, "warnings": warnings,
        "summary": summary(ev, sched, x, regular=regular), "games": describe(sched, lk_keys, ow_keys, regular=regular),
        "reference": reference,
        "solver": {"engine": SOLVER, "seconds": round(secs, 3), "candidate_games": int(len(use)),
                   "schedules_compared": len(screened) or 1, "total_seconds": round(time.time() - t0, 1)},
        "at_large_cutoff_rpi": AT_LARGE_CUTOFF_RPI,
    }


def team_list():
    """Every eligible opponent, for the dashboard's search boxes."""
    D = data()
    c = D["pred"][(D["pred"].scenario == "Base") & (D["pred"].location == "Home")]
    return [{"team_id": r.team_id, "name": r.team_name, "conference": r.conference, "pred_rank": int(r.opp_pred_rank_2027)}
            for r in c.sort_values("team_name").itertuples()]


def check_limits(x: dict, sched: pd.DataFrame, locked: list, owed: list, excluded: set) -> list[str]:
    """Every coach limit this hand-edited schedule breaks, in plain words (empty list = it meets all of them)."""
    names = data()["names"]; out = []
    nm = lambda t: names.get(t, t)
    n_home, n_away = int((sched.location == "Home").sum()), int((sched.location == "Away").sum())

    def lo(key, have, label):
        if x[key] is not None and have < x[key]:
            out.append(f"{label} is {x[key]}, but this schedule has {have}.")

    def hi(key, have, label, fmt=str):
        if x[key] is not None and have > x[key]:
            out.append(f"{label} is {fmt(x[key])}, but this schedule has {fmt(have)}.")
    if x["slots"] is not None and len(sched) != x["slots"]:
        out.append(f"Non-conference slots is {x['slots']}, but this schedule has {len(sched)} games.")
    lo("min_home", n_home, "Min home games"); lo("min_away", n_away, "Min away games"); hi("max_away", n_away, "Max away trips")
    lo("min_top50", int((sched.pred_rank <= 50).sum()), "Min games vs predicted top 50")
    lo("min_top25", int((sched.pred_rank <= 25).sum()), "Min games vs predicted top 25")
    hi("max_top25", int((sched.pred_rank <= 25).sum()), "Max games vs predicted top 25")
    hi("max_200plus", int((sched.pred_rank >= 200).sum()), "Max games vs teams predicted 200+")
    if x["max_per_conf"] is not None:
        for conf, k in sched.conference.value_counts().items():
            if k > x["max_per_conf"]:
                out.append(f"Max games vs one conference is {x['max_per_conf']}, but this schedule has {k} vs the {conf}.")
    money = lambda v: f"${v:,.0f}"
    hi("max_budget", float(sched.trip_cost.sum()), "Travel budget", money)
    hi("max_flights", int(sched.fly.sum()), "Max flights")
    hi("max_miles", float(sched.trip_miles.sum()), "Max road miles", lambda v: f"{v:,.0f} mi")
    hi("max_hours", float(sched.trip_hours.sum()), "Max travel hours", lambda v: f"{v:,.1f} hrs")
    for g in sched.itertuples():
        if g.team_id in excluded:
            out.append(f"{nm(g.team_id)} is on the never-schedule list.")
    have = set(zip(sched.team_id, sched.location))
    for g in owed:
        if (g["team_id"], g["location"]) not in have:
            out.append(f"{nm(g['team_id'])} is owed as {'a home' if g['location'] == 'Home' else 'an away'} game.")
    on = set(sched.team_id)
    for g in locked:
        if g["location"] == "Either":
            if g["team_id"] not in on:
                out.append(f"{nm(g['team_id'])} is on your Schedule list but not on this schedule.")
        elif (g["team_id"], g["location"]) not in have and g not in owed:
            out.append(f"{nm(g['team_id'])} is locked as {'a home' if g['location'] == 'Home' else 'an away'} game.")
    return out


def set_travel_mode(sched: pd.DataFrame, modes: dict) -> pd.DataFrame:
    """Coach switched an away game between bus and fly: recompute its cost and hours with the same rates."""
    if not modes:
        return sched
    sched = sched.copy(); tr = travel_rates()
    for i, g in sched.iterrows():
        m = modes.get(g.team_id)
        if g.location == "Home" or m not in ("Bus", "Fly"):
            continue
        one_way = g.road_miles_round_trip / 2
        fly = m == "Fly"
        sched.at[i, "fly"] = int(fly)
        sched.at[i, "trip_cost"] = tr["party"] * tr["airfare"] if fly else tr["bus_fixed"] + g.road_miles_round_trip * tr["bus_per_mile"]
        sched.at[i, "trip_hours"] = 2 * (FLIGHT_FIXED_HOURS + one_way / FLIGHT_MPH) if fly else 2 * one_way / BUS_MPH
    return sched


def evaluate(raw_inputs: dict, games: list, results: dict | None = None, conf: list | None = None) -> dict:
    """A schedule the coach changed by hand (home/away or bus/fly switched, Big Ten games swapped) and/or results the
    coach entered: simulate it (reusing the simulation when only results changed), check it against the limits,
    and return the same shape as optimize()."""
    t0 = time.time()
    x = clean_inputs(raw_inputs)
    c = candidates(x).set_index(["team_id", "location"])
    keys = [(g["team_id"], g["location"]) for g in games if (g["team_id"], g["location"]) in c.index]
    if not keys:
        return {"ok": False, "error": "This schedule has no eligible non-conference games."}
    sched = set_travel_mode(c.loc[keys].reset_index(), {g["team_id"]: g.get("mode") for g in games if g.get("mode")})
    regular = conf_slate(conf)
    valid_keys = set(sched.team_id) | {t for t, _ in regular} | {"T:" + t for t, _ in conf_template()[1]}
    results = {k: v for k, v in (results or {}).items() if v in WP_OF and k in valid_keys}
    owed, _ = parse_owed(x["owed_text"])
    locked = [{"team_id": g["team_id"], "location": g["location"]} for g in x["locked"]]
    excluded = set(x["excluded"])
    ev = simulate(keys, x["scenario"], cache=True, conf=regular)
    delta = results_delta(sched, results, regular, x["scenario"])
    ev2 = with_results(ev, delta)
    lk_keys = {(g["team_id"], l) for g in locked + owed for l in (SITES if g["location"] == "Either" else (g["location"],))}
    ow_keys = {(g["team_id"], g["location"]) for g in owed}
    problems = check_limits(x, sched, locked, owed, excluded)
    n_reg = len(conf_template()[0])
    if len(regular) != n_reg:
        problems.append(f"The Big Ten schedule has {len(regular)} regular-season games, but it should have {n_reg}.")
    return {
        "ok": True, "inputs": x, "warnings": [], "violations": problems,
        "summary": summary(ev2, sched, x, results, regular, delta),
        "games": describe(sched, lk_keys, ow_keys, x["scenario"], results, delta, regular),
        "solver": {"engine": "your edits", "schedules_compared": 1, "total_seconds": round(time.time() - t0, 1)},
        "at_large_cutoff_rpi": AT_LARGE_CUTOFF_RPI,
    }


if __name__ == "__main__":
    r = optimize({})
    print(json.dumps({k: r[k] for k in ["ok", "warnings", "solver"]}, indent=1))
    print(json.dumps({k: v for k, v in r["summary"].items() if k != "rank_probs"}, indent=1))
    for g in r["games"]:
        print(g["name"], g["location"], g["pred_rank"], g["rpi_value"], g["travel_mode"], g["cost"])
