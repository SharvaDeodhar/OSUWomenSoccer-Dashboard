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
DEFAULTS = {
    "slots": 6,                    # non-conference games to schedule (locked and owed games count toward this)
    "min_home": 4,
    "min_away": 1,
    "max_away": 2,                 # away games = road trips (one trip per away game)
    "min_top50": 1,                # games vs teams predicted top 50 in 2027
    "min_top25": 0,                # games vs teams predicted top 25 in 2027 (at least)
    "max_top25": 2,                # games vs teams predicted top 25 in 2027
    "max_200plus": None,           # games vs teams predicted 200th or worse (not on the dashboard; still usable from code)
    "max_per_conf": 2,             # games vs any one conference
    "max_budget": None, "max_flights": 1, "max_miles": None, "max_hours": None,
    "locked": [],                  # [{"team_id": "D038", "location": "Away"}]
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
RULE_TOP50_NO_HOME = True          # teams ranked top 50 in 2026 play OSU away only (they don't come to Columbus)
RULE_LOW_HOME_ONLY = True          # teams ranked worse than 150 in 2026 play OSU at home only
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
    x = {**DEFAULTS, **{k: v for k, v in (raw or {}).items() if k in DEFAULTS}}
    for k in ["slots", "min_home", "min_away", "max_away", "min_top50", "min_top25", "max_top25", "max_200plus", "max_per_conf", "max_flights"]:
        x[k] = None if x[k] in (None, "") else int(float(x[k]))
    for k in ["max_budget", "max_miles", "max_hours"]:
        x[k] = None if x[k] in (None, "") else float(x[k])
    x["locked"] = [g for g in x["locked"] if g.get("location") in SITES]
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
        if k in key:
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
def simulate(schedule, scenario, n_sims=N_SIMS_FINAL, seed=21):
    D = data(); P = D["P"]
    ev = rc.evaluate_schedule(league(scenario), schedule, theta(), D["bands"], n_sims=n_sims,
                              drift_sd=P["drift_sd"], rank_sd=P["rank_sd"], seed=seed)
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
def describe(sched_df: pd.DataFrame, locked_keys: set, owed_keys: set, scenario: str = SCENARIO):
    """One row per game. rpi_if_win / _tie / _loss = OSU's expected season RPI if that game ends that way and every
    other game stays at its expected value: E[RPI] + 0.25 x (result WP - expected WP) / total games."""
    D = data(); rs = D["rank_sum"]; P = D["P"]["scenarios"][scenario]
    n_games = P["G_conf"] + len(sched_df)
    e_rpi = (P["conf_rpi_total"] + sched_df.rpi_value.sum()) / n_games
    rows = []
    for _, g in sched_df.sort_values("rpi_value", ascending=False).iterrows():
        k = (g.team_id, g.location)
        rows.append({
            "team_id": g.team_id, "name": g.team_name, "conference": g.conference, "location": g.location,
            "pred_rank": int(g.pred_rank), "rank_2026": None if pd.isna(g.rank_2026) else int(g.rank_2026),
            "opp_p_top25": float(rs.loc[g.team_id, "p_within_10"]) if False else None,
            "p_win": round(float(g.p_win), 3), "p_tie": round(float(g.p_tie), 3), "p_loss": round(float(g.p_loss), 3),
            "rpi_value": round(float(g.rpi_value), 4),
            **{f"rpi_if_{res}": round(float(e_rpi + 0.25 * (wp - g.exp_wp_points) / n_games), 4)
               for res, wp in (("win", 1.0), ("tie", 1 / 3), ("loss", 0.0))},
            "travel_mode": "Home" if g.location == "Home" else ("Fly" if g.fly else "Bus"),
            "miles": round(float(g.trip_miles)), "hours": round(float(g.trip_hours), 1), "cost": round(float(g.trip_cost)),
            "locked": k in locked_keys, "owed": k in owed_keys,
        })
    return rows


def summary(ev, sched_df, x):
    P = data()["P"]
    G = P["scenarios"][x["scenario"]]["G_conf"]
    lin = (P["scenarios"][x["scenario"]]["conf_rpi_total"] + sched_df.rpi_value.sum()) / (G + len(sched_df))
    s = ev["rank_summary"]
    return {
        "expected_rpi": round(float(lin), 4), "simulated_rpi": round(ev["rpi_mean"], 4),
        "rpi_range": [round(ev["rpi_p10"], 4), round(ev["rpi_p90"], 4)],
        "predicted_rank": int(ev["rank_point"]), "most_likely_rank": s["most_likely_rank"],
        "p_within_5": round(s["p_within_5"], 3), "p_top10": round(ev["p_top10"], 3), "p_top25": round(ev["p_rank_top25"], 3),
        "p_top50": round(ev["p_rank_top50"], 3), "p_at_large": round(ev["p_at_large"], 3), "p_top16_seed": round(ev["p_top16_seed"], 3),
        "rank_probs": ev["rank_probs"], "rank_buckets": ev["rank_buckets"], "rank_cumulative": ev["rank_cumulative"], "median_rank": int(np.median(ev["_rank"])),
        "exp_wins": round(float(sched_df.p_win.sum()), 2), "exp_ties": round(float(sched_df.p_tie.sum()), 2),
        "exp_losses": round(float(sched_df.p_loss.sum()), 2),
        "travel": {"cost": round(float(sched_df.trip_cost.sum())), "miles": round(float(sched_df.trip_miles.sum())),
                   "hours": round(float(sched_df.trip_hours.sum()), 1), "trips": int((sched_df.location != "Home").sum()),
                   "flights": int(sched_df.fly.sum())},
        "games_total": int(G + len(sched_df)), "big_ten_games": int(G),
        "rpi_hist": rpi_hist(ev["_rpi"]), "p_above_cutoff": round(float(np.mean(ev["_rpi"] >= AT_LARGE_CUTOFF_RPI)), 3),
        "big_ten": big_ten_block(), "travel_rates": travel_rates(),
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


@lru_cache(maxsize=1)
def big_ten_block():
    """The predetermined part of the season, from the workbook's Conference Block tab: every possible Big Ten
    opponent's win chance at home and away, the tournament game, and OSU's expected Big Ten record.
    Win chance is backed out of WP points (W + T/3) and loss chance: W = (3*WP - 1 + L) / 2."""
    cb = pd.read_excel(WB, sheet_name="Conference Block", header=3)
    teams = cb[cb.team_id.astype(str).str.match(r"^D\d+$")].copy()
    pw = lambda wp, l: float((3 * wp - 1 + l) / 2)
    opponents = [{"team_id": r.team_id, "name": BIG_TEN_SHORT.get(r.opponent, r.opponent),
                  "p_win_home": round(pw(r.wp_points_home, r.p_loss_home), 3),
                  "p_win_away": round(pw(r.wp_points_away, r.p_loss_away), 3)} for r in teams.itertuples()]
    tot = pd.read_excel(WB, sheet_name="Conference Block", header=None)
    lookup = {str(a).strip(): b for a, b in zip(tot[0], tot[1]) if isinstance(a, str)}
    G = int(lookup["Conference games (regular season + tournament)"])
    wp = float(lookup["Expected WP points (wins + tie weight × ties)"])
    L = float(lookup["Expected conference losses"])
    T = (G - L - wp) * 1.5
    W = wp - T / 3
    return {"games": G, "regular_season": G - 1, "tournament": 1, "exp_wins": round(W, 2), "exp_ties": round(T, 2),
            "exp_losses": round(L, 2), "opponents": opponents,
            "p_win_tournament": round(pw(teams.wp_points_neutral.mean(), teams.p_loss_neutral.mean()), 3),
            "schedule_released": False}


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
    for g in list(locked):
        if g["location"] not in SITES:
            warnings.append(f"{data()['names'].get(g['team_id'], g['team_id'])}: neutral-site games are off for now, so it was not locked. "
                            "Enter it as Home or Away.")
            locked.remove(g); continue
        if (g["team_id"], g["location"]) not in known:
            warnings.append(f"{data()['names'].get(g['team_id'], g['team_id'])} ({g['location']}) is not an eligible non-conference game "
                            "(Big Ten team, or not Division I), so it was not locked.")
            locked.remove(g)
    lk_keys = {(g["team_id"], g["location"]) for g in locked}
    ow_keys = {(g["team_id"], g["location"]) for g in owed}

    sols, infeasible, secs, use = solve(c, x, locked, excluded, POOL)
    if sols is None:
        return {"ok": False, "inputs": x, "warnings": warnings,
                "error": "No schedule meets all of these limits at once. These inputs conflict: " + "; ".join(infeasible) + ".",
                "conflicts": infeasible}

    screened = [simulate(list(zip(s.team_id, s.location)), x["scenario"], n_sims=N_SIMS_SCREEN, seed=100 + k)
                for k, s in enumerate(sols)] if len(sols) > 1 else []
    best = pick_best(screened)[0] if screened else 0
    sched = sols[best]
    ev = simulate(list(zip(sched.team_id, sched.location)), x["scenario"])
    reference = None
    if include_reference:
        ref_sum, ref_rows = _reference(x["scenario"])
        reference = {"label": "2026 non-conference slate", "summary": ref_sum, "games": ref_rows}
    return {
        "ok": True, "inputs": x, "warnings": warnings,
        "summary": summary(ev, sched, x), "games": describe(sched, lk_keys, ow_keys),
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


def evaluate(raw_inputs: dict, games: list) -> dict:
    """RPI what-if: simulate a schedule a coach builds by hand (no optimization)."""
    x = clean_inputs(raw_inputs)
    c = candidates(x).set_index(["team_id", "location"])
    keys = [(g["team_id"], g["location"]) for g in games if (g["team_id"], g["location"]) in c.index]
    if not keys:
        return {"ok": False, "error": "Add at least one eligible game."}
    sched = c.loc[keys].reset_index()
    ev = simulate(keys, x["scenario"])
    return {"ok": True, "summary": summary(ev, sched, {**x, "slots": len(keys)}), "games": describe(sched, set(), set())}


if __name__ == "__main__":
    r = optimize({})
    print(json.dumps({k: r[k] for k in ["ok", "warnings", "solver"]}, indent=1))
    print(json.dumps({k: v for k, v in r["summary"].items() if k != "rank_probs"}, indent=1))
    for g in r["games"]:
        print(g["name"], g["location"], g["pred_rank"], g["rpi_value"], g["travel_mode"], g["cost"])
