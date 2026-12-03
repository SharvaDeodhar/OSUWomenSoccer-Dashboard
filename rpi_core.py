"""Shared code for the OSU women's soccer schedule model.

Used by 01_prediction_model.ipynb, 02_optimizer.ipynb and, later, the Flask app.

Contents
- load_inputs():        read every tab the model needs from the workbook
- outcome_probs():      the win/tie/loss model (symmetric ordered logit)
- fit_outcome_model():  fit it by maximum likelihood
- League:               a whole Division I season (teams + games) as arrays
- simulate_league():    Monte Carlo of a season -> every team's WP, OWP, OOWP, RPI, rank
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import openpyxl
from scipy.optimize import minimize
from scipy.special import expit
from scipy import sparse

POWER = {"ACC", "Big 12", "Big Ten", "Pac-12", "SEC"}
OSU_ID = "D212"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def _label_values(ws, label_col=1, value_col=2, first=1, last=None):
    out = {}
    for r in range(first, (last or ws.max_row) + 1):
        lab = ws.cell(r, label_col).value
        if isinstance(lab, str) and lab.strip():
            out[lab.strip()] = ws.cell(r, value_col).value
    return out


def load_inputs(path: str) -> dict:
    """Read the model-ready workbook. Formula cells are read as their saved values."""
    wb = openpyxl.load_workbook(path, data_only=True)
    ms = _label_values(wb["Model Settings"], 1, 2, 4, 45)
    tv = wb["Travel"]
    travel_settings = {**_label_values(tv, 1, 2, 5, 14), **_label_values(tv, 8, 9, 5, 16)}
    read = lambda name, hdr: pd.read_excel(path, sheet_name=name, header=hdr - 1, keep_default_na=False, na_values=[""])
    d = {
        "settings": ms,
        "travel_settings": travel_settings,
        "teams": read("Teams", 4),
        "games": read("Games", 4),
        "ratings": read("Team Ratings", 4),
        "opp_proj": read("Opponent Projections", 4),
        "opp_odds": read("Opponent Odds", 4),
        "travel": read("Travel", 17),
        "commitments": read("Commitments", 4),
        "big_ten": read("Big Ten 2027", 4),
        "selection": read("Selection Odds", 5),
    }
    d["ratings"]["season"] = d["ratings"]["season"].astype(int)
    d["games"]["season"] = d["games"]["season"].astype(int)
    sel = d["selection"]
    sel = sel[pd.to_numeric(sel["rank_from"], errors="coerce").notna()].copy()
    sel[["rank_from", "rank_to"]] = sel[["rank_from", "rank_to"]].astype(int)
    d["selection_bands"] = sel[sel["band"] == "5 spot"][["rank_from", "rank_to", "p_at_large"]].reset_index(drop=True)
    xl = pd.ExcelFile(path)
    for key, sheet in [("player_seasons", "Player Seasons"), ("rosters", "Rosters")]:
        if sheet in xl.sheet_names:
            t = pd.read_excel(xl, sheet, header=3)
            t["season"] = t["season"].astype(int)
            t["player_key"] = t["player_name"].map(player_key)
            d[key] = t
    return d


def player_key(name) -> str:
    """Name used to match a player across seasons and sources (same rule as scrapers/integrate_external.py)."""
    import re, unicodedata
    s = " ".join(str(name).split())
    if "," in s and re.search(r"\d", s):
        s = s.rsplit(",", 1)[1].strip()
    elif "," in s:
        last, first = [x.strip() for x in s.split(",", 1)]
        s = f"{first} {last}"
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(jr|sr|ii|iii)\b\.?", "", s)
    return re.sub(r"[^a-z]", "", s)


# ---------------------------------------------------------------------------
# Win / tie / loss model
# ---------------------------------------------------------------------------
def outcome_probs(theta, gap, loc, power_diff):
    """theta = (b, h, c, k). gap = team RPI - opponent RPI (previous season).
    loc = +1 home, 0 neutral, -1 away. power_diff = team power flag - opponent power flag.
    Returns an (n, 3) array of P(win), P(tie), P(loss) for the team."""
    b, h, c, k = theta
    s = b * np.asarray(gap, float) + h * np.asarray(loc, float) + k * np.asarray(power_diff, float)
    pw, pl = expit(s - c), expit(-s - c)
    return np.stack([pw, 1.0 - pw - pl, pl], axis=-1)


_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(15)
_GH_W = _GH_W / _GH_W.sum()


def outcome_probs_marginal(theta, gap, loc, power_diff, drift_sd=0.0):
    """Win/tie/loss chances averaged over how much both teams may change from last season.
    Each team's strength moves by N(0, drift_sd), so the gap moves by N(0, drift_sd * sqrt(2)).
    With drift_sd = 0 this is outcome_probs."""
    if drift_sd <= 0:
        return outcome_probs(theta, gap, loc, power_diff)
    gap = np.asarray(gap, float)
    sd = drift_sd * np.sqrt(2)
    return sum(w * outcome_probs(theta, gap + sd * x, loc, power_diff) for x, w in zip(_GH_X, _GH_W))


def fit_outcome_model(gap, loc, power_diff, y, drift_sd=0.0):
    """y: 0 = win, 1 = tie, 2 = loss (team perspective). Returns theta and mean log loss.
    With drift_sd > 0 the fit accounts for teams changing between seasons, so that the season
    simulation (which draws that change) reproduces the observed game-level odds."""
    gap, loc, power_diff, y = map(np.asarray, (gap, loc, power_diff, y))

    def nll(theta):
        p = outcome_probs_marginal(theta, gap, loc, power_diff, drift_sd)
        return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).sum()

    r = minimize(nll, x0=[10, 0.3, 0.6, 0.5], method="Nelder-Mead",
                 options={"maxiter": 8000, "xatol": 1e-7, "fatol": 1e-7})
    return r.x, r.fun / len(y)


def game_frame(games: pd.DataFrame, ratings: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    """Rows = D-I games that count for RPI, with each team's RPI from `lag` seasons earlier,
    home-perspective result (0 home win, 1 tie, 2 away win), location and power flags."""
    rpi = ratings.set_index(["season", "team_id"])["rpi"]
    g = games[games["counts_for_rpi"] == "Yes"].copy()
    g["r_home"] = [rpi.get((s - lag, t), np.nan) for s, t in zip(g.season, g.home_id)]
    g["r_away"] = [rpi.get((s - lag, t), np.nan) for s, t in zip(g.season, g.away_id)]
    g = g.dropna(subset=["r_home", "r_away"]).copy()
    g["gap"] = g.r_home - g.r_away
    g["loc"] = np.where(g.neutral_site == "Yes", 0, 1)
    pw = g.home_conference.isin(POWER).astype(int) - g.away_conference.isin(POWER).astype(int)
    g["power_diff"] = np.where(g.conference_game == "Yes", 0, pw)
    g["y"] = np.select([g.result == "Home win", g.result == "Tie"], [0, 1], 2)
    return g


# ---------------------------------------------------------------------------
# League simulation
# ---------------------------------------------------------------------------
class League:
    """One season's teams and games as integer arrays, ready to simulate.

    teams: list of team_ids. strength: previous-season RPI per team. power: 0/1 per team.
    home, away: team index per game. loc: +1 for a home game, 0 for neutral."""

    def __init__(self, team_ids, strength, power, home, away, loc):
        self.team_ids = list(team_ids)
        self.idx = {t: i for i, t in enumerate(self.team_ids)}
        self.strength = np.asarray(strength, float)
        self.power = np.asarray(power, int)
        self.home = np.asarray(home, int)
        self.away = np.asarray(away, int)
        self.loc = np.asarray(loc, float)
        self._build()

    @classmethod
    def from_games(cls, games: pd.DataFrame, strength: dict, power: dict):
        g = games[games["counts_for_rpi"] == "Yes"]
        ids = sorted(set(g.home_id) | set(g.away_id))
        ok = [t for t in ids if t in strength]
        keep = set(ok)
        g = g[g.home_id.isin(keep) & g.away_id.isin(keep)]
        idx = {t: i for i, t in enumerate(ok)}
        loc = np.where(g.neutral_site == "Yes", 0, 1)
        return cls(ok, [strength[t] for t in ok], [power.get(t, 0) for t in ok],
                   [idx[t] for t in g.home_id], [idx[t] for t in g.away_id], loc)

    def with_team_schedule(self, team_id, games_list):
        """Return a copy where `team_id` plays these extra games: list of (opponent_id, loc_for_team),
        loc +1 home, 0 neutral, -1 away."""
        t = self.idx[team_id]
        home, away, loc = list(self.home), list(self.away), list(self.loc)
        for opp, l in games_list:
            o = self.idx[opp]
            if l >= 0:
                home.append(t); away.append(o); loc.append(1 if l > 0 else 0)
            else:
                home.append(o); away.append(t); loc.append(1)
        return League(self.team_ids, self.strength, self.power, home, away, loc)

    def without_team_games(self, team_id, keep_opponents=None):
        """Copy with all of `team_id`'s games removed, except those against `keep_opponents`."""
        t = self.idx[team_id]
        keep_o = {self.idx[o] for o in (keep_opponents or []) if o in self.idx}
        m = np.ones(len(self.home), bool)
        for g in range(len(self.home)):
            h, a = self.home[g], self.away[g]
            if h == t or a == t:
                other = a if h == t else h
                m[g] = other in keep_o
        return League(self.team_ids, self.strength, self.power, self.home[m], self.away[m], self.loc[m])

    def _build(self):
        G, T = len(self.home), len(self.team_ids)
        self.G, self.T = G, T
        # game sides: side 2g = home team's view, 2g+1 = away team's view
        self.side_team = np.empty(2 * G, int); self.side_opp = np.empty(2 * G, int)
        self.side_team[0::2], self.side_team[1::2] = self.home, self.away
        self.side_opp[0::2], self.side_opp[1::2] = self.away, self.home
        # pair id for every game (unordered pair of teams)
        a, b = np.minimum(self.home, self.away), np.maximum(self.home, self.away)
        pair_key = a.astype(np.int64) * T + b
        uniq, self.pair_of_game = np.unique(pair_key, return_inverse=True)
        self.P = len(uniq)
        self.pair_lo = (uniq // T).astype(int)
        self.n_pair = np.bincount(self.pair_of_game, minlength=self.P)
        self.n_games = np.bincount(self.side_team, minlength=T)
        # incidence: sides -> team (for per-team averages over its games)
        self.side_to_team = sparse.csr_matrix((np.ones(2 * G), (np.arange(2 * G), self.side_team)), shape=(2 * G, T))
        self.game_home_to_team = sparse.csr_matrix((np.ones(G), (np.arange(G), self.home)), shape=(G, T))
        self.game_away_to_team = sparse.csr_matrix((np.ones(G), (np.arange(G), self.away)), shape=(G, T))
        # pair points: which games belong to which pair, and whether the pair's "lo" team was home
        self.game_to_pair = sparse.csr_matrix((np.ones(G), (np.arange(G), self.pair_of_game)), shape=(G, self.P))
        self.home_is_lo = self.home == self.pair_lo[self.pair_of_game]

    def game_probs(self, theta, strength=None):
        s = self.strength if strength is None else strength
        if s.ndim == 1:
            gap = s[self.home] - s[self.away]
        else:  # (sims, T)
            gap = s[:, self.home] - s[:, self.away]
        pdiff = self.power[self.home] - self.power[self.away]
        return outcome_probs(theta, gap, self.loc, pdiff)  # (..., G, 3), home perspective


def rpi_from_results(lg: League, R: np.ndarray, tie_wp=1 / 3, tie_opp=0.5):
    """R: (sims, G) results, 0 home win, 1 tie, 2 away win. Returns dict of (sims, T) arrays."""
    hw, tie, aw = (R == 0).astype(float), (R == 1).astype(float), (R == 2).astype(float)
    # own WP (tie weight 1/3)
    wp_pts = (hw + tie_wp * tie) @ lg.game_home_to_team + (aw + tie_wp * tie) @ lg.game_away_to_team
    WP = wp_pts / lg.n_games
    # records used for opponents (ties 1/2)
    rec_h, rec_a = hw + tie_opp * tie, aw + tie_opp * tie
    rec_pts = rec_h @ lg.game_home_to_team + rec_a @ lg.game_away_to_team          # (S, T)
    lo_pts_game = np.where(lg.home_is_lo, rec_h, rec_a)                            # lo team's points per game
    lo_pts_pair = lo_pts_game @ lg.game_to_pair                                    # (S, P)
    hi_pts_pair = lg.n_pair - lo_pts_pair
    # for each side: opponent's record excluding games against this team
    pair_side = np.repeat(lg.pair_of_game, 2)
    opp = lg.side_opp
    opp_is_lo = opp == lg.pair_lo[pair_side]
    opp_pts_vs = np.where(opp_is_lo, lo_pts_pair[:, pair_side], hi_pts_pair[:, pair_side])
    denom = lg.n_games[opp] - lg.n_pair[pair_side]
    with np.errstate(invalid="ignore", divide="ignore"):
        opp_wpct = np.where(denom > 0, (rec_pts[:, opp] - opp_pts_vs) / denom, np.nan)
    valid = ~np.isnan(opp_wpct)
    OWP = (np.nan_to_num(opp_wpct) @ lg.side_to_team) / (valid.astype(float) @ lg.side_to_team)
    OOWP = (OWP[:, opp] @ lg.side_to_team) / lg.n_games
    RPI = 0.25 * WP + 0.5 * OWP + 0.25 * OOWP
    WPCT = rec_pts / lg.n_games
    return {"WP": WP, "OWP": OWP, "OOWP": OOWP, "RPI": RPI, "WPCT": WPCT}


def simulate_league(lg: League, theta, n_sims=2000, drift_sd=0.0, seed=0, strength_override=None, chunk=500, known=None):
    """Monte Carlo of a whole season. Each simulation:
    1. every team's strength = previous-season RPI + N(0, drift_sd) (how much teams change in a year),
    2. every game's result is drawn from the win/tie/loss model,
    3. WP, OWP, OOWP and RPI are computed for every team with NCAA rules.
    known: optional (G,) array of results already played (0 home win, 1 tie, 2 away win, -1 not yet played);
    played games keep their real result in every simulation.
    Returns dict of (n_sims, T) arrays plus 'rank' (1 = best)."""
    rng = np.random.default_rng(seed)
    base = lg.strength if strength_override is None else np.asarray(strength_override, float)
    outs = []
    for start in range(0, n_sims, chunk):
        S = min(chunk, n_sims - start)
        st = base[None, :] + rng.normal(0, drift_sd, size=(S, lg.T)) if drift_sd > 0 else np.repeat(base[None, :], S, 0)
        p = lg.game_probs(theta, st)                       # (S, G, 3)
        u = rng.random((S, lg.G))
        R = (u > p[..., 0]).astype(int) + (u > p[..., 0] + p[..., 1]).astype(int)
        if known is not None:
            R = np.where(np.asarray(known)[None, :] >= 0, np.asarray(known)[None, :], R)
        outs.append(rpi_from_results(lg, R))
    res = {k: np.vstack([o[k] for o in outs]) for k in outs[0]}
    order = np.argsort(-res["RPI"], axis=1)
    rank = np.empty_like(order)
    rows = np.arange(order.shape[0])[:, None]
    rank[rows, order] = np.arange(1, lg.T + 1)[None, :]
    res["rank"] = rank
    return res


def p_at_large(rank, bands: pd.DataFrame, rank_sd=0.0, rng=None):
    """Map ranks to at-large chance with the 5-spot bands; ranks past the table get 0.
    rank_sd adds noise for the gap between our rank and the official rank."""
    r = np.asarray(rank, float)
    if rank_sd > 0:
        rng = rng or np.random.default_rng(1)
        r = np.clip(np.rint(r + rng.normal(0, rank_sd, r.shape)), 1, None)
    out = np.zeros_like(r, dtype=float)
    for _, b in bands.iterrows():
        out[(r >= b.rank_from) & (r <= b.rank_to)] = b.p_at_large
    return out


# ---------------------------------------------------------------------------
# 2027 setup and schedule evaluation
# ---------------------------------------------------------------------------
def season_inputs(d: dict, template_season: int = 2026):
    """Strengths (template-season RPI), power flags and the template season's games."""
    r = d["ratings"][d["ratings"].season == template_season].set_index("team_id")
    conf = d["opp_proj"].set_index("team_id")["conference_2026"].to_dict()
    conf[OSU_ID] = "Big Ten"
    strength = r["rpi"].to_dict()
    power = {t: int(conf.get(t) in POWER) for t in strength}
    games = d["games"][d["games"].season == template_season]
    return strength, power, games


def build_2027_league(d: dict, osu_strength: float | None = None, template_season: int = 2026) -> League:
    """2027 stand-in season: every other team plays its 2026 schedule; OSU keeps only its
    Big Ten games (2026 slate, including the Big Ten tournament) until non-conference games are added.
    Team strength = 2026 RPI; OSU's can be overridden by the strength scenario."""
    strength, power, games = season_inputs(d, template_season)
    if osu_strength is not None:
        strength = {**strength, OSU_ID: osu_strength}
    lg = League.from_games(games, strength, power)
    big_ten = [t for t in lg.team_ids if power.get(t) and d["opp_proj"].set_index("team_id")["conference_2026"].get(t) == "Big Ten"]
    return lg.without_team_games(OSU_ID, keep_opponents=big_ten)


LOC_CODE = {"Home": 1, "Neutral": 0, "Away": -1}


def evaluate_schedule(base: League, schedule, theta, bands, n_sims=2000, drift_sd=0.06, rank_sd=6.0, seed=7):
    """schedule: list of (opponent_id, 'Home'|'Away'|'Neutral'). Simulates the whole season with
    OSU's non-conference games added and returns OSU's RPI, rank and at-large chance."""
    lg = base.with_team_schedule(OSU_ID, [(o, LOC_CODE[l]) for o, l in schedule])
    res = simulate_league(lg, theta, n_sims=n_sims, drift_sd=drift_sd, seed=seed)
    i = lg.idx[OSU_ID]
    rpi, rank = res["RPI"][:, i], res["rank"][:, i]
    mean_rpi = res["RPI"].mean(0)
    rank_point = int((mean_rpi > mean_rpi[i]).sum() + 1)   # rank of OSU's expected RPI among every team's expected RPI
    pal = p_at_large(rank, bands, rank_sd=rank_sd, rng=np.random.default_rng(seed + 1))
    return {
        "rpi_mean": float(rpi.mean()), "rpi_p10": float(np.percentile(rpi, 10)), "rpi_p90": float(np.percentile(rpi, 90)),
        "rank_point": rank_point, "rank_median": float(np.median(rank)), "rank_p10": float(np.percentile(rank, 10)), "rank_p90": float(np.percentile(rank, 90)),
        "p_at_large": float(pal.mean()),
        "p_rank_top25": float(np.mean(rank <= 25)), "p_rank_top50": float(np.mean(rank <= 50)),
        "n_games": int(lg.n_games[i]),
        "_rpi": rpi, "_rank": rank,
        "_league_rpi": res["RPI"], "_osu_index": i,     # every team's simulated RPI, for re-ranking OSU after fixed results
    }


def rank_distribution(rank_samples, coverage: float = 0.80) -> pd.DataFrame:
    """Probability of each final rank, from the simulated ranks of one team.
    Returns every rank inside the central `coverage` range (default 80%: 10th to 90th percentile) with
    P(exactly this rank), P(this rank or better) and P(this rank or worse)."""
    r = np.asarray(rank_samples).astype(int)
    lo, hi = np.percentile(r, [50 * (1 - coverage), 100 - 50 * (1 - coverage)])
    lo, hi = int(np.floor(lo)), int(np.ceil(hi))
    counts = np.bincount(r, minlength=hi + 2) / len(r)
    ranks = np.arange(lo, hi + 1)
    return pd.DataFrame({"rank": ranks, "probability": counts[ranks],
                         "p_this_or_better": np.cumsum(counts)[ranks],
                         "p_this_or_worse": 1 - np.cumsum(counts)[ranks] + counts[ranks]})


def rank_summary(rank_samples, point_rank: int) -> dict:
    """Headline numbers for one team: predicted rank, most likely rank and how sure each is."""
    r = np.asarray(rank_samples).astype(int)
    counts = np.bincount(r) / len(r)
    mode = int(counts.argmax())
    return {"predicted_rank": int(point_rank), "p_exactly_predicted": float(counts[point_rank]) if point_rank < len(counts) else 0.0,
            "most_likely_rank": mode, "p_most_likely": float(counts[mode]),
            "p_within_2": float(np.mean(np.abs(r - point_rank) <= 2)), "p_within_5": float(np.mean(np.abs(r - point_rank) <= 5)),
            "p_within_10": float(np.mean(np.abs(r - point_rank) <= 10))}


# ---------------------------------------------------------------------------
# Version 2: team strength from score-based ratings
# ---------------------------------------------------------------------------
def score_ratings(games: pd.DataFrame, season: int, lam: float = 0.25, cap: int = 5) -> pd.Series:
    """Goal-difference ratings for one season (ridge regression, a 'Massey' rating):
    home goals - away goals (capped at +/-cap) = rating_home - rating_away + home edge.
    A rating of +1 means about one goal better than an average Division I team on a neutral field."""
    g = games[(games.season == season) & (games.counts_for_rpi == "Yes")]
    ids = sorted(set(g.home_id) | set(g.away_id)); ix = {t: i for i, t in enumerate(ids)}
    n, T = len(g), len(ids)
    X = np.zeros((n, T + 1))
    X[np.arange(n), [ix[t] for t in g.home_id]] = 1
    X[np.arange(n), [ix[t] for t in g.away_id]] = -1
    X[:, T] = np.where(g.neutral_site == "Yes", 0, 1)
    y = (g.home_score - g.away_score).clip(-cap, cap).values.astype(float)
    P = np.eye(T + 1) * lam; P[T, T] = 0
    w = np.linalg.solve(X.T @ X + P, X.T @ y)
    return pd.Series(w[:T], index=ids)


def season_conferences(games: pd.DataFrame, season: int) -> pd.Series:
    g = games[games.season == season]
    return pd.concat([g[["home_id", "home_conference"]].set_axis(["t", "c"], axis=1),
                      g[["away_id", "away_conference"]].set_axis(["t", "c"], axis=1)]).dropna().drop_duplicates("t").set_index("t").c


BASE_FEATURES = ["rating_last", "rating_2_ago", "conf_rating_last"]
CONTINUITY_FEATURES = ["continuity_starts", "continuity_goals"]
FEATURES = BASE_FEATURES + CONTINUITY_FEATURES

# How roster continuity is measured (see notebook 11h):
#   "eligible": share of last season's starts / goals made by non-seniors (players who could come back).
#               Known as soon as a season ends, so it can be used when the next schedule is built.
#   "roster":   share of last season's starts / goals made by players on THIS season's roster.
#               More accurate, but only once rosters are posted (August).
CONTINUITY_MODE = "eligible"
MIN_CLASS_KNOWN = 0.8        # eligible mode: class year must be known for this share of a team's starts


def continuity_inputs(d: dict, season: int, mode: str | None = None) -> pd.DataFrame:
    """continuity_starts / continuity_goals for each team going into `season` (NaN where unknown)."""
    mode = mode or CONTINUITY_MODE
    ps = d.get("player_seasons")
    if ps is None:
        return pd.DataFrame(columns=CONTINUITY_FEATURES)
    last = ps[ps.season == season - 1]
    if mode == "eligible":
        keep = ~last.class_year.isin(["Sr", "Gr"])
        known = last.assign(k=last.class_year.notna() * last.games_started).groupby("team_id").k.sum() / \
            last.groupby("team_id").games_started.sum().clip(lower=1)
        ok = known[known >= MIN_CLASS_KNOWN].index
    elif mode == "roster":
        ros = d.get("rosters")
        ros = ros[ros.season == season] if ros is not None else pd.DataFrame(columns=["team_id", "player_key"])
        on_roster = set(zip(ros.team_id, ros.player_key))
        keep = pd.Series([(t, k) in on_roster for t, k in zip(last.team_id, last.player_key)], index=last.index)
        ok = ros.team_id.unique()
    else:
        raise ValueError(mode)
    tot = last.groupby("team_id")[["games_started", "goals"]].sum()
    part = last[keep].groupby("team_id")[["games_started", "goals"]].sum().reindex(tot.index).fillna(0)
    out = pd.DataFrame({"continuity_starts": part.games_started / tot.games_started.clip(lower=1),
                        "continuity_goals": part.goals / tot.goals.clip(lower=1)})
    out.loc[tot.goals == 0, "continuity_goals"] = np.nan
    return out[out.index.isin(ok)]


def team_features(games, season, conf_this_season: pd.Series, ratings_by_season: dict, fill_pct=20, continuity=None):
    """Features known before `season` starts, for every team in conf_this_season:
    last season's rating, the rating two seasons ago, and the average last-season rating of the
    team's conference this season. Teams without a rating (new to Division I) get a low value."""
    r1, r2 = ratings_by_season[season - 1], ratings_by_season[season - 2]
    ids = conf_this_season.index
    f = pd.DataFrame(index=ids)
    f["rating_last"] = r1.reindex(ids)
    f["rating_2_ago"] = r2.reindex(ids)
    f["rating_2_ago"] = f["rating_2_ago"].fillna(f["rating_last"])
    for c in ["rating_last", "rating_2_ago"]:
        f[c] = f[c].fillna(np.nanpercentile(r1.values, fill_pct))
    conf_mean = f.groupby(conf_this_season.reindex(ids).values)["rating_last"].transform("mean")
    f["conf_rating_last"] = conf_mean.fillna(f["rating_last"].mean())
    # roster continuity; teams without player data get the league average for that season
    c = continuity if continuity is not None else pd.DataFrame(columns=CONTINUITY_FEATURES)
    for col in CONTINUITY_FEATURES:
        v = c[col].reindex(ids).astype(float) if col in c else pd.Series(np.nan, index=ids)
        f[col + "_known"] = v.notna()
        f[col] = v.fillna(c[col].mean() if col in c and c[col].notna().any() else 0.6)
    f["conference"] = conf_this_season.reindex(ids)
    return f


def composite_probs(theta, xdiff, loc, drift_sd=0.0):
    """theta = (w_1..w_F, h, c). xdiff = (n, F) feature differences team - opponent."""
    F = np.asarray(xdiff).shape[1]
    w, h, c = np.asarray(theta[:F]), theta[F], theta[F + 1]
    gap = np.asarray(xdiff) @ w
    return outcome_probs_marginal((1.0, h, c, 0.0), gap, loc, np.zeros_like(gap), drift_sd)


def fit_composite(xdiff, loc, y, drift_sd=0.0):
    xdiff, loc, y = np.asarray(xdiff, float), np.asarray(loc, float), np.asarray(y)
    F = xdiff.shape[1]

    def nll(theta):
        p = composite_probs(theta, xdiff, loc, drift_sd)
        return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).sum()

    r = minimize(nll, np.r_[np.full(F, 0.3), 0.3, 0.6], method="L-BFGS-B")
    return r.x, r.fun / len(y)


def composite_strength(theta, feats: pd.DataFrame):
    F = len(FEATURES)
    return pd.Series(feats[FEATURES].values @ np.asarray(theta[:F]), index=feats.index)


SIM_THETA = lambda theta: (1.0, theta[len(FEATURES)], theta[len(FEATURES) + 1], 0.0)   # for League / simulate_league


def build_2027_league_v2(d, strength: pd.Series, template_season=2026):
    """Like build_2027_league, but team strength is the composite rating (power flags unused)."""
    games = d["games"][d["games"].season == template_season]
    lg = League.from_games(games, strength.to_dict(), {})
    conf = d["opp_proj"].set_index("team_id")["conference_2026"]
    big_ten = [t for t in lg.team_ids if conf.get(t) == "Big Ten"]
    return lg.without_team_games(OSU_ID, keep_opponents=big_ten)
