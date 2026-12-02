"""Who drives the rank miss? Per-team preseason predictions for 2025 and 2026 (model v3, trained on earlier
seasons only), joined to team traits, plus an 'oracle' run that knows every team's true end-of-season strength.
Used by notebook section 11i. Does not change the model."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
import rpi_core as rc

WB = "data/RPI_Model_Data_v2.xlsx"
LAM, CAP, DRIFT, N_SIMS, TOP_N = 0.1, 3, 0.75, 2000, 100
d = rc.load_inputs(WB); G = d["games"]
R = {s: rc.score_ratings(G, s, LAM, CAP) for s in range(2022, 2027)}
RPI = {s: d["ratings"][d["ratings"].season == s].set_index("team_id").rpi for s in range(2022, 2027)}
NAMES = d["teams"].set_index("team_id").team_name
POWER = {"ACC", "Big Ten", "Big 12", "SEC", "Big East"}


def frames():
    out = {}
    for s in [2024, 2025, 2026]:
        conf = rc.season_conferences(G, s)
        f = rc.team_features(G, s, conf, R, continuity=rc.continuity_inputs(d, s))
        g = G[(G.season == s) & (G.counts_for_rpi == "Yes")].copy()
        xd = f.reindex(g.home_id)[rc.FEATURES].values - f.reindex(g.away_id)[rc.FEATURES].values
        xd[(g.conference_game == "Yes").values, 2] = 0
        loc = np.where(g.neutral_site == "Yes", 0, 1)
        y = np.select([g.result == "Home win", g.result == "Tie"], [0, 1], 2)
        out[s] = dict(f=f, g=g, xd=xd, loc=loc, y=y, conf=conf)
    return out


FR = frames()


def stack(seasons):
    return (np.vstack([FR[s]["xd"] for s in seasons]), np.concatenate([FR[s]["loc"] for s in seasons]),
            np.concatenate([FR[s]["y"] for s in seasons]))


def simulate(yr, strength, theta_sim, drift):
    lg = rc.League.from_games(FR[yr]["g"], strength.to_dict(), {})
    sim = rc.simulate_league(lg, theta_sim, n_sims=N_SIMS, drift_sd=drift, seed=yr)
    return lg, sim


def oracle_theta(yr):
    """Fit h and c with each team's ACTUAL end-of-season rating as strength (in-sample: an upper bound)."""
    g = FR[yr]["g"]
    xd = (R[yr].reindex(g.home_id).fillna(R[yr].quantile(0.2)).values - R[yr].reindex(g.away_id).fillna(R[yr].quantile(0.2)).values)[:, None]
    th, _ = rc.fit_composite(xd, FR[yr]["loc"], FR[yr]["y"], drift_sd=0.0)
    return th


def coaching():
    try:
        cc = pd.read_excel(WB, "Coaching Changes", header=3)
        return set(zip(cc[cc.new_head_coach == "Yes"].season, cc[cc.new_head_coach == "Yes"].team_id))
    except ValueError:
        return set()


def team_table():
    new_coach = coaching(); rows = []
    for yr in [2025, 2026]:
        th, _ = rc.fit_composite(*stack([s for s in FR if s < yr]), drift_sd=DRIFT)
        st = rc.composite_strength(th, FR[yr]["f"])
        lg, sim = simulate(yr, st, rc.SIM_THETA(th), DRIFT)
        tho = oracle_theta(yr)
        so = R[yr].reindex(lg.team_ids).fillna(R[yr].quantile(0.2)) * tho[0]
        _, simo = simulate(yr, so, (1.0, tho[1], tho[2], 0.0), 0.0)
        ids = lg.team_ids
        act = RPI[yr].reindex(ids).values
        ract = pd.Series(act, index=ids).rank(ascending=False)
        prpi = pd.Series(sim["RPI"].mean(0), index=ids); prank = prpi.rank(ascending=False)
        orpi = pd.Series(simo["RPI"].mean(0), index=ids); orank = orpi.rank(ascending=False)
        prev = RPI[yr - 1].rank(ascending=False)
        srt = np.sort(act)
        f = FR[yr]["f"].reindex(ids)
        gp = pd.concat([FR[yr]["g"].home_id, FR[yr]["g"].away_id]).value_counts()
        for t in ids:
            a = RPI[yr].get(t)
            rows.append({
                "season": yr, "team_id": t, "team": NAMES.get(t, t), "conference": FR[yr]["conf"].get(t),
                "power_conf": FR[yr]["conf"].get(t) in POWER,
                "prev_rank": prev.get(t, np.nan), "pred_rank": prank[t], "actual_rank": ract[t],
                "miss": abs(prank[t] - ract[t]), "signed": prank[t] - ract[t],      # + = did better than predicted
                "oracle_rank": orank[t], "oracle_miss": abs(orank[t] - ract[t]),
                "rpi_miss": abs(prpi[t] - a), "oracle_rpi_miss": abs(orpi[t] - a),
                "pred_rpi": prpi[t], "actual_rpi": a,
                "teams_within_0.01_rpi": int(((srt > a - 0.01) & (srt < a + 0.01)).sum() - 1),
                "rating_last": R[yr - 1].get(t, np.nan), "rating_now": R[yr].get(t, np.nan),
                "strength_surprise": R[yr].get(t, np.nan) - R[yr - 1].get(t, np.nan),
                "continuity_starts": f.continuity_starts[t], "continuity_known": bool(f.continuity_starts_known[t]),
                "new_coach": (yr, t) in new_coach, "games": int(gp.get(t, 0)),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    T = team_table(); T.to_csv("outputs/eda_team_misses.csv", index=False)
    top = T[T.actual_rank <= TOP_N]
    pd.set_option("display.width", 250)
    print(top.groupby("season")[["miss", "oracle_miss"]].agg(["mean", "median"]).round(1))
