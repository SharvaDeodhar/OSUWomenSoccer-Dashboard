"""Feature test (step 1): does last season's RPI / rank, or roster continuity, improve the model?
Same protocol as the notebook: train on earlier seasons only, predict 2025 and 2026, judge on per-game
log loss and on end-of-season rank for teams that finished top 100. The production model is not changed.
"""
import sys, json, time
import numpy as np, pandas as pd
from sklearn.metrics import log_loss
sys.path.insert(0, ".")
import rpi_core as rc

WB = "data/RPI_Model_Data_v2.xlsx"
d = rc.load_inputs(WB); G = d["games"]
LAM, CAP, DRIFT, TOP_N, BUFFER, N_SIMS = 0.1, 3, 0.7, 100, 175, 2000
R = {s: rc.score_ratings(G, s, LAM, CAP) for s in range(2022, 2027)}
RPI = {s: d["ratings"][d["ratings"].season == s].set_index("team_id").rpi for s in range(2022, 2027)}
TC = pd.read_excel(WB, "Team Continuity", header=3)
TC["net_transfer_starts"] = TC.transfer_in_starts_last_season - TC.transfer_out_starts_last_season

# --- Preseason (leak-free) continuity: who is on THIS season's roster, against LAST season's stats.
#     Rosters are published before the season; nothing from this season's games is used.
sys.path.insert(0, "scrapers")
from integrate_external import name_key
PS = pd.read_excel(WB, "Player Seasons", header=3); PS["k"] = PS.player_name.map(name_key)
RO = pd.read_excel(WB, "Rosters", header=3); RO["k"] = RO.player_name.map(name_key)


def preseason_continuity(s):
    last, ros = PS[PS.season == s - 1], RO[RO.season == s]
    if ros.empty:
        return pd.DataFrame()
    cnt = last.k.value_counts(); uniq_last = last[last.k.map(cnt) == 1].set_index("k")
    rows = []
    for tid, r in ros.groupby("team_id"):
        p = last[last.team_id == tid]
        if p.empty:
            continue
        back = p.k.isin(r.k)
        gone_sr = ~back & p.class_year.isin(["Sr", "Gr"])
        newcomers = r[~r.k.isin(p.k) & r.k.isin(uniq_last.index)]
        t_in = uniq_last.loc[newcomers.k]
        t_in = t_in[t_in.team_id != tid]
        rows.append({"team_id": tid, "pre_returning_starts_share": p.games_started[back].sum() / max(p.games_started.sum(), 1),
                     "pre_starts_lost_to_seniors_share": p.games_started[gone_sr].sum() / max(p.games_started.sum(), 1),
                     "pre_transfer_in_starts": t_in.games_started.sum()})
    out = pd.DataFrame(rows).set_index("team_id")
    # starts that left for another team's roster
    others = ros[["k", "team_id"]].rename(columns={"team_id": "new_team"})
    moved = last[last.k.map(cnt) == 1].merge(others, on="k")
    moved = moved[moved.team_id != moved.new_team]
    out["pre_transfer_out_starts"] = moved.groupby("team_id").games_started.sum().reindex(out.index).fillna(0)
    out["pre_net_transfer_starts"] = (out.pre_transfer_in_starts - out.pre_transfer_out_starts) / 20
    return out


PRE = {s: preseason_continuity(s) for s in [2024, 2025, 2026]}


def eligible_starts(s):
    """Known at scheduling time (right after season s-1): share of last season's starts made by players
    who were not seniors / grad students, i.e. who could come back. No roster for season s needed."""
    last = PS[PS.season == s - 1]
    tot = last.groupby("team_id").games_started.sum()
    non_sr = last[~last.class_year.isin(["Sr", "Gr"])].groupby("team_id").games_started.sum()
    known = last.groupby("team_id").class_year.apply(lambda x: x.notna().mean())
    out = (non_sr.reindex(tot.index).fillna(0) / tot.clip(lower=1)).rename("eligible_starts_share")
    return out[known >= 0.8]


ELIG = {s: eligible_starts(s) for s in [2024, 2025, 2026, 2027]}


def features(s):
    conf = rc.season_conferences(G, s)
    f = rc.team_features(G, s, conf, R)
    ids = f.index
    rp = RPI[s - 1]
    f["rpi_last"] = rp.reindex(ids).fillna(rp.quantile(0.2))
    rank = rp.rank(ascending=False)
    f["log_rank_last"] = -np.log(rank.reindex(ids).fillna(rank.max()))       # higher = better
    c = TC[TC.season == s].set_index("team_id").reindex(ids)
    for col in ["returning_starts_share", "starts_lost_to_seniors_share", "net_transfer_starts"]:
        f[col] = c[col].astype(float)
        f[col + "_known"] = f[col].notna()
        f[col] = f[col].fillna(TC[TC.season == s][col].mean())
    f["net_transfer_starts"] = f.net_transfer_starts / 20                     # ~ one season of a starter = 1.0
    pc = PRE[s].reindex(ids)
    for col in ["pre_returning_starts_share", "pre_starts_lost_to_seniors_share", "pre_net_transfer_starts"]:
        f[col + "_known"] = pc[col].notna() if col in pc else False
        f[col] = (pc[col] if col in pc else np.nan)
        f[col] = f[col].astype(float).fillna(PRE[s][col].mean())
    ce = rc.continuity_inputs(d, s, "eligible").reindex(ids)
    for col in ["continuity_starts", "continuity_goals"]:
        f["elig_" + col] = ce[col].astype(float).fillna(ce[col].mean())
    e = ELIG[s].reindex(ids)
    f["eligible_starts_share"] = e.fillna(ELIG[s].mean())
    ret_c = f.returning_starts_share - TC[TC.season == s].returning_starts_share.mean()
    f["rating_x_returning"] = f.rating_last * ret_c
    return f


def frames(cols):
    out = {}
    for s in [2024, 2025, 2026]:
        f = features(s)
        g = G[(G.season == s) & (G.counts_for_rpi == "Yes")].copy()
        xd = f.reindex(g.home_id)[cols].values - f.reindex(g.away_id)[cols].values
        if "conf_rating_last" in cols:
            xd[(g.conference_game == "Yes").values, cols.index("conf_rating_last")] = 0
        loc = np.where(g.neutral_site == "Yes", 0, 1)
        y = np.select([g.result == "Home win", g.result == "Tie"], [0, 1], 2)
        out[s] = dict(f=f, g=g, xd=xd, loc=loc, y=y)
    return out


def stack(fr, seasons):
    return (np.vstack([fr[s]["xd"] for s in seasons]), np.concatenate([fr[s]["loc"] for s in seasons]),
            np.concatenate([fr[s]["y"] for s in seasons]))


def evaluate(name, cols, drift=DRIFT):
    fr = frames(cols); rows = []
    for yr in [2025, 2026]:
        th, _ = rc.fit_composite(*stack(fr, [s for s in fr if s < yr]), drift_sd=drift)
        p = rc.composite_probs(th, fr[yr]["xd"], fr[yr]["loc"], drift)
        st = pd.Series(fr[yr]["f"][cols].values @ th[:len(cols)], index=fr[yr]["f"].index)
        lg = rc.League.from_games(fr[yr]["g"], st.to_dict(), {})
        sim = rc.simulate_league(lg, (1.0, th[len(cols)], th[len(cols) + 1], 0.0), n_sims=N_SIMS, drift_sd=drift, seed=yr)
        act = RPI[yr].reindex(lg.team_ids).values
        ract = pd.Series(act).rank(ascending=False).values
        prank = pd.Series(sim["RPI"].mean(0)).rank(ascending=False).values
        lo, hi = np.percentile(sim["RPI"], [10, 90], axis=0); top = ract <= TOP_N
        rows.append({"model": name, "season": yr,
                     "log loss": log_loss(fr[yr]["y"], p, labels=[0, 1, 2]),
                     "rank miss, top 100": np.mean(np.abs(prank - ract)[top]),
                     "median miss, top 100": np.median(np.abs(prank - ract)[top]),
                     "rank miss, all": np.mean(np.abs(prank - ract)),
                     "inside 80%, top 100": np.mean(((act >= lo) & (act <= hi))[top]),
                     "buffer catch": np.mean((prank <= BUFFER)[top]),
                     "weights": dict(zip(cols, np.round(th[:len(cols)], 3)))})
    return rows


BASE = ["rating_last", "rating_2_ago", "conf_rating_last"]
CANDIDATES_ALL = {
    "Current model": BASE,
    "+ last season's RPI": BASE + ["rpi_last"],
    "+ last season's rank (log)": BASE + ["log_rank_last"],
    "+ returning starts": BASE + ["returning_starts_share"],
    "+ rating × returning starts": BASE + ["rating_x_returning"],
    "+ net transfer starts": BASE + ["net_transfer_starts"],
    "+ returning starts + transfers + seniors lost": BASE + ["returning_starts_share", "net_transfer_starts", "starts_lost_to_seniors_share"],
    "+ rating × returning + transfers": BASE + ["rating_x_returning", "net_transfer_starts"],
    "+ RPI + rating × returning + transfers": BASE + ["rpi_last", "rating_x_returning", "net_transfer_starts"],
}

CANDIDATES = {
    "Before: 3 inputs": BASE,
    "+ last season's RPI": BASE + ["rpi_last"],
    "+ last season's rank (log)": BASE + ["log_rank_last"],
    "+ eligible starts share (known at scheduling time)": BASE + ["eligible_starts_share"],
    "+ eligible starts + goals share (MODEL NOW)": BASE + ["elig_continuity_starts", "elig_continuity_goals"],
    "+ returning starts (preseason roster)": BASE + ["pre_returning_starts_share"],
    "+ returning + transfers + seniors (preseason roster)": BASE + ["pre_returning_starts_share", "pre_net_transfer_starts", "pre_starts_lost_to_seniors_share"],
    "+ returning starts (in-season stats, leaks)": BASE + ["returning_starts_share"],
}

if __name__ == "__main__":
    for s_ in PRE:
        print(s_, "teams with preseason roster continuity:", len(PRE[s_]), PRE[s_].mean().round(3).to_dict())
    t0 = time.time(); rows = []
    for name, cols in CANDIDATES.items():
        rows += evaluate(name, cols)
        print(f"{name}  ({time.time()-t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv("outputs/feature_test.csv", index=False)
    pd.set_option("display.width", 250)
    avg = res.groupby("model", sort=False)[["log loss", "rank miss, top 100", "median miss, top 100", "rank miss, all", "inside 80%, top 100", "buffer catch"]].mean()
    print(avg.round(4).to_string())
    print(res[["model", "season", "log loss", "rank miss, top 100"]].round(4).to_string())
    for s_ in ELIG: print(s_, "teams with eligible-starts share:", len(ELIG[s_]), round(ELIG[s_].mean(), 3))
    for name in ["+ eligible starts share (known at scheduling time)", "+ returning starts (preseason roster)"]:
        print(name, res[res.model == name].weights.tolist())
