"""Writes 01_prediction_model.ipynb (version 3: score-based team ratings + roster continuity)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# 1. Prediction model: OSU's 2027 RPI and rank

**What this notebook does**
1. Rates every Division I team from its game scores (goal difference, adjusted for opponents and home field).
2. Builds a win / tie / loss model from those ratings and tests it on games it has not seen, against the earlier RPI-based model and XGBoost.
3. Simulates whole Division I seasons with NCAA RPI rules and backtests the predicted RPI and rank of every team.
4. **Predicts OSU's 2027 RPI, rank and at-large chance** under three strength scenarios.
5. Predicts every possible 2027 non-conference game (each opponent at home, away and neutral) and saves the results to `outputs/` for the optimizer notebook.

**Inputs:** `data/RPI_Model_Data_v2.xlsx`. Shared code: `rpi_core.py` (used by the optimizer notebook and the dashboard too).

**Why version 2:** RPI mostly measures *who you played*, not *how good you are*. Ratings built from scores measure strength directly, and they predict next season's games and RPI better (section 3).

**Version 3 (Nov 30):** adds roster continuity (how much of last season's starts and goals could come back), built from the new player data, and chooses drift on top-100 teams. Top-100 rank miss 39.4 → 37.2 spots (sections 10 and 11h).""")

code("""import sys, json, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import log_loss
sys.path.insert(0, ".")
import rpi_core as rc

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
WB, OUT = "data/RPI_Model_Data_v2.xlsx", "outputs"
d = rc.load_inputs(WB)
S, G = d["settings"], d["games"]
RANK_SD = float(S["Rank noise, standard deviation in spots"])
N_SLOTS = int(S["Open non-conference slots (default)"])
BANDS = d["selection_bands"]
print(f"Games: {len(G):,} (2022–2026)   Team-seasons: {len(d['ratings']):,}   Possible opponents: {len(d['opp_odds'])}")""")

md("""## 1. Team ratings from scores
For each season, every team gets a rating from a regression on game scores:

$\\text{home goals} - \\text{away goals} = \\text{rating}_{home} - \\text{rating}_{away} + \\text{home edge}$

Goal differences are capped (so a 9–0 rout counts like a 5–0 win) and ratings are pulled slightly toward zero (ridge penalty) so teams with few games are not over-rated. A rating of +1.0 means about one goal better per game than an average Division I team on a neutral field.

The cap and penalty are chosen on **2025 only** (model trained on 2024), so the 2026 test in section 3 stays clean.""")
code("""def build_frames(R):
    frames = {}
    for s in [2024, 2025, 2026]:
        conf = rc.season_conferences(G, s)
        f = rc.team_features(G, s, conf, R, continuity=rc.continuity_inputs(d, s))
        g = G[(G.season == s) & (G.counts_for_rpi == "Yes")].copy()
        xd = f.reindex(g.home_id)[rc.FEATURES].values - f.reindex(g.away_id)[rc.FEATURES].values
        xd[(g.conference_game == "Yes").values, 2] = 0          # same conference: no conference-strength gap
        loc = np.where(g.neutral_site == "Yes", 0, 1)
        y = np.select([g.result == "Home win", g.result == "Tie"], [0, 1], 2)
        frames[s] = dict(f=f, g=g, xd=xd, loc=loc, y=y)
    return frames

def stack(frames, seasons, cols=slice(None)):
    return (np.vstack([frames[s]["xd"][:, cols] for s in seasons]), np.concatenate([frames[s]["loc"] for s in seasons]),
            np.concatenate([frames[s]["y"] for s in seasons]))

rows = []
for lam in [0.1, 0.25, 0.5, 1.0, 2.0]:
    for cap in [3, 5, 8]:
        R = {s: rc.score_ratings(G, s, lam, cap) for s in range(2022, 2027)}
        fr = build_frames(R)
        th, _ = rc.fit_composite(*stack(fr, [2024]))
        p = rc.composite_probs(th, fr[2025]["xd"], fr[2025]["loc"])
        rows.append({"ridge penalty": lam, "goal cap": cap, "2025 log loss": log_loss(fr[2025]["y"], p, labels=[0, 1, 2])})
tune = pd.DataFrame(rows).sort_values("2025 log loss")
LAM, CAP = float(tune.iloc[0]["ridge penalty"]), int(tune.iloc[0]["goal cap"])
R = {s: rc.score_ratings(G, s, LAM, CAP) for s in range(2022, 2027)}
FR = build_frames(R)
print(f"Chosen on 2025: ridge penalty {LAM}, goal cap {CAP}")
display(tune.head(6).round(4))
names = d["teams"].set_index("team_id").team_name
top = R[2026].sort_values(ascending=False).head(10).rename("2026 rating").to_frame()
top.insert(0, "team", names.reindex(top.index).values)
print(f"OSU 2026 rating: {R[2026]['D212']:+.2f} (rank {int((R[2026] > R[2026]['D212']).sum() + 1)} of {len(R[2026])})")
top.round(2)""")

md("""## 2. The win / tie / loss model
Each team's strength going into a season is a weighted sum of five things known before the season starts:
- **last season's rating**,
- **the rating two seasons ago** (teams regress, so older form still tells us something),
- **the average rating of its conference last season** (a team in a strong conference tends to be stronger than its own record shows),
- **roster continuity, starts:** the share of last season's games started by players who could come back (non-seniors),
- **roster continuity, goals:** the share of last season's goals scored by players who could come back.

The continuity inputs come from the player data in the workbook (Player Seasons tab); section 11h shows how they were chosen. Both are known as soon as a season ends, so they can be used when the next schedule is built. In August, once rosters are posted, `rc.CONTINUITY_MODE = "roster"` switches them to "share made by players on this season's roster", which is more accurate. Teams without player data get the league average.

Then for a game: $s = \\text{strength}_{team} - \\text{strength}_{opp} + h \\times \\text{location}$, with
$P(\\text{win}) = \\frac{1}{1+e^{-(s-c)}}$, $P(\\text{loss}) = \\frac{1}{1+e^{-(-s-c)}}$, $P(\\text{tie}) = 1 - P(\\text{win}) - P(\\text{loss})$. Location is +1 home, 0 neutral, −1 away. The weights, $h$ and $c$ are fit by maximum likelihood.""")

md("""## 3. Test on 2026 games no model has seen
All models below are trained on 2024–2025 games and scored on the 3,196 games of 2026. Lower log loss is better.""")
code("""import xgboost as xgb
X_tr, L_tr, Y_tr = stack(FR, [2024, 2025]); X_te, L_te, Y_te = stack(FR, [2026])
res = {}
res["Base rates"] = np.tile(np.bincount(Y_tr, minlength=3) / len(Y_tr), (len(Y_te), 1))
# earlier model: last season's RPI + power-conference flag
gf = rc.game_frame(G, d["ratings"], lag=1)
tr_old, te_old = gf[gf.season.isin([2024, 2025])], gf[gf.season == 2026]
th_old, _ = rc.fit_outcome_model(tr_old.gap, tr_old["loc"], tr_old.power_diff, tr_old.y)
res["Earlier model: last season's RPI"] = rc.outcome_probs(th_old, te_old.gap, te_old["loc"], te_old.power_diff)
for label, cols in [("New: last season's rating", [0]), ("New: + rating two seasons ago", [0, 1]), ("New: + conference strength", [0, 1, 2]),
                    ("New: + roster continuity (final)", [0, 1, 2, 3, 4])]:
    th, _ = rc.fit_composite(X_tr[:, cols], L_tr, Y_tr)
    res[label] = rc.composite_probs(th, X_te[:, cols], L_te)
def raw(frames, seasons):
    out = []
    for s in seasons:
        f, g = frames[s]["f"], frames[s]["g"]
        X = pd.concat([f.reindex(g.home_id)[rc.FEATURES].reset_index(drop=True).add_prefix("home_"),
                       f.reindex(g.away_id)[rc.FEATURES].reset_index(drop=True).add_prefix("away_")], axis=1)
        X["loc"] = frames[s]["loc"]; X["conf_game"] = (g.conference_game == "Yes").values.astype(int); out.append(X)
    return pd.concat(out, ignore_index=True)
xg = xgb.XGBClassifier(objective="multi:softprob", num_class=3, n_estimators=500, max_depth=2, learning_rate=0.03, subsample=0.8,
                       colsample_bytree=0.8, min_child_weight=20, random_state=0)
xg.fit(raw(FR, [2024, 2025]), Y_tr)
res["XGBoost (same inputs, both teams)"] = xg.predict_proba(raw(FR, [2026]))
y_old = te_old.y.values
score = pd.DataFrame({name: {"log loss": log_loss(y_old if "Earlier" in name else Y_te, p, labels=[0, 1, 2]),
                             "most likely outcome happened": np.mean(p.argmax(1) == (y_old if "Earlier" in name else Y_te)),
                             "predicted tie share": p[:, 1].mean()} for name, p in res.items()}).T
print(f"Actual 2026 tie share: {np.mean(Y_te == 1):.3f}")
score.round(4)""")

md("""**Reading this:** score-based ratings beat last season's RPI, each added input helps, and the simple model beats XGBoost given the same information. The final model uses all five inputs. The calibration check asks whether a predicted 60% really happens about 60% of the time.""")
code("""def calib(p, y, k, bins=np.linspace(0, 1, 11)):
    b = np.clip(np.digitize(p[:, k], bins) - 1, 0, len(bins) - 2)
    t = pd.DataFrame({"pred": p[:, k], "hit": (y == k).astype(float), "bin": b}).groupby("bin").agg(predicted=("pred", "mean"), actual=("hit", "mean"), games=("hit", "size"))
    return t[t.games >= 25]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (k, lab) in zip(axes, [(0, "Home win"), (1, "Tie"), (2, "Away win")]):
    for name, mk, y in [("New: + roster continuity (final)", "o", Y_te), ("Earlier model: last season's RPI", "s", y_old)]:
        c = calib(res[name], y, k); ax.plot(c.predicted, c.actual, marker=mk, label=name.split(":")[0] + (" (scores)" if "New" in name else " (RPI)"))
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--"); ax.set_title(f"{lab}: predicted vs. actual, 2026")
    ax.set_xlabel("predicted chance"); ax.set_ylabel("actual share"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
axes[0].legend(); plt.tight_layout(); plt.savefig(f"{OUT}/calibration_2026.png", dpi=130); plt.show()""")

md("""## 4. Season simulator
`rpi_core.simulate_league` simulates **every Division I game** of a season. Each run moves every team's strength by a random amount (teams change during a season and between seasons), draws every result, then computes every team's WP, OWP, OOWP and RPI with NCAA rules (ties 1/3 in WP and 1/2 in opponents' records; opponents' games against the team left out of OWP) and ranks all teams. OSU's RPI and rank therefore come from the same simulated season as everyone else's.

**Check: fed the real results, does it reproduce the real RPI?**""")
code("""for yr in [2025, 2026]:
    g = G[G.season == yr]; r = d["ratings"][d["ratings"].season == yr].set_index("team_id")
    lg = rc.League.from_games(g, r.rpi.to_dict(), {})
    gg = g[(g.counts_for_rpi == "Yes") & g.home_id.isin(lg.idx) & g.away_id.isin(lg.idx)]
    Rr = np.select([gg.result == "Home win", gg.result == "Tie"], [0, 1], 2)[None, :]
    mine = pd.Series(rc.rpi_from_results(lg, Rr)["RPI"][0], index=lg.team_ids)
    print(f"{yr}: {lg.T} teams, {lg.G:,} games. Largest difference from the workbook RPI: {(mine - r.rpi.reindex(lg.team_ids)).abs().max():.7f}")""")

md("""## 5. Backtest: predicted RPI and rank vs. what happened
For 2025 and 2026, each model is trained only on earlier seasons, the real schedule is simulated 1,000 times, and every team's predicted RPI and rank are compared with the real ones.
- **RPI error / rank error:** average miss across all ~350 teams (lower is better).
- **Rank error, top 100:** average rank miss for teams that finished in the top 100, the main yardstick (rank = where the team's expected RPI ranks).
- **Inside 80% range:** how often the real RPI landed inside the predicted 10th–90th percentile range. It should be about 80%; this sets how much teams are allowed to change (`drift`). Drift is chosen so that **teams that finished top 100** land inside their range about 80% of the time, since that is the yardstick.""")
code("""def backtest_new(yr, drift, n=1000):
    th, _ = rc.fit_composite(*stack(FR, [s for s in FR if s < yr]), drift_sd=drift)
    st = rc.composite_strength(th, FR[yr]["f"])
    lg = rc.League.from_games(FR[yr]["g"], st.to_dict(), {})
    return lg, rc.simulate_league(lg, rc.SIM_THETA(th), n_sims=n, drift_sd=drift, seed=yr)

def backtest_old(yr, drift=0.05, n=1000):
    tr = gf[gf.season < yr]; th, _ = rc.fit_outcome_model(tr.gap, tr["loc"], tr.power_diff, tr.y, drift_sd=drift)
    g = G[G.season == yr]; prev = d["ratings"][d["ratings"].season == yr - 1].set_index("team_id").rpi
    conf = rc.season_conferences(G, yr); ids = sorted(set(g.home_id) | set(g.away_id)); fill = prev.quantile(0.2)
    lg = rc.League.from_games(g, {t: prev.get(t, fill) for t in ids}, {t: int(conf.get(t) in rc.POWER) for t in ids})
    return lg, rc.simulate_league(lg, th, n_sims=n, drift_sd=drift, seed=yr)

def summarize(model, drift, yr, lg, res):
    act = d["ratings"][d["ratings"].season == yr].set_index("team_id").rpi.reindex(lg.team_ids).values
    ract = pd.Series(act).rank(ascending=False).values
    lo, hi = np.percentile(res["RPI"], [10, 90], axis=0); o = lg.idx[rc.OSU_ID]; rk = res["rank"][:, o]
    prank = pd.Series(res["RPI"].mean(0)).rank(ascending=False).values; top = ract <= TOP_N
    return {"model": model, "drift": drift, "season": yr, "RPI error": np.mean(np.abs(res["RPI"].mean(0) - act)),
            "rank error": np.mean(np.abs(np.median(res["rank"], 0) - ract)), "rank error, top 100": np.mean(np.abs(prank - ract)[top]),
            "inside 80% range": np.mean((act >= lo) & (act <= hi)), "inside 80% range, top 100": np.mean(((act >= lo) & (act <= hi))[top]),
            "OSU predicted rank (10th / median / 90th)": f"{np.percentile(rk,10):.0f} / {np.median(rk):.0f} / {np.percentile(rk,90):.0f}",
            "OSU actual rank": int(ract[o])}

TOP_N, BUFFER = 100, 175      # judge on teams that finish top 100; track everyone predicted inside the top 175
t0, rows = time.time(), []
for yr in [2025, 2026]:
    rows.append(summarize("Earlier (RPI)", 0.05, yr, *backtest_old(yr)))
    for drift in [0.55, 0.65, 0.7, 0.75, 0.85, 0.95, 1.05]:
        rows.append(summarize("New (scores)", drift, yr, *backtest_new(yr, drift)))
bt = pd.DataFrame(rows)
cov = bt[bt.model == "New (scores)"].groupby("drift")["inside 80% range, top 100"].mean()     # judged on the top 100
DRIFT = float((cov - 0.80).abs().idxmin())
print(f"({time.time()-t0:.0f}s)  Chosen drift for the new model: {DRIFT}")
show = bt[(bt.model == "Earlier (RPI)") | (bt.drift == DRIFT)]
display(show.groupby("model")[["RPI error", "rank error", "rank error, top 100", "inside 80% range", "inside 80% range, top 100"]].mean().round(4))
show.round(4)""")

md("""**Reading this:** the new model misses each team's final RPI and rank by less than the earlier one, and its 80% ranges hold about 80% of real outcomes. Even so, a preseason rank range is wide (tens of spots): a lot happens in a season. The dashboard should show OSU's rank as a range plus an at-large chance, not a single number.""")

md("""## 6. Final model for 2027
Refit on all of 2024–2026 with the chosen drift.""")
code("""theta, ll = rc.fit_composite(*stack(FR, [2024, 2025, 2026]), drift_sd=DRIFT)
W = dict(zip(rc.FEATURES + ["home_edge_h", "tie_band_c"], map(float, theta)))
print("Weights:", {k: round(v, 3) for k, v in W.items()}, f" drift={DRIFT}  games={sum(len(FR[s]['y']) for s in FR):,}")

# features going into 2027: ratings from 2026 and 2025; conference = 2026 conference
conf27 = d["opp_proj"].set_index("team_id")["conference_2026"].copy(); conf27[rc.OSU_ID] = "Big Ten"
R[2027] = None
F27 = rc.team_features(G, 2027, conf27, R, continuity=rc.continuity_inputs(d, 2027))
print(f"Continuity mode: {rc.CONTINUITY_MODE}; teams with 2027 continuity data: {int(F27.continuity_starts_known.sum())} of {len(F27)}"
      f" (OSU: starts {F27.loc[rc.OSU_ID, 'continuity_starts']:.2f}, goals {F27.loc[rc.OSU_ID, 'continuity_goals']:.2f})")
STR27 = rc.composite_strength(theta, F27)

# OSU strength scenarios: Base = going into 2027; Typical / Down = OSU's average / weakest preseason strength 2025–2027
osu_hist = {}
for s in [2025, 2026]:
    osu_hist[s] = float(rc.composite_strength(theta, FR[s]["f"])[rc.OSU_ID])
osu_hist[2027] = float(STR27[rc.OSU_ID])
SCEN = {"Base": osu_hist[2027], "Typical": float(np.mean(list(osu_hist.values()))), "Down": float(min(osu_hist.values()))}
print("OSU preseason strength by season:", {k: round(v, 3) for k, v in osu_hist.items()})
print("Scenarios:", {k: round(v, 3) for k, v in SCEN.items()},
      f"  OSU strength rank going into 2027: {int((STR27 > STR27[rc.OSU_ID]).sum() + 1)} of {len(STR27)}")""")

md("""## 7. OSU's predicted 2027 RPI and rank
The simulated 2027 season until real schedules exist:
- every other team replays its **2026 schedule**, starting from its 2027 preseason strength,
- OSU plays its **2026 Big Ten slate** (12 games + 1 Big Ten tournament game) as the stand-in,
- OSU's non-conference games: here, the **2026 non-conference slate repeated** (Clemson away; Kansas, Kentucky, Princeton, Memphis at home), as a reference point before the optimizer picks a better one.

Rank comes straight from the simulated season (all ~350 teams). The **rank prediction** is where OSU's expected RPI ranks among every team's expected RPI (section 10d shows why this beats other choices); the 80% range comes from the spread of simulated ranks. The at-large chance adds a ±6-spot gap between our rank and the NCAA's official rank (bonus points we cannot see) and uses the 2022–2026 at-large rates by rank.""")
code("""name_to_id = d["opp_odds"].set_index("team_name").team_id
REF = [(name_to_id[n], l) for n, l in [("Clemson University", "Away"), ("University of Kansas", "Home"), ("University of Kentucky", "Home"),
                                       ("Princeton University", "Home"), ("University of Memphis", "Home")]]
TH_SIM = rc.SIM_THETA(theta)
leagues, headline, ranks_base = {}, [], None
for scen, s_osu in SCEN.items():
    st = STR27.copy(); st[rc.OSU_ID] = s_osu
    lg0 = rc.build_2027_league_v2(d, st); leagues[scen] = lg0
    for label, sched in [("Big Ten games only", []), ("+ 2026 non-conference slate repeated", REF)]:
        ev = rc.evaluate_schedule(lg0, sched, TH_SIM, BANDS, n_sims=4000, drift_sd=DRIFT, rank_sd=RANK_SD, seed=21)
        headline.append({"scenario": scen, "schedule": label, "games": ev["n_games"], "RPI (mean)": ev["rpi_mean"],
                         "RPI 80% range": f"{ev['rpi_p10']:.3f}–{ev['rpi_p90']:.3f}", "rank (prediction)": ev["rank_point"],
                         "rank 80% range": f"{ev['rank_p10']:.0f}–{ev['rank_p90']:.0f}", "P(top 25)": ev["p_rank_top25"],
                         "P(top 50)": ev["p_rank_top50"], "P(at-large bid)": ev["p_at_large"]})
        if scen == "Base" and sched: ranks_base, point_base = ev["_rank"], ev["rank_point"]
osu_pred = pd.DataFrame(headline); osu_pred.round(3)""")
md("""### 7b. How likely is each rank?
The predicted rank is where OSU's expected RPI ranks. To show how sure that is, the 4,000 simulated 2027 seasons give the **probability of every final rank**: how often OSU finished exactly 9th, exactly 10th, and so on. The table lists each rank inside the 80% range (10th to 90th percentile of the simulations) with P(exactly this rank) and the running chance of finishing this rank or better. Section 10e checks on 2025 and 2026 that these probabilities match what actually happened.""")
code("""osu_sum = rc.rank_summary(ranks_base, point_base)
osu_dist = rc.rank_distribution(ranks_base)
print(f"OSU 2027 (Base scenario, 2026 non-conference slate repeated): predicted rank {osu_sum['predicted_rank']}")
print(f"  P(exactly {osu_sum['predicted_rank']}): {osu_sum['p_exactly_predicted']:.1%}   most likely single rank: {osu_sum['most_likely_rank']} ({osu_sum['p_most_likely']:.1%})")
print(f"  P(within 2 spots): {osu_sum['p_within_2']:.0%}   within 5: {osu_sum['p_within_5']:.0%}   within 10: {osu_sum['p_within_10']:.0%}")
fig, ax = plt.subplots(figsize=(11, 3.6))
cnt = np.bincount(ranks_base.astype(int), minlength=121)[1:121] / len(ranks_base)
inr = (np.arange(1, 121) >= osu_dist["rank"].min()) & (np.arange(1, 121) <= osu_dist["rank"].max())
ax.bar(np.arange(1, 121)[inr], cnt[inr], color="#BB0000", width=0.85, label="inside the 80% range")
ax.bar(np.arange(1, 121)[~inr], cnt[~inr], color="#BBBBBB", width=0.85, label="outside")
ax.axvline(point_base, color="black", lw=1.5); ax.text(point_base + 0.8, cnt.max() * 0.95, f"predicted {point_base}", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
ax.set_xlim(0, 100); ax.set_xlabel("OSU's final 2027 RPI rank"); ax.set_ylabel("probability"); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
ax.set_title("OSU 2027: probability of each final rank (Base scenario, 2026 non-conference slate repeated)"); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(f"{OUT}/osu_rank_distribution.png", dpi=130); plt.show()
osu_dist.assign(probability=lambda x: (x.probability * 100).round(1).astype(str) + "%",
                p_this_or_better=lambda x: (x.p_this_or_better * 100).round(0).astype(int).astype(str) + "%",
                p_this_or_worse=lambda x: (x.p_this_or_worse * 100).round(0).astype(int).astype(str) + "%").set_index("rank").T""")

md("""**Reading this:** no single rank is likely. Even the most likely one has only about a 4% chance, because the 2027 outcome spreads over many ranks. The predicted rank (9) is where OSU's *average* simulated RPI ranks. The distribution leans toward the top: about a 1 in 3 chance of finishing top 10, a coin flip for top 20, and a long tail of bad seasons. The running total ("this rank or better") is the most useful way to read it: e.g. P(top 10) ≈ 33%, P(top 25) ≈ 60%.""")

md("""## 8. Predict every possible non-conference game
One row per **scenario × opponent × location** with OSU's win / tie / loss chances and `rpi_value`, what the game adds to OSU's RPI total:

$\\text{rpi\\_value} = 0.25 \\times (P(\\text{win}) + \\tfrac{1}{3}P(\\text{tie})) + 0.50 \\times \\text{opponent's 2027 win \\%} + 0.25 \\times \\text{opponent's 2027 OWP}$

**Expected RPI = (Big Ten total + sum of rpi_values) ÷ total games**, which is linear in the games picked, so Gurobi can solve the schedule exactly. Opponents' 2027 win % and OWP come from the Big Ten-only simulation. Each row also carries whether the default rules allow that team at that site, plus travel miles, hours and cost.""")
code("""base_sims = {}
for scen, lg0 in leagues.items():
    r0 = rc.simulate_league(lg0, TH_SIM, n_sims=4000, drift_sd=DRIFT, seed=11); o = lg0.idx[rc.OSU_ID]
    base_sims[scen] = {"G_conf": int(lg0.n_games[o]), "rpi_conf_mean": float(r0["RPI"][:, o].mean())}
    if scen == "Base":                                     # every team's chance of each final rank, for the dashboard
        mean_rpi = r0["RPI"].mean(0); pts = (mean_rpi[None, :] > mean_rpi[:, None]).sum(1) + 1
        rank_probs, rank_heads = [], []
        for t, i in lg0.idx.items():
            dist = rc.rank_distribution(r0["rank"][:, i]); dist.insert(0, "team_id", t); rank_probs.append(dist)
            rank_heads.append({"team_id": t, **rc.rank_summary(r0["rank"][:, i], int(pts[i]))})
    if scen == "Base":
        opp27 = pd.DataFrame({"team_id": lg0.team_ids, "strength_2027": [STR27.get(t, np.nan) for t in lg0.team_ids],
                              "exp_win_pct_2027": r0["WPCT"].mean(0), "exp_owp_2027": r0["OWP"].mean(0), "exp_rpi_2027": r0["RPI"].mean(0),
                              "rank_median": np.median(r0["rank"], 0), "rank_p10": np.percentile(r0["rank"], 10, 0), "rank_p90": np.percentile(r0["rank"], 90, 0)})
        opp27["pred_rank_2027"] = opp27.exp_rpi_2027.rank(ascending=False, method="min").astype(int)
        opp27["in_top175_buffer"] = np.where(opp27.pred_rank_2027 <= BUFFER, "Yes", "No")
oo = d["opp_odds"]
elig = oo[oo.eligible_nonconference == "Yes"].drop(columns=[c for c in opp27.columns if c != "team_id" and c in oo.columns]).merge(opp27, on="team_id", how="left")
tv = d["travel"].set_index("team_id")
rows = []
for scen, s_osu in SCEN.items():
    for loc_name, loc, allow_col in [("Home", 1, "allow_home"), ("Away", -1, "allow_away"), ("Neutral", 0, "allow_neutral")]:
        p = rc.outcome_probs_marginal(TH_SIM, s_osu - elig.strength_2027.values, loc, 0, DRIFT)
        t = pd.DataFrame({"scenario": scen, "team_id": elig.team_id, "team_name": elig.team_name, "conference": elig.conference_2026,
                          "rank_2026": elig.rank_2026, "strength_2027": elig.strength_2027, "location": loc_name,
                          "allowed": elig[allow_col].astype(int), "possible_return_game": elig.possible_return_game.fillna(""),
                          "p_win": p[:, 0], "p_tie": p[:, 1], "p_loss": p[:, 2],
                          "opp_exp_win_pct_2027": elig.exp_win_pct_2027, "opp_exp_owp_2027": elig.exp_owp_2027, "opp_exp_rank_2027": elig.rank_median,
                          "opp_pred_rank_2027": elig.pred_rank_2027, "opp_in_top175_buffer": elig.in_top175_buffer})
        t["exp_wp_points"] = t.p_win + t.p_tie / 3
        t["rpi_value"] = 0.25 * t.exp_wp_points + 0.5 * t.opp_exp_win_pct_2027 + 0.25 * t.opp_exp_owp_2027
        trav = tv.reindex(t.team_id); away = loc_name != "Home"
        t["road_miles_round_trip"] = np.where(away, 2 * trav.road_miles_one_way.values, 0)
        t["travel_hours_round_trip"] = np.where(away, 2 * trav.travel_hours_one_way.values, 0)
        t["travel_mode"] = np.where(away, trav["mode"].values, "None")
        t["travel_cost"] = np.where(away, trav.round_trip_cost.values, 0.0)
        t["charter_option"] = np.where(away, trav.charter_option.values, "No")
        t["charter_cost_low"] = np.where(away & (trav.charter_option.values == "Yes"), trav.charter_cost_low.values, np.nan)
        t["charter_cost_high"] = np.where(away & (trav.charter_option.values == "Yes"), trav.charter_cost_high.values, np.nan)
        rows.append(t)
pred = pd.concat(rows, ignore_index=True)
pred["tier_2026"] = pd.cut(pred.rank_2026, [0, 50, 100, 150, 999], labels=["Top 50", "51 to 100", "101 to 150", "151 and below"])
b = pred[pred.scenario == "Base"]
print(f"{len(pred):,} rows = 3 scenarios × {pred.team_id.nunique()} opponents × 3 locations; allowed under default rules: {b.allowed.sum()}")
print(f"Opponents inside the predicted top-175 buffer: {b[b.opp_in_top175_buffer == 'Yes'].team_id.nunique()} of {b.team_id.nunique()}")
b.sort_values("rpi_value", ascending=False).head(12)[["team_name", "rank_2026", "location", "allowed", "p_win", "p_tie", "p_loss", "rpi_value", "travel_cost"]].round(3)""")
code("""b.groupby(["tier_2026", "location"], observed=True).agg(opponents=("team_id", "nunique"), avg_rpi_value=("rpi_value", "mean"),
        avg_p_win=("p_win", "mean"), avg_p_loss=("p_loss", "mean"), avg_travel_cost=("travel_cost", "mean")).round(3)""")

md("""## 9. Check the optimizer's straight-line math against the full simulation""")
code("""def linear_rpi(sched, scen="Base"):
    v = pred[pred.scenario == scen].set_index(["team_id", "location"]).rpi_value; br = base_sims[scen]
    return (br["G_conf"] * br["rpi_conf_mean"] + sum(v[(o, l)] for o, l in sched)) / (br["G_conf"] + len(sched))
examples = {
    "2026 non-conference slate repeated": REF,
    "6 home games vs. teams ranked 151+": list(b[(b.location == "Home") & (b.rank_2026 > 150)].nlargest(6, "rpi_value")[["team_id", "location"]].itertuples(index=False, name=None)),
    "6 highest rpi_value, rules ignored": list(b.sort_values("rpi_value", ascending=False).drop_duplicates("team_id").head(6)[["team_id", "location"]].itertuples(index=False, name=None)),
}
out = []
for name, sched in examples.items():
    ev = rc.evaluate_schedule(leagues["Base"], sched, TH_SIM, BANDS, n_sims=3000, drift_sd=DRIFT, rank_sd=RANK_SD)
    pl = sum(b.set_index(["team_id", "location"]).p_loss[(o, l)] for o, l in sched)
    out.append({"schedule": name, "games": len(sched), "linear expected RPI": linear_rpi(sched), "simulated mean RPI": ev["rpi_mean"],
                "rank (prediction)": ev["rank_point"], "rank 80% range": f"{ev['rank_p10']:.0f}–{ev['rank_p90']:.0f}",
                "P(at-large bid)": ev["p_at_large"], "expected non-conf losses": pl})
ex_tbl = pd.DataFrame(out); ex_tbl.round(4)""")


md("""## 10. How accurate is the model?
Everything here is scored on seasons the model was **not** trained on.

**Yardstick: the top 100.** The model is judged on teams that **finish in the top 100**, the part of the table that matters for OSU's opponents and for bids. Because about 29 teams cross the top-100 line each year (section 11e), the model keeps a **buffer**: every team it predicts inside the **top 175** is tracked, which catches about 9 in 10 of the real top 100 before the season. The season simulation itself still runs all ~350 teams, because OSU's OWP and OOWP depend on everyone's records. All-team numbers are kept for context.

### 10a. Each match (2026 games, model trained on 2024–2025)
- **Accuracy:** how often the most likely outcome happened. Soccer has three outcomes and many upsets, so 55–60% is strong; always guessing "home win" gets 47%.
- **Precision:** when the model's top pick was X, how often X happened. **Recall:** of the games that ended X, how many the model picked as X.
- **Log loss / Brier:** how good the probabilities are (lower is better). These matter most here, because the optimizer uses the probabilities, not the picks.""")
code("""from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
P_new = res["New: + roster continuity (final)"]
lab = ["Home win", "Tie", "Away win"]
def match_metrics(p, y):
    return {"games": len(y), "accuracy": np.mean(p.argmax(1) == y), "log loss": log_loss(y, p, labels=[0, 1, 2]),
            "Brier score": np.mean(((p - np.eye(3)[y]) ** 2).sum(1))}
g26 = FR[2026]["g"]
big_ten = (g26.home_conference == "Big Ten") | (g26.away_conference == "Big Ten")
nonconf = (g26.conference_game == "No").values
osu_g = ((g26.home_id == rc.OSU_ID) | (g26.away_id == rc.OSU_ID)).values
acc_match = pd.DataFrame({
    "All 2026 games": match_metrics(P_new, Y_te),
    "Non-conference games": match_metrics(P_new[nonconf], Y_te[nonconf]),
    "Games with a Big Ten team": match_metrics(P_new[big_ten.values], Y_te[big_ten.values]),
    "OSU's games": match_metrics(P_new[osu_g], Y_te[osu_g]),
    "Always pick home win (baseline)": {"games": len(Y_te), "accuracy": np.mean(Y_te == 0), "log loss": np.nan, "Brier score": np.nan},
}).T
display(acc_match.round(3))
pr, rc_, f1, sup = precision_recall_fscore_support(Y_te, P_new.argmax(1), labels=[0, 1, 2], zero_division=0)
display(pd.DataFrame({"precision": pr, "recall": rc_, "games": sup, "times picked": np.bincount(P_new.argmax(1), minlength=3)}, index=lab).round(3))
display(pd.DataFrame(confusion_matrix(Y_te, P_new.argmax(1), labels=[0, 1, 2]), index=[f"actual {l}" for l in lab], columns=[f"picked {l}" for l in lab]))
conf_ = P_new.max(1)
bins = pd.cut(conf_, [0.33, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
display(pd.DataFrame({"confidence": bins, "right": P_new.argmax(1) == Y_te}).groupby("confidence", observed=True).agg(games=("right", "size"), accuracy=("right", "mean")).round(3))""")
md("""**Reading this:** the model almost never picks a tie as the single most likely result, because a tie is rarely more likely than both a win and a loss. Ties still get their share of probability (about 21%, matching reality), and that is what the RPI math uses. When the model is very confident (over 80%), it is right about as often as it says.""")

md("""### 10b. End of season: RPI and rank (2025 and 2026, each predicted before the season from earlier seasons only)
The real schedule is simulated 2,000 times; the prediction for each team is its average simulated RPI, and its rank prediction is where that average ranks among all teams.
- **Finished top 100** is the main yardstick.
- **Predicted top 175 (buffer)** scores the teams the model would track before the season; **buffer catch rate** is how many of the real top 100 were inside it.""")
code("""def season_metrics(yr, lg, sim, subset=None):
    act = d["ratings"][d["ratings"].season == yr].set_index("team_id").rpi.reindex(lg.team_ids).values
    ract = pd.Series(act).rank(ascending=False).values
    prpi = sim["RPI"].mean(0); prank = pd.Series(prpi).rank(ascending=False).values
    m = np.ones(len(act), bool) if subset is None else subset(ract, prank)
    lo, hi = np.percentile(sim["RPI"], [10, 90], axis=0); rlo, rhi = np.percentile(sim["rank"], [10, 90], axis=0)
    e, er = np.abs(prpi - act)[m], np.abs(prank - ract)[m]
    return {"teams": int(m.sum()), "RPI: average miss": e.mean(), "RPI: typical miss (median)": np.median(e), "RPI: correlation": np.corrcoef(prpi[m], act[m])[0, 1],
            "RPI inside 80% range": np.mean(((act >= lo) & (act <= hi))[m]),
            "rank: average miss (spots)": er.mean(), "rank: typical miss (median)": np.median(er), "rank within 10 spots": np.mean(er <= 10),
            "rank within 25 spots": np.mean(er <= 25), "rank inside 80% range": np.mean(((ract >= rlo) & (ract <= rhi))[m]),
            "rank correlation (Spearman)": pd.Series(prank[m]).corr(pd.Series(ract[m]), method="spearman"),
            "buffer catch rate (real top 100 inside predicted top 175)": np.mean((prank <= BUFFER)[ract <= TOP_N])}
GROUPS = [("Finished top 100 (main yardstick)", lambda r, p: r <= TOP_N),
          ("Predicted top 175 (buffer)", lambda r, p: p <= BUFFER),
          ("All Division I (context)", None)]
rows, sims_bt = [], {}
for yr in [2025, 2026]:
    lg, sim = backtest_new(yr, DRIFT, n=2000); sims_bt[yr] = (lg, sim)
    for gname, f in GROUPS:
        rows.append({"season": yr, "group": gname, **season_metrics(yr, lg, sim, f)})
acc_season = pd.DataFrame(rows).set_index(["season", "group"])
acc_season_avg = acc_season.groupby(level="group", sort=False).mean()
print("Average of 2025 and 2026:"); display(acc_season_avg.round(3).T)
display(acc_season.round(3).T)
osu_rows = []
for yr, (lg, sim) in sims_bt.items():
    o = lg.idx[rc.OSU_ID]; act = d["ratings"][(d["ratings"].season == yr)].set_index("team_id")
    ract = int(act.rpi.rank(ascending=False)[rc.OSU_ID])
    osu_rows.append({"season": yr, "predicted RPI": sim["RPI"][:, o].mean(), "actual RPI": act.rpi[rc.OSU_ID],
                     "predicted rank": int((sim["RPI"].mean(0) > sim["RPI"].mean(0)[o]).sum() + 1), "80% range": f"{np.percentile(sim['rank'][:, o], 10):.0f}–{np.percentile(sim['rank'][:, o], 90):.0f}",
                     "actual rank": ract})
pd.DataFrame(osu_rows).round(4)""")
md("""**Reading this (top 100):** before a ball is kicked, the model (v3, with roster continuity) misses the final rank of a top-100 team by about **37 spots on average (median about 26)**, against about 45 for all teams. Before roster continuity was added it was 39 (median 28). Its RPI miss is the same size as for everyone else (about 0.03). The rank miss is smaller only because the top of the table is less crowded. Half of top-100 teams land within 25 spots of their prediction. The **top-175 buffer caught about 94% of the real top 100** (2025 and 2026), so very few eventual top-100 teams fall outside what the dashboard tracks.

**Ranges:** drift is now chosen on the top 100 (0.75). For top-100 teams the 80% ranges hold the real RPI about 78% of the time and the real rank about 75%, close to the 80% they should; for all teams about 81%.""")

md("""### 10d. Against the SameAsBefore baseline
**SameAsBefore** predicts that every team finishes the new season exactly where it finished last season: last season's RPI and last season's rank. It is the natural yardstick, because it is what people assume without a model. Teams new to Division I (no previous RPI) get the same low starting value our model gives them.

Both are scored on the same teams in the same seasons: teams that finished top 100 (main yardstick), teams inside our predicted top-175 buffer, and all teams for context. Two ways of turning our simulations into one rank are shown: the median simulated rank, and the rank of each team's expected RPI. The median drags top teams toward the middle (a team ranked 5th can fall 60 spots but can only rise 4), so the model uses the rank of expected RPI. *Closer for more teams* counts, team by team, whose rank prediction was nearer the real rank; the p-value (Wilcoxon signed-rank test) says whether the difference in misses could be luck.""")
code("""from scipy.stats import wilcoxon
def point_metrics(prpi, prank, act, ract, m):
    e, er = np.abs(prpi - act)[m], np.abs(prank - ract)[m]
    return {"teams": int(m.sum()), "RPI: average miss": e.mean(), "RPI: typical miss (median)": np.median(e),
            "rank: average miss (spots)": er.mean(), "rank: typical miss (median)": np.median(er),
            "rank within 10 spots": np.mean(er <= 10), "rank within 25 spots": np.mean(er <= 25),
            "rank correlation (Spearman)": pd.Series(prank[m]).corr(pd.Series(ract[m]), method="spearman")}
rows, paired, osu_b = [], [], []
for yr, (lg, sim) in sims_bt.items():
    act = d["ratings"][d["ratings"].season == yr].set_index("team_id").rpi.reindex(lg.team_ids).values
    ract = pd.Series(act).rank(ascending=False).values
    prev = d["ratings"][d["ratings"].season == yr - 1].set_index("team_id").rpi.reindex(lg.team_ids)
    had_prev = prev.notna().values
    b_rpi = prev.fillna(prev.quantile(0.2)).values
    b_rank = pd.Series(b_rpi).rank(ascending=False, method="average").values
    m_rpi = sim["RPI"].mean(0); m_rank = pd.Series(m_rpi).rank(ascending=False).values; med_rank = np.median(sim["rank"], 0)
    for group, mask in [("Finished top 100 (main yardstick)", ract <= TOP_N), ("Predicted top 175 (buffer)", m_rank <= BUFFER),
                        ("All Division I (context)", np.ones(len(act), bool))]:
        for model, pr, pk in [("SameAsBefore", b_rpi, b_rank), ("Our model: median simulated rank", m_rpi, med_rank), ("Our model (used): rank of expected RPI", m_rpi, m_rank)]:
            rows.append({"season": yr, "group": group, "model": model, **point_metrics(pr, pk, act, ract, mask)})
        eb, em = np.abs(b_rank - ract)[mask], np.abs(m_rank - ract)[mask]
        ebr, emr = np.abs(b_rpi - act)[mask], np.abs(m_rpi - act)[mask]
        paired.append({"season": yr, "group": group, "teams": int(mask.sum()),
                       "rank miss: SameAsBefore": eb.mean(), "rank miss: our model": em.mean(), "spots saved per team": eb.mean() - em.mean(),
                       "our model closer for": np.mean(em < eb), "SameAsBefore closer for": np.mean(eb < em),
                       "p-value (rank)": wilcoxon(eb, em).pvalue, "RPI miss: SameAsBefore": ebr.mean(), "RPI miss: our model": emr.mean(),
                       "p-value (RPI)": wilcoxon(ebr, emr).pvalue})
    o = lg.idx[rc.OSU_ID]
    osu_b.append({"season": yr, "SameAsBefore rank (= last season)": int(b_rank[o]), "our model rank": int(m_rank[o]),
                  "our 80% range": f"{np.percentile(sim['rank'][:, o], 10):.0f}–{np.percentile(sim['rank'][:, o], 90):.0f}", "actual rank": int(ract[o]),
                  "SameAsBefore RPI": b_rpi[o], "our predicted RPI": m_rpi[o], "actual RPI": act[o]})
vs_base = pd.DataFrame(rows)
vs_paired = pd.DataFrame(paired)
avg = vs_base.groupby(["group", "model"], sort=False)[["RPI: average miss", "rank: average miss (spots)", "rank: typical miss (median)", "rank within 10 spots",
                                                       "rank within 25 spots", "rank correlation (Spearman)"]].mean()
print("Average of 2025 and 2026:"); display(avg.round(3))
display(vs_paired.round(4))
pd.DataFrame(osu_b).round(4)""")
md("""**Reading this:** on the top-100 yardstick, the model beats SameAsBefore by about **6–7 spots per team** (37 vs. 44 spots; typical miss 26 vs. 28) and is closer for 56–58% of the teams. The gap is significant in 2025 (p ≈ 0.03) and borderline in 2026 (p ≈ 0.06) on 100 teams each. Across the buffer and all teams, where there are more teams to judge on, it is clear (p < 0.02).""")
code("""# SameAsBefore on its own for every season we can score (context: how much ranks move year to year)
rows = []
for yr in [2023, 2024, 2025, 2026]:
    cur = d["ratings"][d["ratings"].season == yr].set_index("team_id").rpi
    prev = d["ratings"][d["ratings"].season == yr - 1].set_index("team_id").rpi.reindex(cur.index)
    ract = cur.rank(ascending=False).values; b = prev.fillna(prev.quantile(0.2)).values
    br = pd.Series(b).rank(ascending=False).values; er = np.abs(br - ract)
    rows.append({"season": yr, "teams": len(cur), "rank: average miss": er.mean(), "rank: typical miss": np.median(er), "within 25 spots": np.mean(er <= 25),
                 "RPI: average miss": np.mean(np.abs(b - cur.values))})
same_alone = pd.DataFrame(rows); same_alone.round(3)""")

md("""### 10c. As matches are played: how the end-of-season prediction sharpens (2026)
The dashboard can be re-run during the season with real results locked in. Here 2026 is replayed: at each point, games played so far keep their real result and the rest are simulated. (Team strengths are not yet updated from in-season results, so this understates how much the forecast could improve mid-season.)""")
code("""lg26, _ = sims_bt[2026]
th26, _ = rc.fit_composite(*stack(FR, [2024, 2025]), drift_sd=DRIFT)
g = FR[2026]["g"]; dts = pd.to_datetime(g.date).reset_index(drop=True); y26 = FR[2026]["y"]
act = d["ratings"][d["ratings"].season == 2026].set_index("team_id").rpi.reindex(lg26.team_ids).values
ract = pd.Series(act).rank(ascending=False).values; o = lg26.idx[rc.OSU_ID]
rows = []
for frac in [0.0, 0.25, 0.5, 0.75, 0.9]:
    cut = dts.quantile(frac) if frac > 0 else None
    known = np.where((dts <= cut).values, y26, -1) if frac > 0 else None
    sim = rc.simulate_league(lg26, rc.SIM_THETA(th26), n_sims=1000, drift_sd=DRIFT, seed=5, known=known)
    prpi = sim["RPI"].mean(0); prank = pd.Series(prpi).rank(ascending=False).values
    rows.append({"season played": f"{frac:.0%}", "through date": "preseason" if frac == 0 else str(cut.date()),
                 "RPI average miss": np.mean(np.abs(prpi - act)), "rank average miss": np.mean(np.abs(prank - ract)),
                 "rank average miss, top 100": np.mean(np.abs(prank - ract)[ract <= TOP_N]),
                 "rank within 10 spots": np.mean(np.abs(prank - ract) <= 10),
                 "OSU predicted rank (80% range)": f"{int(prank[o])} ({np.percentile(sim['rank'][:, o], 10):.0f}–{np.percentile(sim['rank'][:, o], 90):.0f})",
                 "OSU actual rank": int(ract[o])})
acc_inseason = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(range(len(rows)), acc_inseason["rank average miss, top 100"], marker="o", color="#BB0000", label="teams that finished top 100")
ax.plot(range(len(rows)), acc_inseason["rank average miss"], marker="o", color="#BB0000", alpha=0.35, ls=":", label="all teams (context)")
b26 = vs_base[(vs_base.season == 2026) & (vs_base.group == "Finished top 100 (main yardstick)") & (vs_base.model == "SameAsBefore")]["rank: average miss (spots)"].iloc[0]
ax.axhline(b26, color="grey", ls="--", lw=1.2); ax.text(len(rows) - 1, b26 + 1.5, f"SameAsBefore, top 100 ({b26:.0f})", ha="right", color="grey")
ax.legend(loc="lower left", fontsize=8, frameon=False)
ax.set_xticks(range(len(rows)), acc_inseason["season played"]); ax.set_xlabel("share of the 2026 season already played")
ax.set_ylabel("average rank miss (spots)"); ax.set_ylim(0, None); ax.set_title("End-of-season rank prediction error")
plt.tight_layout(); plt.savefig(f"{OUT}/accuracy_through_season.png", dpi=130); plt.show()
acc_inseason.round(4)""")

md("""### 10e. Are the rank probabilities right? (2025 and 2026)
Section 7b gives the chance of every final rank. Here the same thing is done for **every team in 2025 and 2026**, predicted before each season from earlier seasons only, and checked against where teams finished:
- **Within-k check:** for each team the model says P(finishing within 2 / 5 / 10 / 25 spots of its predicted rank). If those numbers are right, the share of teams that actually landed that close should match the average predicted chance.
- **Exact-rank check:** the model's probability for the rank each team actually finished at, compared with a no-skill guess that spreads probability evenly over the 80% range.""")
code("""rows, pit = [], []
for yr in [2025, 2026]:
    lg, sim = sims_bt[yr]
    act = d["ratings"][d["ratings"].season == yr].set_index("team_id").rpi.reindex(lg.team_ids).values
    ract = pd.Series(act).rank(ascending=False, method="first").values.astype(int)
    mean_rpi = sim["RPI"].mean(0); pts = pd.Series(mean_rpi).rank(ascending=False, method="first").values.astype(int)
    R_ = sim["rank"].astype(int)
    for i in range(lg.T):
        r = R_[:, i]; cnt = np.bincount(r, minlength=lg.T + 2) / len(r)
        lo, hi = np.percentile(r, [10, 90])
        row = {"season": yr, "team_id": lg.team_ids[i], "predicted_rank": pts[i], "actual_rank": ract[i], "top100": ract[i] <= TOP_N,
               "p_actual_rank": cnt[ract[i]], "no_skill_p": 1 / (int(np.ceil(hi)) - int(np.floor(lo)) + 1)}
        for k in [2, 5, 10, 25]:
            row[f"p_within_{k}"] = np.mean(np.abs(r - pts[i]) <= k); row[f"hit_within_{k}"] = abs(ract[i] - pts[i]) <= k
        rows.append(row)
        pit.append(np.mean(r < ract[i]) + np.random.default_rng(i).uniform() * cnt[ract[i]])
RC = pd.DataFrame(rows); RC["pit"] = pit
cal_rows = []
for grp, x in [("Finished top 100", RC[RC.top100]), ("All teams", RC)]:
    for k in [2, 5, 10, 25]:
        cal_rows.append({"group": grp, "within k spots of predicted rank": k, "predicted chance (average)": x[f"p_within_{k}"].mean(),
                         "actually happened": x[f"hit_within_{k}"].mean(), "teams": len(x)})
rank_cal = pd.DataFrame(cal_rows)
display(rank_cal.round(3))
t = RC[RC.top100]
print(f"Exact rank, top-100 finishers: model's average probability for the rank they actually finished at = {t.p_actual_rank.mean():.1%} "
      f"(no-skill guess over the 80% range: {t.no_skill_p.mean():.1%})")
x = RC[RC.top100].copy(); x["predicted chance"] = pd.cut(x.p_within_5, [0, .1, .2, .3, .5, 1])
display(x.groupby("predicted chance", observed=True).agg(teams=("hit_within_5", "size"), predicted=("p_within_5", "mean"), actually_within_5=("hit_within_5", "mean")).round(3))
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.hist(RC.pit, bins=10, range=(0, 1), color="#BB0000", alpha=0.85, edgecolor="white"); ax.axhline(len(RC) / 10, color="black", lw=1, ls="--")
ax.set_xlabel("Where the actual rank fell in the simulated rank distribution"); ax.set_ylabel("teams")
ax.set_title("Flat = probabilities are right (2025 + 2026, all teams)"); plt.tight_layout(); plt.show()""")

md("""## 11. EDA: where do the rank misses come from?
The average miss of ~46 spots is too high to be useful on its own. This section looks for where it comes from, **without changing the model**.

**Theory to test:** teams ranked below the top 20 last season account for most of the miss. If so, a *batched* model (different weights for teams grouped by last season's rank) could fix it.

**Method:** for 2025 and 2026, each team's preseason prediction (from the backtests above) is compared with its real final rank. Teams are grouped by **last season's final rank** in batches of 10, 20 and 30, since a batched model could only use rankings known before the season. Teams new to Division I form their own group.""")
code("""tm_rows = []
for yr, (lg, sim) in sims_bt.items():
    cur = d["ratings"][d["ratings"].season == yr].set_index("team_id")
    prv = d["ratings"][d["ratings"].season == yr - 1].set_index("team_id")
    prev_rank = prv.rpi.rank(ascending=False)
    act = cur.rpi.reindex(lg.team_ids).values; ract = pd.Series(act).rank(ascending=False).values
    p_rpi = sim["RPI"].mean(0); p_rank = pd.Series(p_rpi).rank(ascending=False).values
    prev_rpi = prv.rpi.reindex(lg.team_ids)
    b_rank = pd.Series(prev_rpi.fillna(prev_rpi.quantile(0.2)).values).rank(ascending=False).values
    conf = rc.season_conferences(G, yr)
    for i, t in enumerate(lg.team_ids):
        tm_rows.append({"season": yr, "team_id": t, "team": names.get(t, t), "conference": conf.get(t, ""),
                        "prev_rank": prev_rank.get(t, np.nan), "prev_rpi": prev_rpi.get(t, np.nan),
                        "pred_rpi": p_rpi[i], "pred_rank": p_rank[i], "actual_rpi": act[i], "actual_rank": ract[i],
                        "same_rank": b_rank[i], "rank_80_lo": np.percentile(sim["rank"][:, i], 10), "rank_80_hi": np.percentile(sim["rank"][:, i], 90)})
tm = pd.DataFrame(tm_rows)
tm["miss"] = (tm.pred_rank - tm.actual_rank).abs(); tm["signed"] = tm.pred_rank - tm.actual_rank     # signed > 0: predicted too low (worse) than reality
tm["same_miss"] = (tm.same_rank - tm.actual_rank).abs(); tm["rpi_miss"] = (tm.pred_rpi - tm.actual_rpi).abs()
tm["moved"] = (tm.actual_rank - tm.prev_rank).abs()
print(f"{len(tm)} team-seasons; {tm.prev_rank.isna().sum()} new to Division I")
print("Biggest misses (2025–2026):")
tm.sort_values("miss", ascending=False).head(15)[["season", "team", "conference", "prev_rank", "pred_rank", "actual_rank", "miss", "pred_rpi", "actual_rpi"]].round(3)""")

md("""### 11a. Miss by last season's rank, in batches of 10, 20 and 30
`our miss` / `SameAsBefore miss` are average rank misses. `bias` is the average signed miss: positive means we predicted the batch to finish **worse** than it did, negative means **better**. `RPI miss` is the miss in RPI points. `teams within ±0.01 RPI` measures how crowded that part of the table is: the more teams packed together, the more spots a small RPI miss costs.""")
code("""crowd = {}
for yr in [2025, 2026]:
    r = d["ratings"][d["ratings"].season == yr].rpi.values
    crowd[yr] = {v: ((r >= v - 0.01) & (r <= v + 0.01)).sum() - 1 for v in r}
tm["crowding"] = [crowd[s].get(v, np.nan) for s, v in zip(tm.season, tm.actual_rpi)]

def batch_label(rank, k):
    if np.isnan(rank): return "new to D-I"
    lo = int((rank - 1) // k) * k + 1
    return f"{lo}–{lo + k - 1}"

def batch_table(k, by="prev_rank"):
    t = tm.copy(); t["batch"] = [batch_label(r, k) for r in t[by]]
    t["order"] = [(r - 1) // k if not np.isnan(r) else 999 for r in t[by]]
    out = t.groupby(["order", "batch"]).agg(teams=("miss", "size"), our_miss=("miss", "mean"), our_median=("miss", "median"),
                                            same_miss=("same_miss", "mean"), bias=("signed", "mean"), rpi_miss=("rpi_miss", "mean"),
                                            crowding=("crowding", "mean"))
    out = out.reset_index(level=0, drop=True)
    out.columns = ["teams (2 seasons)", "our miss", "our median miss", "SameAsBefore miss", "bias (+ = predicted too low)",
                   "RPI miss", "teams within ±0.01 RPI"]
    return out

BT = {k: batch_table(k) for k in [10, 20, 30]}
for k in [20, 30]:
    print(f"Batches of {k} (by last season's rank)"); display(BT[k].round(3))""")
code("""print("Batches of 10 (by last season's rank)")
BT[10].round(3)""")
code("""fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, k in zip(axes, [10, 20, 30]):
    t = BT[k].drop(index="new to D-I", errors="ignore"); x = np.arange(len(t))
    ax.bar(x - 0.2, t["our miss"], 0.4, color="#BB0000", label="our model")
    ax.bar(x + 0.2, t["SameAsBefore miss"], 0.4, color="#9E9E9E", label="SameAsBefore")
    ax.set_xticks(x, t.index, rotation=90 if k == 10 else 45, fontsize=7 if k == 10 else 8)
    ax.set_title(f"Average rank miss by last season's rank, batches of {k}"); ax.set_xlabel("last season's rank")
axes[0].set_ylabel("average miss (spots)"); axes[0].legend()
plt.tight_layout(); plt.savefig(f"{OUT}/eda_miss_by_batch.png", dpi=130); plt.show()""")

md("""### 11b. Is it the batch, or how crowded that part of the table is?
A rank miss is an RPI miss multiplied by how many teams sit in that RPI range. If the middle of the table is crowded, the same RPI miss costs many more spots there. Here both are shown by last season's rank (batches of 20), and the overall relationship between crowding and miss.""")
code("""t = BT[20].drop(index="new to D-I", errors="ignore")
fig, ax1 = plt.subplots(figsize=(11, 4.4)); x = np.arange(len(t))
ax1.bar(x, t["our miss"], color="#BB0000", alpha=0.85, label="rank miss (spots, left)")
ax1.set_ylabel("average rank miss (spots)"); ax1.set_xticks(x, t.index, rotation=45); ax1.set_xlabel("last season's rank (batches of 20)")
ax2 = ax1.twinx(); ax2.plot(x, t["RPI miss"] * 1000, color="black", marker="o", label="RPI miss (×1000, right)")
ax2.plot(x, t["teams within ±0.01 RPI"], color="#1F6FB2", marker="s", label="teams within ±0.01 RPI (right)")
ax2.set_ylabel("RPI miss ×1000 / teams within ±0.01"); h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=8, frameon=False); ax1.set_title("Rank miss vs. RPI miss and crowding")
plt.tight_layout(); plt.savefig(f"{OUT}/eda_miss_vs_crowding.png", dpi=130); plt.show()
print("Correlation across teams: rank miss vs crowding", round(tm[["miss", "crowding"]].corr().iloc[0, 1], 3),
      "| rank miss vs RPI miss", round(tm[["miss", "rpi_miss"]].corr().iloc[0, 1], 3),
      "| rank miss vs RPI miss × crowding", round(np.corrcoef(tm.miss, tm.rpi_miss * tm.crowding)[0, 1], 3))
share = tm.assign(top=tm.prev_rank <= 20).groupby("top").miss.agg(["size", "mean", "sum"])
share["share of all missed spots"] = share["sum"] / share["sum"].sum()
share.index = ["ranked below 20 last season (or new)", "top 20 last season"]
share.round(3)""")

md("""### 11c. What could a batched model gain? (test only, not applied)
To see whether batching is worth building, a simple batch-specific adjustment is tested **out of sample**: within each batch of last season's rank, a straight-line correction of our predicted RPI (optionally using last season's RPI too) is fit on one season and applied to the other, then all teams are re-ranked. Each direction (fit 2025 → test 2026, fit 2026 → test 2025) is scored and averaged. "1 batch" is the same correction for everyone; a straight-line correction applied to everyone cannot reorder teams, so it shows how much of any gain comes from batching itself. Fewer batches with the same accuracy is better (fewer numbers to estimate, less overfitting).""")
code("""def corrected(train, test, k, use_prev):
    def lab(r): return -1 if np.isnan(r) else (0 if k is None else int((r - 1) // k))
    train, test = train.copy(), test.copy()
    train["b"] = [lab(r) for r in train.prev_rank]; test["b"] = [lab(r) for r in test.prev_rank]
    fill = train.prev_rpi.quantile(0.2)
    def X(df): return np.column_stack([np.ones(len(df)), df.pred_rpi] + ([df.prev_rpi.fillna(fill)] if use_prev else []))
    glob = np.linalg.lstsq(X(train), train.actual_rpi, rcond=None)[0]
    adj = test.pred_rpi.values.copy(); n_par = 0
    for b, tb in test.groupby("b"):
        tr = train[train.b == b]
        coef = np.linalg.lstsq(X(tr), tr.actual_rpi, rcond=None)[0] if len(tr) >= X(tr).shape[1] + 3 else glob
        adj[test.b.values == b] = X(tb) @ coef; n_par += X(tb).shape[1]
    new_rank = pd.Series(adj).rank(ascending=False).values
    return np.mean(np.abs(new_rank - test.actual_rank.values)), np.mean(np.abs(adj - test.actual_rpi.values)), n_par

rows = []
for label, k in [("no correction", "none"), ("1 batch (everyone)", None), ("batches of 30", 30), ("batches of 20", 20), ("batches of 10", 10)]:
    for use_prev in ([False] if k == "none" else [False, True]):
        res_ = []
        for tr_yr, te_yr in [(2025, 2026), (2026, 2025)]:
            tr_, te_ = tm[tm.season == tr_yr], tm[tm.season == te_yr]
            if k == "none":
                res_.append((te_.miss.mean(), te_.rpi_miss.mean(), 0))
            else:
                res_.append(corrected(tr_, te_, k, use_prev))
        rows.append({"adjustment": label, "uses last season's RPI too": use_prev, "numbers to estimate": int(np.mean([r[2] for r in res_])),
                     "rank miss (out of sample)": np.mean([r[0] for r in res_]), "RPI miss (out of sample)": np.mean([r[1] for r in res_])})
gain = pd.DataFrame(rows)
gain["vs. no correction (spots)"] = gain["rank miss (out of sample)"] - gain.loc[0, "rank miss (out of sample)"]
gain.round(4)""")


md("""### 11d. Findings
1. **The theory is partly right.** Teams ranked below 20 last season are missed by more (about 47 spots vs. 25 for the top 20) and make up 97% of all missed spots, though that is mostly because 94% of teams are below 20. The miss is **not** worst at the bottom: it peaks for teams ranked roughly 60th–280th last season (about 50–60 spots) and is smallest at both ends (top 20: ~25; bottom 30: ~15).
2. **The miss in spots comes mostly from how crowded the table is, not from a different error in each batch.** The RPI miss is about the same in every batch (0.025–0.036). But around the middle of the table about 35 teams sit within ±0.01 RPI of each other, against about 13 at the top, so the same RPI miss costs about three times as many spots there. RPI miss × crowding explains rank miss with a correlation of 0.90.
3. **There is a pattern in the direction of the misses** (teams that were good last season are predicted a bit too high, weak teams a bit too low, by about 10–30 spots). This is what any imperfect forecast does when results are noisy: the real ranks of teams predicted at the extremes end up closer to the middle. Re-ordering teams by batch does not remove it.
4. **Batching by last season's rank makes out-of-sample predictions worse, and more batches make it worse still:** batches of 30 add about 1 spot of miss, batches of 20 about 2, batches of 10 about 6 (more with last season's RPI added). Each batch has only 20–60 teams per season, so batch-specific weights fit the noise of one season and do not carry over to the next. The fewest batches (one, which is the current model) are the most accurate.
5. **The biggest misses are teams whose seasons swung far from their history** (Weber State 297th → 91st, Texas 14th → 207th, Niagara 255th → 96th). Nothing in last season's results predicts those swings. The information that would (returning players, coaching changes, transfers, recruiting classes) is not in our data, and in-season results (section 10c) cut the miss to about 28 spots by mid-season.""")


md("""### 11e. Before limiting the model to the top 100: how many teams cross that line each year?
If the model only looked at last season's top 100, every team that climbs into the top 100 from below (like Weber State) would be missed. This counts, for each pair of seasons, the teams that stayed in, dropped out and climbed in, where the climbers came from, and how deep a cutoff on last season's rank would have to go to catch 90%, 95% or 100% of next season's top 100.""")
code("""rk = d["ratings"][["season", "team_id", "rpi"]].copy(); rk["rank"] = rk.groupby("season").rpi.rank(ascending=False)
wide = rk.pivot(index="team_id", columns="season", values="rank")
rows = []
for a, b in [(2022, 2023), (2023, 2024), (2024, 2025), (2025, 2026)]:
    p, n = wide[a], wide[b]; tp, tn = p <= 100, n <= 100
    ent, lev = p[~tp & tn], n[tp & ~tn]
    rows.append({"seasons": f"{a} → {b}", "stayed in top 100": int((tp & tn).sum()), "dropped out": int((tp & ~tn).sum()), "climbed in": int((~tp & tn).sum()),
                 "climbers from 101–150": int(((ent > 100) & (ent <= 150)).sum()), "from 151–200": int(((ent > 150) & (ent <= 200)).sum()),
                 "from below 200": int((ent > 200).sum()), "droppers fell below 200": int((lev > 200).sum()),
                 "last-season rank needed to catch 90%": int(np.nanpercentile(p[tn], 90)), "95%": int(np.nanpercentile(p[tn], 95)),
                 "100%": int(np.nanmax(p[tn])), "moved 100+ spots (any team)": int(((p - n).abs() >= 100).sum())})
churn = pd.DataFrame(rows).set_index("seasons")
churn.loc["average"] = churn.mean().round(1)
display(churn)
# same question with our model's preseason prediction instead of last season's rank
rows = []
for yr in [2025, 2026]:
    t = tm[tm.season == yr]; top = t.actual_rank <= 100
    rows.append({"season": yr, **{f"real top 100 caught if cutoff = predicted rank ≤ {c}": f"{int(((t.pred_rank <= c) & top).sum())} of 100" for c in [100, 125, 150, 175, 200]},
                 "same with last season's rank ≤ 150": f"{int(((t.prev_rank <= 150) & top).sum())} of 100"})
pd.DataFrame(rows).set_index("season")""")
md("""**Reading this:** about 30 of each season's top 100 were not in the previous season's top 100, and 5–9 of them came from below 200th. A cutoff at last season's top 100 would miss about 30% of next season's top 100. To catch 90% the cutoff would have to reach about 165th, and 95% about 210th.

**What this means for "top 100 only":** the RPI itself cannot be limited to 100 teams. OSU's OWP and OOWP come from the records of its opponents and *their* opponents, which run through all ~350 teams, so the season simulation must keep everyone. A top-100 focus can apply to (a) how the model is tuned and judged (accuracy for teams that finish in the top 100) and (b) which teams the dashboard highlights, with a buffer of about the top 175 by predicted rank to catch most climbers.""")


md("""### 11f. Would returning-player data help? A first test
The biggest misses are teams whose seasons swung (section 11d). The usual cause is roster change. As a first test, player season stats from stats.ncaa.org (public repository [NCAAWomensSoccerData](https://github.com/dwillis/NCAAWomensSoccerData), MIT license, Matt Waite and Derek Willis) give, for each team, the **share of last season's starts made by freshmen, sophomores and juniors**, a simple stand-in for how much of the team returns. It ignores transfers and fifth-year players, so it understates the real signal.

Complete seasons in that repository: 2021–2024 (2025 is nearly empty and 2026 stops in September), so the test covers the changes into 2023 and 2024.""")
code("""from rapidfuzz import process, fuzz
PS = {y: pd.read_csv(f"data/external/ncaa_womens_soccer_playerstats_{y}.csv", low_memory=False) for y in [2021, 2022, 2023, 2024]}
alias = {}
for _, t in d["teams"].iterrows():
    for n in [t.team_name] + str(t.other_names).split(";"):
        n = n.strip()
        if n and n != "nan": alias[n] = t.team_id
keys = list(alias)
def match(stats_name):          # stats.ncaa.org names carry the mascot ("Ohio St. Buckeyes"): try shorter prefixes
    w, best = stats_name.split(), None
    for k in range(len(w), 0, -1):
        m = process.extractOne(" ".join(w[:k]), keys, scorer=fuzz.ratio)
        if m and (best is None or m[1] > best[1]): best = m
    return alias[best[0]], best[1]
names_ps = sorted(set().union(*[set(p.team) for p in PS.values()]))
mt = pd.DataFrame([(n, *match(n)) for n in names_ps], columns=["stats_name", "team_id", "score"])
ok = mt[mt.score >= 90].set_index("stats_name").team_id
print(f"stats.ncaa.org team names: {len(mt)}; matched to our teams with score ≥ 90: {len(ok)}")
rows = []
for y in [2022, 2023]:
    p = PS[y].assign(team_id=lambda x: x.team.map(ok)).dropna(subset=["team_id"])
    p["starts"] = pd.to_numeric(p.gs, errors="coerce").fillna(0)
    sh = p.groupby("team_id").apply(lambda x: x.loc[x.yr.isin(["Fr", "So", "Jr"]), "starts"].sum() / max(x.starts.sum(), 1), include_groups=False)
    for t, v in sh.items(): rows.append({"season": y + 1, "team_id": t, "returning_starts_share": v})
ret = pd.DataFrame(rows)
parts = []
for yn in [2023, 2024]:
    df = pd.DataFrame({"rating_last": R[yn - 1], "rating_now": R[yn]}).dropna().join(ret[ret.season == yn].set_index("team_id"), how="inner")
    b_ = np.polyfit(df.rating_last, df.rating_now, 1); df["unexplained_change"] = df.rating_now - np.polyval(b_, df.rating_last)
    parts.append(df.assign(season=yn))
rs = pd.concat(parts)
r2 = lambda X: 1 - np.sum((rs.rating_now - X @ np.linalg.lstsq(X, rs.rating_now, rcond=None)[0]) ** 2) / np.sum((rs.rating_now - rs.rating_now.mean()) ** 2)
one = np.ones(len(rs))
print(f"Teams × seasons: {len(rs)}.  Correlation of returning share with the change last season's rating does not explain: "
      f"{rs[['returning_starts_share', 'unexplained_change']].corr().iloc[0, 1]:.2f}")
print(f"Share of this season's rating explained: last season's rating only {r2(np.column_stack([one, rs.rating_last])):.3f}; "
      f"+ returning starts {r2(np.column_stack([one, rs.rating_last, rs.returning_starts_share])):.3f}")
rs["returning group"] = pd.qcut(rs.returning_starts_share, 4, labels=["least returning (bottom 25%)", "2nd", "3rd", "most returning (top 25%)"])
rs.groupby("returning group", observed=True).agg(teams=("unexplained_change", "size"), share_of_starts_returning=("returning_starts_share", "mean"),
                                                 unexplained_change_in_goals_per_game=("unexplained_change", "mean")).round(3)""")
md("""**Reading this:** the signal is real but modest. Teams returning the fewest starts do about 0.11 goals per game worse than their history predicts and teams returning the most do slightly better, but this crude version adds only about half a point of explained variance. A better version would count actual minutes (available from 2024), mark fifth-year seniors and add incoming transfers and recruits, which is where most of the remaining swing should be.""")

md("""### 11g. Returning players, measured properly (new workbook tabs)
The outside data is now cleaned and stored in the workbook (tabs **Player Seasons**, **Team Continuity**, **Transfers**, **External Team Map**, added by `scrapers/integrate_external.py`). Unlike 11f, which guessed returners from class year, **Team Continuity** counts the players who actually came back, the share of last season's starts and goals they made, starts lost to graduating seniors, and D-I transfers in and out (found by matching players across teams). This repeats the 11f test with those measures, for the changes into 2023 through 2026 (2022 has no rating from the season before). 2021–2024 player data comes from the NCAA files; 2025–2026 comes from our own scrape of school athletics sites (about 300 and 250 teams). **Test only; the model is not changed.**""")
code("""tc = pd.read_excel(WB, "Team Continuity", header=3); tc["season"] = tc.season.astype(int)
print(f"Team Continuity: {len(tc)} team-seasons ({tc.season.min()}–{tc.season.max()})")
parts = []
for yn in [2023, 2024, 2025, 2026]:
    df = pd.DataFrame({"rating_last": R[yn - 1], "rating_now": R[yn]}).dropna().join(tc[tc.season == yn].set_index("team_id"), how="inner")
    parts.append(df.assign(season=yn))
rs2 = pd.concat(parts)
rs2["net_transfer_starts"] = rs2.transfer_in_starts_last_season - rs2.transfer_out_starts_last_season
def r2_(cols):
    X = np.column_stack([np.ones(len(rs2)), rs2.rating_last] + [rs2[c].fillna(rs2[c].mean()) for c in cols])
    fit = X @ np.linalg.lstsq(X, rs2.rating_now, rcond=None)[0]
    return 1 - np.sum((rs2.rating_now - fit) ** 2) / np.sum((rs2.rating_now - rs2.rating_now.mean()) ** 2)
tests = [("last season's rating only", []), ("+ returning starts share", ["returning_starts_share"]),
         ("+ returning goals share", ["returning_starts_share", "returning_goals_share"]),
         ("+ net transfer starts", ["returning_starts_share", "returning_goals_share", "net_transfer_starts"]),
         ("+ starts lost to seniors", ["returning_starts_share", "returning_goals_share", "net_transfer_starts", "starts_lost_to_seniors_share"])]
cont_test = pd.DataFrame([{"inputs": n, "share of this season's rating explained (R²)": r2_(c)} for n, c in tests])
cont_test["gain vs. rating only"] = cont_test.iloc[:, 1] - cont_test.iloc[0, 1]
display(cont_test.round(4))
by_season = rs2.groupby("season")[["returning_starts_share", "starts_lost_to_seniors_share", "transfers_in_from_D1"]].mean().round(3)
display(by_season)
osu_tc = tc[tc.team_id == rc.OSU_ID][["season", "returning_players", "returning_starts_share", "returning_goals_share",
                                      "starts_lost_to_seniors_share", "transfers_in_from_D1", "transfers_out_to_D1"]]
osu_tc""")
md("""**Reading this:** across 2023–2026 (about 1,200 team-seasons), knowing how much of last season's team actually came back adds about **2.5 points** of explained variance on top of last season's rating (76.4% to 78.9%). Returning starts gives most of that (+1.8). Net transfer starts and starts lost to seniors add the rest.

**Turnover rose in 2025.** The share of starts coming back fell from about 0.63 to 0.51. Starts lost to graduating seniors rose from about 0.26 to 0.36, consistent with the last COVID extra-year players finishing. In 2026 it recovered partway (0.57), while D-I transfers per team kept rising (1.5 → 1.9).

This is still an in-sample check, so read small gains with care. **Not applied yet: the model is unchanged until you decide.** The natural next step is an out-of-sample test with returning-starts and net-transfer features added to the team features.""")


md("""### 11h. Feature test: last season's RPI / rank, and roster continuity
Can new inputs make the preseason prediction better? Each candidate is added to the original three inputs and tested exactly like the model: **train on earlier seasons only, predict 2025 and 2026**, judge on game log loss and the final-rank miss for teams that finished top 100. The code is in `feature_test.py`. **Test only; the model is not changed.**

Candidates, all known before the season:
- **Last season's RPI**, and **last season's rank** (log scale: the gap between 5th and 10th matters more than between 205th and 210th).
- **Eligible starts (and goals) share:** the share of last season's starts (and goals) made by non-seniors, i.e. players who could come back. Known as soon as a season ends, so usable **when the next schedule is built**.
- **Returning starts (preseason roster):** the share of last season's starts made by players on this season's roster. Known in **August**, once rosters are posted. Also tried with D-I transfers in/out and starts lost to seniors.
- **Returning starts (in-season stats):** the same measure built from who actually played. Shown only for comparison: it leaks in-season information (an injured returner counts as gone).""")
code("""import importlib, feature_test as ft
importlib.reload(ft)
rows = []
for name, cols in ft.CANDIDATES.items():
    rows += ft.evaluate(name, cols)
feat_test = pd.DataFrame(rows)
cols_show = ["log loss", "rank miss, top 100", "median miss, top 100", "rank miss, all", "inside 80%, top 100", "buffer catch"]
feat_avg = feat_test.groupby("model", sort=False)[cols_show].mean()
feat_avg["top-100 miss vs. before"] = feat_avg["rank miss, top 100"] - feat_avg.loc["Before: 3 inputs", "rank miss, top 100"]
print("Average of 2025 and 2026 (each predicted from earlier seasons only):")
display(feat_avg.round(3))
display(feat_test.pivot(index="model", columns="season", values="rank miss, top 100").reindex(feat_avg.index).round(1))
print("Teams with the scheduling-time input for 2027 (class known for ≥80% of starts):", len(ft.ELIG[2027]))""")
md("""**Reading this:**
- **Last season's RPI or rank adds nothing.** Once the model has last season's score-based rating, RPI carries no extra information; its weight comes out slightly negative (teams whose RPI ran ahead of their real strength tend to slip back).
- **Roster continuity is the real gain.** (Numbers in this bullet compare against the original 3-input model.) With preseason rosters, the top-100 rank miss falls from about **39 to 36 spots** (typical miss 28 → 25), game log loss improves (0.922 → 0.908), and the 80% ranges hold about 78% of outcomes, up from 74%. It improves both test seasons. Transfers and seniors lost add little on top of returning starts.
- **It is not a leak.** The roster version, built only from information available in August, does as well as the in-season version.
- **Timing matters for scheduling.** Non-conference schedules are built months before rosters are posted. At that point the usable input is the **eligible starts share**, which gives about half the gain (top-100 miss 39 → 38). Adding the matching **goals** share (non-seniors' share of last season's goals) brings it to about 37, the best option available when the schedule is built. The roster version can replace it in August to sharpen the forecast.
- **Coverage:** about 45 teams a season have no scraped roster (non-Sidearm sites, including some top programs) and get the league average for these inputs.

**Applied (model v3):** the model now uses the eligible starts and goals shares (`rc.CONTINUITY_MODE = "eligible"`). In August, once 2027 rosters are scraped, set `rc.CONTINUITY_MODE = "roster"` and re-run the notebook. Last season's RPI / rank were not added.""")

md("""### 11i. Which teams drive the rank miss?
Every team's preseason prediction for 2025 and 2026 (model v3, trained on earlier seasons only) is compared with where it finished, and joined to team traits: last season's rank, conference type, how much its strength really changed, how crowded its part of the RPI table was, roster continuity and coaching changes (`eda_misses.py`).

**Oracle check:** the same seasons are simulated again with every team's *true* end-of-season strength. The miss that is left is luck and schedule, which no preseason model can remove. The difference between the two is the part that comes from not knowing preseason how good teams will be. **EDA only; the model is not changed.**""")
code("""import eda_misses as em
importlib.reload(em)
TM = em.team_table()
tm = TM[TM.actual_rank <= TOP_N].copy()
tm["last season"] = pd.cut(tm.prev_rank.fillna(400), [0, 25, 50, 100, 175, 400], labels=["top 25", "26–50", "51–100", "101–175", "176+ / new"])
tm["finished"] = pd.cut(tm.actual_rank, [0, 10, 25, 50, 75, 100], labels=["1–10", "11–25", "26–50", "51–75", "76–100"])
tm["strength change"] = pd.cut(tm.strength_surprise.abs(), [-.01, .25, .5, 1, 9], labels=["< 0.25 goals", "0.25–0.5", "0.5–1", "> 1 goal"])
tm["crowding"] = pd.qcut(tm["teams_within_0.01_rpi"], 3, labels=["least crowded third", "middle third", "most crowded third"])
tm["conference type"] = np.where(tm.power_conf, "Power (ACC, Big Ten, Big 12, SEC, Big East)", "Other")
tm["head coach"] = np.where(tm.new_coach, "New head coach", "Same head coach")
def grp(col):
    g = tm.groupby(col, observed=True).agg(teams=("miss", "size"), avg_miss=("miss", "mean"), median_miss=("miss", "median"),
                                           within_10=("miss", lambda x: (x <= 10).mean()), oracle_median=("oracle_miss", "median"))
    return g.round(2)
print("Teams that finished top 100, 2025 + 2026:")
print(f"  model:  average miss {tm.miss.mean():.1f}, median {tm.miss.median():.1f}")
print(f"  oracle (true strength known): average miss {tm.oracle_miss.mean():.1f}, median {tm.oracle_miss.median():.1f}")
for col in ["last season", "conference type", "strength change", "finished", "crowding", "head coach"]:
    display(grp(col))""")
code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
ax = axes[0]
for pw, mk, lab in [(True, "o", "Power conference"), (False, "^", "Other conference")]:
    x = tm[tm.power_conf == pw]
    ax.scatter(x.strength_surprise, x.signed, s=22, marker=mk, alpha=0.7, label=lab)
ax.axhline(0, color="grey", lw=1); ax.axvline(0, color="grey", lw=1)
ax.set_xlabel("How much the team's strength changed from last season (goals per game)")
ax.set_ylabel("Predicted rank − actual rank (+ = did better)"); ax.set_title("Big misses are teams that changed a lot"); ax.legend(frameon=False)
ax = axes[1]
g = tm.groupby("last season", observed=True)[["miss", "oracle_miss"]].median()
xs = np.arange(len(g)); ax.bar(xs - 0.2, g.miss, 0.4, label="model", color="#BB0000"); ax.bar(xs + 0.2, g.oracle_miss, 0.4, label="oracle (true strength known)", color="#999999")
ax.set_xticks(xs); ax.set_xticklabels(g.index); ax.set_xlabel("Last season's rank"); ax.set_ylabel("Median rank miss (spots)")
ax.set_title("Top-100 finishers: median miss by last season's rank"); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(f"{OUT}/eda_rank_miss_drivers.png", dpi=130); plt.show()
show_cols = ["season", "team", "conference", "prev_rank", "pred_rank", "actual_rank", "miss", "strength_surprise", "oracle_miss"]
print("Largest misses:"); display(tm.sort_values("miss", ascending=False).head(10)[show_cols].round(2))
print("Smallest misses:"); display(tm.sort_values("miss").head(10)[show_cols].round(2))""")
code("""# Is any miss systematic (fixable)? Check every team on the RPI scale, which has no floor or ceiling.
TM["rpi_signed"] = TM.actual_rpi - TM.pred_rpi
TM["continuity"] = pd.cut(TM.continuity_starts, [0, .55, .7, 1.01], labels=["low", "mid", "high"])
TM["predicted"] = pd.cut(TM.pred_rank, [0, 25, 50, 100, 175, 400], labels=["1–25", "26–50", "51–100", "101–175", "176+"])
print("Actual minus predicted RPI, all teams (0 = no bias):")
display(TM.groupby("predicted", observed=True).rpi_signed.agg(["mean", "median", "size"]).round(4))
display(TM.groupby(["power_conf", "continuity"], observed=True).rpi_signed.agg(["mean", "median", "size"]).round(4))
# test: give continuity k times its fitted weight, each season predicted from earlier seasons only
rows = []
for yr in [2025, 2026]:
    th, _ = rc.fit_composite(*em.stack([s for s in em.FR if s < yr]), drift_sd=em.DRIFT); f = em.FR[yr]["f"]
    for k in [1.0, 1.5, 2.0, 2.5]:
        w = th[:len(rc.FEATURES)].copy(); w[3:5] *= k
        st = pd.Series(f[rc.FEATURES].values @ w, index=f.index)
        lg, sim = em.simulate(yr, st, rc.SIM_THETA(th), em.DRIFT)
        act = em.RPI[yr].reindex(lg.team_ids).values; ract = pd.Series(act).rank(ascending=False).values
        prank = pd.Series(sim["RPI"].mean(0)).rank(ascending=False).values; top = ract <= TOP_N
        rows.append({"continuity weight × k": k, "season": yr, "top-100 avg miss": np.mean(np.abs(prank - ract)[top]),
                     "top-100 median miss": np.median(np.abs(prank - ract)[top])})
display(pd.DataFrame(rows).groupby("continuity weight × k")[["top-100 avg miss", "top-100 median miss"]].mean().round(2))""")
md("""**Reading this:**
- **Most of the miss is not knowing how much teams will change.** With every team's true end-of-season strength, the typical top-100 miss would be about **7 spots** (average about 11). The model's typical miss is about 25. So about three-quarters of the miss comes from strength changes that last season's results, ratings and roster continuity do not predict. Only the last ~7 spots are luck and schedule.
- **Breakout teams drive it.** Teams that were outside the top 100 the season before are about 31% of top-100 finishers but about **55% of the total miss** (median miss 56). Examples: Weber State 2025 (predicted 295th, finished 91st), Niagara 2026, UNC Wilmington 2025. Their strength jumped by more than a goal per game, which nothing preseason flagged. With true strength known, most of these misses shrink to single digits.
- **The middle of the table is crowded.** Teams that finish 51–100 have about twice as many teams within ±0.01 RPI as the top 50. So a smaller RPI miss still becomes a bigger rank miss (median 37 vs. 15 spots).
- **Low misses: established teams.** Top-100 finishers that were top 50 the season before: median miss **12.5**, 45% within 10 spots. Power-conference teams: median **13.5**. Top-10 finishers: median 9, 65% within 10. These are the teams OSU schedules and competes with for bids, so for them the model is much tighter than the overall 25 suggests.
- **New head coaches** missed more (median 52), but on only 14 top-100 team-seasons; too few to act on.
- **One systematic pattern, not worth fixing.** On the RPI scale there is no bias by predicted rank or conference. Teams with low continuity do finish a bit below prediction (about −0.01 RPI) and high-continuity teams a bit above, so the model under-weights continuity. That is expected from a noisy stand-in (non-senior share vs. who actually returns). Doubling the continuity weight removes the bias, but the top-100 miss barely moves (37.2 → 36.6) and the typical miss gets slightly worse, so the model is left as is. The roster version in August measures continuity directly and should shrink this bias on its own.

**What could shrink the miss further** is information about preseason strength changes: actual 2027 rosters (August), transfer quality, and recruiting class rankings. During the season, results do it quickly: the top-100 miss falls to about 22 spots by mid-season (section 10c).""")

md("""### 11j. Can the top 10 be predicted better?
The typical miss for top-10 finishers is about 9 spots. Three checks (**EDA only; the model is not changed**):
1. **Expert comparison:** the United Soccer Coaches preseason poll (released early August; saved in `data/external/preseason_polls.csv`, sources in the file). Coaches know about departures, transfers and recruits. Does the poll call the final RPI top 10 / top 25 better than the model?
2. **Poll as an input:** add the poll to model v3 and test it the usual way (train on earlier seasons, predict 2025 and 2026).
3. **Are the model's probabilities honest?** For P(finish top 10) and P(finish top 25), does a predicted 30% happen about 30% of the time?""")
code("""POLL = pd.read_csv("data/external/preseason_polls.csv"); POLL["pr"] = pd.to_numeric(POLL.poll_rank, errors="coerce")
rows = []
for yr in [2025, 2026]:
    x = TM[TM.season == yr].set_index("team_id"); p = POLL[(POLL.season == yr) & POLL.pr.notna()].set_index("team_id").join(x[["actual_rank"]])
    for k in [10, 25]:
        pp, mm = p[p.pr <= k], x[x.pred_rank <= k]
        rows.append({"season": yr, "group": f"predicted top {k}",
                     "poll: avg miss": (pp.pr - pp.actual_rank).abs().mean(), "poll: median miss": (pp.pr - pp.actual_rank).abs().median(),
                     "poll: finished there": f"{(pp.actual_rank <= k).sum()}/{len(pp)}",
                     "model: avg miss": mm.miss.mean(), "model: median miss": mm.miss.median(),
                     "model: finished there": f"{(mm.actual_rank <= k).sum()}/{len(mm)}"})
display(pd.DataFrame(rows).round(1))

# 2. poll as an extra input
_orig = ft.features
def _with_poll(s):
    f = _orig(s); p = POLL[POLL.season == s].set_index("team_id")
    f["poll_score"] = pd.Series(np.where(p.pr.notna(), 26 - p.pr, 0.5), index=p.index).reindex(f.index).fillna(0) / 25
    return f
ft.features = _with_poll
V3 = ft.BASE + ["elig_continuity_starts", "elig_continuity_goals"]
pr = pd.DataFrame(ft.evaluate("model v3", V3) + ft.evaluate("model v3 + preseason poll", V3 + ["poll_score"]))
ft.features = _orig
display(pr.groupby("model", sort=False)[["log loss", "rank miss, top 100", "median miss, top 100"]].mean().round(3))
print("poll weight by test season:", [round(float(w["poll_score"]), 3) for w in pr[pr.model.str.contains("poll")].weights])

# 3. calibration of P(top 10) and P(top 25)
cal = []
for yr in [2025, 2026]:
    th, _ = rc.fit_composite(*em.stack([s for s in em.FR if s < yr]), drift_sd=em.DRIFT)
    lg, sim = em.simulate(yr, rc.composite_strength(th, em.FR[yr]["f"]), rc.SIM_THETA(th), em.DRIFT)
    ract = em.RPI[yr].reindex(lg.team_ids).rank(ascending=False).values
    for k in [10, 25]:
        cal.append(pd.DataFrame({"k": k, "p": (sim["rank"] <= k).mean(0), "hit": (ract <= k).astype(int)}))
cal = pd.concat(cal)
for k in [10, 25]:
    c = cal[(cal.k == k) & (cal.p > 0.005)].copy(); c["predicted chance"] = pd.cut(c.p, [0, .05, .15, .3, .5, .7, 1])
    t = c.groupby("predicted chance", observed=True).agg(teams=("hit", "size"), predicted=("p", "mean"), actually_happened=("hit", "mean")).round(3)
    a = cal[cal.k == k]
    print(f"P(finish top {k}), 2025 + 2026. Brier {np.mean((a.p - a.hit) ** 2):.4f} vs. {np.mean((a.hit.mean() - a.hit) ** 2):.4f} for a no-skill guess")
    display(t)""")
md("""**Reading this:**
- **The top 10 cannot be called much better before the season, by anyone.** The coaches' poll got 4 of its top 10 into the final RPI top 10 in both seasons, and its average miss was larger than the model's (e.g. 20 vs. 8 spots for the 2026 top 10). Added to the model, the poll changes nothing (top-100 miss 37.2 → 37.2), and its weight comes out negative: coaches overrate the teams they rank compared with what the ratings already say.
- **Why:** the RPI gap between #1 and #10 (about 0.05–0.07) is about the size of a typical preseason RPI miss for a top team (about 0.045). Elite teams change by up to a goal per game from one year to the next (UNC 28th → 1st in 2026; Arkansas 3rd → 37th in 2025), and nothing before the season shows it.
- **The model's probabilities are honest.** When it gives a team a 38% chance of a top-10 finish, 40% of those teams made it. For top 25, predicted and actual line up from 2% to 79%. So a team "predicted 10th" should be read as "about a 30–40% chance of top 10, about a 75% chance of top 25", not as a promise.
- **For OSU's decisions the exact rank of a top opponent matters little.** #1 and #10 differ by about 0.1 in win %; as one of about 18 opponents that moves OSU's RPI by about 0.004, worth 1–2 of OSU's rank spots. The optimizer works with expected win % and OWP over all simulated seasons, so this uncertainty is already priced in.

**What to do with it:** show ranks as ranges and chances (P(top 10), P(top 25), P(at-large)) in the dashboard rather than single numbers, and re-run with real results as the season goes (`simulate_league(..., known=...)`): the miss shrinks quickly once games are played (section 10c).""")

md("""## 12. Save outputs for the optimizer and dashboard""")
code("""pred.to_csv(f"{OUT}/game_predictions.csv", index=False)
opp27.to_csv(f"{OUT}/opponent_2027_projection.csv", index=False)
osu_pred.to_csv(f"{OUT}/osu_2027_prediction.csv", index=False)
bt.to_csv(f"{OUT}/backtest.csv", index=False)
pd.concat(rank_probs).to_csv(f"{OUT}/rank_probabilities_2027.csv", index=False); pd.DataFrame(rank_heads).to_csv(f"{OUT}/rank_summary_2027.csv", index=False); osu_dist.to_csv(f"{OUT}/osu_rank_probabilities_2027.csv", index=False); rank_cal.to_csv(f"{OUT}/accuracy_rank_probabilities.csv", index=False);
acc_match.to_csv(f"{OUT}/accuracy_per_match.csv"); acc_season.to_csv(f"{OUT}/accuracy_end_of_season.csv"); acc_season_avg.to_csv(f"{OUT}/accuracy_end_of_season_avg.csv"); cont_test.to_csv(f"{OUT}/eda_team_continuity_test.csv", index=False); feat_test.drop(columns="weights").to_csv(f"{OUT}/feature_test.csv", index=False); TM.to_csv(f"{OUT}/eda_team_misses.csv", index=False); acc_inseason.to_csv(f"{OUT}/accuracy_through_season.csv", index=False)
tm.to_csv(f"{OUT}/eda_rank_miss_by_team.csv", index=False); churn.to_csv(f"{OUT}/eda_top100_churn.csv"); gain.to_csv(f"{OUT}/eda_batch_correction_test.csv", index=False)
for k_, t_ in BT.items(): t_.to_csv(f"{OUT}/eda_miss_by_prev_rank_batch{k_}.csv")
vs_base.to_csv(f"{OUT}/accuracy_vs_sameasbefore.csv", index=False); vs_paired.to_csv(f"{OUT}/accuracy_vs_sameasbefore_paired.csv", index=False)
ex_tbl.to_csv(f"{OUT}/example_schedules.csv", index=False)
pd.DataFrame({s: R[s] for s in range(2022, 2027)}).rename_axis("team_id").to_csv(f"{OUT}/team_ratings.csv")
F27.assign(strength_2027=STR27).to_csv(f"{OUT}/team_features_2027.csv")
params = {"model": "score ratings v2", "weights": W, "drift_sd": DRIFT, "rank_sd": RANK_SD, "ridge_penalty": LAM, "goal_cap": CAP,
          "scenarios": {k: {"osu_strength": SCEN[k], **base_sims[k], "conf_rpi_total": base_sims[k]["G_conf"] * base_sims[k]["rpi_conf_mean"]} for k in SCEN},
          "default_slots": N_SLOTS, "template_season": 2026, "selection_bands": BANDS.to_dict(orient="records"),
          "test_2026_log_loss": score["log loss"].round(4).to_dict(), "judge_on_top_n": TOP_N, "tracking_buffer_pred_rank": BUFFER}
json.dump(params, open(f"{OUT}/model_params.json", "w"), indent=1)
print("Saved to outputs/: game_predictions.csv, osu_2027_prediction.csv, opponent_2027_projection.csv, team_ratings.csv,",
      "team_features_2027.csv, backtest.csv, example_schedules.csv, model_params.json, calibration_2026.png, osu_rank_distribution.png")""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "01_prediction_model.ipynb")
print("written")
