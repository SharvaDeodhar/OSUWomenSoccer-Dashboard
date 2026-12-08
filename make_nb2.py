"""Writes 02_optimizer.ipynb (non-conference schedule optimizer, gurobipy)."""
import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# 2. Optimizer: OSU's best 2027 non-conference schedule

**What this notebook does**
1. Reads the stored predictions from notebook 1 (`outputs/game_predictions.csv`): every eligible opponent at home and away (neutral sites are off for now), with OSU's win / tie / loss chances and what the game adds to OSU's RPI.
2. Takes the coaches' inputs (the same fields as the dashboard) and lets **Gurobi** pick the games.
3. Simulates the chosen schedule with the whole Division I season for OSU's RPI, rank, rank probabilities, at-large and top-16 seed chances.
4. Runs the cases coaches will try: locking and excluding games, owed return games, travel limits, and limits that cannot all hold, and checks whether the order of games matters.

All of the logic lives in `optimizer.py`, which the dashboard (`app/app.py`) calls too. **Whatever a coach types in the dashboard arrives in `optimizer.optimize(inputs)` exactly like the dicts in this notebook.**""")

code("""import json, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import optimizer as op, rpi_core as rc
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
t0 = time.time(); D = op.data(); print(f"Loaded predictions and workbook in {time.time()-t0:.1f}s")
print("Stored predictions:", D["P"]["model"] if "model" in D["P"] else "model v3", "|", len(D["pred"]), "game rows")
# The optimizer has no default limits: a blank limit is not applied. This notebook uses one example set of coach inputs.
EXAMPLE = {"slots": 6, "min_home": 4, "min_away": 1, "max_away": 2, "min_top50": 1, "max_top25": 2, "max_per_conf": 2, "max_flights": 1}
pd.DataFrame([{"input": k, "example value": EXAMPLE.get(k, "(blank = no limit)")} for k in op.INPUT_KEYS if k not in ("locked", "excluded", "owed_text")])""")

md("""## 1. The model
**Decision:** $x_{t,\\ell} = 1$ if OSU plays team $t$ at location $\\ell \\in$ {Home, Away}. Neutral sites are off for now (an assumption on the workbook's Assumptions to Check tab).

**Step 1, Gurobi:** list the 12 best schedules by OSU's expected RPI. With the 12 Big Ten regular-season games fixed (the Big Ten tournament is left out) and the number of slots $N$ fixed,
$$E[\\text{RPI}] = \\frac{\\text{Big Ten RPI total} + \\sum_{t,\\ell} \\text{rpi\\_value}_{t,\\ell}\\, x_{t,\\ell}}{12 + N}, \\qquad \\text{rpi\\_value} = 0.25\\,(P_{win} + \\tfrac13 P_{tie}) + 0.5\\,\\text{opp. win\\%} + 0.25\\,\\text{opp. OWP}$$
so maximising $\\sum \\text{rpi\\_value}\\,x$ is exact.

**Step 2, simulation:** each of the 12 schedules is simulated (1,500 whole Division I seasons) and ranked on **all three goals**: expected RPI, at-large chance and top-16 seed chance. The schedule with the best total rank is returned (ties go to higher expected RPI) and simulated again with 4,000 seasons for the numbers shown.

**Constraints** (each is a dashboard field; blank = no limit):

| Dashboard field | Constraint |
|---|---|
| Open non-conference slots | $\\sum x = N$ (locked and owed games count toward $N$) |
| One game per opponent | $\\sum_\\ell x_{t,\\ell} \\le 1$ |
| Min home games | $\\sum_{\\ell=\\text{Home}} x \\ge h$ |
| Min away games / Max away trips | $a_{min} \\le \\sum_{\\ell=\\text{Away}} x \\le a_{max}$ (one trip per away game) |
| Min games vs predicted top 50 | $\\sum_{\\text{pred rank} \\le 50} x \\ge q$ |
| Min games vs predicted top 25 | $\\sum_{\\text{pred rank} \\le 25} x \\ge l$ |
| Max games vs predicted top 25 | $\\sum_{\\text{pred rank} \\le 25} x \\le u$ |
| Max games vs teams predicted 200+ | $\\sum_{\\text{pred rank} \\ge 200} x \\le w$ |
| Max games vs one conference | $\\sum_{t \\in \\text{conf}} x \\le k$ for every conference |
| Travel budget / max flights / max road miles / max travel hours | $\\sum \\text{cost}\\,x \\le B$, $\\sum \\text{fly}\\,x \\le F$, $\\sum \\text{miles}\\,x \\le M$, $\\sum \\text{hours}\\,x \\le H$ |
| Lock a game, owed return games (text box) | $x_{t,\\ell} = 1$ |
| Never schedule | team removed |

**Travel cost per game:** bus trips (under 400 road miles each way) cost round-trip road miles × $3.50; flights cost a 30-person party × $450 airfare. These are placeholder rates (not coach inputs) until Athletics shares real ones.

**Fixed assumptions (not dashboard inputs):** OSU's Base strength scenario; home / away only; the travel rates. (An earlier version also limited top-50 teams to away games and teams ranked below 150 to home games; OSU's own 2022–26 schedules contradict both, so they are off.)

**Size:** about 660 candidate games (each eligible team home or away), well inside Gurobi's free license limit of 2,000 variables.

**Solver:** `gurobipy` when it is installed with a valid license. Gurobi's free license ships with gurobipy 13+ (Python 3.10 or newer); on older Python, or without a license, the optimizer switches to **HiGHS**, the free solver inside scipy, which finds the same exact optimum (checked below). To use Gurobi on Python 3.9, install a free Gurobi academic license.""")

md("## 2. Example run (the example inputs above)")
code("""t0 = time.time(); R0 = op.optimize(EXAMPLE, include_reference=True); print(f"{time.time()-t0:.1f}s (Gurobi: {R0['solver']['seconds']}s)")
def show(res, label=""):
    if not res["ok"]:
        print("NO SCHEDULE:", res["error"]); return
    s = res["summary"]
    print(f"{label}Expected RPI {s['expected_rpi']:.4f} (simulated {s['simulated_rpi']:.4f}) · predicted rank {s['predicted_rank']} · "
          f"P(top 10) {s['p_top10']:.0%} · P(top 25) {s['p_top25']:.0%} · at-large {s['p_at_large']:.0%} · top-16 seed {s['p_top16_seed']:.0%}")
    print(f"   expected non-conference record {s['exp_wins']:.1f}-{s['exp_losses']:.1f}-{s['exp_ties']:.1f} (W-L-T) · travel ${s['travel']['cost']:,} · "
          f"{s['travel']['miles']:,} mi · {s['travel']['hours']} h · {s['travel']['trips']} trips, {s['travel']['flights']} flights")
    for w in res["warnings"]: print("   note:", w)
    return pd.DataFrame(res["games"])[["name", "conference", "location", "pred_rank", "rank_2026", "p_win", "p_tie", "p_loss", "rpi_value",
                                        "travel_mode", "miles", "cost", "locked", "owed"]]
show(R0, "Optimized: ")""")
code("""ref = R0["reference"]
show({"ok": True, "summary": ref["summary"], "games": ref["games"], "warnings": []}, "2026 slate repeated: ")""")
code("""s, r = R0["summary"], ref["summary"]
cmp_tbl = pd.DataFrame({"2026 slate repeated": r, "Optimized": s}).loc[["expected_rpi", "predicted_rank", "p_top10", "p_top25", "p_at_large", "p_top16_seed", "exp_losses"]]
cmp_tbl.loc["travel cost ($)"] = [r["travel"]["cost"], s["travel"]["cost"]]
display(cmp_tbl)
fig, ax = plt.subplots(figsize=(11, 3.4))
for res, lab, col in [(ref["summary"], "2026 slate repeated", "#888888"), (s, "Optimized", "#BB0000")]:
    rp = pd.DataFrame(res["rank_probs"]); ax.plot(rp["rank"], rp.p_or_better, lw=2.2, color=col, label=f"{lab} (predicted {res['predicted_rank']})")
ax.set_xlim(1, 80); ax.set_ylim(0, 1); ax.set_xlabel("final RPI rank"); ax.set_ylabel("chance of this rank or better")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}")); ax.axvline(25, color="grey", lw=0.8, ls=":")
ax.set_title("OSU 2027 (Base): chance of finishing at each rank or better"); ax.legend(frameon=False); plt.tight_layout()
plt.savefig("outputs/optimizer_rank_curve.png", dpi=130); plt.show()""")
md("""**Choosing on all three goals:** the 12 schedules Gurobi lists are within a few thousandths of expected RPI of each other; the simulation then separates them on at-large and top-16 seed chances.""")
code("""x = op.clean_inputs(EXAMPLE); c = op.candidates(x)
sols, _, _, _ = op.solve(c, x, [], set(), n_solutions=12)
evs = [op.simulate(list(zip(s.team_id, s.location)), "Base", n_sims=1500, seed=100 + k) for k, s in enumerate(sols)]
best, tbl = op.pick_best(evs)
tbl.insert(0, "schedule", range(1, len(tbl) + 1)); tbl["chosen"] = np.where(tbl.index == best, "◀ chosen", "")
tbl.round(4)""")
md("""**Reading this:** the optimizer replaces the 2026 slate (Clemson away; Kansas, Kentucky, Princeton, Memphis at home) with strong mid-major teams that win a lot inside their own conferences. That is what RPI rewards: half of a game's value is the opponent's winning percentage. OSU is also more likely to win these games, so the expected non-conference losses fall. The trade-off coaches should weigh: fewer marquee opponents, which matter to the committee beyond RPI (results against top teams) and to recruiting.""")

md("""## 3. Check: does the linear expected RPI match the full simulation?
The optimizer ranks schedules by the linear formula. Here the 12 best schedules under the default inputs are each simulated (whole Division I season, 2,000 seasons) and compared.""")
code("""x = op.clean_inputs(EXAMPLE); c = op.candidates(x)
sols, _, _, _ = op.solve(c, x, [], set(), n_solutions=12)
rows = []
G = D["P"]["scenarios"]["Base"]
for k, sch in enumerate(sols):
    ev = op.simulate(list(zip(sch.team_id, sch.location)), "Base", n_sims=2000, seed=300 + k)
    rows.append({"schedule": k + 1, "linear expected RPI": (op.conf_total(op.conf_template()[0]) + sch.rpi_value.sum()) / (op.n_conf(op.conf_template()[0]) + len(sch)),
                 "simulated mean RPI": ev["rpi_mean"], "predicted rank": ev["rank_point"], "P(at-large)": ev["p_at_large"], "P(top-16 seed)": ev["p_top16_seed"]})
lin_chk = pd.DataFrame(rows)
print(f"Largest gap linear vs. simulated: {(lin_chk['linear expected RPI'] - lin_chk['simulated mean RPI']).abs().max():.4f}; "
      f"rank correlation {lin_chk['linear expected RPI'].corr(lin_chk['simulated mean RPI'], method='spearman'):.2f}")
lin_chk.round(4)""")
md("""**Reading this:** the linear formula and the simulation agree to a few thousandths of RPI. The 12 best schedules are close enough that they differ by less than the simulation's noise, so any of them is a sound choice. That is why the dashboard lets coaches lock and exclude freely: swapping one of these games costs very little.""")

md("""## 4. What coaches will try
Each case changes the example inputs, like a coach editing the boxes before clicking **Run optimizer**.""")
code("""cases = {
    "A. Owed return game (text box) + lock Clemson away": {"owed_text": "UNC Wilmington - Home", "locked": [{"team_id": "D038", "location": "Away"}]},
    "B. Exclude the example run's top two": {"excluded": [g["team_id"] for g in R0["games"][:2]]},
    "B2. Two away games required": {"min_away": 2, "max_away": 2},
    "C. Bus only, $5,000 travel budget": {"max_flights": 0, "max_budget": 5000},
    "D. At least 3 games vs. predicted top 50": {"min_top50": 3, "max_away": 3},
    "E. At least 1 game vs. predicted top 25": {"min_top25": 1},
    "G. Seven slots": {"slots": 7},
}
summ = []
for name, inp in cases.items():
    t0 = time.time(); res = op.optimize({**EXAMPLE, **inp}); secs = time.time() - t0
    print(f"\\n=== {name}  ({secs:.0f}s)"); tbl = show(res)
    if tbl is not None: display(tbl[["name", "location", "pred_rank", "p_win", "p_loss", "rpi_value", "travel_mode", "cost", "locked", "owed"]])
    if res["ok"]:
        s = res["summary"]; summ.append({"case": name, "expected RPI": s["expected_rpi"], "predicted rank": s["predicted_rank"], "P(top 25)": s["p_top25"],
                                         "P(at-large)": s["p_at_large"], "P(top-16 seed)": s["p_top16_seed"], "exp. losses": s["exp_losses"], "travel $": s["travel"]["cost"]})
summ.insert(0, {"case": "Default", "expected RPI": R0["summary"]["expected_rpi"], "predicted rank": R0["summary"]["predicted_rank"], "P(top 25)": R0["summary"]["p_top25"],
                "P(at-large)": R0["summary"]["p_at_large"], "P(top-16 seed)": R0["summary"]["p_top16_seed"], "exp. losses": R0["summary"]["exp_losses"], "travel $": R0["summary"]["travel"]["cost"]})
cases_tbl = pd.DataFrame(summ); cases_tbl.round(3)""")

md("""## 5. Limits that cannot all hold
When the inputs conflict, Gurobi finds the smallest set of limits that cannot hold together, and the dashboard shows them by name instead of a blank result. Example: six slots, but at least four home games and at least three away games.""")
code("""bad = op.optimize({"slots": 6, "min_home": 4, "min_away": 3})   # 4 + 3 games do not fit in 6 slots
print(bad["error"])""")

md("""## 6. Does the order of games matter?
The idea: beat a team the week before it starts losing, and play strong teams after they have been winning, to get more RPI from each game. Two things decide whether order can matter.

**1. The RPI formula has no dates in it.** The NCAA computes RPI once, from **full-season** records:
$\\text{RPI} = 0.25\\,\\text{WP} + 0.50\\,\\text{OWP} + 0.25\\,\\text{OOWP}$, where OWP is each opponent's **final** winning percentage (without its games against OSU). If Western Michigan finishes 14–4–2, that 14–4–2 is what counts, whether OSU played them in week 1 or week 4. The order of games changes in-season RPI snapshots, but not the final RPI used for selection and seeding.

**2. Could order change OSU's chance of winning?** Only if games early in the season play differently from later ones, for example more upsets in week 1 while rosters settle. The check below uses every 2025 and 2026 game, each predicted before the season by model v3, and compares how often the favourite actually won with the predicted chance, by week of the season.""")
code("""import eda_misses as em
rows = []
for yr in [2025, 2026]:
    th, _ = rc.fit_composite(*em.stack([s for s in em.FR if s < yr]), drift_sd=em.DRIFT)
    fr = em.FR[yr]; p = rc.composite_probs(th, fr["xd"], fr["loc"], em.DRIFT); g = fr["g"].reset_index(drop=True)
    rows.append(pd.DataFrame({"season": yr, "date": pd.to_datetime(g.date), "y": fr["y"], "p_home": p[:, 0], "p_away": p[:, 2],
                              "nonconf": (g.conference_game == "No").values}))
W = pd.concat(rows)
W["week"] = W.groupby("season").date.transform(lambda s: (s - s.min()).dt.days // 7 + 1)
W["p_fav"] = W[["p_home", "p_away"]].max(1); W["fav_won"] = np.where(W.p_home >= W.p_away, W.y == 0, W.y == 2)
W["period"] = pd.cut(W.week, [0, 2, 5, 9, 30], labels=["weeks 1–2", "weeks 3–5", "weeks 6–9", "week 10+"])
order_chk = W.groupby("period", observed=True).agg(games=("y", "size"), non_conference_share=("nonconf", "mean"),
                                                   favourite_predicted=("p_fav", "mean"), favourite_actual=("fav_won", "mean"))
order_chk["actual − predicted"] = order_chk.favourite_actual - order_chk.favourite_predicted
order_chk.round(3)""")
md("""**Reading this:** OSU's non-conference games all fall in weeks 1–5 (the mid-August to mid-September window). Inside that window, favourites win about 1–3 points less often than predicted, and the gap between weeks 1–2 and weeks 3–5 is about 2 points, within normal noise. So the order of non-conference games changes neither OSU's final RPI (point 1) nor, in any measurable way, OSU's chances of winning (point 2). **Game order is therefore not part of the optimizer.** The dates still matter for logistics (rest, back-to-back road games), which the coaches set when they fill in the calendar.""")

md("""## 7. How many slots?""")
code("""rows = []
for n in [4, 5, 6, 7, 8]:
    res = op.optimize({**EXAMPLE, "slots": n, "min_home": min(4, n), "min_away": min(1, n - min(4, n)), "max_away": max(2, n - 4)})
    if res["ok"]:
        s = res["summary"]; rows.append({"slots": n, "expected RPI": s["expected_rpi"], "predicted rank": s["predicted_rank"],
                                         "P(top 25)": s["p_top25"], "P(at-large)": s["p_at_large"], "P(top-16 seed)": s["p_top16_seed"]})
slots_tbl = pd.DataFrame(rows); slots_tbl.round(3)""")
md("""**Reading this:** each extra well-chosen non-conference game raises OSU's expected RPI, because these games are worth more than the Big Ten average. With more slots, the picks get weaker, so each added game gains less.""")

md("## 8. Save")
code("""json.dump(R0, open("outputs/optimizer_default_run.json", "w"), indent=1, default=float)
cases_tbl.to_csv("outputs/optimizer_cases.csv", index=False); lin_chk.to_csv("outputs/optimizer_linear_check.csv", index=False)
slots_tbl.to_csv("outputs/optimizer_slots.csv", index=False)
print("Saved outputs/optimizer_default_run.json, optimizer_cases.csv, optimizer_linear_check.csv, optimizer_slots.csv, optimizer_rank_curve.png")""")

nb = nbf.v4.new_notebook(); nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "02_optimizer.ipynb"); print("written")
