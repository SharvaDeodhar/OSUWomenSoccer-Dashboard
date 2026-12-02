"""Daily data refresh: scrape only the most recent information, and rebuild only if something changed.

What it scrapes
- Rosters for the current season (the calendar year: in Jan-Jul that is the coming fall, posted over the summer).
- Player stats for the current season, Aug-Dec only (stats do not change out of season).
- Older seasons are never re-scraped: they no longer change.
Teams whose page fails today keep their last good data (--merge), so a bad day never erases anything.

What it does after
- Compares each team's rows before and after. If nothing changed: stops (nothing to commit, no email).
- With --rebuild and something changed: re-adds the data to the workbook (integrate_external.py) and re-runs the
  prediction model (01_prediction_model.ipynb), so the dashboard's predictions use the new data.
- Writes a short report to logs/daily_summary.md (used for the email) and, on GitHub Actions, sets the step
  output changed=true/false.

Fails (exit code 1, so you get a failure email) if a scraper crashes, or if more than half of the teams that had
data before could not be read today (a sign the sites are blocking us or changed their pages).

Usage:  python scrapers/daily_update.py [--rebuild] [--date 2026-12-02]
"""
from __future__ import annotations
import argparse, datetime as dt, os, subprocess, sys, time
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = HERE / "raw"
SUMMARY = HERE / "logs" / "daily_summary.md"
BLOCKED_SHARE = 0.5          # fail the run if more than this share of previously-readable teams fail today


def team_rows(path: Path) -> dict[str, tuple]:
    """team_id -> that team's rows (as text), for comparing before and after."""
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if df.empty or "team_id" not in df:
        return {}
    return {tid: tuple(map(tuple, g.drop(columns=["source_url", "parser"], errors="ignore").values))
            for tid, g in df.groupby("team_id", sort=False)}


def failures(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
        return df if "team_id" in df else pd.DataFrame(columns=["team_id"])
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame(columns=["team_id"])


def run(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=HERE, check=True)


def predicted_ranks() -> pd.Series:
    """Every team's predicted 2027 RPI rank from the model (D212 = Ohio State)."""
    f = ROOT / "outputs" / "rank_summary_2027.csv"
    return pd.read_csv(f).set_index("team_id").predicted_rank if f.exists() else pd.Series(dtype=int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="if data changed, update the workbook and re-run the model")
    ap.add_argument("--date", help="pretend today is this date (YYYY-MM-DD), for testing")
    a = ap.parse_args()
    today = dt.date.fromisoformat(a.date) if a.date else dt.date.today()
    season = today.year
    in_season = 8 <= today.month <= 12
    names = pd.read_csv(HERE / "team_sites.csv").set_index("team_id").team_name
    started = time.time()

    files = {("Rosters", season): RAW / "rosters" / f"players_{season}.csv",
             ("Coaching staffs", season): RAW / "rosters" / f"coaches_{season}.csv"}
    if in_season:
        files[("Player stats", season)] = RAW / "school_stats" / f"playerstats_{season}.csv"
    before = {k: team_rows(p) for k, p in files.items()}

    py = sys.executable
    run([py, "-u", "scrape_rosters.py", "--seasons", str(season), "--merge"])
    roster_fails = failures(HERE / "logs" / "roster_failures.csv")
    stats_fails = pd.DataFrame(columns=["team_id"])
    if in_season:
        run([py, "-u", "scrape_school_stats.py", "--seasons", str(season), "--merge"])
        stats_fails = failures(HERE / "logs" / "stats_failures.csv")
    after = {k: team_rows(p) for k, p in files.items()}

    # ---- what changed
    lines, changed_any, problems = [], False, []
    for (label, s), p in files.items():
        b, n = before[(label, s)], after[(label, s)]
        new_teams = [t for t in n if t not in b]
        changed = [t for t in n if t in b and n[t] != b[t]]
        if new_teams or changed:
            changed_any = True
        show = lambda ts: ", ".join(names.get(t, t) for t in ts[:8]) + (f" and {len(ts) - 8} more" if len(ts) > 8 else "")
        lines.append(f"- **{label} {s}:** {len(n)} teams on file"
                     + (f"; {len(changed)} changed ({show(changed)})" if changed else "")
                     + (f"; {len(new_teams)} new ({show(new_teams)})" if new_teams else "")
                     + ("" if changed or new_teams else "; no changes"))
    for label, fails, key in (("Rosters", roster_fails, ("Rosters", season)), ("Player stats", stats_fails, ("Player stats", season))):
        had = set(before.get(key, {}))
        if not had:
            continue
        lost = had & set(fails.team_id)
        share = len(lost) / len(had)
        lines.append(f"- {label}: {len(lost)} of {len(had)} teams with data could not be read today (they keep their last data)")
        if share > BLOCKED_SHARE:
            problems.append(f"{label}: {share:.0%} of teams that had data could not be read. The sites may be blocking "
                            f"GitHub's servers or have changed their pages.")

    ranks_before, rebuilt = predicted_ranks(), False
    if changed_any and a.rebuild and not problems:
        run([py, "-u", "integrate_external.py", str(ROOT / "data" / "RPI_Model_Data_v2.xlsx")])
        print("\n$ jupyter nbconvert --execute 01_prediction_model.ipynb", flush=True)
        subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        "--ExecutePreprocessor.timeout=3600", "01_prediction_model.ipynb"], cwd=ROOT, check=True)
        rebuilt = True
    ranks_after = predicted_ranks()

    mins = (time.time() - started) / 60
    head = ("❌ Failed" if problems else "✅ Success: new data" if changed_any else "✅ Success: no changes")
    report = [f"### Daily data refresh, {today:%a %b %d, %Y}: {head}", "", *lines]
    if problems:
        report += ["", "**Problem:** " + " ".join(problems), "Nothing was rebuilt; yesterday's data and predictions are unchanged."]
    elif rebuilt:
        report += ["", "Workbook updated and prediction model re-run."]
        moved = (ranks_after - ranks_before.reindex(ranks_after.index)).dropna()
        moved = moved[moved != 0]
        report.append(f"Predicted 2027 RPI ranks changed for {len(moved)} teams." if len(moved) else "No team's predicted 2027 RPI rank changed.")
        if "D212" in ranks_after.index and "D212" in ranks_before.index:
            b, n = int(ranks_before["D212"]), int(ranks_after["D212"])
            report.append(f"Ohio State's baseline prediction (before the optimizer picks non-conference games): "
                          + (f"#{b} → #{n}." if b != n else f"#{n}, unchanged."))
    elif changed_any:
        report += ["", "Raw data updated (run without --rebuild, so the workbook and model were not updated)."]
    report += ["", f"Run time: {mins:.0f} min."]
    SUMMARY.parent.mkdir(exist_ok=True)
    SUMMARY.write_text("\n".join(report) + "\n")
    print("\n" + "\n".join(report))

    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"changed={'true' if changed_any and not problems else 'false'}\n")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
