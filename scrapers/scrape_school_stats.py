"""Scrape season player stats (games played, games started, minutes, goals, assists) from each school's
Sidearm stats page: {site}/sports/womens-soccer/stats/{season}

This fills 2025 and 2026, which the public NCAA player-stats files (2021-2024) don't cover. Output has the
same columns as raw/ncaa_player_stats so the integration script can stack them.

Output: raw/school_stats/playerstats_{season}.csv
Usage:  python scrape_school_stats.py --seasons 2025 2026 [--teams D212]
"""
from __future__ import annotations
import argparse, re
from io import StringIO
import pandas as pd
from common import fetch, clean, HERE, run_parallel
from scrape_rosters import merge_keep_failed

OUT = HERE / "raw" / "school_stats"; OUT.mkdir(parents=True, exist_ok=True)
WANT = {"gp": ["gp"], "gs": ["gs"], "minutes": ["min", "mins", "minutes"], "goals": ["g", "goals"],
        "assists": ["a", "ast", "assists"], "points": ["pts", "points"]}


def flatten(t):
    if isinstance(t.columns, pd.MultiIndex):
        t.columns = [c[-1] for c in t.columns]
    t.columns = [clean(c).lower() for c in t.columns]
    return t


def player_table(html):
    """Pick the individual field-player table: has a player column plus GP and GS."""
    try:
        tables = [flatten(t) for t in pd.read_html(StringIO(html), flavor="lxml")]
    except Exception:
        return None
    for t in tables:
        name = next((c for c in t.columns if c in ("player", "name")), None)
        if name and "gp" in t.columns and "gs" in t.columns and len(t) >= 8:
            t = t[t[name].notna()]
            out = pd.DataFrame({"full_name": t[name].astype(str).map(clean)})
            for k, opts in WANT.items():
                col = next((c for c in opts if c in t.columns), None)
                out[k] = pd.to_numeric(t[col], errors="coerce") if col else pd.NA
            num = next((c for c in t.columns if c in ("#", "no", "no.")), None)
            out["number"] = t[num] if num else pd.NA
            if num:
                out = out[~t[num].astype(str).str.contains("total|opponent", case=False)]
            # drop totals / opponent rows
            out = out[~out.full_name.str.contains(r"^(?:total|totals|opponents?|team)\b", case=False, regex=True)]
            # Sidearm often prints "12 Last, First" in one cell
            out["full_name"] = out.full_name.str.replace(r"^\d+\s+", "", regex=True)
            out = out[(out.full_name.str.len() > 2) & out.gp.notna()]       # drop Total / Opponents footer rows
            out["full_name"] = out.full_name.map(lambda s: " ".join(reversed([x.strip() for x in s.split(",", 1)])) if "," in s else s)
            return out
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="+", type=int, default=[2025, 2026])
    ap.add_argument("--teams", nargs="*")
    ap.add_argument("--merge", action="store_true",
                    help="keep each failed team's existing rows instead of dropping them (used by the daily run)")
    a = ap.parse_args()
    sites = pd.read_csv(HERE / "team_sites.csv")
    if a.teams:
        sites = sites[sites.team_id.isin(a.teams)]
    fails = []
    for season in a.seasons:
        rows, ok = [], set()
        active = sites[sites.seasons_division_I.astype(str).str.contains(str(season))] if season <= 2026 else sites
        teams = list(active.itertuples())

        def one(t):
            url = t.stats_url_pattern.format(season=season)
            try:
                html = fetch(url)
                return url, (player_table(html) if html else None)
            except Exception:                           # one odd page never stops the run
                return url, None

        for i, (t, (url, tab)) in enumerate(zip(teams, run_parallel(one, teams)), 1):
            print(f"[{season}] {i}/{len(teams)} {t.team_name}: {0 if tab is None else len(tab)} players")
            if tab is None:
                fails.append({"team_id": t.team_id, "season": season, "url": url}); continue
            tab.insert(0, "team_id", t.team_id); tab.insert(1, "season", season)
            tab["source_url"] = url
            rows.append(tab); ok.add(t.team_id)
        if not rows:
            print(f"[{season}] no stats found -> file left as it was")
            continue
        out = pd.concat(rows)
        if a.merge:
            out = merge_keep_failed(OUT / f"playerstats_{season}.csv", out, ok)
        out.to_csv(OUT / f"playerstats_{season}.csv", index=False)
    pd.DataFrame(fails).to_csv(HERE / "logs" / "stats_failures.csv", index=False)
    print(f"Done. {len(fails)} team-seasons failed -> logs/stats_failures.csv")


if __name__ == "__main__":
    main()
