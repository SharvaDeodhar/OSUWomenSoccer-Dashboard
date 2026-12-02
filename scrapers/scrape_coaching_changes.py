"""Cross-check for coaching changes using Wikipedia's public API (not page scraping).

Main source of coaching changes is the rosters: integrate_external.py flags a change when a team's head
coach differs from the season before. This script pulls the "Coaching changes" table from Wikipedia's
season pages (e.g. "2025 NCAA Division I women's soccer season"), when the page has one, so the two can
be compared.

Output: raw/coaching/wikipedia_coaching_changes_{season}.csv
Usage:  python scrape_coaching_changes.py --seasons 2023 2024 2025 2026
"""
from __future__ import annotations
import argparse, json
from io import StringIO
import pandas as pd
from common import fetch, clean, HERE, log

OUT = HERE / "raw" / "coaching"; OUT.mkdir(parents=True, exist_ok=True)
API = "https://en.wikipedia.org/w/api.php?action=parse&format=json&prop=text&redirects=1&page={page}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="+", type=int, default=[2023, 2024, 2025, 2026])
    a = ap.parse_args()
    for season in a.seasons:
        page = f"{season}_NCAA_Division_I_women%27s_soccer_season"
        raw = fetch(API.format(page=page))
        if not raw:
            print(season, "page not available"); continue
        html = json.loads(raw).get("parse", {}).get("text", {}).get("*", "")
        found = []
        for t in pd.read_html(StringIO(html)) if html else []:
            cols = [clean(c).lower() for c in (t.columns.get_level_values(-1) if hasattr(t.columns, "levels") else t.columns)]
            t.columns = cols
            if any("former" in c or "outgoing" in c for c in cols) and any("new" in c or "incoming" in c or "replacement" in c for c in cols):
                found.append(t)
        if not found:
            log("no_coaching_table", season=season); print(season, "no coaching-changes table on the page"); continue
        df = pd.concat(found, ignore_index=True)
        df.insert(0, "season", season)
        df["source_url"] = f"https://en.wikipedia.org/wiki/{page}"
        df.to_csv(OUT / f"wikipedia_coaching_changes_{season}.csv", index=False)
        print(season, len(df), "rows")


if __name__ == "__main__":
    main()
