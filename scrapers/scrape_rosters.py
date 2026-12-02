"""Scrape women's soccer rosters (players + coaching staff) from each school's athletics site.

Most D-I schools run Sidearm Sports sites, where the roster lives at
    {site}/sports/womens-soccer/roster/{season}
We try three layouts in order: classic Sidearm cards, Sidearm "next-gen" cards, then any HTML table
(the ?view=2 table view). Anything that can't be parsed is logged to logs/roster_failures.csv.

What these give us for the model:
- returning players   -> same name on the team's roster last season
- transfers in        -> "Previous School" field / Gr or transfer note
- recruiting class    -> first-year players with no previous college
- coaching changes    -> head coach this season differs from last season

Output (one file per season, never overwritten unless --refresh):
    raw/rosters/players_{season}.csv
    raw/rosters/coaches_{season}.csv

Usage:
    python scrape_rosters.py --seasons 2024 2025 2026            # all teams
    python scrape_rosters.py --seasons 2026 --teams D212 D020    # test on a couple of teams
"""
from __future__ import annotations
import argparse, re
from io import StringIO
from pathlib import Path
import pandas as pd
from bs4 import BeautifulSoup
from common import run_parallel, fetch, clean, HERE

OUT = HERE / "raw" / "rosters"; OUT.mkdir(parents=True, exist_ok=True)

CLASS_MAP = {"fr": "Fr", "freshman": "Fr", "first-year": "Fr", "first year": "Fr",
             "so": "So", "sophomore": "So", "jr": "Jr", "junior": "Jr", "sr": "Sr", "senior": "Sr",
             "gr": "Gr", "graduate": "Gr", "grad": "Gr", "5th": "Gr", "fifth": "Gr"}


def parse_class(raw: str):
    s = clean(raw).lower().replace(".", "")
    redshirt = bool(re.search(r"\br-?\s?|redshirt|\brs\b", s)) and not s.startswith("sr")
    s = re.sub(r"redshirt|\br-|\brs\b", "", s).strip()
    for k, v in CLASS_MAP.items():
        if s.startswith(k):
            return v, redshirt
    return None, redshirt


def _txt(el, sel):
    x = el.select_one(sel)
    return clean(x.get_text(" ")) if x else ""


def parse_classic(soup):
    players = []
    for li in soup.select("li.sidearm-roster-player"):
        players.append({
            "name": _txt(li, ".sidearm-roster-player-name h3") or _txt(li, ".sidearm-roster-player-name"),
            "number": _txt(li, ".sidearm-roster-player-jersey-number"),
            "position": _txt(li, ".sidearm-roster-player-position .text-bold") or _txt(li, ".sidearm-roster-player-position"),
            "class_raw": _txt(li, ".sidearm-roster-player-academic-year"),
            "hometown": _txt(li, ".sidearm-roster-player-hometown"),
            "high_school": _txt(li, ".sidearm-roster-player-highschool"),
            "previous_school": _txt(li, ".sidearm-roster-player-previous-school"),
        })
    coaches = [{"name": _txt(c, ".sidearm-roster-coach-name"), "title": _txt(c, ".sidearm-roster-coach-title")}
               for c in soup.select(".sidearm-roster-coach")]
    return players, coaches


def _field(card, test_id_suffix):
    """Text of a Sidearm next-gen field, without its label span (e.g. 'Academic Year Sr.' -> 'Sr.')."""
    el = card.select_one(f'[data-test-id$="{test_id_suffix}"]')
    if not el:
        return ""
    label = el.find("span")
    full = clean(el.get_text(" "))
    lab = clean(label.get_text(" ")) if label else ""
    return clean(full[len(lab):]) if lab and full.startswith(lab) else full


def parse_nextgen(soup):
    """Sidearm next-gen roster cards (e.g. ohiostatebuckeyes.com). Staff use a different card type."""
    players = []
    for card in soup.select('[data-test-id="s-person-card-list__root"]'):
        name = _txt(card, '[data-test-id="s-person-details__personal-single-line"] h3') or \
            _txt(card, '[data-test-id="s-person-details__personal-single-line"]')
        players.append({
            "name": name,
            "number": clean(_txt(card, ".s-stamp__text").replace("Jersey Number", "")),
            "position": _field(card, "person-position-short") or _field(card, "person-position"),
            "class_raw": _field(card, "person-title"),
            "hometown": _field(card, "person-hometown"),
            "high_school": _field(card, "person-high-school"),
            "previous_school": _field(card, "person-previous-school"),
        })
    return players, []


def parse_tables(html):
    try:
        tables = pd.read_html(StringIO(html), flavor="lxml")
    except Exception:
        return [], []
    players, coaches = [], []
    for t in tables:
        if isinstance(t.columns, pd.MultiIndex):
            t.columns = [c[-1] for c in t.columns]
        cols = {c: str(c).lower() for c in t.columns}
        pick = lambda *keys: next((c for c, l in cols.items() if any(k in l for k in keys)), None)
        name, title = pick("name", "full name", "player"), pick("title")
        if name and title and not pick("pos"):
            coaches += [{"name": clean(r[name]), "title": clean(r[title])} for _, r in t.iterrows()]
        elif name and (pick("pos") or pick("cl", "year", "yr")):
            for _, r in t.iterrows():
                g = lambda c: clean(r[c]) if c is not None and pd.notna(r[c]) else ""
                players.append({"name": g(name), "number": g(pick("#", "no")), "position": g(pick("pos")),
                                "class_raw": g(pick("cl", "year", "yr", "academic")), "hometown": g(pick("hometown")),
                                "high_school": g(pick("high school", "last school")),
                                "previous_school": g(pick("previous", "prev"))})
    return players, coaches


def scrape_team(team, season):
    base = team.roster_url_pattern.format(season=season)
    for url in (base, base + "?view=2"):
        html = fetch(url)
        if not html:
            continue
        soup = BeautifulSoup(html, "lxml")
        tp, tc = parse_tables(html)                     # staff tables (and a fallback roster table)
        for parser_name, fn in (("classic", parse_classic), ("nextgen", parse_nextgen)):
            p, c = fn(soup)
            if len(p) >= 8:
                return p, (c or tc), url, parser_name
        if len(tp) >= 8:
            return tp, tc, url, "table"
    return [], [], base, None


def merge_keep_failed(path, new_df, ok_teams):
    """Daily mode: replace only the teams scraped successfully this time; teams that failed keep last good data."""
    if not path.exists():
        return new_df
    old = pd.read_csv(path, dtype=str, keep_default_na=False)    # kept rows are written back exactly as they were
    if old.empty or "team_id" not in old:
        return new_df
    keep = old[~old.team_id.isin(ok_teams)]
    out = pd.concat([keep, new_df], ignore_index=True)
    return site_order(out)


def site_order(df):
    """Rows in team_sites.csv order (the order a full run writes), so unchanged teams give unchanged files."""
    if df.empty:
        return df
    order = {tid: i for i, tid in enumerate(pd.read_csv(HERE / "team_sites.csv").team_id)}
    return df.assign(_o=df.team_id.map(order)).sort_values("_o", kind="stable").drop(columns="_o").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="+", type=int, default=[2024, 2025, 2026])
    ap.add_argument("--teams", nargs="*", help="team_ids to scrape (default: all)")
    ap.add_argument("--merge", action="store_true",
                    help="keep each failed team's existing rows instead of dropping them (used by the daily run)")
    a = ap.parse_args()
    sites = pd.read_csv(HERE / "team_sites.csv")
    if a.teams:
        sites = sites[sites.team_id.isin(a.teams)]
    fails = []
    for season in a.seasons:
        P, C, ok = [], [], set()
        active = sites[sites.seasons_division_I.astype(str).str.contains(str(season))] if season <= 2026 else sites
        teams = list(active.itertuples())

        def one(t):
            try:
                return scrape_team(t, season)
            except Exception as e:                      # one odd page never stops the run
                return [], [], str(t.roster_url_pattern).format(season=season), f"error: {e.__class__.__name__}"

        for i, (t, (p, c, url, how)) in enumerate(zip(teams, run_parallel(one, teams)), 1):
            print(f"[{season}] {i}/{len(teams)} {t.team_name}: {len(p)} players, {len(c)} staff ({how})")
            if not p:
                fails.append({"team_id": t.team_id, "team_name": t.team_name, "season": season, "url": url})
                continue
            ok.add(t.team_id)
            for r in p:
                r["class_year"], r["redshirt"] = parse_class(r["class_raw"])
                P.append({"team_id": t.team_id, "season": season, **r, "source_url": url, "parser": how})
            C += [{"team_id": t.team_id, "season": season, **r, "source_url": url} for r in c]
        Pdf, Cdf = pd.DataFrame(P), pd.DataFrame(C)
        if a.merge:
            if not ok:
                print(f"[{season}] no rosters found (not posted yet?) -> files left as they were")
                continue
            Pdf = merge_keep_failed(OUT / f"players_{season}.csv", Pdf, ok)
            Cdf = merge_keep_failed(OUT / f"coaches_{season}.csv", Cdf, ok)
        Pdf.to_csv(OUT / f"players_{season}.csv", index=False)
        Cdf.to_csv(OUT / f"coaches_{season}.csv", index=False)
    pd.DataFrame(fails).to_csv(HERE / "logs" / "roster_failures.csv", index=False)
    print(f"Done. {len(fails)} team-seasons could not be parsed -> logs/roster_failures.csv")


if __name__ == "__main__":
    main()
