"""Clean the outside data (player stats, rosters, coaching staff, recruiting) and add it to the model
workbook as NEW tabs at the end. Existing tabs are never edited, except that new rows are appended to
Sources and README.

Re-running is safe: the tabs this script owns are rebuilt from scratch, and Sources / README rows are only
added once.

Inputs (any that are missing are skipped):
    team_sites.csv, ncaa_stats_team_names.csv              (build_team_map.py)
    raw/ncaa_player_stats/*.csv                            (NCAA player stats 2021-2024, public GitHub data)
    raw/school_stats/playerstats_{season}.csv             (scrape_school_stats.py)
    raw/rosters/players_{season}.csv, coaches_{season}.csv (scrape_rosters.py)
    raw/coaching/wikipedia_coaching_changes_{season}.csv  (scrape_coaching_changes.py)
    raw/recruiting/recruiting_class_rankings.csv          (typed in by hand, see template)

Usage: python integrate_external.py ../data/RPI_Model_Data_v2.xlsx
"""
from __future__ import annotations
import glob, re, sys, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from xlsx_values import formula_values, restore_formula_values
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.utils import get_column_letter

HERE = Path(__file__).parent
WB = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent / "data" / "RPI_Model_Data_v2.xlsx")
MIN_TEAMS_FOR_FULL_SEASON = 300          # a season file with fewer teams than this is incomplete: skip it
MIN_TEAMS_SCRAPED = 200                  # scraped school-site seasons need at least this many teams parsed
CLASS_ORDER = {"Fr": 1, "So": 2, "Jr": 3, "Sr": 4, "Gr": 5}
LOG: list = []                       # notes from loaders that run before main() has its own log
OWNED_TABS = ["External Team Map", "Player Seasons", "Team Continuity", "Transfers",
              "Rosters", "Coaching Changes", "Recruiting Classes"]


# ------------------------------------------------------------------------------------------------
# cleaning helpers
# ------------------------------------------------------------------------------------------------
def clean_name(s):
    s = " ".join(str(s).split())
    if "," in s and re.search(r"\d", s):            # "Summer 2Toone, Summer Toone" (hidden text + number) -> "Summer Toone"
        s = s.rsplit(",", 1)[1].strip()
    elif "," in s:                                   # "Last, First" -> "First Last"
        last, first = [x.strip() for x in s.split(",", 1)]
        s = f"{first} {last}"
    return s


def name_key(s):
    s = unicodedata.normalize("NFKD", clean_name(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(jr|sr|ii|iii)\b\.?", "", s)
    return re.sub(r"[^a-z]", "", s)


def norm_class(x):
    s = str(x).strip().lower().replace(".", "")
    s = re.sub(r"^(r-?|rs-?|redshirt)\s*", "", s)
    for k, v in (("fr", "Fr"), ("first", "Fr"), ("so", "So"), ("jr", "Jr"), ("jun", "Jr"),
                 ("sr", "Sr"), ("sen", "Sr"), ("gr", "Gr"), ("grad", "Gr"), ("5", "Gr"), ("fifth", "Gr")):
        if s.startswith(k):
            return v
    return None


POS_TOKENS = {"GK": "GK", "G": "GK", "GOALKEEPER": "GK", "KEEPER": "GK", "GOALIE": "GK",
              "D": "D", "DEF": "D", "DEFENDER": "D", "DEFENSE": "D", "B": "D", "BACK": "D", "CB": "D", "FB": "D",
              "M": "M", "MF": "M", "MID": "M", "MIDFIELD": "M", "MIDFIELDER": "M", "CM": "M",
              "F": "F", "FW": "F", "FWD": "F", "FORWARD": "F", "STRIKER": "F", "ATT": "F", "ATTACKER": "F", "WING": "F", "WINGER": "F"}
WORDS = {"GOALKEEPER", "KEEPER", "GOALIE", "DEFENDER", "DEFENSE", "BACK", "MIDFIELD", "MIDFIELDER", "FORWARD", "STRIKER", "ATTACKER", "WINGER", "WING"}


def norm_pos(x):
    """F / M / D / GK, or a combination like FM or MD.
    Handles abbreviations (GK, MF = midfielder, M/F), words (Defender/Midfielder) and both together
    ('Defender D', 'Midfielder MF'): when a site gives both, its abbreviation wins."""
    s = str(x).upper().strip()
    if s in ("", "NAN", "NONE"):
        return None
    if s in ("FM", "MD", "DM", "MF/F"):                                   # NCAA combination codes
        s = {"FM": "F/M", "MD": "M/D", "DM": "D/M", "MF/F": "M/F"}[s]
    toks = [t for t in re.split(r"[^A-Z]+", s) if t]
    toks = [t[:-1] if t.endswith("S") and t[:-1] in POS_TOKENS else t for t in toks]
    abbr = [POS_TOKENS[t] for t in toks if t in POS_TOKENS and t not in WORDS]
    words = [POS_TOKENS[t] for t in toks if t in WORDS]
    found = set(abbr or words)
    if "GK" in found:
        return "GK"
    return "".join(ch for ch in "FMD" if ch in found) or None


# ------------------------------------------------------------------------------------------------
# 1. player seasons
# ------------------------------------------------------------------------------------------------
def load_player_seasons(log):
    name_map = pd.read_csv(HERE / "ncaa_stats_team_names.csv").set_index("ncaa_stats_team").team_id
    frames = []
    for f in sorted(glob.glob(str(HERE / "raw" / "ncaa_player_stats" / "*.csv"))):
        d = pd.read_csv(f)
        season = int(d.season.iloc[0])
        if d.team.nunique() < MIN_TEAMS_FOR_FULL_SEASON:
            log.append(f"Skipped {Path(f).name}: only {d.team.nunique()} teams (season not complete in the source)")
            continue
        d["team_id"] = d.team.str.strip().map(name_map)
        assert d.team_id.notna().all(), d[d.team_id.isna()].team.unique()
        frames.append(pd.DataFrame({
            "season": season, "team_id": d.team_id, "player_name": d.full_name.map(clean_name),
            "class_year": d.yr.map(norm_class), "position": d.pos.map(norm_pos),
            "games_played": pd.to_numeric(d.gp, errors="coerce"), "games_started": pd.to_numeric(d.gs, errors="coerce"),
            "minutes": pd.to_numeric(d["minutes"], errors="coerce").round(0) if "minutes" in d else np.nan,
            "goals": pd.to_numeric(d.goals, errors="coerce").fillna(0), "assists": pd.to_numeric(d.assists, errors="coerce").fillna(0),
            "source": "NCAA player stats (stats.ncaa.org via NCAAWomensSoccerData)"}))
    for f in sorted(glob.glob(str(HERE / "raw" / "school_stats" / "playerstats_*.csv"))):
        d = own_site_only(pd.read_csv(f), f"School stats {Path(f).stem[-4:]}", log)
        if d.team_id.nunique() < MIN_TEAMS_SCRAPED:
            log.append(f"Skipped {Path(f).name}: only {d.team_id.nunique()} teams parsed")
            continue
        frames.append(pd.DataFrame({
            "season": d.season, "team_id": d.team_id, "player_name": d.full_name.map(clean_name), "class_year": None,
            "position": None, "games_played": d.gp, "games_started": d.gs, "minutes": d["minutes"].round(0),
            "goals": d.goals.fillna(0), "assists": d.assists.fillna(0), "source": "School athletics site stats page"}))
    ps = pd.concat(frames, ignore_index=True)
    ps = ps[ps.player_name.str.len() > 2]
    ps = ps[~ps.player_name.str.contains(r"^(?:team|totals?|opponents?)$", case=False, regex=True)]
    ps["player_key"] = ps.player_name.map(name_key)
    before = len(ps)
    ps = ps.sort_values(["games_played"], ascending=False).drop_duplicates(["season", "team_id", "player_key"])
    if before != len(ps):
        log.append(f"Player Seasons: dropped {before - len(ps)} duplicate player rows (same name, team and season)")
    for c in ("games_played", "games_started", "goals", "assists"):
        ps[c] = ps[c].fillna(0).astype(int)
    ps["points"] = 2 * ps.goals + ps.assists
    return ps.sort_values(["season", "team_id", "games_started", "player_name"], ascending=[True, True, False, True]).reset_index(drop=True)


def fill_class_from_rosters(ps, rosters):
    if rosters is None:
        return ps
    r = rosters.drop_duplicates(["season", "team_id", "player_key"]).set_index(["season", "team_id", "player_key"])
    idx = pd.MultiIndex.from_frame(ps[["season", "team_id", "player_key"]])
    ps["class_year"] = ps.class_year.fillna(pd.Series(r.class_year.reindex(idx).values, index=ps.index))
    ps["position"] = ps.position.fillna(pd.Series(r.position.reindex(idx).values, index=ps.index))
    return ps


# ------------------------------------------------------------------------------------------------
# 2. transfers between Division I teams, found in consecutive player-stats seasons
# ------------------------------------------------------------------------------------------------
def find_transfers(ps):
    out = []
    seasons = sorted(ps.season.unique())
    for s in seasons[1:]:
        prev, cur = ps[ps.season == s - 1], ps[ps.season == s]
        if prev.empty:
            continue
        pcount, ccount = prev.player_key.value_counts(), cur.player_key.value_counts()
        m = cur.merge(prev, on="player_key", suffixes=("", "_prev"))
        m = m[(m.team_id != m.team_id_prev) & m.player_key.map(pcount).eq(1) & m.player_key.map(ccount).eq(1)]
        co, po = m.class_year.map(CLASS_ORDER), m.class_year_prev.map(CLASS_ORDER)
        m = m[~(co < po)]                                         # class can't go backwards
        co, po = m.class_year.map(CLASS_ORDER), m.class_year_prev.map(CLASS_ORDER)
        m["confidence"] = np.where(co.isna() | po.isna(), "Check", np.where((co - po).between(0, 1) | ((po == 4) & (co == 4)), "High", "Check"))
        for _, r in m.iterrows():
            out.append({"season": s, "player_name": r.player_name, "from_team_id": r.team_id_prev, "to_team_id": r.team_id,
                        "class_last_season": r.class_year_prev, "class_this_season": r.class_year, "position": r.position or r.position_prev,
                        "starts_last_season": r.games_started_prev, "goals_last_season": r.goals_prev,
                        "starts_this_season": r.games_started, "confidence": r.confidence,
                        "how_found": "Same unique name on a different D-I team the season before"})
    return pd.DataFrame(out)


LABEL = re.compile(r"^\s*(club team\s*/\s*)?(previous|prev\.?|last|former)\s*(school|college)\s*:\s*", re.I)
COLLEGE = re.compile(r"\b(university|college|univ|state|tech|institute|community|cc|jc|juco)\b", re.I)
NOT_COLLEGE = re.compile(r"\b(hs|high|high school|academy|prep|preparatory|secondary|school|lyc[eé]e|gymnasium|ecnl|fc|sc|soccer club|"
                         r"united|rising|fusion|surf|rush|premier|elite|select|club|ga|gsa|dpl|npl|mls next|ida|youth)\b", re.I)


def school_keys(sites):
    """normalised name -> team_id, for every name we know a Division I school by."""
    teams = pd.read_excel(WB, "Teams", header=3)
    keys = {}
    def add(name, tid):
        k = name_norm(name)
        if k:
            keys.setdefault(k, set()).add(tid)
    for _, t in teams[teams.team_id.str.startswith("D")].iterrows():
        for n in [t.team_name] + str(t.other_names).split(";"):
            if n.strip() and n.strip() != "nan":
                add(n, t.team_id)
    for _, r in sites.iterrows():
        if isinstance(r.get("stats_ncaa_name"), str):
            add(r.stats_ncaa_name, r.team_id)
    wbb = pd.read_csv(HERE / "reference" / "wbb_teams_sports_roster_data.csv")
    site_to_id = dict(zip(sites.athletics_site, sites.team_id))
    for _, w in wbb.iterrows():
        tid = site_to_id.get(re.sub(r"/sports/.*$", "", str(w.url)).rstrip("/"))
        if tid:
            add(w.team, tid)
    return {k: next(iter(v)) for k, v in keys.items() if len(v) == 1}


def name_norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().replace("&", " and ")
    s = re.sub(r"\bst\.?(?=\s|$)", "state", s)
    s = re.sub(r"\b(university|univ|the|of|at)\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def classify_previous(raw, keys):
    """-> (cleaned name, level, team_id). level: Division I / Other college / High school or club / Unclear."""
    if not isinstance(raw, str) or not raw.strip():
        return None, None, None
    name = LABEL.sub("", raw).strip(" ,;/")
    if not name:
        return None, None, None
    first = re.split(r"\s*[/;]\s*|,\s+(?=[A-Z])", name)[-1].strip() if "/" in name or ";" in name else name
    tid = keys.get(name_norm(first)) or keys.get(name_norm(name))
    if tid:
        return name, "Division I", tid
    if COLLEGE.search(name) and not re.search(r"\b(hs|high school|prep|academy)\b", name, re.I):
        return name, "Other college (D-II, D-III, NAIA, junior college or abroad)", None
    if NOT_COLLEGE.search(name):
        return name, "High school or club", None
    return name, "Unclear", None


def roster_transfers(rosters, sites, ps_transfers):
    """Players a school lists with a previous COLLEGE (D-I or otherwise). High schools and clubs are left out."""
    if rosters is None or "previous_school" not in rosters:
        return pd.DataFrame()
    r = rosters[rosters.prev_level.isin(["Division I", "Other college (D-II, D-III, NAIA, junior college or abroad)"])]
    r = r[~((r.prev_level == "Division I") & (r.prev_team_id == r.team_id))].copy()
    out = pd.DataFrame({"season": r.season, "player_name": r.player_name, "from_team_id": r.prev_team_id,
                        "from_school_listed": r.prev_school_clean, "from_level": r.prev_level, "to_team_id": r.team_id,
                        "class_this_season": r.class_year, "position": r.position,
                        "confidence": "Listed by school", "how_found": "Roster 'previous school' field", "player_key": r.player_key})
    # a move already found in the player stats keeps that row; the roster just confirms it
    if len(ps_transfers):
        have = set(zip(ps_transfers.season, ps_transfers.to_team_id, ps_transfers.player_name.map(name_key)))
        out = out[[(a, b, c) not in have for a, b, c in zip(out.season, out.to_team_id, out.player_key)]]
    return out.drop(columns="player_key")


# ------------------------------------------------------------------------------------------------
# 3. team continuity
# ------------------------------------------------------------------------------------------------
def team_continuity(ps, tr):
    rows = []
    seasons = sorted(ps.season.unique())
    for s in seasons[1:]:
        prev, cur = ps[ps.season == s - 1], ps[ps.season == s]
        if prev.empty:
            continue
        for tid, c in cur.groupby("team_id"):
            p = prev[prev.team_id == tid]
            if p.empty:
                continue
            back = p.player_key.isin(c.player_key)
            gone_sr = ~back & p.class_year.isin(["Sr", "Gr"])
            t_in = tr[(tr.season == s) & (tr.to_team_id == tid)] if len(tr) else pd.DataFrame()
            t_out = tr[(tr.season == s) & (tr.from_team_id == tid)] if len(tr) else pd.DataFrame()
            div = lambda a, b: round(a / b, 3) if b else None
            rows.append({
                "season": s, "team_id": tid,
                "players_last_season": len(p), "players_this_season": len(c),
                "returning_players": int(back.sum()),
                "returning_starts_share": div(p.games_started[back].sum(), p.games_started.sum()),
                "returning_minutes_share": div(p.minutes[back].sum(), p.minutes.sum()) if p.minutes.notna().any() else None,
                "returning_goals_share": div(p.goals[back].sum(), p.goals.sum()),
                "starts_lost_to_seniors_share": div(p.games_started[gone_sr].sum(), p.games_started.sum()),
                "first_year_players": int((c.class_year == "Fr").sum()),
                "transfers_in_from_D1": len(t_in),
                "transfer_in_starts_last_season": int(t_in.starts_last_season.sum()) if len(t_in) else 0,
                "transfers_out_to_D1": len(t_out),
                "transfer_out_starts_last_season": int(t_out.starts_last_season.sum()) if len(t_out) else 0,
            })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# 4. optional scraper outputs
# ------------------------------------------------------------------------------------------------
def load_rosters():
    files = sorted(glob.glob(str(HERE / "raw" / "rosters" / "players_*.csv")))
    files = [f for f in files if Path(f).stat().st_size > 10]
    if not files:
        return None
    r = own_site_only(pd.concat([pd.read_csv(f) for f in files], ignore_index=True), "Rosters", LOG)
    n = r.groupby("season").team_id.nunique()
    r = r[r.season.map(n) >= MIN_TEAMS_SCRAPED]              # skip test runs / thin seasons
    if r.empty:
        return None
    r["player_name"] = r.name.map(clean_name)
    r["player_key"] = r.player_name.map(name_key)
    r["class_year"] = r.class_raw.map(norm_class)
    raw_rs = r.class_raw.fillna("").astype(str).str.contains(r"^\s*(?:r-|rs|redshirt)", case=False)
    r["redshirt"] = r["redshirt"].fillna(raw_rs) if "redshirt" in r else raw_rs
    for col in ("number", "hometown", "high_school", "previous_school", "source_url"):
        if col not in r:
            r[col] = None
    r["position"] = r.position.map(norm_pos)
    r = r.drop_duplicates(["season", "team_id", "player_key"])
    keys = school_keys(pd.read_csv(HERE / "team_sites.csv"))
    cl = [classify_previous(x, keys) for x in r.previous_school]
    r["prev_school_clean"] = [c[0] for c in cl]
    r["prev_level"] = [c[1] for c in cl]
    r["prev_team_id"] = [c[2] for c in cl]
    return r


def coaching_changes():
    files = [f for f in sorted(glob.glob(str(HERE / "raw" / "rosters" / "coaches_*.csv"))) if Path(f).stat().st_size > 10]
    if not files:
        return pd.DataFrame()
    c = own_site_only(pd.concat([pd.read_csv(f) for f in files], ignore_index=True), "Coaching staff", LOG)
    n = c.groupby("season").team_id.nunique()
    c = c[c.season.map(n) >= MIN_TEAMS_SCRAPED]
    c = c[c.title.fillna("").str.contains(r"head coach", case=False) & ~c.title.fillna("").str.contains(r"assistant|associate", case=False)]
    hc = c.assign(head_coach=c.name.map(clean_name)).drop_duplicates(["season", "team_id"]).set_index(["team_id", "season"]).head_coach
    rows = []
    for (tid, s), name in hc.items():
        prev = hc.get((tid, s - 1))
        if prev is None:
            continue
        rows.append({"season": s, "team_id": tid, "head_coach": name, "head_coach_last_season": prev,
                     "new_head_coach": "Yes" if name_key(name) != name_key(prev) else "No",
                     "source": "School roster page staff list"})
    return pd.DataFrame(rows)


def recruiting_classes(rosters):
    rows = pd.DataFrame()
    if rosters is not None:
        fr = rosters[(rosters.class_year == "Fr") & ~rosters.redshirt.astype(bool) &
                     ~rosters.prev_level.isin(["Division I", "Other college (D-II, D-III, NAIA, junior college or abroad)"])]
        rows = fr.groupby(["season", "team_id"]).agg(first_year_players=("player_key", "size")).reset_index()
        rows["source"] = "School roster page (true first-years: class Fr, not redshirt, no previous college)"
    f = HERE / "raw" / "recruiting" / "recruiting_class_rankings.csv"
    if f.exists():
        k = pd.read_csv(f).dropna(subset=["team_id", "class_rank"])
        k = k[["season", "team_id", "class_rank", "ranking_source", "ranking_url"]]
        rows = k if rows.empty else rows.merge(k, on=["season", "team_id"], how="outer")
    return rows


# ------------------------------------------------------------------------------------------------
# 5. write to the workbook
# ------------------------------------------------------------------------------------------------
TITLE, SUB = Font(name="Arial", size=14, bold=True), Font(name="Arial", size=10, italic=True, color="555555")
HEAD = Font(name="Arial", bold=True, color="FFFFFF"); HEAD_FILL = PatternFill("solid", fgColor="BB0000")
BODY = Font(name="Arial")
PCT_COLS = {"returning_starts_share", "returning_minutes_share", "returning_goals_share", "starts_lost_to_seniors_share"}


def write_tab(wb, name, df, subtitle, table_name, widths=None):
    if name in wb.sheetnames:
        del wb[name]
    ws = wb.create_sheet(name)                                   # appended after every existing tab
    ws["A1"], ws["A1"].font = name, TITLE
    ws["A2"], ws["A2"].font = subtitle, SUB
    df = df.copy()
    if "season" in df:
        df["season"] = df.season.astype(int).astype(str)          # seasons are text everywhere else in the workbook
    df = df.astype(object).where(df.notna(), None)
    for j, col in enumerate(df.columns, 1):
        c = ws.cell(4, j, col); c.font, c.fill = HEAD, HEAD_FILL
        c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.column_dimensions[get_column_letter(j)].width = (widths or {}).get(col, max(10, min(40, len(col) + 2)))
    for i, row in enumerate(df.itertuples(index=False), 5):
        for j, v in enumerate(row, 1):
            c = ws.cell(i, j, v.item() if hasattr(v, "item") else v)
            c.font = BODY
            if df.columns[j - 1] in PCT_COLS:
                c.number_format = "0.0%"
    last = get_column_letter(len(df.columns)) + str(max(5, 4 + len(df)))
    t = Table(displayName=table_name, ref=f"A4:{last}")
    t.tableStyleInfo = TableStyleInfo(name="TableStyleLight1", showRowStripes=True)
    ws.add_table(t)
    ws.freeze_panes = "A5"
    return ws


def append_once(ws, rows, key_col=1, start_row=None):
    have = {ws.cell(r, key_col).value for r in range(1, ws.max_row + 1)}
    r = start_row or ws.max_row + 1
    added = 0
    for row in rows:
        if row[0] in have:
            continue
        for j, v in enumerate(row, 1):
            c = ws.cell(r, j, v); c.font = BODY
        r += 1; added += 1
    return added


def own_site_only(df, label, log):
    """Keep scraped rows only if they came from the team's own website (guards against crosswalk mistakes)."""
    if df is None or df.empty or "source_url" not in df:
        return df
    site = pd.read_csv(HERE / "team_sites.csv").set_index("team_id").athletics_site
    ok = [isinstance(u, str) and isinstance(site.get(t), str) and u.startswith(site.get(t)) for t, u in zip(df.team_id, df.source_url)]
    bad = df.loc[[not x for x in ok], "team_id"].unique()
    if len(bad):
        log.append(f"{label}: left out {len(bad)} team(s) whose pages came from another site: {sorted(bad)} (re-run the scrapers to fetch them)")
    return df[ok]


def main():
    log = []
    sites = pd.read_csv(HERE / "team_sites.csv")
    rosters = load_rosters()
    ps = fill_class_from_rosters(load_player_seasons(log), rosters)
    tr = find_transfers(ps)
    cont = team_continuity(ps, tr)
    rtr = roster_transfers(rosters, sites, tr)
    tr_all = pd.concat([tr, rtr], ignore_index=True) if len(rtr) else tr
    cc = coaching_changes()
    rc = recruiting_classes(rosters)

    saved_values = formula_values(WB, skip=OWNED_TABS)   # openpyxl drops calculated values; put them back after saving
    wb = load_workbook(WB)
    for name in OWNED_TABS:                      # rebuild this script's tabs from scratch (drops leftovers from test runs)
        if name in wb.sheetnames:
            del wb[name]
    existing = list(wb.sheetnames)
    names = {n: v for n, v in zip(sites.team_id, sites.team_name)}
    add_name = lambda df, col="team_id", at=2, label="team_name": df.insert(at, label, df[col].map(names)) or df

    m = sites[["team_id", "team_name", "seasons_division_I", "athletics_site", "roster_url_pattern", "stats_url_pattern",
               "ncaa_org_id", "ncaa_stats_team_names", "match_method", "needs_review"]].copy()
    m["needs_review"] = np.where(m.match_method.eq("manual"), "Check website (typed in by hand)", "")
    write_tab(wb, "External Team Map", m,
              "How each team in Teams is named on outside sites. Used to attach player, roster and coach data to team_id.",
              "ExternalTeamMap", {"team_name": 40, "athletics_site": 32, "roster_url_pattern": 60, "stats_url_pattern": 60, "ncaa_stats_team_names": 50})

    seasons = sorted(ps.season.unique())
    ps_out = add_name(ps.drop(columns=["player_key"]))
    write_tab(wb, "Player Seasons", ps_out,
              f"One row per player per team per season ({seasons[0]} to {seasons[-1]}). Players who appeared in at least one game. Minutes start in 2024. points = 2 x goals + assists.",
              "PlayerSeasons", {"team_name": 34, "player_name": 26, "source": 50})

    cont_out = add_name(cont)
    write_tab(wb, "Team Continuity", cont_out,
              "How much of last season's team came back. Shares use last season's games started (or minutes / goals). Transfers are moves between D-I teams found in the player stats.",
              "TeamContinuity", {"team_name": 34})

    if len(tr_all):
        tr_out = tr_all.copy()
        tr_out.insert(3, "from_team", tr_out.from_team_id.map(names))
        tr_out.insert(5, "to_team", tr_out.to_team_id.map(names))
        write_tab(wb, "Transfers", tr_out,
                  "Players who changed teams. 'High' = same unique name and class moved up one year (or stayed a senior). 'Check' = look at it before relying on it.",
                  "Transfers", {"player_name": 26, "from_team": 34, "to_team": 34, "how_found": 50})
    if rosters is not None:
        r_out = add_name(rosters[["season", "team_id", "player_name", "number", "position", "class_year", "redshirt",
                                  "hometown", "high_school", "prev_school_clean", "prev_level", "prev_team_id", "source_url"]]
                         .rename(columns={"prev_school_clean": "previous_school_listed", "prev_level": "previous_school_type",
                                          "prev_team_id": "previous_school_team_id"}).copy())
        write_tab(wb, "Rosters", r_out, "Full rosters from school athletics sites (scrape_rosters.py).", "Rosters")
    if len(cc):
        write_tab(wb, "Coaching Changes", add_name(cc), "Head coach each season from school roster pages; new_head_coach = Yes when it changed.", "CoachingChanges")
    if len(rc):
        write_tab(wb, "Recruiting Classes", add_name(rc), "Size of each incoming class from rosters, plus published class rankings where typed in.", "RecruitingClasses")

    # keep every original tab in its original order, new tabs after
    new = [s for s in OWNED_TABS if s in wb.sheetnames]
    wb._sheets = [wb[s] for s in existing] + [wb[s] for s in new]

    src = wb["Sources"]
    added_src = append_once(src, [
        ["Player stats by season 2021 to 2024 (games, starts, minutes from 2024, goals, assists, class, position)",
         "stats.ncaa.org, collected by the NCAAWomensSoccerData project (MIT license)", "Player Seasons, Team Continuity, Transfers",
         "https://github.com/dwillis/NCAAWomensSoccerData"],
        ["School athletics websites and NCAA team ids", "Sports Roster Data project, University of Maryland (MIT license), checked by hand for new D-I schools",
         "External Team Map", "https://github.com/Sports-Roster-Data/womens-college-basketball"],
    ] + ([["Rosters and coaching staff by season", "School athletics sites (Sidearm roster pages), collected with scrapers/scrape_rosters.py",
           "Rosters, Coaching Changes, Recruiting Classes, Transfers", "see source_url column on Rosters"]] if rosters is not None else [])
      + ([["Player stats 2025 onward", "School athletics site stats pages, collected with scrapers/scrape_school_stats.py",
           "Player Seasons", "see scrapers/raw/school_stats"]] if any(ps.source.str.startswith("School")) else []))

    rd = wb["README"]
    added_rd = append_once(rd, [
        ["Added Nov 30: outside data (new tabs at the end; no existing tab changed)"],
        ["• External Team Map: each team's athletics website and NCAA stats names, so outside data joins on team_id."],
        ["• Player Seasons: every player who appeared, by team and season, cleaned (names First Last, class Fr/So/Jr/Sr/Gr, position F/M/D/GK)."],
        ["• Team Continuity: returning players and share of last season's starts, minutes and goals that came back; seniors lost; D-I transfers in and out."],
        ["• Transfers: players found on a different D-I team than the season before, with a confidence flag."],
        ["• Rosters, Coaching Changes, Recruiting Classes appear once the scrapers in scrapers/ are run (see scrapers/README.md)."],
    ], start_row=rd.max_row + 2)
    wb.save(WB)
    restored = restore_formula_values(WB, saved_values)

    print("Tabs:", wb.sheetnames[len(existing):])
    print(f"Player Seasons {len(ps):,} rows, seasons {seasons}; Team Continuity {len(cont):,}; Transfers {len(tr_all):,} "
          f"(High {int((tr_all.confidence == 'High').sum()) if len(tr_all) else 0})")
    print(f"Sources rows added: {added_src}; README rows added: {added_rd}; calculated values kept for {restored:,} formula cells")
    for l in log + [x for x in dict.fromkeys(LOG)]:
        print("NOTE:", l)


if __name__ == "__main__":
    main()
