"""Build scrapers/team_sites.csv: one row per Division I team in our workbook with its stats.ncaa.org
name and org id, athletics website, and the roster / stats URLs the scrapers visit.

Sources (both MIT licensed, see reference/):
- reference/ncaa_womens_soccer_teamurls_{2025,2026}.csv (NCAAWomensSoccerData): stats.ncaa.org soccer team ids
- reference/wbb_teams_sports_roster_data.csv (Sports Roster Data, U. of Maryland): school athletics websites

Usage: python build_team_map.py [workbook.xlsx]
"""
from __future__ import annotations
import re, sys
from pathlib import Path
import pandas as pd
from rapidfuzz import process, fuzz

HERE = Path(__file__).parent
WB = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent / "data" / "RPI_Model_Data_v2.xlsx")


def norm(s) -> str:
    s = str(s).lower().replace("&", " and ").replace("-", " ").replace("–", " ")
    s = re.sub(r"\bst\.?(?=\s|$)", "state", s)            # "Ohio St." -> "ohio state"
    s = re.sub(r"\buniv\.?\b|\buniversity\b|\bthe\b|\bof\b|\bat\b|\bcollege\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# --- inputs -----------------------------------------------------------------------------------
teams = pd.read_excel(WB, "Teams", header=3)
teams = teams[teams.team_id.str.startswith("D")].copy()

urls = []
for y in (2025, 2026):
    u = pd.read_csv(HERE / "reference" / f"ncaa_womens_soccer_teamurls_{y}.csv")
    u = u.rename(columns={"school": "team"})
    u["org_id"] = u.playerstatsurl.str.extract(r"/team/(\d+)/")[0].astype(int)
    urls.append(u[["team", "org_id"]])
all_names = pd.concat(urls).drop_duplicates()
soccer = all_names.drop_duplicates("org_id", keep="last").reset_index(drop=True)
soccer["n"] = soccer.team.map(norm)

wbb = pd.read_csv(HERE / "reference" / "wbb_teams_sports_roster_data.csv")
wbb = wbb[wbb.division == "I"].reset_index(drop=True)
wbb["site"] = wbb.url.str.replace(r"/sports/.*$", "", regex=True).str.rstrip("/")
wbb_names = {i: norm(n) for i, n in wbb.team.items()}
wbb_names.update({len(wbb) + i: norm(n) for i, n in wbb.stats_name.dropna().items()})  # second key space

# Hand-checked fixes where names differ too much, or the school is newer to D-I than the reference lists.
# team_id -> (stats.ncaa.org soccer name, athletics website)
MANUAL = {
    "D018": ("Boston U.", "https://goterriers.com"),
    "D034": ("Central Conn. St.", "https://ccsubluedevils.com"),
    "D044": ("Colorado Col.", "https://cctigers.com"),
    "D059": ("East Texas A&M", "https://lionathletics.com"),
    "D066": ("Fairleigh Dickinson", "https://fduknights.com"),
    "D091": ("IUPUI", "https://iuindyjags.com"),
    "D105": ("Le Moyne", "https://lemoynedolphins.com"),
    "D108": ("Lindenwood", "https://lindenwoodlions.com"),
    "D124": ("Mercyhurst", "https://hurstathletics.com"),
    "D171": ("Saint Francis (PA)", "https://sfuathletics.com"),
    "D211": ("The Citadel", "https://citadelsports.com"),
    "D281": ("New Haven", "https://newhavenchargers.com"),
    "D335": ("VMI", "https://vmikeydets.com"),
    "D353": ("West Florida", "https://goargos.com"),
}


def best_match(names, choices):
    best = (None, 0)
    for nm in names:
        m = process.extractOne(nm, choices, scorer=fuzz.token_sort_ratio)
        if m and m[1] > best[1]:
            best = (m[2], m[1])
    return best


rows = []
for _, t in teams.iterrows():
    names = [t.team_name] + [x.strip() for x in str(t.other_names).split(";") if x.strip() and x.strip() != "nan"]
    nn = [norm(x) for x in names]
    how = "name match"
    if t.team_id in MANUAL:
        sname, site = MANUAL[t.team_id]
        hit = all_names[all_names.team == sname]
        org, score, how = (int(hit.org_id.iloc[0]) if len(hit) else None), 100.0, "manual"
    else:
        exact = soccer[soccer.n.isin(nn)]
        if len(exact):
            sname, org, score = exact.team.iloc[0], int(exact.org_id.iloc[0]), 100.0
        else:
            k, score = best_match(nn, soccer.n.to_dict())
            sname, org = (soccer.team[k], int(soccer.org_id[k])) if score >= 90 else (None, None)
        k, s2 = best_match(nn, wbb_names)
        site = wbb.site[k % len(wbb)] if s2 >= 90 else None
        score = min(score, s2)
    rows.append({
        "team_id": t.team_id, "team_name": t.team_name, "seasons_division_I": t.seasons_division_I,
        "ncaa_org_id": org, "stats_ncaa_name": sname, "athletics_site": site,
        "roster_url_pattern": None if site is None else site + "/sports/womens-soccer/roster/{season}",
        "stats_url_pattern": None if site is None else site + "/sports/womens-soccer/stats/{season}",
        "match_method": how, "match_score": round(score, 1),
        "needs_review": "Yes" if (site is None or score < 95 or how == "manual") else "No",
    })
out = pd.DataFrame(rows)

# --- names used in the NCAA player-stats files (school + mascot, e.g. "Ohio St. Buckeyes") -----------
# Matched by longest unambiguous school-name prefix. The 2024 file also carries the real stats.ncaa.org
# org id, which we trust over the team-URL lists.
import glob
ps = pd.concat([pd.read_csv(f, usecols=lambda c: c in ("season", "team", "team_id"))
                for f in sorted(glob.glob(str(HERE / "raw" / "ncaa_player_stats" / "*.csv")))])
ps["team"] = ps.team.str.strip()
STATS_MANUAL = {"Boston College Eagles": "D017", "Colorado Buffaloes": "D242", "Tex. A&M-Commerce Lions": "D059",
                "Houston Baptist Huskies": "D086", "Mississippi Val. Devilettes": "D130"}
keys = {}
for _, t in teams.iterrows():
    for n in [t.team_name] + str(t.other_names).split(";"):
        if n.strip() and n.strip() != "nan":
            keys.setdefault(norm(n), set()).add(t.team_id)
for _, r in out.dropna(subset=["stats_ncaa_name"]).iterrows():
    keys.setdefault(norm(r.stats_ncaa_name), set()).add(r.team_id)
stats_map = {}
for nm in ps.team.unique():
    if nm in STATS_MANUAL:
        stats_map[nm] = STATS_MANUAL[nm]; continue
    n, best = norm(nm), None
    for k, ids in keys.items():
        if k and len(ids) == 1 and (n == k or n.startswith(k + " ")) and (best is None or len(k) > len(best[0])):
            best = (k, next(iter(ids)))
    stats_map[nm] = best[1] if best else None
unmatched = [k for k, v in stats_map.items() if v is None]
assert not unmatched, f"unmatched NCAA stats team names: {unmatched}"
ps["our_id"] = ps.team.map(stats_map)
dup = ps.drop_duplicates(["season", "team"]).groupby(["season", "our_id"]).team.nunique()
assert (dup == 1).all(), f"two stats teams map to one of ours: {dup[dup > 1]}"
names = ps.drop_duplicates(["our_id", "team"]).groupby("our_id").team.apply(lambda x: "; ".join(sorted(x)))
org24 = ps[ps.season == 2024].dropna(subset=["team_id"]).drop_duplicates("our_id").set_index("our_id").team_id
out["ncaa_stats_team_names"] = out.team_id.map(names)
out["ncaa_org_id"] = out.team_id.map(org24).combine_first(out.ncaa_org_id)
pd.Series(stats_map, name="team_id").rename_axis("ncaa_stats_team").reset_index().to_csv(HERE / "ncaa_stats_team_names.csv", index=False)
out["ncaa_org_id"] = out.ncaa_org_id.astype("Int64")
dup = out[out.athletics_site.notna() & out.athletics_site.duplicated(keep=False)]
assert dup.empty, f"two teams share one website, fix MANUAL: {dup[['team_id', 'team_name', 'athletics_site']].values.tolist()}"
out.to_csv(HERE / "team_sites.csv", index=False)
print(f"Teams: {len(out)}; website found: {out.athletics_site.notna().sum()}; stats.ncaa.org id found: {out.ncaa_org_id.notna().sum()}")
print(f"Needs review: {(out.needs_review == 'Yes').sum()} (manual: {(out.match_method == 'manual').sum()})")
print(out[(out.needs_review == "Yes") & (out.match_method != "manual")][["team_id", "team_name", "stats_ncaa_name", "athletics_site", "match_score"]].to_string())
print("\nNo stats.ncaa.org id:", out[out.ncaa_org_id.isna()].team_name.tolist())
