# Outside data: returning players, transfers, coaching changes, recruiting classes

These scripts collect roster and player data, clean it, and add it to `data/RPI_Model_Data_v2.xlsx`
as **new tabs at the end**. They never change an existing tab. The only exception is that a few rows are
appended to `Sources` and `README`.

## What is already in the workbook

| Tab | What it holds | Seasons |
|---|---|---|
| External Team Map | Each team's athletics website, roster/stats URLs, NCAA stats names | all D-I teams |
| Player Seasons | Every player who appeared: team, class, position, GP, GS, minutes (2024+), goals, assists | 2021–2026 |
| Team Continuity | Returning players; share of last season's starts, goals and minutes that came back; starts lost to seniors; D-I transfers in and out | 2022–2026 |
| Transfers | Players found on a different D-I team than the season before (High / Check), plus players whose roster lists a previous college | 2022–2026 |
| Rosters | Full rosters with class, redshirt, previous school (cleaned and typed: Division I / other college / high school or club) | 2024–2026 |
| Coaching Changes | Head coach each season, and whether it changed | 2025–2026 |
| Recruiting Classes | True first-years per team (class Fr, not redshirt, no previous college) | 2024–2026 |

**Coverage of the scraped seasons:** rosters for about 308 of 350 teams each season, stats for 311 teams (2025) and
253 (2026). About 40 schools don't use the standard Sidearm site layout and are missing, including several strong
programs (e.g. Stanford, UCLA, Notre Dame, Penn State, Virginia). They are listed in `logs/roster_failures.csv`
and `logs/stats_failures.csv`. Their 2021–2024 data from the NCAA files is complete.

Source: stats.ncaa.org player stats as collected by the public
[NCAAWomensSoccerData](https://github.com/dwillis/NCAAWomensSoccerData) project (MIT license). Its 2025
file is nearly empty and its 2026 file stops in September, so those seasons are skipped. The scrapers
below fill them in.

## What the scrapers add (run on your laptop)

| Script | Gets | From | Becomes |
|---|---|---|---|
| `scrape_rosters.py` | Full rosters (class, redshirt, previous school, high school) and coaching staff | each school's athletics site, `/sports/womens-soccer/roster/{season}` | Rosters, Coaching Changes, Recruiting Classes, more Transfers |
| `scrape_school_stats.py` | 2025 and 2026 player stats with minutes | each school's site, `/sports/womens-soccer/stats/{season}` | Player Seasons 2025–2026, Team Continuity 2025–2026 |
| typed in by hand | Published recruiting class rankings | e.g. TopDrawerSoccer's free Top 25 lists | Recruiting Classes (`class_rank`) |

Recruiting rankings are typed in by hand rather than scraped. TopDrawerSoccer's rankings are mostly
behind its subscription, and its site isn't something to crawl automatically. To add them, copy
`raw/recruiting/recruiting_class_rankings_TEMPLATE.csv` to `raw/recruiting/recruiting_class_rankings.csv`
and fill it in.

### How they behave

- **One request every 3 seconds per site.** A full run is about 350 teams × 3 seasons. With most pages
  cached after the first run, expect roughly 1–2 hours for rosters and about 1 hour for stats.
- **Checks robots.txt** before every site and skips anything it disallows.
- **Identifies itself honestly.** Before running, put your email in `CONTACT` in `common.py`.
- **Does not retry with tricks.** A 403 or 429 means skip and log. There is no browser spoofing.
- **Caches every page** in `cache/`. Re-running never re-downloads, so you can stop and restart any time.
- Logs go to `logs/`:
  - `fetch_log.jsonl` records every request.
  - `roster_failures.csv` and `stats_failures.csv` list teams whose page couldn't be parsed. A few
    schools don't use the standard page layout; add those by hand or skip them.

## Run it

Easiest: `bash run_all.sh` does every step below in order. Or step by step:


```bash
cd scrapers
pip install -r ../requirements.txt

# 0. (already done) build the team -> website map. Re-run only if Teams changes.
python build_team_map.py ../data/RPI_Model_Data_v2.xlsx

# 1. Test on one team first (Ohio State) and look at the output
python scrape_rosters.py --seasons 2026 --teams D212
python scrape_school_stats.py --seasons 2026 --teams D212

# 2. Full runs
python scrape_rosters.py --seasons 2024 2025 2026
python scrape_school_stats.py --seasons 2025 2026

# 3. Clean everything and add it to the workbook (rebuilds only the tabs it owns)
python integrate_external.py ../data/RPI_Model_Data_v2.xlsx
```

Then open the workbook in Excel and save it once, so the formulas in the original tabs are recalculated.

## How the cleaning works (`integrate_external.py`)

- **Teams:** every outside name is mapped to our `team_id` through `team_sites.csv` and
  `ncaa_stats_team_names.csv`. The run stops if any name is unmatched, or if two names land on one team in
  the same season.
- **Names:** "Last, First" becomes "First Last". Accents and suffixes are dropped for matching only.
- **Class:** Fr / So / Jr / Sr / Gr. Redshirt is kept as its own column.
- **Position:** F / M / D / GK, or combinations like FM.
- **Duplicates:** the same player on the same team in the same season is kept once.
- **Incomplete seasons:** any season file covering fewer than 300 teams is skipped.
- **Transfers:** two sources.
  - Player stats: the same name appears on exactly one team each season, at different teams, and the
    class doesn't go backwards. These are tagged `High` or `Check`.
  - Rosters: the school's own "previous school" field.
- **Coaching changes:** the head coach on this season's roster page differs from last season's.
- **Recruiting class:** first-year players with no previous college, plus a typed-in rank where available.
- **Re-runs:** the script deletes and rebuilds only its own tabs. Sources and README rows are added once.

## Daily run
`daily_update.py` is the daily job (run by GitHub Actions at 5:00 AM, see the main README). It scrapes only the latest
season with `--merge`, so a team whose page fails keeps its last good rows, and reports which teams changed.
Speed settings (environment variables): `SCRAPE_WORKERS` (schools at once, default 1), `SCRAPE_GLOBAL_GAP` (seconds
between any two requests, default 1.5), `SCRAPE_MAX_SECONDS_PER_PAGE` (default 45). Each school's own site always gets
at least 3 seconds (or its Crawl-delay) between requests. `integrate_external.py` keeps the workbook's calculated
formula values when it saves (`xlsx_values.py`), so pandas and the model can read it without Excel.

## Files

```
build_team_map.py          team_id -> website / NCAA names   -> team_sites.csv, ncaa_stats_team_names.csv
common.py                  polite fetch: robots.txt, per-site delay, cache, log, parallel helper
daily_update.py            daily job: latest season only, change report, rebuild if changed
xlsx_values.py             keeps calculated values when the workbook is saved
scrape_rosters.py          rosters + staff                   -> raw/rosters/
scrape_school_stats.py     player stats 2025+                -> raw/school_stats/
scrape_coaching_changes.py (not used: Wikipedia's robots.txt disallows automated access to its API paths)
integrate_external.py      clean + add tabs to the workbook
reference/                 source lists + their MIT licenses
raw/ncaa_player_stats/     NCAA player stats 2021-2024 (public GitHub data)
```

Manual fixes in `team_sites.csv` are marked `match_method = manual`; check those 12 websites once. They
are mostly schools new to Division I and schools whose names changed.
