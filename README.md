# OSU Women's Soccer: RPI prediction model + non-conference schedule optimizer

| Part | File | What it does |
|---|---|---|
| Prediction model | `01_prediction_model.ipynb` (+ `rpi_core.py`) | Rates every D-I team, predicts every possible 2027 game, simulates whole seasons for RPI, rank, rank probabilities and bid chances. Saves everything to `outputs/`. |
| Optimizer | `02_optimizer.ipynb` (+ `optimizer.py`) | Takes the coaches' constraints and picks the best non-conference schedule (Gurobi), then simulates it. |
| Dashboard | `app/` (Flask) | The coaches' page. Every field is sent to the optimizer when **Run optimizer** is clicked. |
| Data | `data/RPI_Model_Data_v2.xlsx`, `scrapers/` | Workbook and the outside-data scrapers (see `scrapers/README.md`). |

## Run the dashboard

```bash
bash run_dashboard.sh        # installs packages, starts the server
```
Open **http://127.0.0.1:5050**. The first run loads the predictions (about 20–30 s); after that each run takes a few seconds.

## Solver
The optimizer uses **gurobipy** when it is installed with a valid license, and otherwise **HiGHS** (free, inside scipy),
which finds the same exact optimum. The page shows which one ran ("Solved in …").
- Gurobi's free license comes with gurobipy 13+, which needs **Python 3.10 or newer**. On Python 3.9, pip installs an
  older gurobipy whose free license expired on Nov 23, 2026, so the optimizer switches to HiGHS automatically.
- To use Gurobi: run with Python 3.10+ (for example Anaconda's Python), or install a free Gurobi academic license.

## Travel costs
Trip costs start as estimates (bus $3.50 per mile, flights $450 per person, 30 people). Staff can enter their own on
the dashboard (**Travel → Enter our travel costs**): fixed cost per bus trip, bus model (fills in a typical MPG),
diesel price and other cost per mile, and flight cost per person. Bus $/mile = diesel price / MPG + other $/mile.
The values are saved in `data/travel_settings.json` and used on every run; "Go back to the estimates" deletes that file.

## Daily data refresh (GitHub Actions, 5:00 AM)
`.github/workflows/daily-data-refresh.yml` runs on GitHub's servers every morning at 5:00 AM Eastern (6:00 AM in
summer); no laptop needs to be on. It runs `scrapers/daily_update.py --rebuild`, which:
1. Scrapes only the most recent data: this season's rosters (in Jan–Jul, the coming season's, once posted) and, in
   Aug–Dec, this season's player stats. Older seasons are never re-scraped. About 6 schools are read at a time; each
   school's own site still gets a 3-second pause (or its robots.txt Crawl-delay) between requests.
2. Keeps the last good data for any team whose page fails that day.
3. If any team's data changed: updates the workbook (calculated values are kept, see `scrapers/xlsx_values.py`),
   re-runs `01_prediction_model.ipynb`, and commits the new data and predictions to `main`.
4. Comments on the **Daily data refresh log** issue (emailed to the repo owner) when the data changed or the run failed.
   Days with no changes send nothing. A run fails if more than half of the teams that had data cannot be read.

Expected time: about 15–20 minutes on days with changes, less without (well under GitHub's free 2,000 minutes a month).
Run it by hand: **Actions → Daily data refresh → Run workflow**. Because the job commits to `main`, run `git pull`
before editing. Running the same steps on a Mac instead: `bash scrapers/install_daily_scrape.sh` (only runs while the Mac is on).
The dashboard picks up new predictions after a `git pull` and a restart.

## Refresh after new data
1. `scrapers/run_all.sh` (full re-scrape of all seasons; the daily job only does the latest) → workbook updated.
2. Re-run `01_prediction_model.ipynb` → `outputs/` updated (in August set `rc.CONTINUITY_MODE = "roster"` first).
3. Restart the dashboard.
