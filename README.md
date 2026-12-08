# OSU Women's Soccer: Non-Conference Schedule Optimizer

A dashboard for the Ohio State women's soccer coaching staff. You enter your scheduling limits (how many games, home
and away, opponent strength, travel), and it builds the non-conference schedule that gives OSU the best RPI and the
best chance at an NCAA at-large bid and a top-16 seed. It then shows how the whole 2027 season is likely to play out.

**Coaches:** the first four sections below are for you. Everything after "For the analytics team" is technical.

---

## How to use the dashboard

| | |
|---|---|
| **1** | **Enter your limits.** Type the number of non-conference games in **Slots**. Count any games you already owe. This is the only box you must fill in (marked with a red *). You can also limit home and away games, opponent strength and travel. Blank means no limit. |
| **2** | **Add games you owe and teams to avoid.** List promised games under **Owed return games**, one per line, like "UNC Wilmington - Home." Use **Never schedule** to rule out a team. |
| **3** | **Click Run Optimizer.** Your schedule usually appears in 10 to 20 seconds. |
| **4** | **Read the results.** Start with the four large numbers at the top. Then look at the game cards. Red means home and dark gray means away. Each card shows our chance to win. |
| **5** | **Make it yours.** Click **Lock** to keep a game or **Exclude** to drop it. Then click **Re-run Optimizer** to get a new schedule. Games you did not lock may change. |
| **6** | **Test a "what if."** Click **Home ⇄** or **Away ⇄** on a card to switch the site, or **Fly ⇄ / Bus ⇄** to switch how the team travels. In the full season table, pick **W**, **T** or **L** to see how a result changes our outlook. The numbers update, but the opponents stay the same. |
| **7** | **Enter real travel costs.** Click **Enter our travel costs** in the Travel box. Until you do, costs are only estimates. |

The dashboard remembers the limits you typed (in that browser), so they are still there next time.

---

## What the results mean

**The four numbers at the top**
- **Predicted RPI rank:** where OSU is expected to finish in the RPI with this schedule, plus the chance of landing
  within 5 spots of it.
- **At-large bid chance:** the chance OSU's RPI is good enough for an NCAA tournament at-large bid.
- **Top-16 seed chance:** the chance of a top-16 seed. It allows for small differences between our RPI calculation
  and the NCAA's official one.
- **Non-conf record (W - T - L):** the expected record in the non-conference games, in whole games, with the exact
  expected numbers underneath (for example "Predicted 5.3 - 0.5 - 0.3").

**Where the schedule lands:** the red dot is OSU's predicted RPI. The darker band is the range OSU finishes in 8 out of
10 simulated seasons. The black line is the RPI usually needed for an at-large bid.

**Where OSU could finish:** the chance of finishing at each rank or better (top 5, top 10, top 16, ...). The highlighted
bar is the group that includes OSU's predicted rank. Top 16 is the seed line.

**Game cards:** opponent, home or away, how OSU travels, win chance, and **RPI if win / tie / loss**, which is OSU's
expected season RPI if that game ends that way. Away cards also show the trip's travel time and cost.

**Full season table:** all 19 games: the 6 non-conference games, 12 Big Ten games and the Big Ten tournament game.
Each has its win, tie and loss chance and a result picker. The bottom row shows the full-season record, RPI and rank.
The 5 Big Ten teams OSU does not play are listed underneath; use **Add to schedule** and **Remove** to swap them.

**Travel:** total cost, trips and flights, miles and hours for the non-conference games.

**A red message at the top** means the schedule breaks one of the limits you entered (for example, over the travel
budget, or the Big Ten slate is not 12 games). The numbers still show, so you can decide what to change.

---

## Open the dashboard (first time)

The dashboard runs on your own computer and opens in your web browser. Setup takes about 10 minutes once.

**1. Install Python** (skip if you already have Python 3.10 or newer)
Download it from [python.org/downloads](https://www.python.org/downloads/) and run the installer.
On Windows, tick **"Add Python to PATH"** on the first screen of the installer.

**2. Get the files**
On this GitHub page, click the green **Code** button, then **Download ZIP**, and unzip it (double-click the file).
If you can't see this page, ask the project team to add you to the repository.

**3. Start the dashboard**

*Mac:* open the **Terminal** app, type `cd ` (with a space), drag the unzipped folder into the Terminal window, press
Return, then run:
```bash
bash run_dashboard.sh
```

*Windows:* open the unzipped folder, click the address bar, type `cmd` and press Enter, then run:
```bash
py -m pip install -r requirements.txt
py app\app.py
```

The first start installs what the dashboard needs (a few minutes, only once).

**4. Open it in your browser**
Go to the address the Terminal prints, usually **http://127.0.0.1:5050**. The page needs about 20–30 seconds to load
the predictions the first time.

**Next time:** repeat step 3 only. **To stop it:** click the Terminal window and press **Ctrl + C**.
Keep the Terminal window open while you use the dashboard; closing it stops the dashboard.

---

## Good to know

- **These are predictions, not guarantees.** They come from simulating the 2027 season thousands of times. Ranks can
  move a lot: for a team in the top 100, a typical miss is about 25 spots.
- **What the predictions use:** every team's results from the last two seasons, conference strength, and how much of
  last season's lineup returns. Recruits and transfers count once rosters are posted in the summer.
- **The 2027 Big Ten schedule is not out yet.** Until it is, the dashboard assumes the same Big Ten opponents and
  home/away sites as 2026. Change them in the full season table to match the real schedule.
- **RPI is our own calculation** of the NCAA formula, RPI = 0.25 × WP + 0.50 × OWP + 0.25 × OOWP, so it can differ
  slightly from the NCAA's official numbers.
- **Travel costs are estimates** (bus $3.50 per mile, flights $450 per person, 30 people) until staff enter real
  costs. Trips of 400 or more road miles each way fly; shorter trips go by bus.
- **The data updates itself every morning.** If you use Git, run `git pull` to get the latest; otherwise download the
  ZIP again. Restart the dashboard afterwards.
- **"The dashboard server is running an older version than this page":** stop the dashboard (Ctrl + C) and start it
  again, then reload the page.
- **The page does not open:** check the Terminal window is still open and use the exact address it printed (if 5050 is
  busy, it picks 5051 or the next free number).

---

## For the analytics team

| Part | File | What it does |
|---|---|---|
| Prediction model | `01_prediction_model.ipynb` (+ `rpi_core.py`) | Rates every D-I team, predicts every possible 2027 game, simulates whole seasons for RPI, rank, rank probabilities and bid chances. Saves everything to `outputs/`. |
| Optimizer | `02_optimizer.ipynb` (+ `optimizer.py`) | Takes the coaches' limits and picks the best non-conference schedule (Gurobi), then simulates it. No default limits: a blank input is not applied. |
| Dashboard | `app/` (Flask) | The coaches' page. Every field is sent to the optimizer when **Run optimizer** is clicked. |
| Data | `data/RPI_Model_Data_v2.xlsx`, `scrapers/` | Workbook and the outside-data scrapers (see `scrapers/README.md`). |

Run locally: `bash run_dashboard.sh` (installs packages, starts the server on port 5050, or the next free port).

### Solver
The optimizer uses **gurobipy** when it is installed with a valid license, and otherwise **HiGHS** (free, inside scipy),
which finds the same exact optimum. The page shows which one ran ("Solved in …").
- Gurobi's free license comes with gurobipy 13+, which needs **Python 3.10 or newer**. On Python 3.9, pip installs an
  older gurobipy whose free license expired on Nov 23, 2026, so the optimizer switches to HiGHS automatically.
- To use Gurobi: run with Python 3.10+ (for example Anaconda's Python), or install a free Gurobi academic license.

### Editing a schedule by hand (how it works)
- **Home ⇄ Away** and **Fly ⇄ Bus** on a game card switch that game and re-score the whole dashboard (no
  re-optimizing). A switch that breaks a limit still happens; the page scrolls up to a message naming the limit.
- **Full season table:** the 12 Big Ten games start as the 2026 opponents and sites (the model's template). Big Ten
  rows show both the home and the away chance; switch a game's site, remove it, or add one of the 5 Big Ten teams not
  on the slate. Changing the Big Ten slate or a site re-runs the simulation.
- Entered results move OSU's RPI in each simulated season (only the WP part of those games changes), and OSU is
  re-ranked against every other team's simulated RPI. Other teams' seasons stay as simulated.
- The **Pred.** button shows our pick for each game; the picks add up to the whole-game record in the Expected
  record box (highest loss chances are the predicted losses, then highest tie chances the predicted ties).

### Travel costs
Staff values from **Travel → Enter our travel costs** (fixed cost per bus trip, bus model → typical MPG, diesel price,
other cost per mile, flight cost per person) are saved in `data/travel_settings.json` and used on every run.
Bus $/mile = diesel price / MPG + other $/mile. "Go back to the estimates" deletes that file.

### Daily data refresh (GitHub Actions, 5:00 AM)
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
Run it by hand: **Actions → Daily data refresh → Run workflow**. Because the job commits to `main`, run
`git pull --rebase` before editing. Running the same steps on a Mac instead: `bash scrapers/install_daily_scrape.sh`
(only runs while the Mac is on).

### Refresh after new data (by hand)
1. `scrapers/run_all.sh` (full re-scrape of all seasons; the daily job only does the latest) → workbook updated.
2. Re-run `01_prediction_model.ipynb` → `outputs/` updated (in August set `rc.CONTINUITY_MODE = "roster"` first).
3. Restart the dashboard.
