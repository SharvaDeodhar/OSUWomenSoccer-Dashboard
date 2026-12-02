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

## Refresh after new data
1. `scrapers/run_all.sh` (new rosters / stats) → workbook updated.
2. Re-run `01_prediction_model.ipynb` → `outputs/` updated (in August set `rc.CONTINUITY_MODE = "roster"` first).
3. Restart the dashboard.
