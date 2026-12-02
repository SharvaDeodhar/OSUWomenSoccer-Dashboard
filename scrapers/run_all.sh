#!/bin/bash
# Run every scraper, then add the cleaned data to the workbook. Safe to stop (Ctrl+C) and re-run:
# pages already downloaded are cached in cache/ and are not fetched again.
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p logs
PY="python3 -u"      # -u: show progress lines right away (no output buffering)
echo "== installing packages"; $PY -m pip install -q --no-warn-script-location -r ../requirements.txt
echo "== test: Ohio State 2026";
$PY scrape_rosters.py --seasons 2026 --teams D212
$PY scrape_school_stats.py --seasons 2026 --teams D212
echo "== full run: rosters (about 30-45 min)";  $PY scrape_rosters.py --seasons 2024 2025 2026 | tee logs/rosters_run.txt
echo "== full run: player stats (about 20-30 min)"; $PY scrape_school_stats.py --seasons 2025 2026 | tee logs/stats_run.txt
echo "== adding cleaned data to the workbook"; $PY integrate_external.py ../data/RPI_Model_Data_v2.xlsx | tee logs/integrate_run.txt
echo "== DONE. Tell Claude it finished."
