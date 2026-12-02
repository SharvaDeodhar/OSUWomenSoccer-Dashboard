#!/bin/bash
# Optional: run the daily refresh on this Mac instead of GitHub Actions (the main way; see
# .github/workflows/daily-data-refresh.yml). Same steps: scrape the latest data and, if anything changed,
# update the workbook and re-run the prediction model. Log: scrapers/logs/daily_YYYY-MM-DD.txt
set -o pipefail
cd "$(dirname "$0")"
mkdir -p logs
export PATH="/opt/homebrew/bin:/usr/local/bin:/Library/Frameworks/Python.framework/Versions/Current/bin:$PATH"
export SCRAPE_WORKERS=6 SCRAPE_GLOBAL_GAP=0.5 SCRAPE_MAX_SECONDS_PER_PAGE=25
python3 -u daily_update.py --rebuild >> "logs/daily_$(date +%F).txt" 2>&1
