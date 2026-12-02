#!/bin/bash
# Optional (the main way is GitHub Actions): run once to make this Mac run the daily refresh at 5:00 AM.
#   bash scrapers/install_daily_scrape.sh            turn it on
#   bash scrapers/install_daily_scrape.sh --off      turn it off
# If the Mac is asleep at 5:00 AM, the run happens as soon as it wakes. If it is shut down, that day is skipped.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
LABEL="com.osu.rpi.dailyscrape"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"

if [ "$1" = "--off" ]; then
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
  rm -f "$PLIST"; echo "Daily scrape turned off."; exit 0
fi

mkdir -p "$HOME/Library/LaunchAgents" "$HERE/logs"
sed -e "s#__SCRIPT__#$HERE/daily_scrape.sh#g" -e "s#__LOGS__#$HERE/logs#g" "$HERE/schedule/$LABEL.plist" > "$PLIST"
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "Daily scrape turned on: every day at 5:00 AM."
echo "Logs: $HERE/logs/daily_<date>.txt"
echo "Run it now to test:  launchctl kickstart gui/$(id -u)/$LABEL"
