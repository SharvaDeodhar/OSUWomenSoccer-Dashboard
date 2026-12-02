#!/bin/bash
# Start the schedule optimizer dashboard, then open http://127.0.0.1:5050
cd "$(dirname "$0")"
python3 -m pip install -q --no-warn-script-location -r requirements.txt
python3 app/app.py
