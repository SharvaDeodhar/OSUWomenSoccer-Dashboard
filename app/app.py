"""Dashboard server for the OSU non-conference schedule optimizer.

Run from the project folder:
    python3 app/app.py
then open http://127.0.0.1:5050 in a browser. (Not port 5000: on macOS, AirPlay Receiver uses it.)

The page sends every input on the form to /api/optimize when "Run optimizer" is clicked; this server
passes them to optimizer.optimize() (Gurobi + season simulation) and returns the results as JSON.
"""
import sys, threading, traceback
from pathlib import Path

from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import optimizer as op  # noqa: E402

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["TEMPLATES_AUTO_RELOAD"] = True          # edited pages show up without a restart
API_VERSION = 3                                    # bumped when the page and the server must change together


@app.context_processor
def asset_version():
    """Add ?v=<last change time> to the CSS / JS links so the browser never runs an old copy of app.js."""
    static = Path(app.static_folder)
    return {"asset_v": int(max(f.stat().st_mtime for f in static.iterdir() if f.is_file())), "api_version": API_VERSION}
_ready = threading.Event()


def _warm_up():
    """Load the stored predictions and workbook once, in the background, so the first run is quick."""
    try:
        op.data(); op.name_index(); op.league("Base")
    finally:
        _ready.set()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    return jsonify({"ready": _ready.is_set()})


@app.get("/api/setup")
def setup():
    _ready.wait()
    P = op.data()["P"]
    return jsonify({"api_version": API_VERSION, "teams": op.team_list(), 
                    "at_large_cutoff_rpi": op.AT_LARGE_CUTOFF_RPI, "big_ten_games": P["scenarios"]["Base"]["G_conf"]})


@app.post("/api/optimize")
def run_optimizer():
    _ready.wait()
    try:
        return jsonify(op.optimize(request.get_json(force=True) or {}))
    except Exception as e:  # show the problem on the page instead of a blank result
        traceback.print_exc()
        return jsonify({"ok": False, "error": f"The optimizer stopped with an error: {e}"}), 500


@app.post("/api/evaluate")
def run_evaluate():
    """Home/away switched on a game card, or results entered in the Full season table."""
    _ready.wait()
    b = request.get_json(force=True) or {}
    try:
        return jsonify(op.evaluate(b.get("inputs") or {}, b.get("games") or [], b.get("results"), b.get("conf")))
    except Exception as e:
        traceback.print_exc()
        return jsonify({"ok": False, "error": f"Could not update the schedule: {e}"}), 500


@app.get("/travel")
def travel_page():
    return render_template("travel.html")


@app.get("/api/travel-settings")
def get_travel():
    return jsonify({"saved": op.travel_settings(), "rates": op.travel_rates(), "bus_models": op.BUS_MODELS,
                    "estimates": {**op.TRAVEL, "fuel_price": op.DIESEL_PRICE}})


@app.post("/api/travel-settings")
def set_travel():
    try:
        saved = op.save_travel_settings(request.get_json(force=True) or {})
        return jsonify({"ok": True, "saved": saved, "rates": op.travel_rates()})
    except (ValueError, TypeError) as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.delete("/api/travel-settings")
def reset_travel():
    op.reset_travel_settings()
    return jsonify({"ok": True, "rates": op.travel_rates()})


def _free_port(start=5050):
    import socket
    for port in range(start, start + 20):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port)); return port
            except OSError:
                continue
    raise SystemExit("No free port between 5050 and 5069.")


if __name__ == "__main__":
    port = _free_port()
    threading.Thread(target=_warm_up, daemon=True).start()
    print(f"\n  Dashboard: open  http://127.0.0.1:{port}  in your browser")
    print("  (Loading predictions takes about 30 seconds the first time. Ctrl+C to stop.)\n")
    app.run(host="127.0.0.1", port=port, debug=False)
