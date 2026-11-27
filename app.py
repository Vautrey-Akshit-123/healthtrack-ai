import json
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from flask import Flask, redirect, render_template, request, url_for

from model import PredictionError, SymptomModel, normalize

MAX_INPUT_LEN = 500
SAVE_FILE = Path(os.environ.get("SAVE_FILE", Path(__file__).parent / "saved_results.json"))
_lock = threading.Lock()
IST = timezone(timedelta(hours=5, minutes=30), "IST")


def create_app(model=None) -> Flask:
    app = Flask(__name__)
    app.config["MODEL"] = model or SymptomModel()

    @app.template_filter("pretty_time")
    def pretty_time(iso: str) -> str:
        """Show a stored timestamp in Indian Standard Time, e.g. 27-11-2026 08:20 PM IST."""
        return datetime.fromisoformat(iso).astimezone(IST).strftime("%d-%m-%Y %I:%M %p IST")

    def predict_or_error(raw):
        """Return (predictions, unrecognized, error_message)."""
        if not normalize(raw):
            return None, [], "Please enter at least one symptom"
        if len(raw) > MAX_INPUT_LEN:
            return None, [], f"Input too long (max {MAX_INPUT_LEN} characters)"
        try:
            preds, unknown = app.config["MODEL"].predict(raw)
            return preds, unknown, None
        except PredictionError as exc:
            return None, [], str(exc)

    def read_saved():
        return json.loads(SAVE_FILE.read_text()) if SAVE_FILE.exists() else []

    @app.get("/")
    def index():
        return render_template("index.html", error=None, symptoms="")

    @app.post("/predict")
    def predict():
        raw = request.form.get("symptoms", "")
        preds, unknown, error = predict_or_error(raw)
        if error:
            status = 422 if error.startswith("Unable") else 400
            return render_template("index.html", error=error, symptoms=raw), status
        return render_template(
            "results.html", predictions=preds, unknown=unknown, symptoms=", ".join(normalize(raw))
        )

    @app.post("/save")
    def save():
        # Re-run the model server-side so a client cannot save forged results.
        raw = request.form.get("symptoms", "")
        preds, _, error = predict_or_error(raw)
        if error:
            return render_template("index.html", error=error, symptoms=raw), 400
        entry = {
            "saved_at": datetime.now(IST).isoformat(timespec="seconds"),
            "symptoms": normalize(raw),
            "predictions": preds,
        }
        with _lock:
            data = read_saved()
            data.append(entry)
            SAVE_FILE.write_text(json.dumps(data, indent=2))
        return redirect(url_for("saved"))

    @app.get("/saved")
    def saved():
        with _lock:
            data = read_saved()
        return render_template("saved.html", entries=list(reversed(data)))

    return app


if __name__ == "__main__":
    create_app().run(debug=False)