#!/usr/bin/env python3
"""
app.py - the Flask web application.

    python app.py                      # development server on http://127.0.0.1:5000
    gunicorn app:app                   # production (Render, Docker)

Pages:  /  (home)   /predict   /dashboard   /about        API: POST /api/predict   GET /health
Nothing a user types is stored or logged.
"""
import json
import os

from flask import Flask, jsonify, render_template, request, send_from_directory

import config as cfg
from predict import ModelNotReady, Predictor


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024          # form data is tiny; reject big bodies

    state = {"predictor": None, "error": None}

    def predictor():
        """Load the model on first use (so the site still opens before training)."""
        if state["predictor"] is None:
            try:
                state["predictor"] = Predictor()
                state["error"] = None
            except ModelNotReady as exc:
                state["error"] = str(exc)
            except Exception as exc:  # e.g. scikit-learn version mismatch
                state["error"] = f"The model file could not be loaded ({exc}). Re-run train_model.py with the same environment."
        return state["predictor"]

    @app.context_processor
    def inject_globals():
        p = predictor()
        return {
            "model_ready": p is not None,
            "model_error": state["error"],
            "model_cfg": p.config if p else None,
            "weak_model": bool(p and p.weak),
            "country": cfg.COUNTRY,
            "survey_name": cfg.SURVEY_NAME,
        }

    @app.route("/")
    def index():
        return render_template("index.html", summary=read_json(cfg.DATASET_SUMMARY), metrics=read_json(cfg.METRICS_JSON))

    @app.route("/predict")
    def predict_page():
        p = predictor()
        return render_template("predict.html", features=p.features if p else [])

    @app.post("/api/predict")
    def api_predict():
        p = predictor()
        if p is None:
            return jsonify(ok=False, error=state["error"] or "Model not available."), 503
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(ok=False, error="Send the form values as a JSON object."), 400
        result = p.predict(payload)
        return jsonify(result), (200 if result["ok"] else 400)

    @app.route("/dashboard")
    def dashboard():
        data = {"summary": read_json(cfg.DATASET_SUMMARY), "metrics": read_json(cfg.METRICS_JSON)}
        return render_template("dashboard.html", data=data)

    @app.route("/about")
    def about():
        return render_template("about.html", summary=read_json(cfg.DATASET_SUMMARY))

    @app.route("/reports/visualizations/<path:filename>")
    def visualization(filename):
        return send_from_directory(cfg.VIS_DIR, filename)

    @app.route("/health")
    def health():
        return jsonify(status="ok", model_loaded=predictor() is not None)

    @app.errorhandler(404)
    def not_found(_):
        return render_template("error.html", code=404, text="That page does not exist."), 404

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(ok=False, error="Request too large."), 413

    @app.errorhandler(500)
    def server_error(_):
        if request.path.startswith("/api/"):
            return jsonify(ok=False, error="Something went wrong on the server."), 500
        return render_template("error.html", code=500, text="Something went wrong on our side."), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
