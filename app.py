"""Flask web UI and REST API for Phishing Website Detection."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

from flask import Flask, jsonify, render_template, request

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import DEFAULT_MODEL_PATH, PhishingDetector

METRICS_PATH = PROJECT_ROOT / "models" / "model_metrics.json"


def create_app(model_path: Path = DEFAULT_MODEL_PATH) -> Flask:
    app = Flask(__name__)
    detector = PhishingDetector(model_path=model_path)

    def _load_metrics() -> Dict[str, Any]:
        if METRICS_PATH.exists():
            return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        return {}

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            result=None,
            url_input="",
            error=None,
            metrics=_load_metrics(),
        )

    @app.post("/analyze")
    def analyze():
        raw_url = request.form.get("url", "").strip()
        metrics = _load_metrics()
        if not raw_url:
            return (
                render_template(
                    "index.html",
                    result=None,
                    url_input="",
                    error="Please enter a URL to analyze.",
                    metrics=metrics,
                ),
                400,
            )
        try:
            result = detector.predict_url(raw_url)
        except ValueError as exc:
            return (
                render_template(
                    "index.html",
                    result=None,
                    url_input=raw_url,
                    error=str(exc),
                    metrics=metrics,
                ),
                400,
            )
        return render_template(
            "index.html",
            result=result,
            url_input=raw_url,
            error=None,
            metrics=metrics,
        )

    @app.post("/api/predict")
    def api_predict():
        payload = request.get_json(silent=True) or {}
        raw_url = payload.get("url", "")
        if not isinstance(raw_url, str) or not raw_url.strip():
            return jsonify({"error": "JSON body must include a non-empty 'url' string."}), 400
        try:
            return jsonify(detector.predict_url(raw_url))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/api/health")
    def api_health():
        return jsonify(
            {
                "status": "ok",
                "model_name": detector.model_name,
                "num_features": len(detector.feature_names),
            }
        )

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
