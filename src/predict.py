"""CLI and reusable inference module for phishing URL detection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import explain_risk_signals, extract_features, normalize_url

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "phishing_detector.joblib"


class PhishingDetector:
    """Loads a trained model bundle and scores URLs with explainable signals."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Trained model not found at {model_path}. Run `python src/train.py` first."
            )
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.model_name = bundle["model_name"]
        self.feature_names = bundle["feature_names"]
        self.metrics = bundle.get("metrics", {})

    def predict_url(self, raw_url: str) -> Dict[str, Any]:
        normalized = normalize_url(raw_url)
        features = extract_features(normalized)
        vector = np.asarray([[features[name] for name in self.feature_names]], dtype=float)
        phish_prob = float(self.model.predict_proba(vector)[0][1])
        is_phishing = phish_prob >= 0.5
        return {
            "url": normalized,
            "prediction": "phishing" if is_phishing else "legitimate",
            "is_phishing": is_phishing,
            "phishing_probability": round(phish_prob, 4),
            "confidence": round(phish_prob if is_phishing else 1.0 - phish_prob, 4),
            "risk_level": (
                "High" if phish_prob >= 0.80 else "Medium" if phish_prob >= 0.45 else "Low"
            ),
            "model_name": self.model_name,
            "risk_signals": explain_risk_signals(features),
            "features": features,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a URL as legitimate or phishing.")
    parser.add_argument("--url", required=True, help="URL to inspect.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--json", action="store_true", help="Output raw JSON.")
    args = parser.parse_args()

    detector = PhishingDetector(model_path=args.model)
    result = detector.predict_url(args.url)
    if args.json:
        print(json.dumps(result, indent=2))
        return

    print(f"URL:          {result['url']}")
    print(f"Prediction:   {result['prediction'].upper()} (Risk: {result['risk_level']})")
    print(f"Probability:  {result['phishing_probability'] * 100:.2f}% phishing")
    print(f"Model:        {result['model_name']}")
    if result["risk_signals"]:
        print("Risk signals:")
        for sig in result["risk_signals"]:
            print(f"  - {sig}")
    else:
        print("Risk signals: None detected")


if __name__ == "__main__":
    main()
