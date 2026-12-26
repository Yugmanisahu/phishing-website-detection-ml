"""Unit tests for feature extraction, model inference, and Flask API."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app
from src.features import FEATURE_NAMES, explain_risk_signals, extract_features, normalize_url
from src.predict import PhishingDetector


class TestFeatureExtraction(unittest.TestCase):
    def test_extracts_all_18_features(self) -> None:
        features = extract_features("https://www.python.org/downloads/")
        self.assertEqual(len(features), 18)
        self.assertEqual(list(features.keys()), FEATURE_NAMES)
        self.assertEqual(features["uses_https"], 1.0)
        self.assertEqual(features["has_ip_address"], 0.0)
        self.assertEqual(features["is_shortener"], 0.0)

    def test_detects_ip_at_symbol_and_keywords(self) -> None:
        url = "http://paypal.com@185.44.91.12/secure/login/verify.html"
        features = extract_features(url)
        self.assertEqual(features["has_ip_address"], 1.0)
        self.assertEqual(features["has_at_symbol"], 1.0)
        self.assertEqual(features["uses_https"], 0.0)
        self.assertGreaterEqual(features["suspicious_keyword_count"], 2.0)
        signals = explain_risk_signals(features)
        self.assertGreaterEqual(len(signals), 3)

    def test_multipart_tld_subdomain_count(self) -> None:
        features = extract_features("https://portal.nptel.ac.in/courses")
        self.assertEqual(features["subdomain_count"], 1.0)

    def test_normalize_adds_scheme(self) -> None:
        self.assertEqual(normalize_url("example.com/path"), "http://example.com/path")

    def test_empty_url_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            extract_features("   ")


class TestModelAndAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.detector = PhishingDetector()
        cls.app = create_app()
        cls.client = cls.app.test_client()

    def test_legitimate_url_prediction(self) -> None:
        res = self.detector.predict_url("https://docs.python.org/3/tutorial/")
        self.assertEqual(res["prediction"], "legitimate")
        self.assertLess(res["phishing_probability"], 0.5)

    def test_phishing_url_prediction(self) -> None:
        res = self.detector.predict_url("http://paypal-secure-verify-account.xyz/login?session=a91bc82")
        self.assertEqual(res["prediction"], "phishing")
        self.assertGreater(res["phishing_probability"], 0.5)

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["num_features"], 18)

    def test_predict_api_valid_and_invalid(self) -> None:
        ok_resp = self.client.post("/api/predict", json={"url": "https://github.com/Yugmanisahu"})
        self.assertEqual(ok_resp.status_code, 200)
        self.assertIn("phishing_probability", ok_resp.get_json())

        bad_resp = self.client.post("/api/predict", json={"url": ""})
        self.assertEqual(bad_resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
