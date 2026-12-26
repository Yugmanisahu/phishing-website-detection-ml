# Phishing Website Detection Using Machine Learning

An end-to-end Python machine learning pipeline that classifies URLs as **legitimate** or **phishing** using **18 lexical and domain-based features**—complete with multi-model benchmarking, 5-fold cross-validation, explainable risk signals, a CLI scorer, a Flask web UI, a REST API, and automated unit tests.

> **Author:** Yugmani Sahu · [LinkedIn](https://www.linkedin.com/in/yugmani-sahu/)

---

## Key Features

- **18 Engineered URL & Domain Features (`src/features.py`):** Length, structure, digit ratio, IPv4 detection, `@` trick, HTTPS scheme, subdomain depth (handling multi-part TLDs like `.co.in`, `.ac.in`, `.co.uk`), known URL shorteners, high-risk keywords, abused TLDs, and hostname Shannon entropy.
- **Zero-Network, Safe Inference:** Inspects URL strings purely lexically without sending requests to potentially malicious hosts.
- **Multi-Model Training & Selection (`src/train.py`):** Compares `Logistic Regression`, `Decision Tree`, `Random Forest`, and `Gradient Boosting` using stratified 80/20 split + 5-fold cross-validation, automatically exporting the top performer to `models/phishing_detector.joblib`.
- **Explainable Output (`src/predict.py`):** Returns phishing probability, risk level (`Low` / `Medium` / `High`), extracted feature values, and human-readable risk signals.
- **Interactive Flask App & REST API (`app.py`):** Web dashboard + `POST /api/predict` + `GET /api/health`.
- **Automated Tests (`tests/test_pipeline.py`):** Unit tests covering feature engineering, edge cases, model inference, and API endpoints (`9/9` passing).

---

## Model Benchmark Results

Evaluated on **3,000 balanced URLs** (2,400 train / 600 holdout test, 18 features, 5-fold stratified CV on training set):

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | 5-Fold CV F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8950 | 0.9044 | 0.8833 | 0.8938 | 0.9739 | 0.9110 ± 0.0163 |
| Decision Tree | 0.9583 | 0.9758 | 0.9400 | 0.9576 | 0.9853 | 0.9692 ± 0.0103 |
| Random Forest | 0.9550 | 0.9565 | 0.9533 | 0.9549 | 0.9888 | 0.9694 ± 0.0099 |
| **Gradient Boosting ★** | **0.9700** | **0.9862** | **0.9533** | **0.9695** | **0.9943** | **0.9723 ± 0.0048** |

> **Dataset note:** The included `data/urls_dataset.csv` is a reproducible **synthetic benchmark** with overlapping hard cases (HTTPS phishing on `.com`, legitimate URLs on `.info`/shorteners/login paths) generated via `data/generate_dataset.py` so the full pipeline runs offline immediately. To train on real-world public feeds (e.g., UCI Phishing Websites, PhishTank, OpenPhish, or Tranco), pass any CSV with `url,label` columns:
> ```bash
> python src/train.py --data path/to/your_urls.csv
> ```

### Evaluation Visuals

| Confusion Matrix | ROC Curves | Feature Importance |
| :---: | :---: | :---: |
| ![Confusion Matrix](reports/confusion_matrix.png) | ![ROC Curves](reports/roc_curves.png) | ![Feature Importance](reports/feature_importance.png) |

---

## Feature Reference (18 Features)

| Category | Features |
| :--- | :--- |
| **Length & Structure** | `url_length`, `hostname_length`, `path_length`, `num_dots`, `num_hyphens`, `num_underscores`, `num_slashes` |
| **Character Distribution** | `num_digits`, `digit_ratio`, `num_special_chars`, `shannon_entropy` |
| **Domain & Security Signals** | `has_ip_address`, `has_at_symbol`, `uses_https`, `subdomain_count`, `is_shortener`, `suspicious_keyword_count`, `suspicious_tld` |

---

## Project Structure

```text
phishing-website-detection-ml/
├── app.py                        # Flask web UI & REST API server
├── data/
│   ├── generate_dataset.py       # Reproducible synthetic dataset generator
│   └── urls_dataset.csv          # Generated 3,000-URL balanced dataset
├── models/
│   ├── model_metrics.json        # Saved benchmark metrics & metadata
│   └── phishing_detector.joblib  # Serialized best model (Gradient Boosting)
├── reports/
│   ├── confusion_matrix.png      # Holdout confusion matrix chart
│   ├── feature_importance.png    # Feature importance chart
│   └── roc_curves.png            # Multi-model ROC comparison chart
├── src/
│   ├── __init__.py
│   ├── features.py               # 18-feature extractor + risk signal explainer
│   ├── predict.py                # Reusable PhishingDetector class + CLI tool
│   └── train.py                  # Training, CV, evaluation & plotting pipeline
├── static/style.css              # UI styling
├── templates/index.html          # Web dashboard template
├── tests/test_pipeline.py        # Unit tests (features, model & API)
└── requirements.txt
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate dataset & retrain all models
python data/generate_dataset.py --samples 3000 --seed 42
python src/train.py

# 3. Run unit tests
python -m unittest discover -s tests -v

# 4. Score a single URL via CLI
python src/predict.py --url "http://paypal-secure-verify.xyz/login?session=89ab12"

# 5. Start the Flask web app & REST API
python app.py
# Open http://127.0.0.1:5000
```

### REST API Example

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"url": "http://185.44.91.12/hdfc/banking/update.html"}'
```

```json
{
  "url": "http://185.44.91.12/hdfc/banking/update.html",
  "prediction": "phishing",
  "is_phishing": true,
  "phishing_probability": 0.5562,
  "confidence": 0.5562,
  "risk_level": "Medium",
  "model_name": "Gradient Boosting",
  "risk_signals": [
    "Uses a raw IP address instead of a registered domain name.",
    "Does not use HTTPS encryption.",
    "Contains 3 high-risk keyword(s) common in credential lures.",
    "Elevated proportion of numeric digits in the URL."
  ]
}
```

---

## License

MIT License — see [LICENSE](LICENSE).
