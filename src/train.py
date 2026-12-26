"""Train, benchmark, and export phishing URL classification models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.generate_dataset import generate_dataset, save_dataset
from src.features import FEATURE_NAMES, extract_feature_matrix


def load_dataset(data_path: Path) -> pd.DataFrame:
    """Load and validate a CSV dataset with 'url' and 'label' columns."""
    if not data_path.exists():
        rows = generate_dataset(n_samples=3000, seed=42)
        save_dataset(rows, data_path)
        print(f"Dataset not found; generated synthetic dataset at {data_path}")

    df = pd.read_csv(data_path)
    required = {"url", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns {sorted(required)}, got {list(df.columns)}")
    df = df.dropna(subset=["url", "label"]).copy()
    df["label"] = df["label"].astype(int)
    unique_labels = set(df["label"].unique())
    if not unique_labels.issubset({0, 1}) or len(unique_labels) < 2:
        raise ValueError("Column 'label' must contain both binary classes 0 (legitimate) and 1 (phishing).")
    return df


def build_models(random_state: int = 42) -> Dict[str, object]:
    """Create candidate classification models for comparison."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.08,
            max_depth=3,
            random_state=random_state,
        ),
    }


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, model_name: str, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Legitimate (0)", "Phishing (1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=12, pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc_curves(roc_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    for name, (fpr, tpr, auc) in roc_data.items():
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Random baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison Across Models")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(model: object, model_name: str, out_path: Path) -> None:
    estimator = model.named_steps["clf"] if hasattr(model, "named_steps") else model
    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_)
        label = "Gini / Split Importance"
    elif hasattr(estimator, "coef_"):
        importances = np.abs(np.asarray(estimator.coef_)[0])
        label = "|Standardized Coefficient|"
    else:
        return

    order = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(7.6, 6.0))
    ax.barh([FEATURE_NAMES[i] for i in order], importances[order], color="#2563eb")
    ax.set_xlabel(label)
    ax.set_title(f"Feature Importance - {model_name}")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_and_evaluate(
    data_path: Path,
    models_dir: Path,
    reports_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, object]:
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(data_path)
    X = np.asarray(extract_feature_matrix(df["url"].tolist()), dtype=float)
    y = df["label"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    results = {}
    roc_data = {}
    trained_models = {}

    best_name = ""
    best_score = (-1.0, -1.0)

    for name, model in build_models(random_state=random_state).items():
        cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, auc)
        trained_models[name] = (model, y_pred)

        results[name] = {
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(float(auc), 4),
            "cv_f1_mean": round(float(cv_f1.mean()), 4),
            "cv_f1_std": round(float(cv_f1.std()), 4),
        }

        candidate_key = (f1, auc)
        if candidate_key > best_score:
            best_score = candidate_key
            best_name = name

    best_model, best_pred = trained_models[best_name]
    bundle = {
        "model": best_model,
        "model_name": best_name,
        "feature_names": FEATURE_NAMES,
        "metrics": results[best_name],
        "dataset_size": int(len(df)),
    }
    model_path = models_dir / "phishing_detector.joblib"
    joblib.dump(bundle, model_path)

    metrics_payload = {
        "best_model": best_name,
        "dataset_path": str(data_path.name),
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "num_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "results": results,
    }
    metrics_path = models_dir / "model_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    plot_confusion_matrix(y_test, best_pred, best_name, reports_dir / "confusion_matrix.png")
    plot_roc_curves(roc_data, reports_dir / "roc_curves.png")
    plot_feature_importance(best_model, best_name, reports_dir / "feature_importance.png")

    print("\n=== Model Evaluation Summary ===")
    header = f"{'Model':<22} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7} {'CV F1':>13}"
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        marker = " *" if name == best_name else ""
        print(
            f"{name:<22} {m['accuracy']:>7.4f} {m['precision']:>7.4f} {m['recall']:>7.4f} "
            f"{m['f1_score']:>7.4f} {m['roc_auc']:>7.4f} {m['cv_f1_mean']:>6.4f}+-{m['cv_f1_std']:.4f}{marker}"
        )
    print(f"\nBest model: {best_name} -> saved to {model_path}")
    print(f"Metrics saved to {metrics_path}")
    print(f"Charts saved to {reports_dir}")
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train phishing URL detection models.")
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "urls_dataset.csv",
        help="Path to CSV with 'url' and 'label' columns.",
    )
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_and_evaluate(
        data_path=args.data,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        test_size=args.test_size,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
