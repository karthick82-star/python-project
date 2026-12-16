"""Machine learning training, evaluation, and pre-delivery late-risk prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.feature_engineering.features import (
    PRE_DELIVERY_CATEGORICAL_FEATURES,
    PRE_DELIVERY_NUMERIC_FEATURES,
    prepare_ml_dataset,
)

MODEL_FILENAME = "late_delivery_model.joblib"
METRICS_FILENAME = "ml_metrics.json"


def _build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", max_categories=30)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, list(PRE_DELIVERY_NUMERIC_FEATURES)),
            ("cat", categorical_pipe, list(PRE_DELIVERY_CATEGORICAL_FEATURES)),
        ]
    )


def _extract_feature_importance(pipeline: Pipeline, top_n: int = 12) -> list[dict[str, Any]]:
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]

    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = [f"feature_{i}" for i in range(len(PRE_DELIVERY_NUMERIC_FEATURES))]

    if hasattr(clf, "feature_importances_"):
        raw_scores = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        raw_scores = np.abs(np.asarray(clf.coef_[0], dtype=float))
    else:
        raw_scores = np.zeros(len(feature_names), dtype=float)

    total = float(raw_scores.sum()) or 1.0
    norm_scores = raw_scores / total

    pairs = sorted(
        zip(feature_names, norm_scores),
        key=lambda item: item[1],
        reverse=True,
    )[:top_n]

    return [
        {
            "feature": str(name).replace("num__", "").replace("cat__", ""),
            "importance": round(float(score), 4),
        }
        for name, score in pairs
    ]


def train_and_evaluate_models(
    master: pd.DataFrame,
    models_dir: str | Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train Logistic Regression, Decision Tree, and Random Forest on pre-delivery features."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x, y = prepare_ml_dataset(master)
    if len(x) < 20 or y.nunique() < 2:
        raise ValueError(
            "Insufficient delivered orders with both on-time and late classes to train ML models."
        )

    # Cap training rows at 120,000 for responsive interactive retraining on full Olist (~100k rows)
    if len(x) > 120_000:
        x = x.sample(n=120_000, random_state=random_state)
        y = y.loc[x.index]

    min_class_count = int(y.value_counts().min())
    stratify_arg = y if min_class_count >= 2 else None

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=stratify_arg
    )

    classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10, min_samples_leaf=10, class_weight="balanced", random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
    }

    results: dict[str, Any] = {
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "late_rate_pct": round(float(y.mean()) * 100.0, 2),
        "leakage_free_features": list(PRE_DELIVERY_NUMERIC_FEATURES)
        + list(PRE_DELIVERY_CATEGORICAL_FEATURES),
        "models": {},
        "best_model": None,
        "feature_importance": [],
    }

    best_name = ""
    best_f1 = -1.0
    best_pipeline: Pipeline | None = None

    for name, clf in classifiers.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                ("classifier", clf),
            ]
        )
        pipe.fit(x_train, y_train)
        y_pred = pipe.predict(x_test)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
        feat_imp = _extract_feature_importance(pipe, top_n=12)

        results["models"][name] = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "confusion_matrix": cm,
            "feature_importance": feat_imp,
        }

        if f1 > best_f1 or (f1 == best_f1 and name == "Random Forest"):
            best_f1 = f1
            best_name = name
            best_pipeline = pipe

    results["best_model"] = best_name
    results["feature_importance"] = results["models"][best_name]["feature_importance"]

    # Persist best model & metrics
    joblib.dump(
        {
            "model_name": best_name,
            "pipeline": best_pipeline,
            "feature_importance": results["feature_importance"],
        },
        out_dir / MODEL_FILENAME,
    )
    (out_dir / METRICS_FILENAME).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def load_ml_metrics(models_dir: str | Path) -> dict[str, Any] | None:
    """Load persisted ML evaluation metrics if available."""
    metrics_path = Path(models_dir) / METRICS_FILENAME
    if not metrics_path.is_file():
        return None
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def _compute_risk_factors(row: dict[str, Any], top_global: list[dict[str, Any]]) -> list[str]:
    factors: list[str] = []
    if float(row.get("seller_customer_distance_km", 0)) > 800:
        factors.append(
            f"Long shipping distance ({float(row['seller_customer_distance_km']):.0f} km)"
        )
    if int(row.get("same_state", 1)) == 0:
        factors.append(
            f"Interstate shipment ({row.get('seller_state')} -> {row.get('customer_state')})"
        )
    if float(row.get("estimated_delivery_days", 0)) < 10:
        factors.append(
            f"Tight estimated delivery window ({float(row['estimated_delivery_days']):.1f} days)"
        )
    if float(row.get("total_weight_g", 0)) > 3000:
        factors.append(f"Heavy package weight ({float(row['total_weight_g']):.0f} g)")
    if float(row.get("approval_hours", 0)) > 24:
        factors.append(f"Delayed payment approval ({float(row['approval_hours']):.1f} hours)")
    if float(row.get("freight_ratio", 0)) > 0.35:
        factors.append(f"High freight-to-price ratio ({float(row['freight_ratio']):.2f})")

    if not factors and top_global:
        for item in top_global[:3]:
            factors.append(f"Model driver: {item['feature']} (weight {item['importance']:.2f})")
    return factors[:4]


def predict_order_risk(order_input: dict[str, Any], models_dir: str | Path) -> dict[str, Any]:
    """Predict late delivery probability, risk level, and key drivers for a new order."""
    model_path = Path(models_dir) / MODEL_FILENAME
    if not model_path.is_file():
        raise FileNotFoundError("Trained ML model not found. Please upload dataset and train models first.")

    bundle = joblib.load(model_path)
    pipeline: Pipeline = bundle["pipeline"]
    model_name: str = bundle["model_name"]
    top_global: list[dict[str, Any]] = bundle.get("feature_importance", [])

    total_price = max(float(order_input.get("total_price", 100.0)), 0.0)
    total_freight = max(float(order_input.get("total_freight", 20.0)), 0.0)
    customer_state = str(order_input.get("customer_state", "SP")).upper().strip()
    seller_state = str(order_input.get("seller_state", "SP")).upper().strip()
    dayofweek = int(order_input.get("purchase_dayofweek", 2))

    row = {
        "estimated_delivery_days": float(order_input.get("estimated_delivery_days", 14.0)),
        "shipping_limit_days": float(order_input.get("shipping_limit_days", 5.0)),
        "approval_hours": float(order_input.get("approval_hours", 2.0)),
        "item_count": int(order_input.get("item_count", 1)),
        "total_price": total_price,
        "total_freight": total_freight,
        "freight_ratio": total_freight / total_price if total_price > 0 else 0.0,
        "total_weight_g": float(order_input.get("total_weight_g", 800.0)),
        "product_volume_cm3": float(order_input.get("product_volume_cm3", 3500.0)),
        "payment_value": float(order_input.get("payment_value", total_price + total_freight)),
        "payment_installments": int(order_input.get("payment_installments", 1)),
        "seller_customer_distance_km": float(order_input.get("seller_customer_distance_km", 450.0)),
        "same_state": int(customer_state == seller_state),
        "purchase_month": int(order_input.get("purchase_month", 6)),
        "purchase_dayofweek": dayofweek,
        "purchase_hour": int(order_input.get("purchase_hour", 14)),
        "is_weekend": int(dayofweek >= 5),
        "customer_state": customer_state,
        "seller_state": seller_state,
        "product_category_name": str(order_input.get("product_category_name", "bed_bath_table")).lower().strip(),
        "payment_type": str(order_input.get("payment_type", "credit_card")).lower().strip(),
    }

    input_df = pd.DataFrame([row])
    prob_late = float(pipeline.predict_proba(input_df)[0][1])
    is_late = prob_late >= 0.5

    if prob_late >= 0.65:
        risk_level = "High"
    elif prob_late >= 0.35:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    return {
        "model_used": model_name,
        "prediction": "Late Delivery Likely" if is_late else "On-Time Delivery Likely",
        "is_late_predicted": bool(is_late),
        "late_probability_pct": round(prob_late * 100.0, 2),
        "risk_level": risk_level,
        "key_factors": _compute_risk_factors(row, top_global),
    }
