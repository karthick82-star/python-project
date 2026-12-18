"""End-to-end automated tests for cleaning, analytics, ML, DB, and Flask API."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from main import create_app
from src.data_analysis.analyzer import generate_eda_charts, run_all_analytics
from src.data_analysis.report_generator import generate_markdown_report, generate_pdf_report
from src.data_cleaning.cleaner import clean_datasets, inspect_dataset_directory, load_raw_datasets
from src.database.db_manager import DatabaseManager
from src.feature_engineering.features import (
    PRE_DELIVERY_CATEGORICAL_FEATURES,
    PRE_DELIVERY_NUMERIC_FEATURES,
    build_order_master_table,
    prepare_ml_dataset,
)
from src.machine_learning.predictor import predict_order_risk, train_and_evaluate_models


def _write_test_olist_csvs(dataset_dir: Path, n_orders: int = 80) -> None:
    """Create temporary Olist-schema CSVs strictly inside pytest tmp_path."""
    rng = np.random.default_rng(42)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    states = ["SP", "RJ", "MG", "RS", "BA"]
    cities = {"SP": "Sao Paulo", "RJ": "Rio de Janeiro", "MG": "Belo Horizonte", "RS": "Porto Alegre", "BA": "Salvador"}
    zips = {"SP": "01001", "RJ": "20010", "MG": "30110", "RS": "90010", "BA": "40010"}
    cats = ["bed_bath_table", "electronics", "furniture_decor", "sports_leisure"]

    cust_rows, seller_rows, prod_rows = [], [], []
    order_rows, item_rows, pay_rows, rev_rows = [], [], [], []

    for i in range(10):
        st = states[i % len(states)]
        seller_rows.append({
            "seller_id": f"seller_{i}",
            "seller_zip_code_prefix": zips[st],
            "seller_city": cities[st],
            "seller_state": st,
        })
        prod_rows.append({
            "product_id": f"prod_{i}",
            "product_category_name": cats[i % len(cats)],
            "product_name_lenght": 40,
            "product_description_lenght": 200,
            "product_photos_qty": 2,
            "product_weight_g": float(500 + i * 350),
            "product_length_cm": 25.0,
            "product_height_cm": 15.0,
            "product_width_cm": 20.0,
        })

    base_ts = pd.Timestamp("2023-01-01 10:00:00")
    for i in range(n_orders):
        st = states[i % len(states)]
        cid = f"cust_{i}"
        oid = f"order_{i}"
        cust_rows.append({
            "customer_id": cid,
            "customer_unique_id": f"uniq_{i}",
            "customer_zip_code_prefix": zips[st],
            "customer_city": cities[st],
            "customer_state": st,
        })

        purchase = base_ts + pd.Timedelta(days=int(i * 2))
        approved = purchase + pd.Timedelta(hours=2)
        est_days = 12 if st in ("SP", "RJ") else 18
        estimated = purchase + pd.Timedelta(days=est_days)

        if i % 15 == 0:
            status = "canceled"
            carrier = pd.NaT
            delivered = pd.NaT
            score = 1
        else:
            status = "delivered"
            is_late = (i % 4 == 0)
            actual_days = est_days + (5 if is_late else -3)
            carrier = approved + pd.Timedelta(days=2 if not is_late else 5)
            delivered = purchase + pd.Timedelta(days=actual_days)
            score = 2 if is_late else 5

        order_rows.append({
            "order_id": oid,
            "customer_id": cid,
            "order_status": status,
            "order_purchase_timestamp": purchase.strftime("%Y-%m-%d %H:%M:%S"),
            "order_approved_at": approved.strftime("%Y-%m-%d %H:%M:%S"),
            "order_delivered_carrier_date": carrier.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(carrier) else "",
            "order_delivered_customer_date": delivered.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(delivered) else "",
            "order_estimated_delivery_date": estimated.strftime("%Y-%m-%d %H:%M:%S"),
        })

        item_rows.append({
            "order_id": oid,
            "order_item_id": 1,
            "product_id": f"prod_{i % 10}",
            "seller_id": f"seller_{i % 10}",
            "shipping_limit_date": (purchase + pd.Timedelta(days=4)).strftime("%Y-%m-%d %H:%M:%S"),
            "price": float(50 + (i % 5) * 40),
            "freight_value": float(12 + (i % 4) * 8),
        })

        pay_rows.append({
            "order_id": oid,
            "payment_sequential": 1,
            "payment_type": "credit_card" if i % 2 == 0 else "boleto",
            "payment_installments": 1 + (i % 4),
            "payment_value": float(62 + (i % 5) * 40),
        })

        rev_rows.append({
            "review_id": f"rev_{i}",
            "order_id": oid,
            "review_score": score,
            "review_comment_title": "",
            "review_comment_message": "",
            "review_creation_date": (purchase + pd.Timedelta(days=20)).strftime("%Y-%m-%d %H:%M:%S"),
            "review_answer_timestamp": (purchase + pd.Timedelta(days=21)).strftime("%Y-%m-%d %H:%M:%S"),
        })

    geo_rows = [
        {"geolocation_zip_code_prefix": "01001", "geolocation_lat": -23.55, "geolocation_lng": -46.63, "geolocation_city": "Sao Paulo", "geolocation_state": "SP"},
        {"geolocation_zip_code_prefix": "20010", "geolocation_lat": -22.90, "geolocation_lng": -43.17, "geolocation_city": "Rio de Janeiro", "geolocation_state": "RJ"},
        {"geolocation_zip_code_prefix": "30110", "geolocation_lat": -19.91, "geolocation_lng": -43.93, "geolocation_city": "Belo Horizonte", "geolocation_state": "MG"},
        {"geolocation_zip_code_prefix": "90010", "geolocation_lat": -30.03, "geolocation_lng": -51.23, "geolocation_city": "Porto Alegre", "geolocation_state": "RS"},
        {"geolocation_zip_code_prefix": "40010", "geolocation_lat": -12.97, "geolocation_lng": -38.50, "geolocation_city": "Salvador", "geolocation_state": "BA"},
    ]

    pd.DataFrame(order_rows).to_csv(dataset_dir / "orders_dataset.csv", index=False)
    pd.DataFrame(item_rows).to_csv(dataset_dir / "order_items_dataset.csv", index=False)
    pd.DataFrame(cust_rows).to_csv(dataset_dir / "customers_dataset.csv", index=False)
    pd.DataFrame(seller_rows).to_csv(dataset_dir / "sellers_dataset.csv", index=False)
    pd.DataFrame(prod_rows).to_csv(dataset_dir / "products_dataset.csv", index=False)
    pd.DataFrame(pay_rows).to_csv(dataset_dir / "payments_dataset.csv", index=False)
    pd.DataFrame(rev_rows).to_csv(dataset_dir / "reviews_dataset.csv", index=False)
    pd.DataFrame(geo_rows).to_csv(dataset_dir / "geolocation_dataset.csv", index=False)


def test_missing_dataset_returns_not_ready(tmp_path: Path) -> None:
    status = inspect_dataset_directory(tmp_path / "dataset")
    assert status["ready"] is False
    assert status["present_count"] == 0
    assert len(status["missing_datasets"]) == 7


def test_end_to_end_pipeline_analytics_ml_db_and_reports(tmp_path: Path) -> None:
    ds_dir = tmp_path / "dataset"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    _write_test_olist_csvs(ds_dir, n_orders=80)

    raw = load_raw_datasets(ds_dir)
    cleaned, summary = clean_datasets(raw)
    assert summary["orders"]["cleaned_rows"] == 80

    master = build_order_master_table(cleaned)
    assert len(master) == 80

    # Verify zero post-delivery leakage in ML feature matrix
    x, y = prepare_ml_dataset(master)
    expected_cols = set(PRE_DELIVERY_NUMERIC_FEATURES) | set(PRE_DELIVERY_CATEGORICAL_FEATURES)
    assert set(x.columns) == expected_cols
    assert "actual_delivery_days" not in x.columns
    assert "delay_days" not in x.columns
    assert "review_score" not in x.columns
    assert y.nunique() == 2

    # Analytics modules
    analytics = run_all_analytics(master)
    assert analytics["module1_overall"]["total_orders"] == 80
    assert analytics["module4_satisfaction"]["late_impact"]["score_drop"] > 0
    assert len(analytics["module5_sellers"]["sellers"]) > 0
    assert len(analytics["module6_geography"]["state_performance"]) == 5

    # Database persistence (SQLite fallback in test env)
    db = DatabaseManager(reports_dir / "test.db")
    db_res = db.persist_cleaned_tables(cleaned)
    assert db_res["tables"]["orders"] == 80

    # ML training & prediction
    ml_res = train_and_evaluate_models(master, models_dir)
    assert set(ml_res["models"].keys()) == {"Logistic Regression", "Decision Tree", "Random Forest"}
    pred = predict_order_risk(
        {"estimated_delivery_days": 8, "seller_customer_distance_km": 1200, "customer_state": "BA", "seller_state": "SP"},
        models_dir,
    )
    assert pred["risk_level"] in {"Low", "Medium", "High"}
    assert len(pred["key_factors"]) >= 1

    # Charts & Reports
    figs = generate_eda_charts(master, reports_dir / "figures")
    assert len(figs) == 3
    md_path = generate_markdown_report(analytics, summary, ml_res, reports_dir / "report.md")
    pdf_path = generate_pdf_report(analytics, summary, ml_res, reports_dir / "report.pdf")
    assert md_path.is_file() and md_path.stat().st_size > 100
    assert pdf_path.is_file() and pdf_path.stat().st_size > 500


def test_flask_api_upload_process_filter_predict_export(tmp_path: Path) -> None:
    (tmp_path / "dataset").mkdir()
    (tmp_path / "models").mkdir()
    (tmp_path / "reports").mkdir()
    (tmp_path / "dashboard").mkdir()
    (tmp_path / "dashboard" / "index.html").write_text("<html>ok</html>", encoding="utf-8")

    app = create_app(tmp_path)
    client = app.test_client()

    # Before upload: status says not ready, analytics returns 400
    st0 = client.get("/api/status").get_json()
    assert st0["dataset"]["ready"] is False
    assert client.get("/api/analytics").status_code == 400

    # Generate temp CSVs in a separate folder and upload via /api/upload
    src_csvs = tmp_path / "incoming"
    _write_test_olist_csvs(src_csvs, n_orders=60)
    data = {
        "files": [
            (io.BytesIO(p.read_bytes()), p.name)
            for p in src_csvs.glob("*.csv")
        ]
    }
    up_res = client.post("/api/upload", data=data, content_type="multipart/form-data")
    assert up_res.status_code == 200
    assert up_res.get_json()["dataset"]["ready"] is True

    # Process pipeline
    proc_res = client.post("/api/process")
    assert proc_res.status_code == 200
    assert proc_res.get_json()["rows_processed"] == 60

    # Filtered analytics
    an_res = client.get("/api/analytics?state=SP")
    assert an_res.status_code == 200
    assert an_res.get_json()["module1_overall"]["total_orders"] == 12

    # Prediction
    pr_res = client.post("/api/predict", json={"estimated_delivery_days": 10, "customer_state": "RJ", "seller_state": "SP"})
    assert pr_res.status_code == 200
    assert "risk_level" in pr_res.get_json()

    # Exports
    assert client.get("/api/export/csv").status_code == 200
    assert client.get("/api/export/pdf").status_code == 200
    assert client.get("/api/export/markdown").status_code == 200
