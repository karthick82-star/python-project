"""Main entry point and Flask REST API for E-Commerce Fulfilment & Delivery Performance Analysis."""

from __future__ import annotations

import argparse
import io
import threading
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_file, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

from src.data_analysis.analyzer import (
    apply_filters,
    generate_eda_charts,
    get_filter_options,
    run_all_analytics,
)
from src.data_analysis.report_generator import generate_markdown_report, generate_pdf_report
from src.data_cleaning.cleaner import (
    DATASET_SPECS,
    DatasetNotReadyError,
    clean_datasets,
    inspect_dataset_directory,
    load_raw_datasets,
)
from src.database.db_manager import DatabaseManager
from src.database.firebase_manager import FirebaseManager
from src.feature_engineering.features import build_order_master_table
from src.machine_learning.predictor import (
    load_ml_metrics,
    predict_order_risk,
    train_and_evaluate_models,
)

BASE_DIR = Path(__file__).resolve().parent


class PipelineState:
    """Thread-safe in-memory cache of the processed dataset, cleaning summary, and DB/ML status."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.dataset_dir = base_dir / "dataset"
        self.models_dir = base_dir / "models"
        self.reports_dir = base_dir / "reports"
        self.dashboard_dir = base_dir / "dashboard"

        self.lock = threading.Lock()
        self.master_df = None
        self.cleaning_summary: dict[str, Any] = {}
        self.db_status: dict[str, Any] = {"backend": "not_run", "tables": {}}
        self.firebase_manager = FirebaseManager()
        self.firebase_status: dict[str, Any] = self.firebase_manager.last_status
        self.ml_results: dict[str, Any] | None = load_ml_metrics(self.models_dir)
        self.last_error: str | None = None

    def run_pipeline(self) -> dict[str, Any]:
        """Load CSVs, clean data, build features, persist to DB, train ML, and generate reports."""
        with self.lock:
            self.last_error = None
            raw_tables = load_raw_datasets(self.dataset_dir)
            cleaned_tables, cleaning_summary = clean_datasets(raw_tables)
            master = build_order_master_table(cleaned_tables)

            db_manager = DatabaseManager(self.reports_dir / "olist_analytics.db")
            db_status = db_manager.persist_cleaned_tables(cleaned_tables)

            ml_results = train_and_evaluate_models(master, self.models_dir)
            analytics = run_all_analytics(master)

            generate_eda_charts(master, self.reports_dir / "figures")
            generate_markdown_report(
                analytics,
                cleaning_summary,
                ml_results,
                self.reports_dir / "analytical_report.md",
            )
            generate_pdf_report(
                analytics,
                cleaning_summary,
                ml_results,
                self.reports_dir / "analytical_report.pdf",
            )

            self.master_df = master
            self.cleaning_summary = cleaning_summary
            self.db_status = db_status
            self.ml_results = ml_results
            self.firebase_status = self.firebase_manager.sync_analytics_snapshot(
                analytics, cleaning_summary, ml_results
            )

            return {
                "status": "ok",
                "rows_processed": int(len(master)),
                "cleaning_summary": cleaning_summary,
                "database": db_status,
                "firebase": self.firebase_status,
                "best_model": ml_results.get("best_model"),
            }

    def ensure_loaded(self) -> bool:
        """Load and process dataset automatically if all 8 CSVs exist and master_df is not yet cached."""
        if self.master_df is not None:
            return True
        inspection = inspect_dataset_directory(self.dataset_dir)
        if not inspection["ready"]:
            return False
        try:
            self.run_pipeline()
            return True
        except Exception as exc:
            self.last_error = str(exc)
            return False


def _accepted_filename_set() -> set[str]:
    names: set[str] = {"product_category_name_translation.csv"}
    for spec in DATASET_SPECS.values():
        names.update(spec.accepted_filenames)
    return names


def create_app(base_dir: Path | None = None) -> Flask:
    """Create and configure the Flask application."""
    root = base_dir or BASE_DIR
    state = PipelineState(root)

    app = Flask(__name__, static_folder=str(state.dashboard_dir), static_url_path="")
    CORS(app)
    app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024  # 512 MB max upload
    app.extensions["pipeline_state"] = state

    def _extract_filters() -> dict[str, Any]:
        return {
            "start_date": request.args.get("start_date") or None,
            "end_date": request.args.get("end_date") or None,
            "state": request.args.get("state") or "ALL",
            "city": request.args.get("city") or "ALL",
            "category": request.args.get("category") or "ALL",
            "seller_id": request.args.get("seller_id") or "ALL",
        }

    @app.route("/")
    def index() -> Any:
        return send_from_directory(state.dashboard_dir, "index.html")

    @app.route("/api/status", methods=["GET"])
    def api_status() -> Any:
        inspection = inspect_dataset_directory(state.dataset_dir)
        pipeline_ready = state.master_df is not None
        return jsonify(
            {
                "dataset": inspection,
                "pipeline_processed": pipeline_ready,
                "cleaning_summary": state.cleaning_summary,
                "database": state.db_status,
                "firebase": state.firebase_status,
                "ml_ready": state.ml_results is not None,
                "last_error": state.last_error,
            }
        )

    @app.route("/api/upload", methods=["POST"])
    def api_upload() -> Any:
        if "files" not in request.files and "file" not in request.files:
            return jsonify({"error": "No CSV files provided in request."}), 400

        uploaded_files = request.files.getlist("files") or request.files.getlist("file")
        allowed = _accepted_filename_set()
        saved: list[str] = []
        rejected: list[str] = []

        state.dataset_dir.mkdir(parents=True, exist_ok=True)
        for f in uploaded_files:
            if not f or not f.filename:
                continue
            fname = secure_filename(f.filename)
            if fname not in allowed:
                rejected.append(fname)
                continue
            # Remove any other accepted filename variant for the same dataset key
            for spec in DATASET_SPECS.values():
                if fname in spec.accepted_filenames:
                    for old_name in spec.accepted_filenames:
                        old_path = state.dataset_dir / old_name
                        if old_path.is_file() and old_path.name != fname:
                            old_path.unlink()
            dest = state.dataset_dir / fname
            f.save(dest)
            saved.append(fname)

        if not saved and rejected:
            return jsonify(
                {
                    "error": f"Unsupported filename(s): {', '.join(rejected)}",
                    "accepted_filenames": sorted(allowed),
                }
            ), 400

        inspection = inspect_dataset_directory(state.dataset_dir)
        return jsonify(
            {
                "saved_files": saved,
                "rejected_files": rejected,
                "dataset": inspection,
            }
        )

    @app.route("/api/dataset/clear", methods=["POST"])
    def api_dataset_clear() -> Any:
        with state.lock:
            for csv_file in state.dataset_dir.glob("*.csv"):
                csv_file.unlink()
            state.master_df = None
            state.cleaning_summary = {}
            state.db_status = {"backend": "not_run", "tables": {}}
            state.ml_results = None
            state.last_error = None
        return jsonify({"status": "cleared", "dataset": inspect_dataset_directory(state.dataset_dir)})

    @app.route("/api/process", methods=["POST"])
    def api_process() -> Any:
        try:
            result = state.run_pipeline()
            return jsonify(result)
        except DatasetNotReadyError as exc:
            return jsonify({"error": str(exc), "missing_datasets": exc.missing_datasets}), 400
        except Exception as exc:
            state.last_error = str(exc)
            return jsonify({"error": str(exc)}), 500

    @app.route("/api/filters", methods=["GET"])
    def api_filters() -> Any:
        if not state.ensure_loaded():
            return jsonify({"error": "Dataset not loaded. Please upload all 8 Olist CSV files."}), 400
        assert state.master_df is not None
        return jsonify(get_filter_options(state.master_df))

    @app.route("/api/analytics", methods=["GET"])
    def api_analytics() -> Any:
        if not state.ensure_loaded():
            return jsonify({"error": "Dataset not loaded. Please upload all 8 Olist CSV files."}), 400
        assert state.master_df is not None
        filters = _extract_filters()
        data = run_all_analytics(state.master_df, filters)
        return jsonify(data)

    @app.route("/api/ml/metrics", methods=["GET"])
    def api_ml_metrics() -> Any:
        if state.ml_results is None:
            if not state.ensure_loaded():
                return jsonify({"error": "ML models not trained yet. Upload and process dataset first."}), 400
        return jsonify(state.ml_results)

    @app.route("/api/firebase/sync", methods=["POST"])
    def api_firebase_sync() -> Any:
        if not state.ensure_loaded():
            return jsonify({"error": "Dataset not loaded."}), 400
        assert state.master_df is not None
        analytics = run_all_analytics(state.master_df)
        state.firebase_status = state.firebase_manager.sync_analytics_snapshot(
            analytics, state.cleaning_summary, state.ml_results
        )
        return jsonify(state.firebase_status)

    @app.route("/api/predict", methods=["POST"])
    def api_predict() -> Any:
        payload = request.get_json(silent=True) or {}
        try:
            if state.ml_results is None:
                state.ensure_loaded()
            result = predict_order_risk(payload, state.models_dir)
            state.firebase_manager.log_prediction(payload, result)
            return jsonify(result)
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/export/csv", methods=["GET"])
    def api_export_csv() -> Any:
        if not state.ensure_loaded():
            return jsonify({"error": "Dataset not loaded."}), 400
        assert state.master_df is not None
        filtered = apply_filters(state.master_df, _extract_filters())
        export_cols = [
            "order_id",
            "order_status",
            "order_purchase_timestamp",
            "customer_city",
            "customer_state",
            "seller_city",
            "seller_state",
            "product_category_name",
            "item_count",
            "total_price",
            "total_freight",
            "estimated_delivery_days",
            "actual_delivery_days",
            "delay_days",
            "delivery_timeliness",
            "review_score",
        ]
        cols = [c for c in export_cols if c in filtered.columns]
        csv_bytes = filtered[cols].to_csv(index=False).encode("utf-8")
        return send_file(
            io.BytesIO(csv_bytes),
            mimetype="text/csv",
            as_attachment=True,
            download_name="olist_delivery_performance_filtered.csv",
        )

    @app.route("/api/export/pdf", methods=["GET"])
    def api_export_pdf() -> Any:
        if not state.ensure_loaded():
            return jsonify({"error": "Dataset not loaded."}), 400
        assert state.master_df is not None
        analytics = run_all_analytics(state.master_df, _extract_filters())
        pdf_path = generate_pdf_report(
            analytics,
            state.cleaning_summary,
            state.ml_results,
            state.reports_dir / "filtered_analytical_report.pdf",
        )
        return send_file(
            pdf_path,
            mimetype="application/pdf",
            as_attachment=True,
            download_name="olist_delivery_performance_report.pdf",
        )

    @app.route("/api/export/markdown", methods=["GET"])
    def api_export_markdown() -> Any:
        if not state.ensure_loaded():
            return jsonify({"error": "Dataset not loaded."}), 400
        assert state.master_df is not None
        analytics = run_all_analytics(state.master_df, _extract_filters())
        md_path = generate_markdown_report(
            analytics,
            state.cleaning_summary,
            state.ml_results,
            state.reports_dir / "filtered_analytical_report.md",
        )
        return send_file(
            md_path,
            mimetype="text/markdown",
            as_attachment=True,
            download_name="olist_delivery_performance_report.md",
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Olist E-Commerce Fulfilment & Delivery Performance Analysis"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Flask bind host")
    parser.add_argument("--port", type=int, default=5000, help="Flask port")
    parser.add_argument(
        "--run-pipeline",
        action="store_true",
        help="Run the full cleaning, DB, ML, and report pipeline and exit",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Use Flask development server instead of Waitress production WSGI server",
    )
    args = parser.parse_args()

    if args.run_pipeline:
        state = PipelineState(BASE_DIR)
        res = state.run_pipeline()
        print("Pipeline completed:", res)
        return

    app = create_app(BASE_DIR)
    if args.dev:
        print(f"Starting Olist Analytics Dashboard (Flask Dev) at http://{args.host}:{args.port}")
        app.run(host=args.host, port=args.port, debug=False)
    else:
        from waitress import serve

        print(f"Starting Olist Analytics Dashboard (Waitress WSGI) at http://{args.host}:{args.port}")
        serve(app, host=args.host, port=args.port, threads=8)


if __name__ == "__main__":
    main()
