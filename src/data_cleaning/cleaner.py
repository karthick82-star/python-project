"""Data loading, validation, and cleaning pipeline for the Olist Brazilian E-Commerce dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata and validation rules for an Olist CSV table."""

    key: str
    accepted_filenames: tuple[str, ...]
    required_columns: tuple[str, ...]
    description: str
    required: bool = True


DATASET_SPECS: dict[str, DatasetSpec] = {
    "orders": DatasetSpec(
        key="orders",
        accepted_filenames=("orders_dataset.csv", "olist_orders_dataset.csv"),
        required_columns=(
            "order_id",
            "customer_id",
            "order_status",
            "order_purchase_timestamp",
            "order_estimated_delivery_date",
        ),
        description="Core order lifecycle timestamps and status",
    ),
    "order_items": DatasetSpec(
        key="order_items",
        accepted_filenames=("order_items_dataset.csv", "olist_order_items_dataset.csv"),
        required_columns=(
            "order_id",
            "order_item_id",
            "product_id",
            "seller_id",
            "price",
            "freight_value",
        ),
        description="Line items, prices, freight, and seller assignments",
    ),
    "customers": DatasetSpec(
        key="customers",
        accepted_filenames=("customers_dataset.csv", "olist_customers_dataset.csv"),
        required_columns=(
            "customer_id",
            "customer_unique_id",
            "customer_zip_code_prefix",
            "customer_city",
            "customer_state",
        ),
        description="Customer identifiers and locations",
    ),
    "sellers": DatasetSpec(
        key="sellers",
        accepted_filenames=("sellers_dataset.csv", "olist_sellers_dataset.csv"),
        required_columns=(
            "seller_id",
            "seller_zip_code_prefix",
            "seller_city",
            "seller_state",
        ),
        description="Seller identifiers and locations",
    ),
    "products": DatasetSpec(
        key="products",
        accepted_filenames=("products_dataset.csv", "olist_products_dataset.csv"),
        required_columns=("product_id", "product_category_name"),
        description="Product catalog categories and dimensions",
    ),
    "payments": DatasetSpec(
        key="payments",
        accepted_filenames=(
            "payments_dataset.csv",
            "olist_order_payments_dataset.csv",
            "olist_payments_dataset.csv",
        ),
        required_columns=("order_id", "payment_type", "payment_value"),
        description="Order payment methods, installments, and values",
    ),
    "reviews": DatasetSpec(
        key="reviews",
        accepted_filenames=(
            "reviews_dataset.csv",
            "olist_order_reviews_dataset.csv",
            "olist_reviews_dataset.csv",
        ),
        required_columns=("review_id", "order_id", "review_score"),
        description="Customer review scores and timestamps",
    ),
    "geolocation": DatasetSpec(
        key="geolocation",
        accepted_filenames=("geolocation_dataset.csv", "olist_geolocation_dataset.csv"),
        required_columns=(
            "geolocation_zip_code_prefix",
            "geolocation_lat",
            "geolocation_lng",
        ),
        description="Brazilian/regional ZIP code prefix coordinates (optional)",
        required=False,
    ),
}


class DatasetNotReadyError(RuntimeError):
    """Raised when one or more required Olist CSV files are missing or invalid."""

    def __init__(self, message: str, missing_datasets: list[str] | None = None) -> None:
        super().__init__(message)
        self.missing_datasets = missing_datasets or []


def resolve_dataset_file(dataset_dir: Path, spec: DatasetSpec) -> Path | None:
    """Find the first matching CSV file in dataset_dir for a given DatasetSpec."""
    for filename in spec.accepted_filenames:
        candidate = dataset_dir / filename
        if candidate.is_file():
            return candidate
    return None


def inspect_dataset_directory(dataset_dir: str | Path) -> dict[str, Any]:
    """Inspect dataset_dir and return availability and schema metadata for all 8 datasets."""
    directory = Path(dataset_dir)
    directory.mkdir(parents=True, exist_ok=True)

    datasets_info: list[dict[str, Any]] = []
    missing: list[str] = []

    for key, spec in DATASET_SPECS.items():
        path = resolve_dataset_file(directory, spec)
        if path is None:
            if spec.required:
                missing.append(key)
            datasets_info.append(
                {
                    "key": key,
                    "expected_filenames": list(spec.accepted_filenames),
                    "description": spec.description,
                    "required": spec.required,
                    "present": False,
                    "filename": None,
                    "size_bytes": 0,
                    "row_count": 0,
                }
            )
        else:
            size_bytes = path.stat().st_size
            try:
                with path.open("r", encoding="utf-8", errors="ignore") as f:
                    row_count = max(sum(1 for _ in f) - 1, 0)
            except OSError:
                row_count = 0
            datasets_info.append(
                {
                    "key": key,
                    "expected_filenames": list(spec.accepted_filenames),
                    "description": spec.description,
                    "required": spec.required,
                    "present": True,
                    "filename": path.name,
                    "size_bytes": size_bytes,
                    "row_count": row_count,
                }
            )

    required_total = sum(1 for s in DATASET_SPECS.values() if s.required)
    return {
        "ready": len(missing) == 0,
        "dataset_dir": str(directory.resolve()),
        "total_required": required_total,
        "present_count": required_total - len(missing),
        "missing_datasets": missing,
        "datasets": datasets_info,
    }


def load_raw_datasets(dataset_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load and validate all 8 required Olist CSV datasets from dataset_dir."""
    directory = Path(dataset_dir)
    status = inspect_dataset_directory(directory)
    if not status["ready"]:
        missing_str = ", ".join(status["missing_datasets"])
        raise DatasetNotReadyError(
            f"Missing required Olist dataset files: {missing_str}. "
            "Please upload all 8 CSV files via the Dataset Management screen.",
            missing_datasets=status["missing_datasets"],
        )

    raw_tables: dict[str, pd.DataFrame] = {}
    for key, spec in DATASET_SPECS.items():
        file_path = resolve_dataset_file(directory, spec)
        if file_path is None:
            if not spec.required:
                raw_tables[key] = pd.DataFrame(columns=list(spec.required_columns))
                continue
            raise DatasetNotReadyError(f"Missing required dataset: {key}", missing_datasets=[key])
        df = pd.read_csv(file_path, low_memory=False)
        missing_cols = [c for c in spec.required_columns if c not in df.columns]
        if missing_cols:
            raise DatasetNotReadyError(
                f"Dataset '{file_path.name}' is missing required columns: {missing_cols}",
                missing_datasets=[key],
            )
        raw_tables[key] = df

    # Optional English category translation file if user provides it
    translation_path = directory / "product_category_name_translation.csv"
    if translation_path.is_file():
        raw_tables["category_translation"] = pd.read_csv(translation_path, low_memory=False)

    return raw_tables


def _normalize_zip(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.strip()
        .str.zfill(5)
    )


def _clean_orders(df: pd.DataFrame, summary: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    raw_rows = len(out)
    out = out.dropna(subset=["order_id", "customer_id"]).drop_duplicates(subset=["order_id"])

    ts_cols = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    for col in ts_cols:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], errors="coerce")
        else:
            out[col] = pd.NaT

    out = out.dropna(subset=["order_purchase_timestamp", "order_estimated_delivery_date"])
    out["order_status"] = out["order_status"].astype(str).str.strip().str.lower()

    # Fill missing approval timestamp with purchase timestamp where order wasn't canceled
    missing_approval = out["order_approved_at"].isna() & (out["order_status"] != "canceled")
    out.loc[missing_approval, "order_approved_at"] = out.loc[
        missing_approval, "order_purchase_timestamp"
    ]

    summary["orders"] = {
        "raw_rows": raw_rows,
        "cleaned_rows": len(out),
        "duplicates_or_invalid_removed": raw_rows - len(out),
        "missing_delivered_dates": int(out["order_delivered_customer_date"].isna().sum()),
    }
    return out


def _clean_order_items(df: pd.DataFrame, summary: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    raw_rows = len(out)
    out = out.dropna(subset=["order_id", "product_id", "seller_id"])
    out = out.drop_duplicates(subset=["order_id", "order_item_id"])

    if "shipping_limit_date" in out.columns:
        out["shipping_limit_date"] = pd.to_datetime(out["shipping_limit_date"], errors="coerce")
    else:
        out["shipping_limit_date"] = pd.NaT

    for col in ("price", "freight_value"):
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).clip(lower=0.0)

    out["order_item_id"] = pd.to_numeric(out["order_item_id"], errors="coerce").fillna(1).astype(int)

    summary["order_items"] = {
        "raw_rows": raw_rows,
        "cleaned_rows": len(out),
        "duplicates_or_invalid_removed": raw_rows - len(out),
    }
    return out


def _clean_customers(df: pd.DataFrame, summary: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    raw_rows = len(out)
    out = out.dropna(subset=["customer_id"]).drop_duplicates(subset=["customer_id"])
    out["customer_zip_code_prefix"] = _normalize_zip(out["customer_zip_code_prefix"])
    out["customer_city"] = out["customer_city"].fillna("unknown").astype(str).str.strip().str.title()
    out["customer_state"] = out["customer_state"].fillna("UNK").astype(str).str.strip().str.upper()

    summary["customers"] = {
        "raw_rows": raw_rows,
        "cleaned_rows": len(out),
        "duplicates_or_invalid_removed": raw_rows - len(out),
    }
    return out


def _clean_sellers(df: pd.DataFrame, summary: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    raw_rows = len(out)
    out = out.dropna(subset=["seller_id"]).drop_duplicates(subset=["seller_id"])
    out["seller_zip_code_prefix"] = _normalize_zip(out["seller_zip_code_prefix"])
    out["seller_city"] = out["seller_city"].fillna("unknown").astype(str).str.strip().str.title()
    out["seller_state"] = out["seller_state"].fillna("UNK").astype(str).str.strip().str.upper()

    summary["sellers"] = {
        "raw_rows": raw_rows,
        "cleaned_rows": len(out),
        "duplicates_or_invalid_removed": raw_rows - len(out),
    }
    return out


def _clean_products(
    df: pd.DataFrame,
    translation_df: pd.DataFrame | None,
    summary: dict[str, Any],
) -> pd.DataFrame:
    out = df.copy()
    raw_rows = len(out)
    out = out.dropna(subset=["product_id"]).drop_duplicates(subset=["product_id"])

    # Normalize Kaggle's 'lenght' typo if present
    rename_map = {
        "product_name_lenght": "product_name_length",
        "product_description_lenght": "product_description_length",
    }
    out = out.rename(columns={k: v for k, v in rename_map.items() if k in out.columns})

    out["product_category_name"] = (
        out["product_category_name"]
        .fillna("uncategorized")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if translation_df is not None and {
        "product_category_name",
        "product_category_name_english",
    }.issubset(translation_df.columns):
        trans_map = (
            translation_df.dropna(subset=["product_category_name"])
            .drop_duplicates("product_category_name")
            .set_index("product_category_name")["product_category_name_english"]
            .to_dict()
        )
        out["product_category_name"] = out["product_category_name"].map(
            lambda x: trans_map.get(x, x)
        )

    numeric_cols = [
        "product_name_length",
        "product_description_length",
        "product_photos_qty",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ]
    for col in numeric_cols:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
        median_val = out[col].median()
        out[col] = out[col].fillna(0.0 if pd.isna(median_val) else float(median_val)).clip(lower=0.0)

    summary["products"] = {
        "raw_rows": raw_rows,
        "cleaned_rows": len(out),
        "duplicates_or_invalid_removed": raw_rows - len(out),
    }
    return out


def _clean_payments(df: pd.DataFrame, summary: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    raw_rows = len(out)
    out = out.dropna(subset=["order_id"])
    if "payment_sequential" not in out.columns:
        out["payment_sequential"] = 1
    if "payment_installments" not in out.columns:
        out["payment_installments"] = 1

    out["payment_sequential"] = (
        pd.to_numeric(out["payment_sequential"], errors="coerce").fillna(1).astype(int)
    )
    out["payment_installments"] = (
        pd.to_numeric(out["payment_installments"], errors="coerce").fillna(1).clip(lower=1).astype(int)
    )
    out["payment_value"] = pd.to_numeric(out["payment_value"], errors="coerce").fillna(0.0).clip(lower=0.0)
    out["payment_type"] = (
        out["payment_type"].fillna("unknown").astype(str).str.strip().str.lower()
    )

    summary["payments"] = {
        "raw_rows": raw_rows,
        "cleaned_rows": len(out),
        "duplicates_or_invalid_removed": raw_rows - len(out),
    }
    return out


def _clean_reviews(df: pd.DataFrame, summary: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    raw_rows = len(out)
    out = out.dropna(subset=["review_id", "order_id"])
    for col in ("review_creation_date", "review_answer_timestamp"):
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], errors="coerce")
        else:
            out[col] = pd.NaT

    out["review_score"] = pd.to_numeric(out["review_score"], errors="coerce").clip(1, 5)
    out = out.dropna(subset=["review_score"])
    out["review_score"] = out["review_score"].astype(int)
    out = out.sort_values("review_creation_date").drop_duplicates(subset=["review_id"], keep="last")

    for col in ("review_comment_title", "review_comment_message"):
        if col not in out.columns:
            out[col] = ""
        else:
            out[col] = out[col].astype("object").fillna("").astype(str)

    summary["reviews"] = {
        "raw_rows": raw_rows,
        "cleaned_rows": len(out),
        "duplicates_or_invalid_removed": raw_rows - len(out),
    }
    return out


def _clean_geolocation(df: pd.DataFrame, summary: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    raw_rows = len(out)
    out = out.dropna(subset=["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"])
    out["geolocation_zip_code_prefix"] = _normalize_zip(out["geolocation_zip_code_prefix"])
    out["geolocation_lat"] = pd.to_numeric(out["geolocation_lat"], errors="coerce")
    out["geolocation_lng"] = pd.to_numeric(out["geolocation_lng"], errors="coerce")
    out = out.dropna(subset=["geolocation_lat", "geolocation_lng"])

    # Aggregate to unique ZIP prefix centroids so joins remain 1-to-1
    agg = (
        out.groupby("geolocation_zip_code_prefix", as_index=False)
        .agg(
            geolocation_lat=("geolocation_lat", "median"),
            geolocation_lng=("geolocation_lng", "median"),
        )
    )

    summary["geolocation"] = {
        "raw_rows": raw_rows,
        "cleaned_rows": len(agg),
        "zip_prefixes_aggregated": len(agg),
    }
    return agg


def clean_datasets(raw_tables: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Run the full cleaning pipeline across all 8 Olist tables and return cleaned tables + summary."""
    summary: dict[str, Any] = {}
    cleaned: dict[str, pd.DataFrame] = {
        "orders": _clean_orders(raw_tables["orders"], summary),
        "order_items": _clean_order_items(raw_tables["order_items"], summary),
        "customers": _clean_customers(raw_tables["customers"], summary),
        "sellers": _clean_sellers(raw_tables["sellers"], summary),
        "products": _clean_products(
            raw_tables["products"], raw_tables.get("category_translation"), summary
        ),
        "payments": _clean_payments(raw_tables["payments"], summary),
        "reviews": _clean_reviews(raw_tables["reviews"], summary),
        "geolocation": _clean_geolocation(raw_tables["geolocation"], summary),
    }
    return cleaned, summary
