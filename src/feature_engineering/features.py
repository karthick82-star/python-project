"""Feature engineering pipeline with strict pre-delivery data leakage prevention."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Features strictly available at or before order confirmation / dispatch planning.
# Post-delivery timestamps (carrier date, customer delivery date, review score, order_status)
# are explicitly excluded to prevent data leakage.
PRE_DELIVERY_NUMERIC_FEATURES: tuple[str, ...] = (
    "estimated_delivery_days",
    "shipping_limit_days",
    "approval_hours",
    "item_count",
    "total_price",
    "total_freight",
    "freight_ratio",
    "total_weight_g",
    "product_volume_cm3",
    "payment_value",
    "payment_installments",
    "seller_customer_distance_km",
    "same_state",
    "purchase_month",
    "purchase_dayofweek",
    "purchase_hour",
    "is_weekend",
)

PRE_DELIVERY_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "customer_state",
    "seller_state",
    "product_category_name",
    "payment_type",
)


def haversine_km(
    lat1: pd.Series | np.ndarray | float,
    lon1: pd.Series | np.ndarray | float,
    lat2: pd.Series | np.ndarray | float,
    lon2: pd.Series | np.ndarray | float,
) -> np.ndarray:
    """Compute great-circle Haversine distance in kilometers."""
    r = 6371.0
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return r * c


def build_order_master_table(cleaned: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join cleaned Olist tables into an order-level analytical and ML-ready DataFrame."""
    orders = cleaned["orders"].copy()
    order_items = cleaned["order_items"].copy()
    customers = cleaned["customers"].copy()
    sellers = cleaned["sellers"].copy()
    products = cleaned["products"].copy()
    payments = cleaned["payments"].copy()
    reviews = cleaned["reviews"].copy()
    geo = cleaned["geolocation"].copy()

    # Enrich order_items with product dimensions & category before aggregating to order level
    items_enriched = order_items.merge(
        products[
            [
                "product_id",
                "product_category_name",
                "product_weight_g",
                "product_length_cm",
                "product_height_cm",
                "product_width_cm",
            ]
        ],
        on="product_id",
        how="left",
    )
    items_enriched["product_category_name"] = items_enriched["product_category_name"].fillna("uncategorized")
    items_enriched["product_weight_g"] = items_enriched["product_weight_g"].fillna(0.0)
    items_enriched["item_volume_cm3"] = (
        items_enriched["product_length_cm"].fillna(0.0)
        * items_enriched["product_height_cm"].fillna(0.0)
        * items_enriched["product_width_cm"].fillna(0.0)
    )

    items_agg = (
        items_enriched.sort_values(["order_id", "order_item_id"])
        .groupby("order_id", as_index=False)
        .agg(
            item_count=("order_item_id", "count"),
            total_price=("price", "sum"),
            total_freight=("freight_value", "sum"),
            primary_seller_id=("seller_id", "first"),
            primary_product_id=("product_id", "first"),
            product_category_name=("product_category_name", "first"),
            total_weight_g=("product_weight_g", "sum"),
            product_volume_cm3=("item_volume_cm3", "sum"),
            shipping_limit_date=("shipping_limit_date", "min"),
        )
    )

    payments_agg = (
        payments.sort_values(["order_id", "payment_sequential"])
        .groupby("order_id", as_index=False)
        .agg(
            payment_value=("payment_value", "sum"),
            payment_installments=("payment_installments", "max"),
            payment_type=("payment_type", "first"),
        )
    )

    reviews_agg = (
        reviews.groupby("order_id", as_index=False)
        .agg(review_score=("review_score", "mean"))
    )

    # Join all tables onto orders
    master = orders.merge(customers, on="customer_id", how="left")
    master = master.merge(items_agg, on="order_id", how="left")
    master = master.merge(
        sellers,
        left_on="primary_seller_id",
        right_on="seller_id",
        how="left",
    )
    master = master.merge(payments_agg, on="order_id", how="left")
    master = master.merge(reviews_agg, on="order_id", how="left")

    # Join customer & seller geolocation centroids
    master = master.merge(
        geo.rename(
            columns={
                "geolocation_zip_code_prefix": "customer_zip_code_prefix",
                "geolocation_lat": "customer_lat",
                "geolocation_lng": "customer_lng",
            }
        ),
        on="customer_zip_code_prefix",
        how="left",
    )
    master = master.merge(
        geo.rename(
            columns={
                "geolocation_zip_code_prefix": "seller_zip_code_prefix",
                "geolocation_lat": "seller_lat",
                "geolocation_lng": "seller_lng",
            }
        ),
        on="seller_zip_code_prefix",
        how="left",
    )

    # Fill missing item/payment metadata safely
    master["item_count"] = master["item_count"].fillna(0).astype(int)
    for col in ("total_price", "total_freight", "total_weight_g", "product_volume_cm3", "payment_value"):
        master[col] = master[col].fillna(0.0)
    master["payment_installments"] = master["payment_installments"].fillna(1).astype(int)
    master["product_category_name"] = master["product_category_name"].fillna("uncategorized")
    master["payment_type"] = master["payment_type"].fillna("unknown")
    master["customer_state"] = master["customer_state"].fillna("UNK")
    master["customer_city"] = master["customer_city"].fillna("Unknown")
    master["seller_state"] = master["seller_state"].fillna("UNK")
    master["seller_city"] = master["seller_city"].fillna("Unknown")

    # Pre-delivery engineered features
    master["estimated_delivery_days"] = (
        (master["order_estimated_delivery_date"] - master["order_purchase_timestamp"]).dt.total_seconds()
        / 86400.0
    ).clip(lower=0.0)

    master["shipping_limit_days"] = (
        (master["shipping_limit_date"] - master["order_purchase_timestamp"]).dt.total_seconds()
        / 86400.0
    )
    master["shipping_limit_days"] = master["shipping_limit_days"].fillna(
        master["estimated_delivery_days"] * 0.35
    ).clip(lower=0.0)

    master["approval_hours"] = (
        (master["order_approved_at"] - master["order_purchase_timestamp"]).dt.total_seconds()
        / 3600.0
    ).fillna(0.0).clip(lower=0.0)

    master["freight_ratio"] = np.where(
        master["total_price"] > 0,
        master["total_freight"] / master["total_price"],
        0.0,
    )

    dist = haversine_km(
        master["seller_lat"],
        master["seller_lng"],
        master["customer_lat"],
        master["customer_lng"],
    )
    median_dist = float(np.nanmedian(dist)) if np.isfinite(dist).any() else 0.0
    master["seller_customer_distance_km"] = np.where(np.isfinite(dist), dist, median_dist)

    master["same_state"] = (master["customer_state"] == master["seller_state"]).astype(int)
    master["purchase_month"] = master["order_purchase_timestamp"].dt.month
    master["purchase_dayofweek"] = master["order_purchase_timestamp"].dt.day_of_week
    master["purchase_hour"] = master["order_purchase_timestamp"].dt.hour
    master["is_weekend"] = (master["purchase_dayofweek"] >= 5).astype(int)
    master["purchase_year_month"] = master["order_purchase_timestamp"].dt.to_period("M").astype(str)

    # Post-delivery outcome metrics (used ONLY for analytics & ML target label, never as ML inputs)
    master["actual_delivery_days"] = (
        (master["order_delivered_customer_date"] - master["order_purchase_timestamp"]).dt.total_seconds()
        / 86400.0
    )
    master["seller_processing_days"] = (
        (master["order_delivered_carrier_date"] - master["order_approved_at"]).dt.total_seconds()
        / 86400.0
    )
    master["carrier_transit_days"] = (
        (master["order_delivered_customer_date"] - master["order_delivered_carrier_date"]).dt.total_seconds()
        / 86400.0
    )
    master["delay_days"] = (
        (master["order_delivered_customer_date"] - master["order_estimated_delivery_date"]).dt.total_seconds()
        / 86400.0
    )

    master["is_delivered"] = (
        (master["order_status"] == "delivered")
        & master["order_delivered_customer_date"].notna()
    )
    master["is_canceled"] = master["order_status"].isin(["canceled", "unavailable"])
    master["is_late"] = np.where(
        master["is_delivered"],
        (master["delay_days"] > 0).astype(int),
        np.nan,
    )

    conditions = [
        master["is_delivered"] & (master["delay_days"] < -1.0),
        master["is_delivered"] & (master["delay_days"] >= -1.0) & (master["delay_days"] <= 0.0),
        master["is_delivered"] & (master["delay_days"] > 0.0),
    ]
    choices = ["Early", "On-Time", "Late"]
    master["delivery_timeliness"] = np.select(conditions, choices, default="Pending/Other")

    return master


def prepare_ml_dataset(master: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return leakage-free pre-delivery feature matrix X and binary target y (is_late) for delivered orders."""
    delivered = master[master["is_delivered"] & master["is_late"].notna()].copy()
    feature_cols = list(PRE_DELIVERY_NUMERIC_FEATURES) + list(PRE_DELIVERY_CATEGORICAL_FEATURES)
    x = delivered[feature_cols].copy()
    y = delivered["is_late"].astype(int).copy()
    return x, y
