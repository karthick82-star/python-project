"""Six-module analytical engine and statistical analysis for Olist delivery performance."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

BRAZIL_REGIONS: dict[str, str] = {
    "SP": "Southeast", "RJ": "Southeast", "MG": "Southeast", "ES": "Southeast",
    "PR": "South", "SC": "South", "RS": "South",
    "BA": "Northeast", "PE": "Northeast", "CE": "Northeast", "MA": "Northeast",
    "PB": "Northeast", "RN": "Northeast", "AL": "Northeast", "SE": "Northeast", "PI": "Northeast",
    "DF": "Center-West", "GO": "Center-West", "MT": "Center-West", "MS": "Center-West",
    "PA": "North", "AM": "North", "RO": "North", "TO": "North", "AC": "North", "AP": "North", "RR": "North",
}


def _safe_float(val: Any, decimals: int = 2) -> float:
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return 0.0
    return round(float(val), decimals)


def apply_filters(master: pd.DataFrame, filters: dict[str, Any] | None = None) -> pd.DataFrame:
    """Filter the order master table by date range, state, city, category, and seller."""
    if not filters:
        return master

    df = master
    start_date = filters.get("start_date")
    end_date = filters.get("end_date")
    state = filters.get("state")
    city = filters.get("city")
    category = filters.get("category")
    seller_id = filters.get("seller_id")

    mask = pd.Series(True, index=df.index)
    if start_date:
        mask &= df["order_purchase_timestamp"] >= pd.to_datetime(start_date)
    if end_date:
        mask &= df["order_purchase_timestamp"] <= (pd.to_datetime(end_date) + pd.Timedelta(days=1))
    if state and state != "ALL":
        mask &= df["customer_state"] == str(state).upper()
    if city and city != "ALL":
        mask &= df["customer_city"].str.lower() == str(city).lower()
    if category and category != "ALL":
        mask &= df["product_category_name"] == str(category)
    if seller_id and seller_id != "ALL":
        mask &= df["primary_seller_id"] == str(seller_id)

    return df[mask].copy()


def get_filter_options(master: pd.DataFrame) -> dict[str, Any]:
    """Return available filter values from the loaded dataset."""
    min_date = master["order_purchase_timestamp"].min()
    max_date = master["order_purchase_timestamp"].max()

    states = sorted([s for s in master["customer_state"].dropna().unique() if s != "UNK"])
    cities_top = (
        master["customer_city"]
        .value_counts()
        .head(100)
        .index.tolist()
    )
    categories = sorted(master["product_category_name"].dropna().unique().tolist())
    sellers_top = (
        master["primary_seller_id"]
        .dropna()
        .value_counts()
        .head(100)
        .index.tolist()
    )

    return {
        "min_date": min_date.strftime("%Y-%m-%d") if pd.notna(min_date) else None,
        "max_date": max_date.strftime("%Y-%m-%d") if pd.notna(max_date) else None,
        "states": states,
        "cities": sorted(cities_top),
        "categories": categories,
        "sellers": sellers_top,
    }


def compute_module1_overall(df: pd.DataFrame) -> dict[str, Any]:
    """Module 1: Overall Performance Analysis."""
    total_orders = int(len(df))
    delivered_df = df[df["is_delivered"]]
    total_delivered = int(len(delivered_df))
    total_delayed = int((delivered_df["is_late"] == 1).sum()) if total_delivered else 0
    total_canceled = int(df["is_canceled"].sum())

    avg_delivery = delivered_df["actual_delivery_days"].mean() if total_delivered else 0.0
    avg_estimated = delivered_df["estimated_delivery_days"].mean() if total_delivered else 0.0
    on_time_pct = (
        ((total_delivered - total_delayed) / total_delivered) * 100.0
        if total_delivered > 0
        else 0.0
    )
    cancel_pct = (total_canceled / total_orders) * 100.0 if total_orders > 0 else 0.0

    return {
        "total_orders": total_orders,
        "total_delivered_orders": total_delivered,
        "total_delayed_orders": total_delayed,
        "total_canceled_orders": total_canceled,
        "avg_delivery_days": _safe_float(avg_delivery),
        "avg_estimated_days": _safe_float(avg_estimated),
        "on_time_delivery_pct": _safe_float(on_time_pct),
        "late_delivery_pct": _safe_float(100.0 - on_time_pct if total_delivered else 0.0),
        "order_cancellation_pct": _safe_float(cancel_pct),
        "avg_review_score": _safe_float(df["review_score"].mean()),
        "total_freight_cost": _safe_float(df["total_freight"].sum()),
        "total_revenue": _safe_float(df["total_price"].sum()),
    }


def compute_module2_delivery_time(df: pd.DataFrame) -> dict[str, Any]:
    """Module 2: Delivery Time Analysis."""
    delivered = df[df["is_delivered"]].copy()
    if delivered.empty:
        return {
            "avg_shipping_duration_days": 0.0,
            "median_shipping_duration_days": 0.0,
            "avg_estimated_days": 0.0,
            "timeliness_breakdown": [],
            "monthly_trends": [],
            "by_state": [],
            "by_city": [],
        }

    timeliness_counts = (
        delivered["delivery_timeliness"]
        .value_counts()
        .reindex(["Early", "On-Time", "Late"], fill_value=0)
    )
    total_del = len(delivered)
    timeliness_breakdown = [
        {
            "category": cat,
            "count": int(cnt),
            "percentage": _safe_float((cnt / total_del) * 100.0),
        }
        for cat, cnt in timeliness_counts.items()
    ]

    monthly = (
        delivered.groupby("purchase_year_month", as_index=False)
        .agg(
            orders=("order_id", "count"),
            late_orders=("is_late", "sum"),
            avg_actual_days=("actual_delivery_days", "mean"),
            avg_estimated_days=("estimated_delivery_days", "mean"),
        )
        .sort_values("purchase_year_month")
    )
    monthly["late_rate_pct"] = (monthly["late_orders"] / monthly["orders"]) * 100.0
    monthly_trends = [
        {
            "month": row["purchase_year_month"],
            "orders": int(row["orders"]),
            "late_orders": int(row["late_orders"]),
            "late_rate_pct": _safe_float(row["late_rate_pct"]),
            "avg_actual_days": _safe_float(row["avg_actual_days"]),
            "avg_estimated_days": _safe_float(row["avg_estimated_days"]),
        }
        for _, row in monthly.iterrows()
    ]

    by_state_df = (
        delivered.groupby("customer_state", as_index=False)
        .agg(
            orders=("order_id", "count"),
            avg_actual_days=("actual_delivery_days", "mean"),
            avg_estimated_days=("estimated_delivery_days", "mean"),
            late_rate_pct=("is_late", lambda s: float(s.mean()) * 100.0),
        )
        .sort_values("orders", ascending=False)
    )
    by_state = [
        {
            "state": r["customer_state"],
            "orders": int(r["orders"]),
            "avg_actual_days": _safe_float(r["avg_actual_days"]),
            "avg_estimated_days": _safe_float(r["avg_estimated_days"]),
            "late_rate_pct": _safe_float(r["late_rate_pct"]),
        }
        for _, r in by_state_df.iterrows()
    ]

    by_city_df = (
        delivered.groupby(["customer_city", "customer_state"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            avg_actual_days=("actual_delivery_days", "mean"),
            late_rate_pct=("is_late", lambda s: float(s.mean()) * 100.0),
        )
        .sort_values("orders", ascending=False)
        .head(20)
    )
    by_city = [
        {
            "city": f"{r['customer_city']}, {r['customer_state']}",
            "orders": int(r["orders"]),
            "avg_actual_days": _safe_float(r["avg_actual_days"]),
            "late_rate_pct": _safe_float(r["late_rate_pct"]),
        }
        for _, r in by_city_df.iterrows()
    ]

    return {
        "avg_shipping_duration_days": _safe_float(delivered["actual_delivery_days"].mean()),
        "median_shipping_duration_days": _safe_float(delivered["actual_delivery_days"].median()),
        "avg_estimated_days": _safe_float(delivered["estimated_delivery_days"].mean()),
        "timeliness_breakdown": timeliness_breakdown,
        "monthly_trends": monthly_trends,
        "by_state": by_state,
        "by_city": by_city,
    }


def compute_module3_shipping_cost(df: pd.DataFrame) -> dict[str, Any]:
    """Module 3: Shipping Cost Analysis."""
    if df.empty:
        return {
            "total_freight_cost": 0.0,
            "avg_shipping_cost": 0.0,
            "avg_freight_ratio_pct": 0.0,
            "by_category": [],
            "by_seller": [],
            "by_region": [],
        }

    work = df.copy()
    work["region"] = work["customer_state"].map(BRAZIL_REGIONS).fillna("Other")

    by_cat_df = (
        work.groupby("product_category_name", as_index=False)
        .agg(
            orders=("order_id", "count"),
            total_freight=("total_freight", "sum"),
            avg_freight=("total_freight", "mean"),
            avg_price=("total_price", "mean"),
        )
        .sort_values("total_freight", ascending=False)
        .head(15)
    )
    by_category = [
        {
            "category": r["product_category_name"],
            "orders": int(r["orders"]),
            "total_freight": _safe_float(r["total_freight"]),
            "avg_freight": _safe_float(r["avg_freight"]),
            "avg_price": _safe_float(r["avg_price"]),
        }
        for _, r in by_cat_df.iterrows()
    ]

    by_seller_df = (
        work.dropna(subset=["primary_seller_id"])
        .groupby(["primary_seller_id", "seller_state"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            total_freight=("total_freight", "sum"),
            avg_freight=("total_freight", "mean"),
        )
        .sort_values("total_freight", ascending=False)
        .head(15)
    )
    by_seller = [
        {
            "seller_id": r["primary_seller_id"],
            "seller_state": r["seller_state"],
            "orders": int(r["orders"]),
            "total_freight": _safe_float(r["total_freight"]),
            "avg_freight": _safe_float(r["avg_freight"]),
        }
        for _, r in by_seller_df.iterrows()
    ]

    by_region_df = (
        work.groupby("region", as_index=False)
        .agg(
            orders=("order_id", "count"),
            total_freight=("total_freight", "sum"),
            avg_freight=("total_freight", "mean"),
        )
        .sort_values("total_freight", ascending=False)
    )
    by_region = [
        {
            "region": r["region"],
            "orders": int(r["orders"]),
            "total_freight": _safe_float(r["total_freight"]),
            "avg_freight": _safe_float(r["avg_freight"]),
        }
        for _, r in by_region_df.iterrows()
    ]

    return {
        "total_freight_cost": _safe_float(work["total_freight"].sum()),
        "avg_shipping_cost": _safe_float(work["total_freight"].mean()),
        "avg_freight_ratio_pct": _safe_float(work["freight_ratio"].mean() * 100.0),
        "by_category": by_category,
        "by_seller": by_seller,
        "by_region": by_region,
    }


def compute_module4_satisfaction(df: pd.DataFrame) -> dict[str, Any]:
    """Module 4: Customer Satisfaction Analysis."""
    reviewed = df[df["review_score"].notna()].copy()
    if reviewed.empty:
        return {
            "avg_review_score": 0.0,
            "score_distribution": [],
            "monthly_trends": [],
            "review_vs_timeliness": [],
            "by_state": [],
            "late_impact": {
                "on_time_avg_score": 0.0,
                "late_avg_score": 0.0,
                "score_drop": 0.0,
                "p_value": None,
                "statistically_significant": False,
            },
        }

    dist = (
        reviewed["review_score"]
        .round()
        .astype(int)
        .value_counts()
        .reindex([1, 2, 3, 4, 5], fill_value=0)
    )
    score_distribution = [
        {"score": int(s), "count": int(c)} for s, c in dist.items()
    ]

    monthly_df = (
        reviewed.groupby("purchase_year_month", as_index=False)
        .agg(
            avg_score=("review_score", "mean"),
            orders=("order_id", "count"),
        )
        .sort_values("purchase_year_month")
    )
    monthly_trends = [
        {
            "month": r["purchase_year_month"],
            "avg_score": _safe_float(r["avg_score"]),
            "orders": int(r["orders"]),
        }
        for _, r in monthly_df.iterrows()
    ]

    delivered_rev = reviewed[reviewed["is_delivered"]].copy()
    timeliness_df = (
        delivered_rev.groupby("delivery_timeliness", as_index=False)
        .agg(avg_score=("review_score", "mean"), orders=("order_id", "count"))
    )
    review_vs_timeliness = [
        {
            "category": r["delivery_timeliness"],
            "avg_score": _safe_float(r["avg_score"]),
            "orders": int(r["orders"]),
        }
        for _, r in timeliness_df.iterrows()
    ]

    by_state_df = (
        reviewed.groupby("customer_state", as_index=False)
        .agg(avg_score=("review_score", "mean"), orders=("order_id", "count"))
        .sort_values("orders", ascending=False)
    )
    by_state = [
        {
            "state": r["customer_state"],
            "avg_score": _safe_float(r["avg_score"]),
            "orders": int(r["orders"]),
        }
        for _, r in by_state_df.iterrows()
    ]

    on_time_scores = delivered_rev[delivered_rev["is_late"] == 0]["review_score"].dropna()
    late_scores = delivered_rev[delivered_rev["is_late"] == 1]["review_score"].dropna()
    on_time_avg = float(on_time_scores.mean()) if len(on_time_scores) else 0.0
    late_avg = float(late_scores.mean()) if len(late_scores) else 0.0

    p_val: float | None = None
    if len(on_time_scores) >= 2 and len(late_scores) >= 2:
        _, p_raw = stats.mannwhitneyu(on_time_scores, late_scores, alternative="greater")
        p_val = float(p_raw)

    return {
        "avg_review_score": _safe_float(reviewed["review_score"].mean()),
        "score_distribution": score_distribution,
        "monthly_trends": monthly_trends,
        "review_vs_timeliness": review_vs_timeliness,
        "by_state": by_state,
        "late_impact": {
            "on_time_avg_score": _safe_float(on_time_avg),
            "late_avg_score": _safe_float(late_avg),
            "score_drop": _safe_float(on_time_avg - late_avg),
            "p_value": round(p_val, 6) if p_val is not None else None,
            "statistically_significant": bool(p_val is not None and p_val < 0.05),
        },
    }


def compute_module5_sellers(df: pd.DataFrame) -> dict[str, Any]:
    """Module 5: Seller Performance Analysis."""
    delivered = df[df["is_delivered"] & df["primary_seller_id"].notna()].copy()
    if delivered.empty:
        return {"total_sellers": 0, "sellers": []}

    agg = (
        delivered.groupby(["primary_seller_id", "seller_city", "seller_state"], as_index=False)
        .agg(
            order_count=("order_id", "count"),
            late_orders=("is_late", "sum"),
            avg_processing_days=("seller_processing_days", "mean"),
            avg_delivery_days=("actual_delivery_days", "mean"),
            total_freight=("total_freight", "sum"),
            total_revenue=("total_price", "sum"),
            avg_review_score=("review_score", "mean"),
        )
    )
    agg["late_rate_pct"] = (agg["late_orders"] / agg["order_count"]) * 100.0
    agg["on_time_rate_pct"] = 100.0 - agg["late_rate_pct"]

    # Composite performance score favoring high on-time rate, high review score, and volume
    agg["perf_score"] = (
        (agg["on_time_rate_pct"] * 0.5)
        + (agg["avg_review_score"].fillna(3.0) * 10.0)
        + np.log1p(agg["order_count"]) * 3.0
    )
    agg = agg.sort_values(["perf_score", "order_count"], ascending=[False, False]).reset_index(drop=True)
    agg["rank"] = agg.index + 1

    sellers_list = [
        {
            "rank": int(r["rank"]),
            "seller_id": r["primary_seller_id"],
            "seller_city": r["seller_city"],
            "seller_state": r["seller_state"],
            "order_count": int(r["order_count"]),
            "late_orders": int(r["late_orders"]),
            "late_rate_pct": _safe_float(r["late_rate_pct"]),
            "on_time_rate_pct": _safe_float(r["on_time_rate_pct"]),
            "avg_processing_days": _safe_float(r["avg_processing_days"]),
            "avg_delivery_days": _safe_float(r["avg_delivery_days"]),
            "total_freight": _safe_float(r["total_freight"]),
            "total_revenue": _safe_float(r["total_revenue"]),
            "avg_review_score": _safe_float(r["avg_review_score"]),
            "performance_score": _safe_float(r["perf_score"]),
        }
        for _, r in agg.head(100).iterrows()
    ]

    return {
        "total_sellers": int(len(agg)),
        "sellers": sellers_list,
    }


def compute_module6_geography(df: pd.DataFrame) -> dict[str, Any]:
    """Module 6: Geographical Analysis."""
    delivered = df[df["is_delivered"]].copy()
    if delivered.empty:
        return {
            "state_performance": [],
            "city_distribution": [],
            "best_states": [],
            "worst_states": [],
            "delay_heatmap": {"months": [], "states": [], "matrix": []},
        }

    delivered["region"] = delivered["customer_state"].map(BRAZIL_REGIONS).fillna("Other")
    state_df = (
        delivered.groupby(["customer_state", "region"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            late_orders=("is_late", "sum"),
            avg_delivery_days=("actual_delivery_days", "mean"),
            avg_freight=("total_freight", "mean"),
            avg_review_score=("review_score", "mean"),
            lat=("customer_lat", "median"),
            lng=("customer_lng", "median"),
        )
    )
    state_df["late_rate_pct"] = (state_df["late_orders"] / state_df["orders"]) * 100.0
    state_df = state_df.sort_values("orders", ascending=False)

    state_performance = [
        {
            "state": r["customer_state"],
            "region": r["region"],
            "orders": int(r["orders"]),
            "late_orders": int(r["late_orders"]),
            "late_rate_pct": _safe_float(r["late_rate_pct"]),
            "avg_delivery_days": _safe_float(r["avg_delivery_days"]),
            "avg_freight": _safe_float(r["avg_freight"]),
            "avg_review_score": _safe_float(r["avg_review_score"]),
            "lat": _safe_float(r["lat"], 4) if pd.notna(r["lat"]) else None,
            "lng": _safe_float(r["lng"], 4) if pd.notna(r["lng"]) else None,
        }
        for _, r in state_df.iterrows()
    ]

    city_df = (
        delivered.groupby(["customer_city", "customer_state"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            late_rate_pct=("is_late", lambda s: float(s.mean()) * 100.0),
            avg_delivery_days=("actual_delivery_days", "mean"),
        )
        .sort_values("orders", ascending=False)
        .head(20)
    )
    city_distribution = [
        {
            "city": r["customer_city"],
            "state": r["customer_state"],
            "orders": int(r["orders"]),
            "late_rate_pct": _safe_float(r["late_rate_pct"]),
            "avg_delivery_days": _safe_float(r["avg_delivery_days"]),
        }
        for _, r in city_df.iterrows()
    ]

    qualified = state_df[state_df["orders"] >= max(5, int(len(delivered) * 0.002))]
    if qualified.empty:
        qualified = state_df
    best_states = qualified.sort_values("late_rate_pct", ascending=True).head(5)[
        ["customer_state", "late_rate_pct", "avg_delivery_days", "orders"]
    ].to_dict(orient="records")
    worst_states = qualified.sort_values("late_rate_pct", ascending=False).head(5)[
        ["customer_state", "late_rate_pct", "avg_delivery_days", "orders"]
    ].to_dict(orient="records")

    # Heatmap: top 10 states x recent 12 months
    top_states = state_df.head(10)["customer_state"].tolist()
    recent_months = sorted(delivered["purchase_year_month"].unique().tolist())[-12:]
    heat_df = delivered[
        delivered["customer_state"].isin(top_states)
        & delivered["purchase_year_month"].isin(recent_months)
    ]
    pivot = (
        heat_df.pivot_table(
            index="customer_state",
            columns="purchase_year_month",
            values="is_late",
            aggfunc="mean",
        )
        .reindex(index=top_states, columns=recent_months)
        * 100.0
    )

    matrix = [
        [
            _safe_float(pivot.loc[st, m]) if pd.notna(pivot.loc[st, m]) else None
            for m in recent_months
        ]
        for st in top_states
    ]

    return {
        "state_performance": state_performance,
        "city_distribution": city_distribution,
        "best_states": [
            {
                "state": r["customer_state"],
                "late_rate_pct": _safe_float(r["late_rate_pct"]),
                "avg_delivery_days": _safe_float(r["avg_delivery_days"]),
                "orders": int(r["orders"]),
            }
            for r in best_states
        ],
        "worst_states": [
            {
                "state": r["customer_state"],
                "late_rate_pct": _safe_float(r["late_rate_pct"]),
                "avg_delivery_days": _safe_float(r["avg_delivery_days"]),
                "orders": int(r["orders"]),
            }
            for r in worst_states
        ],
        "delay_heatmap": {
            "states": top_states,
            "months": recent_months,
            "matrix": matrix,
        },
    }


def run_all_analytics(master: pd.DataFrame, filters: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute all 6 analytics modules for the given filter selection."""
    filtered = apply_filters(master, filters)
    return {
        "filtered_row_count": int(len(filtered)),
        "module1_overall": compute_module1_overall(filtered),
        "module2_delivery_time": compute_module2_delivery_time(filtered),
        "module3_shipping_cost": compute_module3_shipping_cost(filtered),
        "module4_satisfaction": compute_module4_satisfaction(filtered),
        "module5_sellers": compute_module5_sellers(filtered),
        "module6_geography": compute_module6_geography(filtered),
    }


def generate_eda_charts(master: pd.DataFrame, output_dir: str | Path) -> list[str]:
    """Generate publication-quality Matplotlib/Seaborn figures for EDA & reports."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    saved_paths: list[str] = []

    delivered = master[master["is_delivered"]].copy()
    if delivered.empty:
        return saved_paths

    # 1. Delivery Time Distribution (Estimated vs Actual)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(delivered["actual_delivery_days"].clip(0, 60), bins=30, kde=True, color="#0f172a", label="Actual Days", ax=ax)
    sns.histplot(delivered["estimated_delivery_days"].clip(0, 60), bins=30, kde=True, color="#3b82f6", alpha=0.45, label="Estimated Days", ax=ax)
    ax.set_title("Actual vs. Estimated Delivery Duration (Days)")
    ax.set_xlabel("Days")
    ax.legend()
    p1 = out / "delivery_duration_distribution.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p1))

    # 2. Review Score vs Delivery Timeliness
    reviewed = delivered[delivered["review_score"].notna()]
    if not reviewed.empty:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        order = ["Early", "On-Time", "Late"]
        sns.barplot(
            data=reviewed,
            x="delivery_timeliness",
            y="review_score",
            hue="delivery_timeliness",
            order=[o for o in order if o in reviewed["delivery_timeliness"].unique()],
            palette={"Early": "#10b981", "On-Time": "#3b82f6", "Late": "#ef4444"},
            legend=False,
            ax=ax,
        )
        ax.set_title("Impact of Delivery Timeliness on Customer Review Score")
        ax.set_ylabel("Average Review Score (1-5)")
        ax.set_xlabel("Delivery Timeliness")
        ax.set_ylim(0, 5.2)
        p2 = out / "review_vs_timeliness.png"
        fig.tight_layout()
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        saved_paths.append(str(p2))

    # 3. Top States by Late Delivery Rate
    state_stats = (
        delivered.groupby("customer_state", as_index=False)
        .agg(orders=("order_id", "count"), late_rate=("is_late", lambda s: s.mean() * 100.0))
        .sort_values("orders", ascending=False)
        .head(12)
    )
    if not state_stats.empty:
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        sns.barplot(data=state_stats, x="customer_state", y="late_rate", color="#1e3a8a", ax=ax)
        ax.set_title("Late Delivery Rate (%) Across Top Customer States")
        ax.set_ylabel("Late Delivery Rate (%)")
        ax.set_xlabel("State")
        p3 = out / "state_late_rate.png"
        fig.tight_layout()
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved_paths.append(str(p3))

    return saved_paths
