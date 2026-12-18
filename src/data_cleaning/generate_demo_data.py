"""Generate a realistic Tamil Nadu (India) e-commerce demo dataset in Olist CSV schema."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


# Tamil Nadu districts: (code, city/district, PIN prefix, lat, lng)
TAMIL_NADU_LOCATIONS: list[tuple[str, str, str, float, float]] = [
    ("CHN", "Chennai", "60001", 13.0827, 80.2707),
    ("CBE", "Coimbatore", "64101", 11.0168, 76.9558),
    ("MDU", "Madurai", "62501", 9.9252, 78.1198),
    ("TRY", "Tiruchirappalli", "62001", 10.7905, 78.7047),
    ("SLM", "Salem", "63601", 11.6643, 78.1460),
    ("TIN", "Tirunelveli", "62701", 8.7139, 77.7567),
    ("ERD", "Erode", "63801", 11.3410, 77.7172),
    ("VLR", "Vellore", "63201", 12.9165, 79.1325),
    ("THJ", "Thanjavur", "61301", 10.7870, 79.1378),
    ("TUT", "Thoothukudi", "62801", 8.7642, 78.1348),
    ("DGL", "Dindigul", "62401", 10.3624, 77.9695),
    ("KCH", "Kanchipuram", "63150", 12.8342, 79.7036),
    ("TUP", "Tiruppur", "64160", 11.1085, 77.3411),
    ("NGL", "Nagercoil", "62901", 8.1833, 77.4119),
    ("HOS", "Hosur", "63510", 12.7409, 77.8253),
]

# Categories with base price in INR (₹) and base weight in grams
CATEGORIES: list[tuple[str, float, float]] = [
    ("textiles_silk_sarees", 2450.0, 850.0),
    ("electronics_accessories", 1850.0, 650.0),
    ("home_kitchen", 1150.0, 1800.0),
    ("furniture_decor", 4200.0, 4500.0),
    ("health_ayurveda", 780.0, 550.0),
    ("sports_fitness", 1450.0, 1900.0),
    ("watches_gifts", 2200.0, 450.0),
    ("mobile_telephony", 3100.0, 400.0),
    ("auto_spares", 1650.0, 2600.0),
    ("books_stationery", 520.0, 750.0),
]


def generate_demo_olist_dataset(dataset_dir: str | Path, n_orders: int = 1200, seed: int = 42) -> Path:
    """Create 8 Olist-schema CSV files populated with Tamil Nadu districts and INR pricing."""
    rng = np.random.default_rng(seed)
    out_dir = Path(dataset_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    geo_rows = [
        {
            "geolocation_zip_code_prefix": zip_p,
            "geolocation_lat": lat,
            "geolocation_lng": lng,
            "geolocation_city": city,
            "geolocation_state": st,
        }
        for st, city, zip_p, lat, lng in TAMIL_NADU_LOCATIONS
    ]

    # Sellers concentrated in major TN commercial hubs (Chennai, Coimbatore, Tiruppur, Madurai, Salem)
    seller_weights = np.array([0.32, 0.18, 0.10, 0.07, 0.07, 0.03, 0.05, 0.03, 0.02, 0.02, 0.02, 0.02, 0.04, 0.01, 0.02])
    seller_weights /= seller_weights.sum()
    sellers = []
    for i in range(35):
        idx = int(rng.choice(len(TAMIL_NADU_LOCATIONS), p=seller_weights))
        st, city, zip_p, _, _ = TAMIL_NADU_LOCATIONS[idx]
        sellers.append({
            "seller_id": f"sel_{i:04d}_{st.lower()}",
            "seller_zip_code_prefix": zip_p,
            "seller_city": city,
            "seller_state": st,
        })

    products = []
    for i in range(60):
        cat, _, base_weight = CATEGORIES[i % len(CATEGORIES)]
        products.append({
            "product_id": f"prod_{i:04d}",
            "product_category_name": cat,
            "product_name_lenght": int(rng.integers(25, 65)),
            "product_description_lenght": int(rng.integers(120, 600)),
            "product_photos_qty": int(rng.integers(1, 6)),
            "product_weight_g": round(float(base_weight * rng.uniform(0.6, 1.8)), 1),
            "product_length_cm": round(float(rng.uniform(16, 55)), 1),
            "product_height_cm": round(float(rng.uniform(8, 35)), 1),
            "product_width_cm": round(float(rng.uniform(12, 42)), 1),
        })

    cust_weights = np.array([0.26, 0.14, 0.11, 0.08, 0.07, 0.05, 0.05, 0.05, 0.04, 0.03, 0.03, 0.03, 0.03, 0.015, 0.015])
    cust_weights /= cust_weights.sum()

    customers, orders, order_items, payments, reviews = [], [], [], [], []
    start_date = pd.Timestamp("2024-01-01")
    payment_types = ["upi", "credit_card", "cod", "debit_card"]
    pay_weights = [0.46, 0.24, 0.20, 0.10]

    for i in range(n_orders):
        c_idx = int(rng.choice(len(TAMIL_NADU_LOCATIONS), p=cust_weights))
        c_st, c_city, c_zip, c_lat, c_lng = TAMIL_NADU_LOCATIONS[c_idx]
        cid = f"cust_{i:05d}"
        oid = f"ord_{i:05d}"
        customers.append({
            "customer_id": cid,
            "customer_unique_id": f"uniq_{i % 1050:05d}",
            "customer_zip_code_prefix": c_zip,
            "customer_city": c_city,
            "customer_state": c_st,
        })

        seller = sellers[int(rng.integers(0, len(sellers)))]
        s_info = next(s for s in TAMIL_NADU_LOCATIONS if s[0] == seller["seller_state"])
        dist_approx = float(np.hypot(c_lat - s_info[3], c_lng - s_info[4]) * 111.0)
        same_district = c_st == seller["seller_state"]

        prod = products[int(rng.integers(0, len(products)))]
        cat_base_price = next(c[1] for c in CATEGORIES if c[0] == prod["product_category_name"])
        item_count = int(rng.choice([1, 1, 1, 2, 3]))
        unit_price = round(float(cat_base_price * rng.uniform(0.7, 1.5)), 2)
        freight = round(float(45.0 + dist_approx * 0.14 + (prod["product_weight_g"] / 1000.0) * 22.0 + rng.uniform(0, 35)), 2)

        purchase_ts = start_date + pd.Timedelta(
            days=int(rng.integers(0, 365)),
            hours=int(rng.integers(0, 24)),
            minutes=int(rng.integers(0, 60)),
        )
        approval_hrs = float(rng.exponential(2.5))
        approved_ts = purchase_ts + pd.Timedelta(hours=approval_hrs)
        ship_limit_days = float(rng.choice([2, 3, 4]))
        est_days = float(max(3, round(3 + dist_approx / 110.0 + rng.normal(1.5, 1.0))))
        est_ts = purchase_ts + pd.Timedelta(days=est_days)

        risk_logit = (
            -2.3
            + (0.0028 * dist_approx)
            + (0.50 if not same_district else -0.45)
            + (0.45 if prod["product_weight_g"] > 2500 else 0.0)
            + (0.65 if est_days < 5 else 0.0)
            + (0.30 if purchase_ts.month in (10, 11) else 0.0)
        )
        late_prob = 1.0 / (1.0 + np.exp(-risk_logit))

        if rng.random() < 0.032:
            status = "canceled"
            carrier_ts = pd.NaT
            delivered_ts = pd.NaT
            review_score = int(rng.choice([1, 1, 2]))
        else:
            status = "delivered"
            is_late = rng.random() < late_prob
            proc_days = float(max(0.4, rng.normal(2.6 if is_late else 1.2, 0.7)))
            carrier_ts = approved_ts + pd.Timedelta(days=proc_days)
            if is_late:
                delay = float(max(0.6, rng.exponential(2.5)))
                actual_days = est_days + delay
                review_score = int(rng.choice([1, 1, 2, 2, 3, 4], p=[0.36, 0.14, 0.22, 0.12, 0.10, 0.06]))
            else:
                margin = float(max(0.2, rng.normal(1.8, 1.0)))
                actual_days = max(1.0, est_days - margin)
                review_score = int(rng.choice([3, 4, 5, 5, 5], p=[0.06, 0.24, 0.25, 0.25, 0.20]))
            delivered_ts = purchase_ts + pd.Timedelta(days=actual_days)

        orders.append({
            "order_id": oid,
            "customer_id": cid,
            "order_status": status,
            "order_purchase_timestamp": purchase_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "order_approved_at": approved_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "order_delivered_carrier_date": carrier_ts.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(carrier_ts) else "",
            "order_delivered_customer_date": delivered_ts.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(delivered_ts) else "",
            "order_estimated_delivery_date": est_ts.strftime("%Y-%m-%d %H:%M:%S"),
        })

        for item_idx in range(1, item_count + 1):
            order_items.append({
                "order_id": oid,
                "order_item_id": item_idx,
                "product_id": prod["product_id"],
                "seller_id": seller["seller_id"],
                "shipping_limit_date": (purchase_ts + pd.Timedelta(days=ship_limit_days)).strftime("%Y-%m-%d %H:%M:%S"),
                "price": unit_price,
                "freight_value": round(freight / item_count, 2),
            })

        total_val = round(unit_price * item_count + freight, 2)
        p_type = str(rng.choice(payment_types, p=pay_weights))
        payments.append({
            "order_id": oid,
            "payment_sequential": 1,
            "payment_type": p_type,
            "payment_installments": int(rng.choice([1, 2, 3, 6])) if p_type == "credit_card" else 1,
            "payment_value": total_val,
        })

        rev_ts = (delivered_ts if pd.notna(delivered_ts) else est_ts) + pd.Timedelta(days=1)
        reviews.append({
            "review_id": f"rev_{i:05d}",
            "order_id": oid,
            "review_score": review_score,
            "review_comment_title": "",
            "review_comment_message": "",
            "review_creation_date": rev_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "review_answer_timestamp": (rev_ts + pd.Timedelta(hours=12)).strftime("%Y-%m-%d %H:%M:%S"),
        })

    pd.DataFrame(orders).to_csv(out_dir / "orders_dataset.csv", index=False)
    pd.DataFrame(order_items).to_csv(out_dir / "order_items_dataset.csv", index=False)
    pd.DataFrame(customers).to_csv(out_dir / "customers_dataset.csv", index=False)
    pd.DataFrame(sellers).to_csv(out_dir / "sellers_dataset.csv", index=False)
    pd.DataFrame(products).to_csv(out_dir / "products_dataset.csv", index=False)
    pd.DataFrame(payments).to_csv(out_dir / "payments_dataset.csv", index=False)
    pd.DataFrame(reviews).to_csv(out_dir / "reviews_dataset.csv", index=False)
    pd.DataFrame(geo_rows).to_csv(out_dir / "geolocation_dataset.csv", index=False)
    return out_dir


if __name__ == "__main__":
    dest = Path(__file__).resolve().parents[2] / "dataset"
    generate_demo_olist_dataset(dest, n_orders=1200)
    print(f"Tamil Nadu demo dataset (1,200 orders, 8 CSVs) created in {dest}")
