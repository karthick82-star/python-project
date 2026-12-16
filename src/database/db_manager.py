"""MySQL database manager with automatic SQLite fallback for local portability."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine


class DatabaseManager:
    """Manages relational persistence for cleaned Olist tables in MySQL (or SQLite fallback)."""

    TABLE_LOAD_ORDER: tuple[str, ...] = (
        "customers",
        "sellers",
        "products",
        "orders",
        "order_items",
        "payments",
        "reviews",
    )

    def __init__(self, sqlite_path: str | Path) -> None:
        self.host = os.getenv("MYSQL_HOST", "localhost")
        self.port = int(os.getenv("MYSQL_PORT", "3306"))
        self.user = os.getenv("MYSQL_USER", "root")
        self.password = os.getenv("MYSQL_PASSWORD", "")
        self.database = os.getenv("MYSQL_DATABASE", "olist_analytics")
        self.sqlite_path = Path(sqlite_path)
        self.backend = "uninitialized"
        self.last_error: str | None = None

    def _get_mysql_engine(self, include_db: bool = True) -> Engine:
        db_part = f"/{self.database}" if include_db else ""
        uri = (
            f"mysql+mysqlconnector://{self.user}:{self.password}"
            f"@{self.host}:{self.port}{db_part}"
        )
        return create_engine(uri, pool_pre_ping=True, connect_args={"connect_timeout": 3})

    def _init_mysql_schema(self) -> None:
        root_engine = self._get_mysql_engine(include_db=False)
        with root_engine.begin() as conn:
            conn.execute(
                text(
                    f"CREATE DATABASE IF NOT EXISTS `{self.database}` "
                    "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
                )
            )
        root_engine.dispose()

        schema_file = Path(__file__).with_name("schema.sql")
        ddl_text = schema_file.read_text(encoding="utf-8")
        statements = [
            stmt.strip()
            for stmt in ddl_text.split(";")
            if stmt.strip()
            and not stmt.strip().upper().startswith("CREATE DATABASE")
            and not stmt.strip().upper().startswith("USE ")
        ]
        db_engine = self._get_mysql_engine(include_db=True)
        with db_engine.begin() as conn:
            for stmt in statements:
                conn.execute(text(stmt))
        db_engine.dispose()

    def _init_sqlite_schema(self) -> None:
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.sqlite_path)
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS customers (
                    customer_id TEXT PRIMARY KEY,
                    customer_unique_id TEXT NOT NULL,
                    customer_zip_code_prefix TEXT NOT NULL,
                    customer_city TEXT NOT NULL,
                    customer_state TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sellers (
                    seller_id TEXT PRIMARY KEY,
                    seller_zip_code_prefix TEXT NOT NULL,
                    seller_city TEXT NOT NULL,
                    seller_state TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS products (
                    product_id TEXT PRIMARY KEY,
                    product_category_name TEXT NOT NULL,
                    product_name_length REAL,
                    product_description_length REAL,
                    product_photos_qty REAL,
                    product_weight_g REAL,
                    product_length_cm REAL,
                    product_height_cm REAL,
                    product_width_cm REAL
                );
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    order_status TEXT NOT NULL,
                    order_purchase_timestamp TEXT NOT NULL,
                    order_approved_at TEXT,
                    order_delivered_carrier_date TEXT,
                    order_delivered_customer_date TEXT,
                    order_estimated_delivery_date TEXT NOT NULL,
                    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
                );
                CREATE TABLE IF NOT EXISTS order_items (
                    order_id TEXT NOT NULL,
                    order_item_id INTEGER NOT NULL,
                    product_id TEXT NOT NULL,
                    seller_id TEXT NOT NULL,
                    shipping_limit_date TEXT,
                    price REAL NOT NULL DEFAULT 0.0,
                    freight_value REAL NOT NULL DEFAULT 0.0,
                    PRIMARY KEY (order_id, order_item_id),
                    FOREIGN KEY (order_id) REFERENCES orders(order_id),
                    FOREIGN KEY (product_id) REFERENCES products(product_id),
                    FOREIGN KEY (seller_id) REFERENCES sellers(seller_id)
                );
                CREATE TABLE IF NOT EXISTS payments (
                    order_id TEXT NOT NULL,
                    payment_sequential INTEGER NOT NULL,
                    payment_type TEXT NOT NULL,
                    payment_installments INTEGER NOT NULL DEFAULT 1,
                    payment_value REAL NOT NULL DEFAULT 0.0,
                    PRIMARY KEY (order_id, payment_sequential),
                    FOREIGN KEY (order_id) REFERENCES orders(order_id)
                );
                CREATE TABLE IF NOT EXISTS reviews (
                    review_id TEXT NOT NULL,
                    order_id TEXT NOT NULL,
                    review_score INTEGER NOT NULL,
                    review_comment_title TEXT,
                    review_comment_message TEXT,
                    review_creation_date TEXT,
                    review_answer_timestamp TEXT,
                    PRIMARY KEY (review_id, order_id),
                    FOREIGN KEY (order_id) REFERENCES orders(order_id)
                );
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _prepare_table_df(self, name: str, df: pd.DataFrame) -> pd.DataFrame:
        cols_map: dict[str, list[str]] = {
            "customers": [
                "customer_id",
                "customer_unique_id",
                "customer_zip_code_prefix",
                "customer_city",
                "customer_state",
            ],
            "sellers": [
                "seller_id",
                "seller_zip_code_prefix",
                "seller_city",
                "seller_state",
            ],
            "products": [
                "product_id",
                "product_category_name",
                "product_name_length",
                "product_description_length",
                "product_photos_qty",
                "product_weight_g",
                "product_length_cm",
                "product_height_cm",
                "product_width_cm",
            ],
            "orders": [
                "order_id",
                "customer_id",
                "order_status",
                "order_purchase_timestamp",
                "order_approved_at",
                "order_delivered_carrier_date",
                "order_delivered_customer_date",
                "order_estimated_delivery_date",
            ],
            "order_items": [
                "order_id",
                "order_item_id",
                "product_id",
                "seller_id",
                "shipping_limit_date",
                "price",
                "freight_value",
            ],
            "payments": [
                "order_id",
                "payment_sequential",
                "payment_type",
                "payment_installments",
                "payment_value",
            ],
            "reviews": [
                "review_id",
                "order_id",
                "review_score",
                "review_comment_title",
                "review_comment_message",
                "review_creation_date",
                "review_answer_timestamp",
            ],
        }
        selected = [c for c in cols_map[name] if c in df.columns]
        return df[selected].copy()

    def persist_cleaned_tables(self, cleaned: dict[str, pd.DataFrame]) -> dict[str, Any]:
        """Persist cleaned tables to MySQL if reachable, otherwise SQLite fallback."""
        table_counts: dict[str, int] = {}

        try:
            self._init_mysql_schema()
            engine = self._get_mysql_engine(include_db=True)
            with engine.begin() as conn:
                conn.execute(text("SET FOREIGN_KEY_CHECKS = 0"))
                for tbl in reversed(self.TABLE_LOAD_ORDER):
                    conn.execute(text(f"TRUNCATE TABLE `{tbl}`"))
                conn.execute(text("SET FOREIGN_KEY_CHECKS = 1"))

            for tbl in self.TABLE_LOAD_ORDER:
                df_tbl = self._prepare_table_df(tbl, cleaned[tbl])
                df_tbl.to_sql(tbl, con=engine, if_exists="append", index=False, chunksize=2000)
                table_counts[tbl] = int(len(df_tbl))
            engine.dispose()
            self.backend = "mysql"
            self.last_error = None
        except Exception as exc:
            self.last_error = str(exc)
            self._init_sqlite_schema()
            engine = create_engine(f"sqlite:///{self.sqlite_path}")
            with engine.begin() as conn:
                for tbl in reversed(self.TABLE_LOAD_ORDER):
                    conn.execute(text(f"DELETE FROM {tbl}"))
            for tbl in self.TABLE_LOAD_ORDER:
                df_tbl = self._prepare_table_df(tbl, cleaned[tbl])
                df_tbl.to_sql(tbl, con=engine, if_exists="append", index=False, chunksize=2000)
                table_counts[tbl] = int(len(df_tbl))
            engine.dispose()
            self.backend = "sqlite_fallback"

        return {
            "backend": self.backend,
            "database": self.database if self.backend == "mysql" else str(self.sqlite_path.name),
            "tables": table_counts,
            "mysql_note": None
            if self.backend == "mysql"
            else "MySQL server unreachable; persisted to local SQLite with identical relational schema.",
        }
