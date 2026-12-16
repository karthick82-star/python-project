# E-Commerce Fulfilment & Delivery Performance Analysis (Olist)

An end-to-end data analytics, machine learning, SQL database, and interactive web dashboard project built on the **Olist Brazilian E-Commerce Public Dataset**.

## Project Structure

```text
delivery-performance-analysis/
├── dataset/                 # Place or upload the 8 Olist CSV files here
├── notebooks/               # Jupyter EDA & modeling notebook
├── src/
│   ├── data_cleaning/       # CSV validation, deduplication, normalization
│   ├── data_analysis/       # 6 analytical modules + Matplotlib/Seaborn + PDF/MD reports
│   ├── feature_engineering/ # Order master table + leakage-free pre-delivery features
│   ├── machine_learning/    # Logistic Regression, Decision Tree, Random Forest + risk predictor
│   └── database/            # MySQL schema (schema.sql) + SQLAlchemy manager (with SQLite fallback)
├── models/                  # Saved joblib model & evaluation metrics JSON
├── dashboard/               # Responsive HTML/CSS/JS + Chart.js 9-page analytics dashboard
├── reports/                 # Generated PDF, Markdown, and EDA figures
├── tests/                   # Automated pytest suite
├── main.py                  # Flask REST API + pipeline orchestrator
└── requirements.txt
```

## Quick Start

1. **Activate virtual environment & install dependencies** (already installed in `.venv` if created by setup):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **(Optional) Configure MySQL** via environment variables (`MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE`). If MySQL is not running, the app automatically falls back to a local SQLite database with the identical relational schema.
3. **Launch the Dashboard**:
   ```powershell
   python main.py
   ```
   Open `http://127.0.0.1:5000` in your browser.
4. **Upload Dataset**:
   - If `dataset/` is empty, the dashboard displays a clear **Dataset Management** upload screen (no fake data is substituted).
   - Upload the 8 Olist CSVs (`orders_dataset.csv`, `order_items_dataset.csv`, `customers_dataset.csv`, `sellers_dataset.csv`, `products_dataset.csv`, `payments_dataset.csv`, `reviews_dataset.csv`, `geolocation_dataset.csv` — `olist_*` prefixes are also supported).
   - Click **Run Full Pipeline & Train ML** to process the data, persist to the database, train the 3 ML models, and populate all 9 dashboard pages.

## Running Tests

```powershell
pytest -v
```
