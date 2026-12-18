# E-Commerce Fulfilment & Delivery Performance Analysis Report
_Generated on 2026-12-18 10:35:46_

## 1. Project Overview
End-to-end fulfilment, logistics, shipping cost, customer satisfaction, seller performance, and late-delivery risk modeling using the Olist Brazilian E-Commerce dataset.

## 2. Dataset & Data Cleaning Summary
| Table | Raw Rows | Cleaned Rows | Removed / Aggregated |
|---|---:|---:|---:|
| orders | 1,800 | 1,800 | 0 |
| order_items | 2,898 | 2,898 | 0 |
| customers | 720 | 720 | 0 |
| sellers | 90 | 90 | 0 |
| products | 180 | 180 | 0 |
| payments | 1,758 | 1,758 | 0 |
| reviews | 1,587 | 1,587 | 0 |
| geolocation | 0 | 0 | 0 |

## 3. Overall Performance & Statistical Findings
- **Total Orders:** 1,800
- **Delivered Orders:** 1,587
- **Delayed Orders:** 752 (47.39%)
- **On-Time Delivery Rate:** 52.61%
- **Order Cancellation Rate:** 2.33%
- **Average Actual Delivery Time:** 9.65 days (Estimated: 9.47 days)
- **Total Freight Cost:** ₹139,096.02 (Avg: ₹77.28)
- **Average Customer Review Score:** 3.72 / 5.0
- **Late Delivery Satisfaction Impact:** On-time avg score **3.73** vs. Late avg score **3.72** (Drop: **0.01**, Mann-Whitney p-value: `0.507343`)

## 4. Machine Learning Evaluation (Leakage-Free Pre-Delivery Prediction)
Best Model: **Logistic Regression**

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7547 | 0.7517 | 0.7219 | 0.7365 |
| Decision Tree | 0.6730 | 0.6643 | 0.6291 | 0.6463 |
| Random Forest | 0.7327 | 0.7538 | 0.6490 | 0.6975 |

## 5. Business Insights & Recommendations
- **Seller Dispatch SLAs:** Enforce stricter carrier handoff SLAs for sellers with high processing times and late rates.
- **Regional Carrier Diversification:** Prioritize regional fulfillment hubs or multi-carrier routing for high-delay states (MA, ES, GO).
- **Proactive Customer Alerts:** Use the pre-delivery ML risk score to flag High-Risk orders at checkout/approval and adjust estimated delivery windows.
- **Best-Performing States:** BA, MS, SP