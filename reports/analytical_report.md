# E-Commerce Fulfilment & Delivery Performance Analysis Report
_Generated on 2026-12-18 12:19:24_

## 1. Project Overview
End-to-end fulfilment, logistics, shipping cost, customer satisfaction, seller performance, and late-delivery risk modeling using the Olist Brazilian E-Commerce dataset.

## 2. Dataset & Data Cleaning Summary
| Table | Raw Rows | Cleaned Rows | Removed / Aggregated |
|---|---:|---:|---:|
| orders | 1,000 | 1,000 | 0 |
| order_items | 1,588 | 1,588 | 0 |
| customers | 400 | 400 | 0 |
| sellers | 60 | 60 | 0 |
| products | 120 | 120 | 0 |
| payments | 965 | 965 | 0 |
| reviews | 885 | 885 | 0 |
| geolocation | 0 | 0 | 0 |

## 3. Overall Performance & Statistical Findings
- **Total Orders:** 1,000
- **Delivered Orders:** 885
- **Delayed Orders:** 450 (50.85%)
- **On-Time Delivery Rate:** 49.15%
- **Order Cancellation Rate:** 3.50%
- **Average Actual Delivery Time:** 9.69 days (Estimated: 9.29 days)
- **Total Freight Cost:** ₹63,463.76 (Avg: ₹63.46)
- **Average Customer Review Score:** 3.74 / 5.0
- **Late Delivery Satisfaction Impact:** On-time avg score **3.78** vs. Late avg score **3.70** (Drop: **0.09**, Mann-Whitney p-value: `0.204774`)

## 4. Machine Learning Evaluation (Leakage-Free Pre-Delivery Prediction)
Best Model: **Logistic Regression**

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.6667 | 0.6742 | 0.6667 | 0.6704 |
| Decision Tree | 0.5819 | 0.6053 | 0.5111 | 0.5542 |
| Random Forest | 0.6497 | 0.6489 | 0.6778 | 0.6630 |

## 5. Business Insights & Recommendations
- **Seller Dispatch SLAs:** Enforce stricter carrier handoff SLAs for sellers with high processing times and late rates.
- **Regional Carrier Diversification:** Prioritize regional fulfillment hubs or multi-carrier routing for high-delay states (PE, SP, AM).
- **Proactive Customer Alerts:** Use the pre-delivery ML risk score to flag High-Risk orders at checkout/approval and adjust estimated delivery windows.
- **Best-Performing States:** RN, ES, RJ