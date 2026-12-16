# E-Commerce Fulfilment & Delivery Performance Analysis Report
_Generated on 2026-12-16 13:19:31_

## 1. Project Overview
End-to-end fulfilment, logistics, shipping cost, customer satisfaction, seller performance, and late-delivery risk modeling using the Olist Brazilian E-Commerce dataset.

## 2. Dataset & Data Cleaning Summary
| Table | Raw Rows | Cleaned Rows | Removed / Aggregated |
|---|---:|---:|---:|
| orders | 1,200 | 1,200 | 0 |
| order_items | 1,897 | 1,897 | 0 |
| customers | 1,200 | 1,200 | 0 |
| sellers | 35 | 35 | 0 |
| products | 60 | 60 | 0 |
| payments | 1,200 | 1,200 | 0 |
| reviews | 1,200 | 1,200 | 0 |
| geolocation | 15 | 15 | 15 |

## 3. Overall Performance & Statistical Findings
- **Total Orders:** 1,200
- **Delivered Orders:** 1,161
- **Delayed Orders:** 404 (34.80%)
- **On-Time Delivery Rate:** 65.20%
- **Order Cancellation Rate:** 3.25%
- **Average Actual Delivery Time:** 13.74 days (Estimated: 14.59 days)
- **Total Freight Cost:** R$ 44,103.86 (Avg: R$ 36.75)
- **Average Customer Review Score:** 3.54 / 5.0
- **Late Delivery Satisfaction Impact:** On-time avg score **4.62** vs. Late avg score **1.73** (Drop: **2.89**, Mann-Whitney p-value: `0.0`)

## 4. Machine Learning Evaluation (Leakage-Free Pre-Delivery Prediction)
Best Model: **Logistic Regression**

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.6781 | 0.5306 | 0.6420 | 0.5810 |
| Decision Tree | 0.6009 | 0.4388 | 0.5309 | 0.4804 |
| Random Forest | 0.6824 | 0.5412 | 0.5679 | 0.5542 |

## 5. Business Insights & Recommendations
- **Seller Dispatch SLAs:** Enforce stricter carrier handoff SLAs for sellers with high processing times and late rates.
- **Regional Carrier Diversification:** Prioritize regional fulfillment hubs or multi-carrier routing for high-delay states (AM, PA, CE).
- **Proactive Customer Alerts:** Use the pre-delivery ML risk score to flag High-Risk orders at checkout/approval and adjust estimated delivery windows.
- **Best-Performing States:** SC, GO, ES