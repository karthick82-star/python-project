"""Analytical report generator (Markdown + PDF) for Olist delivery performance."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from fpdf import FPDF


def _ascii_safe(text: str) -> str:
    return text.encode("latin-1", errors="replace").decode("latin-1")


def generate_markdown_report(
    analytics: dict[str, Any],
    cleaning_summary: dict[str, Any],
    ml_results: dict[str, Any] | None,
    output_path: str | Path,
) -> Path:
    """Write a comprehensive Markdown analytical report."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    m1 = analytics.get("module1_overall", {})
    m2 = analytics.get("module2_delivery_time", {})
    m3 = analytics.get("module3_shipping_cost", {})
    m4 = analytics.get("module4_satisfaction", {})
    m6 = analytics.get("module6_geography", {})
    late_impact = m4.get("late_impact", {})

    lines = [
        "# E-Commerce Fulfilment & Delivery Performance Analysis Report",
        f"_Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_",
        "",
        "## 1. Project Overview",
        "End-to-end fulfilment, logistics, shipping cost, customer satisfaction, seller performance, and late-delivery risk modeling using the Olist Brazilian E-Commerce dataset.",
        "",
        "## 2. Dataset & Data Cleaning Summary",
        "| Table | Raw Rows | Cleaned Rows | Removed / Aggregated |",
        "|---|---:|---:|---:|",
    ]
    for tbl, info in cleaning_summary.items():
        removed = info.get("duplicates_or_invalid_removed", info.get("zip_prefixes_aggregated", 0))
        lines.append(f"| {tbl} | {info.get('raw_rows', 0):,} | {info.get('cleaned_rows', 0):,} | {removed:,} |")

    lines.extend([
        "",
        "## 3. Overall Performance & Statistical Findings",
        f"- **Total Orders:** {m1.get('total_orders', 0):,}",
        f"- **Delivered Orders:** {m1.get('total_delivered_orders', 0):,}",
        f"- **Delayed Orders:** {m1.get('total_delayed_orders', 0):,} ({m1.get('late_delivery_pct', 0):.2f}%)",
        f"- **On-Time Delivery Rate:** {m1.get('on_time_delivery_pct', 0):.2f}%",
        f"- **Order Cancellation Rate:** {m1.get('order_cancellation_pct', 0):.2f}%",
        f"- **Average Actual Delivery Time:** {m2.get('avg_shipping_duration_days', 0):.2f} days (Estimated: {m2.get('avg_estimated_days', 0):.2f} days)",
        f"- **Total Freight Cost:** R$ {m3.get('total_freight_cost', 0):,.2f} (Avg: R$ {m3.get('avg_shipping_cost', 0):.2f})",
        f"- **Average Customer Review Score:** {m4.get('avg_review_score', 0):.2f} / 5.0",
        f"- **Late Delivery Satisfaction Impact:** On-time avg score **{late_impact.get('on_time_avg_score', 0):.2f}** vs. Late avg score **{late_impact.get('late_avg_score', 0):.2f}** (Drop: **{late_impact.get('score_drop', 0):.2f}**, Mann-Whitney p-value: `{late_impact.get('p_value')}`)",
        "",
    ])

    if ml_results and ml_results.get("models"):
        lines.extend([
            "## 4. Machine Learning Evaluation (Leakage-Free Pre-Delivery Prediction)",
            f"Best Model: **{ml_results.get('best_model')}**",
            "",
            "| Model | Accuracy | Precision | Recall | F1-Score |",
            "|---|---:|---:|---:|---:|",
        ])
        for name, metrics in ml_results["models"].items():
            lines.append(
                f"| {name} | {metrics['accuracy']:.4f} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1_score']:.4f} |"
            )
        lines.append("")

    best_states = m6.get("best_states", [])
    worst_states = m6.get("worst_states", [])
    lines.extend([
        "## 5. Business Insights & Recommendations",
        "- **Seller Dispatch SLAs:** Enforce stricter carrier handoff SLAs for sellers with high processing times and late rates.",
        "- **Regional Carrier Diversification:** Prioritize regional fulfillment hubs or multi-carrier routing for high-delay states"
        + (f" ({', '.join(s['state'] for s in worst_states[:3])})" if worst_states else "")
        + ".",
        "- **Proactive Customer Alerts:** Use the pre-delivery ML risk score to flag High-Risk orders at checkout/approval and adjust estimated delivery windows.",
        "- **Best-Performing States:**"
        + (f" {', '.join(s['state'] for s in best_states[:3])}" if best_states else " N/A"),
    ])

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def generate_pdf_report(
    analytics: dict[str, Any],
    cleaning_summary: dict[str, Any],
    ml_results: dict[str, Any] | None,
    output_path: str | Path,
) -> Path:
    """Generate a formatted PDF analytical report using fpdf2."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    m1 = analytics.get("module1_overall", {})
    m2 = analytics.get("module2_delivery_time", {})
    m3 = analytics.get("module3_shipping_cost", {})
    m4 = analytics.get("module4_satisfaction", {})
    m6 = analytics.get("module6_geography", {})
    late_impact = m4.get("late_impact", {})

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header banner
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 28, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_xy(12, 8)
    pdf.cell(0, 8, "E-Commerce Fulfilment & Delivery Performance Report")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_xy(12, 17)
    pdf.cell(0, 6, f"Olist Brazilian E-Commerce Analytics | Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}")

    pdf.set_text_color(15, 23, 42)
    pdf.set_xy(12, 34)

    def section(title: str) -> None:
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(30, 58, 138)
        pdf.cell(0, 7, _ascii_safe(title), new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Helvetica", "", 10)

    def bullet(text: str) -> None:
        pdf.multi_cell(0, 5.5, _ascii_safe(f"- {text}"), new_x="LMARGIN", new_y="NEXT")

    section("1. Executive KPI Summary")
    bullet(f"Total Orders: {m1.get('total_orders', 0):,} | Delivered: {m1.get('total_delivered_orders', 0):,} | Delayed: {m1.get('total_delayed_orders', 0):,}")
    bullet(f"On-Time Delivery Rate: {m1.get('on_time_delivery_pct', 0):.2f}% | Cancellation Rate: {m1.get('order_cancellation_pct', 0):.2f}%")
    bullet(f"Avg Actual Delivery Time: {m2.get('avg_shipping_duration_days', 0):.2f} days (Estimated: {m2.get('avg_estimated_days', 0):.2f} days)")
    bullet(f"Total Freight Cost: R$ {m3.get('total_freight_cost', 0):,.2f} | Avg Freight: R$ {m3.get('avg_shipping_cost', 0):.2f}")
    bullet(f"Average Review Score: {m4.get('avg_review_score', 0):.2f} / 5.0")

    section("2. Data Cleaning Summary")
    for tbl, info in cleaning_summary.items():
        bullet(f"{tbl}: {info.get('raw_rows', 0):,} raw -> {info.get('cleaned_rows', 0):,} cleaned rows")

    section("3. Statistical Findings: Late Delivery Impact")
    bullet(
        f"On-time orders average {late_impact.get('on_time_avg_score', 0):.2f} stars vs. "
        f"{late_impact.get('late_avg_score', 0):.2f} stars for late orders "
        f"(drop of {late_impact.get('score_drop', 0):.2f} stars, p={late_impact.get('p_value')})."
    )

    if ml_results and ml_results.get("models"):
        section("4. Machine Learning Model Comparison (Pre-Delivery Features)")
        bullet(f"Best Performing Model: {ml_results.get('best_model')}")
        for name, metrics in ml_results["models"].items():
            bullet(
                f"{name}: Accuracy={metrics['accuracy']:.4f}, Precision={metrics['precision']:.4f}, "
                f"Recall={metrics['recall']:.4f}, F1={metrics['f1_score']:.4f}"
            )

    section("5. Geographical Highlights & Recommendations")
    worst = m6.get("worst_states", [])
    best = m6.get("best_states", [])
    if best:
        bullet("Best Performing States: " + ", ".join(f"{s['state']} ({s['late_rate_pct']:.1f}% late)" for s in best[:3]))
    if worst:
        bullet("Highest Delay States: " + ", ".join(f"{s['state']} ({s['late_rate_pct']:.1f}% late)" for s in worst[:3]))
    bullet("Use the pre-delivery risk classifier to proactively buffer delivery estimates and route high-risk orders to faster carriers.")

    pdf.output(str(path))
    return path
