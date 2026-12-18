/* Interactive Dashboard Controller for Olist Fulfilment & Delivery Performance */

const PAGE_META = {
  overview: ["Overview Dashboard", "Real-time e-commerce fulfilment, logistics SLA, and predictive analytics"],
  delivery: ["Delivery Performance", "Estimated vs. actual duration, timeliness buckets, and regional SLAs"],
  shipping: ["Shipping Cost Analysis", "Freight spend in INR (₹) by product category, seller, and Tamil Nadu region"],
  satisfaction: ["Customer Satisfaction", "Review score distribution and statistical impact of late deliveries"],
  sellers: ["Seller Performance", "Seller-wise processing time, delay rates, and composite ranking"],
  geography: ["Geographical Analysis", "State & city delivery performance and delay intensity heatmap"],
  prediction: ["Late Delivery Prediction", "Leakage-free ML model comparison and order risk estimator"],
  dataset: ["Dataset Management", "Upload Olist CSV files, run cleaning pipeline, and inspect database status"],
  reports: ["Reports & Export", "Export filtered datasets, executive PDF reports, and Markdown summaries"],
};

const charts = {};
let sellerCache = [];
let selectedFiles = [];

function destroyChart(id) {
  if (charts[id]) {
    charts[id].destroy();
    delete charts[id];
  }
}

function renderChart(id, config) {
  destroyChart(id);
  const canvas = document.getElementById(id);
  if (!canvas) return;
  charts[id] = new Chart(canvas.getContext("2d"), config);
}

function fmtNum(val) {
  return Number(val || 0).toLocaleString("en-IN");
}

function fmtCurrency(val) {
  return "\u20B9 " + Number(val || 0).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function getFilterQueryString() {
  const params = new URLSearchParams();
  const s = document.getElementById("filterStartDate").value;
  const e = document.getElementById("filterEndDate").value;
  const st = document.getElementById("filterState").value;
  const ct = document.getElementById("filterCity").value;
  const cat = document.getElementById("filterCategory").value;
  const sel = document.getElementById("filterSeller").value;
  if (s) params.set("start_date", s);
  if (e) params.set("end_date", e);
  if (st && st !== "ALL") params.set("state", st);
  if (ct && ct !== "ALL") params.set("city", ct);
  if (cat && cat !== "ALL") params.set("category", cat);
  if (sel && sel !== "ALL") params.set("seller_id", sel);
  return params.toString();
}

function switchPage(pageKey) {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.page === pageKey);
  });
  document.querySelectorAll(".page-view").forEach((view) => {
    view.classList.toggle("active", view.id === `page-${pageKey}`);
  });
  const [title, sub] = PAGE_META[pageKey] || ["Dashboard", ""];
  document.getElementById("pageTitle").textContent = title;
  document.getElementById("pageSubtitle").textContent = sub;
  document.getElementById("sidebar").classList.remove("open");
}

async function fetchStatus() {
  const res = await fetch("/api/status");
  const data = await res.json();

  const ds = data.dataset || {};
  const dot = document.getElementById("sidebarStatusDot");
  const txt = document.getElementById("sidebarStatusText");
  const banner = document.getElementById("missingDatasetBanner");

  if (ds.ready) {
    dot.classList.add("ready");
    txt.textContent = data.pipeline_processed ? "Dataset Ready & Processed" : "Dataset Ready (Processing...)";
    banner.classList.add("hidden");
  } else {
    dot.classList.remove("ready");
    txt.textContent = `Missing ${ds.missing_datasets?.length || 8} CSV(s)`;
    banner.classList.remove("hidden");
  }

  // Update Dataset Management tab
  document.getElementById("dbBackendText").textContent = data.database?.backend || "not_run";
  const fb = data.firebase || {};
  document.getElementById("firebaseStatusText").textContent = fb.synced
    ? `Connected & Synced (${fb.database_url})`
    : fb.error
      ? `Configured (Sync note: ${fb.error})`
      : `Configured (${fb.database_url || "Firebase RTDB"})`;
  document.getElementById("mlReadyText").textContent = data.ml_ready ? "Trained & Ready" : "Not Trained";
  document.getElementById("datasetDirText").textContent = ds.dataset_dir || "--";

  const checklistBody = document.querySelector("#tableDatasetChecklist tbody");
  checklistBody.innerHTML = (ds.datasets || [])
    .map(
      (item) => `
      <tr>
        <td><strong>${item.key}</strong></td>
        <td><code>${item.expected_filenames.join(" / ")}</code></td>
        <td>${item.description}</td>
        <td><span class="${item.present ? "badge-ok" : "badge-warn"}">${item.present ? "Present" : "Missing"}</span></td>
        <td>${fmtNum(item.row_count)}</td>
      </tr>`
    )
    .join("");

  const cleanBody = document.querySelector("#tableCleaningSummary tbody");
  const summaryEntries = Object.entries(data.cleaning_summary || {});
  cleanBody.innerHTML = summaryEntries.length
    ? summaryEntries
        .map(
          ([tbl, info]) => `
        <tr>
          <td><strong>${tbl}</strong></td>
          <td>${fmtNum(info.raw_rows)}</td>
          <td>${fmtNum(info.cleaned_rows)}</td>
          <td>${fmtNum(info.duplicates_or_invalid_removed ?? info.zip_prefixes_aggregated ?? 0)}</td>
        </tr>`
        )
        .join("")
    : `<tr><td colspan="4" class="muted">Pipeline not run yet.</td></tr>`;

  return data;
}

async function loadFilterOptions(forceReset = false) {
  const res = await fetch("/api/filters");
  if (!res.ok) return;
  const opts = await res.json();

  const startEl = document.getElementById("filterStartDate");
  const endEl = document.getElementById("filterEndDate");
  if (opts.min_date && (forceReset || !startEl.value)) startEl.value = opts.min_date;
  if (opts.max_date && (forceReset || !endEl.value)) endEl.value = opts.max_date;

  const populate = (id, items, labelAll) => {
    const el = document.getElementById(id);
    const current = forceReset ? "ALL" : el.value;
    el.innerHTML = `<option value="ALL">${labelAll}</option>` + items.map((v) => `<option value="${v}">${v}</option>`).join("");
    if (items.includes(current)) el.value = current;
  };

  populate("filterState", opts.states || [], "All Districts");
  populate("filterCity", opts.cities || [], "All Cities");
  populate("filterCategory", opts.categories || [], "All Categories");
  populate("filterSeller", opts.sellers || [], "All Sellers");
}

async function loadAnalytics() {
  const qs = getFilterQueryString();
  const res = await fetch(`/api/analytics${qs ? "?" + qs : ""}`);
  if (!res.ok) return;
  const data = await res.json();

  document.getElementById("filteredCountBadge").textContent = `${fmtNum(data.filtered_row_count)} orders`;

  renderModule1AndOverview(data);
  renderModule2Delivery(data.module2_delivery_time);
  renderModule3Shipping(data.module3_shipping_cost);
  renderModule4Satisfaction(data.module4_satisfaction);
  renderModule5Sellers(data.module5_sellers);
  renderModule6Geography(data.module6_geography);
  renderReportPreview(data);
}

function renderModule1AndOverview(data) {
  const m1 = data.module1_overall;
  const m2 = data.module2_delivery_time;
  const m3 = data.module3_shipping_cost;
  const m4 = data.module4_satisfaction;

  document.getElementById("kpiTotalOrders").textContent = fmtNum(m1.total_orders);
  document.getElementById("kpiDeliveredOrders").textContent = `Delivered: ${fmtNum(m1.total_delivered_orders)}`;
  document.getElementById("kpiOnTimeRate").textContent = `${m1.on_time_delivery_pct}%`;
  document.getElementById("kpiDelayedOrders").textContent = `Delayed: ${fmtNum(m1.total_delayed_orders)}`;
  document.getElementById("kpiAvgDelivery").textContent = `${m1.avg_delivery_days} d`;
  document.getElementById("kpiAvgEstimated").textContent = `Estimated: ${m1.avg_estimated_days} d`;
  document.getElementById("kpiCancelRate").textContent = `${m1.order_cancellation_pct}%`;
  document.getElementById("kpiCanceledCount").textContent = `Canceled: ${fmtNum(m1.total_canceled_orders)}`;
  document.getElementById("kpiTotalFreight").textContent = fmtCurrency(m1.total_freight_cost);
  document.getElementById("kpiAvgFreight").textContent = `Avg: ${fmtCurrency(m3.avg_shipping_cost)}`;
  document.getElementById("kpiAvgReview").textContent = `${m1.avg_review_score} / 5`;

  const trends = m2.monthly_trends || [];
  renderChart("chartOverviewMonthly", {
    type: "line",
    data: {
      labels: trends.map((t) => t.month),
      datasets: [
        { label: "Actual Delivery (days)", data: trends.map((t) => t.avg_actual_days), borderColor: "#0c172c", backgroundColor: "rgba(12,23,44,0.1)", tension: 0.3 },
        { label: "Estimated Delivery (days)", data: trends.map((t) => t.avg_estimated_days), borderColor: "#2563eb", borderDash: [5, 5], tension: 0.3 },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });

  const tb = m2.timeliness_breakdown || [];
  renderChart("chartOverviewTimeliness", {
    type: "doughnut",
    data: {
      labels: tb.map((x) => x.category),
      datasets: [{ data: tb.map((x) => x.count), backgroundColor: ["#10b981", "#2563eb", "#ef4444"] }],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });

  const revTim = m4.review_vs_timeliness || [];
  renderChart("chartOverviewReviewImpact", {
    type: "bar",
    data: {
      labels: revTim.map((x) => x.category),
      datasets: [{ label: "Avg Review Score", data: revTim.map((x) => x.avg_score), backgroundColor: ["#10b981", "#3b82f6", "#ef4444"] }],
    },
    options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 5 } } },
  });

  const cats = (m3.by_category || []).slice(0, 8);
  renderChart("chartOverviewCategoryFreight", {
    type: "bar",
    data: {
      labels: cats.map((c) => c.category),
      datasets: [{ label: "Total Freight (\u20B9)", data: cats.map((c) => c.total_freight), backgroundColor: "#1e355e" }],
    },
    options: { indexAxis: "y", responsive: true, maintainAspectRatio: false },
  });
}

function renderModule2Delivery(m2) {
  document.getElementById("delMeanDays").textContent = `${m2.avg_shipping_duration_days} d`;
  document.getElementById("delMedianDays").textContent = `${m2.median_shipping_duration_days} d`;
  document.getElementById("delEstDays").textContent = `${m2.avg_estimated_days} d`;
  const lateItem = (m2.timeliness_breakdown || []).find((t) => t.category === "Late");
  document.getElementById("delLateShare").textContent = `${lateItem ? lateItem.percentage : 0}%`;

  const trends = m2.monthly_trends || [];
  renderChart("chartDeliveryMonthlyRate", {
    type: "bar",
    data: {
      labels: trends.map((t) => t.month),
      datasets: [
        { label: "Orders", data: trends.map((t) => t.orders), backgroundColor: "rgba(37,99,235,0.25)", yAxisID: "y" },
        { label: "Late Rate (%)", data: trends.map((t) => t.late_rate_pct), type: "line", borderColor: "#dc2626", yAxisID: "y1", tension: 0.3 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: { y: { position: "left" }, y1: { position: "right", grid: { drawOnChartArea: false } } },
    },
  });

  document.querySelector("#tableDeliveryState tbody").innerHTML = (m2.by_state || [])
    .map((r) => `<tr><td><strong>${r.state}</strong></td><td>${fmtNum(r.orders)}</td><td>${r.avg_actual_days}</td><td>${r.avg_estimated_days}</td><td>${r.late_rate_pct}%</td></tr>`)
    .join("");

  document.querySelector("#tableDeliveryCity tbody").innerHTML = (m2.by_city || [])
    .map((r) => `<tr><td>${r.city}</td><td>${fmtNum(r.orders)}</td><td>${r.avg_actual_days}</td><td>${r.late_rate_pct}%</td></tr>`)
    .join("");
}

function renderModule3Shipping(m3) {
  document.getElementById("shipTotalFreight").textContent = fmtCurrency(m3.total_freight_cost);
  document.getElementById("shipAvgFreight").textContent = fmtCurrency(m3.avg_shipping_cost);
  document.getElementById("shipFreightRatio").textContent = `${m3.avg_freight_ratio_pct}%`;

  const cats = m3.by_category || [];
  renderChart("chartShippingCategory", {
    type: "bar",
    data: {
      labels: cats.map((c) => c.category),
      datasets: [{ label: "Total Freight (\u20B9)", data: cats.map((c) => c.total_freight), backgroundColor: "#2563eb" }],
    },
    options: { indexAxis: "y", responsive: true, maintainAspectRatio: false },
  });

  const regs = m3.by_region || [];
  renderChart("chartShippingRegion", {
    type: "bar",
    data: {
      labels: regs.map((r) => r.region),
      datasets: [
        { label: "Total Freight (\u20B9)", data: regs.map((r) => r.total_freight), backgroundColor: "#0c172c" },
        { label: "Avg Freight (\u20B9)", data: regs.map((r) => r.avg_freight), backgroundColor: "#0ea5e9" },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });

  document.querySelector("#tableShippingSellers tbody").innerHTML = (m3.by_seller || [])
    .map((s) => `<tr><td><code>${s.seller_id.slice(0, 12)}...</code></td><td>${s.seller_state}</td><td>${fmtNum(s.orders)}</td><td>${fmtCurrency(s.total_freight)}</td><td>${fmtCurrency(s.avg_freight)}</td></tr>`)
    .join("");
}

function renderModule4Satisfaction(m4) {
  const li = m4.late_impact || {};
  document.getElementById("satAvgScore").textContent = `${m4.avg_review_score} / 5`;
  document.getElementById("satOnTimeScore").textContent = `${li.on_time_avg_score} / 5`;
  document.getElementById("satLateScore").textContent = `${li.late_avg_score} / 5`;
  document.getElementById("satScoreDrop").textContent = `-${li.score_drop} stars`;
  document.getElementById("satPValue").textContent = `Mann-Whitney p: ${li.p_value ?? "N/A"}`;

  const dist = m4.score_distribution || [];
  renderChart("chartSatDistribution", {
    type: "bar",
    data: {
      labels: dist.map((d) => `${d.score} Star`),
      datasets: [{ label: "Orders", data: dist.map((d) => d.count), backgroundColor: ["#ef4444", "#f97316", "#eab308", "#3b82f6", "#10b981"] }],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });

  const trends = m4.monthly_trends || [];
  renderChart("chartSatMonthly", {
    type: "line",
    data: {
      labels: trends.map((t) => t.month),
      datasets: [{ label: "Avg Review Score", data: trends.map((t) => t.avg_score), borderColor: "#2563eb", tension: 0.3 }],
    },
    options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 1, max: 5 } } },
  });

  document.querySelector("#tableSatState tbody").innerHTML = (m4.by_state || [])
    .map((s) => `<tr><td><strong>${s.state}</strong></td><td>${fmtNum(s.orders)}</td><td>${s.avg_score}</td></tr>`)
    .join("");
}

function renderModule5Sellers(m5) {
  sellerCache = m5.sellers || [];
  document.getElementById("totalSellersCount").textContent = `${fmtNum(m5.total_sellers)} active sellers`;

  const top10 = sellerCache.slice(0, 10);
  renderChart("chartTopSellers", {
    type: "bar",
    data: {
      labels: top10.map((s) => `${s.seller_id.slice(0, 8)} (${s.seller_state})`),
      datasets: [
        { label: "On-Time Rate (%)", data: top10.map((s) => s.on_time_rate_pct), backgroundColor: "#10b981" },
        { label: "Orders", data: top10.map((s) => s.order_count), backgroundColor: "#1e355e" },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });

  renderSellerTable();
}

function renderSellerTable() {
  const q = (document.getElementById("sellerSearchInput").value || "").toLowerCase();
  const sortKey = document.getElementById("sellerSortSelect").value;

  const filtered = sellerCache
    .filter((s) => s.seller_id.toLowerCase().includes(q) || s.seller_city.toLowerCase().includes(q) || s.seller_state.toLowerCase().includes(q))
    .sort((a, b) => {
      if (sortKey === "rank") return a.rank - b.rank;
      return b[sortKey] - a[sortKey];
    });

  document.querySelector("#tableSellers tbody").innerHTML = filtered
    .map(
      (s) => `
      <tr>
        <td>#${s.rank}</td>
        <td><code>${s.seller_id.slice(0, 12)}...</code></td>
        <td>${s.seller_city}, ${s.seller_state}</td>
        <td>${fmtNum(s.order_count)}</td>
        <td class="text-emerald">${s.on_time_rate_pct}%</td>
        <td class="text-red">${s.late_rate_pct}%</td>
        <td>${s.avg_processing_days}</td>
        <td>${s.avg_delivery_days}</td>
        <td>${s.avg_review_score}</td>
      </tr>`
    )
    .join("");
}

function renderModule6Geography(m6) {
  document.querySelector("#tableBestStates tbody").innerHTML = (m6.best_states || [])
    .map((s) => `<tr><td><strong>${s.state}</strong></td><td>${fmtNum(s.orders)}</td><td>${s.avg_delivery_days} d</td><td class="text-emerald">${s.late_rate_pct}%</td></tr>`)
    .join("");

  document.querySelector("#tableWorstStates tbody").innerHTML = (m6.worst_states || [])
    .map((s) => `<tr><td><strong>${s.state}</strong></td><td>${fmtNum(s.orders)}</td><td>${s.avg_delivery_days} d</td><td class="text-red">${s.late_rate_pct}%</td></tr>`)
    .join("");

  const sp = (m6.state_performance || []).slice(0, 15);
  renderChart("chartGeoStates", {
    type: "bar",
    data: {
      labels: sp.map((s) => s.state),
      datasets: [
        { label: "Late Rate (%)", data: sp.map((s) => s.late_rate_pct), backgroundColor: "#dc2626" },
        { label: "Avg Delivery Days", data: sp.map((s) => s.avg_delivery_days), backgroundColor: "#2563eb" },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });

  // Render Delivery Delay Heatmap
  const hm = m6.delay_heatmap || { states: [], months: [], matrix: [] };
  const container = document.getElementById("geoDelayHeatmap");
  if (!hm.states.length) {
    container.innerHTML = `<p class="muted">No heatmap data available for current filter.</p>`;
    return;
  }

  let html = `<table class="heatmap-table"><thead><tr><th>State</th>${hm.months.map((m) => `<th>${m}</th>`).join("")}</tr></thead><tbody>`;
  hm.states.forEach((st, i) => {
    html += `<tr><td><strong>${st}</strong></td>`;
    (hm.matrix[i] || []).forEach((val) => {
      if (val === null || val === undefined) {
        html += `<td style="background:#f8fafc;color:#94a3b8;">--</td>`;
      } else {
        const alpha = Math.min(Math.max(val / 35, 0.08), 0.88);
        const textColor = alpha > 0.45 ? "#ffffff" : "#0f172a";
        html += `<td style="background:rgba(220,38,38,${alpha.toFixed(2)});color:${textColor};font-weight:600;">${val.toFixed(1)}%</td>`;
      }
    });
    html += `</tr>`;
  });
  html += `</tbody></table>`;
  container.innerHTML = html;
}

async function loadMlMetrics() {
  const res = await fetch("/api/ml/metrics");
  if (!res.ok) return;
  const ml = await res.json();

  document.getElementById("mlSplitInfo").textContent =
    `Train: ${fmtNum(ml.train_samples)} | Test: ${fmtNum(ml.test_samples)} | Best Model: ${ml.best_model}`;

  const tbody = document.querySelector("#tableMlComparison tbody");
  tbody.innerHTML = Object.entries(ml.models || {})
    .map(([name, m]) => {
      const cm = m.confusion_matrix || [[0, 0], [0, 0]];
      const isBest = name === ml.best_model ? ` <span class="badge-ok">Best</span>` : "";
      return `
      <tr>
        <td><strong>${name}</strong>${isBest}</td>
        <td>${(m.accuracy * 100).toFixed(2)}%</td>
        <td>${(m.precision * 100).toFixed(2)}%</td>
        <td>${(m.recall * 100).toFixed(2)}%</td>
        <td>${(m.f1_score * 100).toFixed(2)}%</td>
        <td><code>[${cm[0][0]}, ${cm[0][1]} / ${cm[1][0]}, ${cm[1][1]}]</code></td>
      </tr>`;
    })
    .join("");

  const fi = ml.feature_importance || [];
  renderChart("chartFeatureImportance", {
    type: "bar",
    data: {
      labels: fi.map((f) => f.feature),
      datasets: [{ label: "Relative Importance", data: fi.map((f) => f.importance), backgroundColor: "#1e355e" }],
    },
    options: { indexAxis: "y", responsive: true, maintainAspectRatio: false },
  });
}

function renderReportPreview(data) {
  const m1 = data.module1_overall;
  const m4 = data.module4_satisfaction;
  const m6 = data.module6_geography;
  const li = m4.late_impact || {};
  const best = (m6.best_states || []).map((s) => `${s.state} (${s.late_rate_pct}%)`).join(", ") || "N/A";
  const worst = (m6.worst_states || []).map((s) => `${s.state} (${s.late_rate_pct}%)`).join(", ") || "N/A";

  document.getElementById("reportPreviewContent").innerHTML = `
    <p><strong>1. Overall Fulfilment:</strong> Out of <strong>${fmtNum(m1.total_orders)}</strong> orders, <strong>${m1.on_time_delivery_pct}%</strong> were delivered on time, with an average delivery duration of <strong>${m1.avg_delivery_days} days</strong> (vs. <strong>${m1.avg_estimated_days} days</strong> estimated).</p>
    <p><strong>2. Statistical Impact on Satisfaction:</strong> On-time orders average <strong>${li.on_time_avg_score}/5</strong> stars compared to <strong>${li.late_avg_score}/5</strong> for late orders (drop of <strong>${li.score_drop}</strong> stars, Mann-Whitney p-value = <code>${li.p_value}</code>).</p>
    <p><strong>3. Regional Benchmarks:</strong> Best performing states: <strong>${best}</strong>. Highest delay states: <strong>${worst}</strong>.</p>
    <p><strong>4. Recommendations:</strong> Enforce carrier dispatch SLAs for slow sellers, diversify regional carriers in high-delay states, and flag High-Risk orders at checkout using the pre-delivery ML classifier.</p>
  `;
}

async function handlePredictionSubmit(e) {
  e.preventDefault();
  const payload = {
    estimated_delivery_days: Number(document.getElementById("predEstDays").value),
    shipping_limit_days: Number(document.getElementById("predShipLimit").value),
    seller_customer_distance_km: Number(document.getElementById("predDistance").value),
    total_weight_g: Number(document.getElementById("predWeight").value),
    total_price: Number(document.getElementById("predPrice").value),
    total_freight: Number(document.getElementById("predFreight").value),
    customer_state: document.getElementById("predCustomerState").value,
    seller_state: document.getElementById("predSellerState").value,
    product_category_name: document.getElementById("predCategory").value,
    payment_type: document.getElementById("predPaymentType").value,
    approval_hours: Number(document.getElementById("predApprovalHours").value),
    item_count: Number(document.getElementById("predItemCount").value),
  };

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  const box = document.getElementById("predictionResultBox");
  box.classList.remove("hidden");

  if (!res.ok) {
    document.getElementById("predLabel").textContent = data.error || "Prediction failed";
    return;
  }

  document.getElementById("predLabel").textContent = data.prediction;
  document.getElementById("predProbText").textContent = `${data.late_probability_pct}%`;
  document.getElementById("predModelUsed").textContent = data.model_used;

  const badge = document.getElementById("predRiskBadge");
  badge.textContent = `${data.risk_level} Risk`;
  badge.className = `risk-badge risk-${data.risk_level.toLowerCase()}`;

  document.getElementById("predFactorsList").innerHTML = (data.key_factors || [])
    .map((f) => `<li>${f}</li>`)
    .join("");

  if (window.firebaseClient) {
    window.firebaseClient.logPrediction(payload, data);
  }
}

async function uploadSelectedFiles() {
  const feedback = document.getElementById("uploadFeedback");
  if (!selectedFiles.length) {
    feedback.textContent = "Please select one or more Olist CSV files first.";
    return;
  }
  feedback.textContent = "Uploading CSV files...";
  const formData = new FormData();
  selectedFiles.forEach((f) => formData.append("files", f));

  const res = await fetch("/api/upload", { method: "POST", body: formData });
  const data = await res.json();
  if (!res.ok) {
    feedback.textContent = `Upload error: ${data.error}`;
    return;
  }
  feedback.textContent = `Uploaded ${data.saved_files.length} file(s): ${data.saved_files.join(", ")}.`;
  await fetchStatus();
  if (data.dataset?.ready) {
    await runFullPipeline();
  }
}

async function runFullPipeline() {
  const feedback = document.getElementById("uploadFeedback");
  feedback.textContent = "Running cleaning pipeline, database persistence, and ML training...";
  const res = await fetch("/api/process", { method: "POST" });
  const data = await res.json();
  if (!res.ok) {
    feedback.textContent = `Pipeline error: ${data.error}`;
    return;
  }
  feedback.textContent = `Pipeline complete! Processed ${fmtNum(data.rows_processed)} orders. Best ML model: ${data.best_model}.`;
  await initializeDashboardData(true);
}

async function initializeDashboardData(forceReset = false) {
  const status = await fetchStatus();
  if (status.dataset?.ready) {
    await loadFilterOptions(forceReset);
    await loadAnalytics();
    await loadMlMetrics();
  }
}

function triggerExport(type) {
  const qs = getFilterQueryString();
  window.location.href = `/api/export/${type}${qs ? "?" + qs : ""}`;
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchPage(btn.dataset.page));
  });
  document.getElementById("menuToggle").addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("open");
  });
  document.getElementById("goToUploadBtn").addEventListener("click", () => switchPage("dataset"));

  document.getElementById("applyFiltersBtn").addEventListener("click", loadAnalytics);
  document.getElementById("resetFiltersBtn").addEventListener("click", () => {
    document.getElementById("filterState").value = "ALL";
    document.getElementById("filterCity").value = "ALL";
    document.getElementById("filterCategory").value = "ALL";
    document.getElementById("filterSeller").value = "ALL";
    loadAnalytics();
  });

  document.getElementById("sellerSearchInput").addEventListener("input", renderSellerTable);
  document.getElementById("sellerSortSelect").addEventListener("change", renderSellerTable);
  document.getElementById("predictionForm").addEventListener("submit", handlePredictionSubmit);

  const dropzone = document.getElementById("uploadDropzone");
  const fileInput = document.getElementById("csvFileInput");
  dropzone.addEventListener("click", (e) => {
    if (e.target !== fileInput) fileInput.click();
  });
  fileInput.addEventListener("change", (e) => {
    selectedFiles = Array.from(e.target.files || []);
    document.getElementById("uploadFeedback").textContent = `${selectedFiles.length} file(s) selected.`;
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    selectedFiles = Array.from(e.dataTransfer.files || []);
    document.getElementById("uploadFeedback").textContent = `${selectedFiles.length} file(s) dropped and ready to upload.`;
  });

  document.getElementById("uploadFilesBtn").addEventListener("click", uploadSelectedFiles);
  document.getElementById("runPipelineBtn").addEventListener("click", runFullPipeline);
  document.getElementById("clearDatasetBtn").addEventListener("click", async () => {
    const feedback = document.getElementById("uploadFeedback");
    feedback.textContent = "Clearing existing dataset...";
    await fetch("/api/dataset/clear", { method: "POST" });
    selectedFiles = [];
    document.getElementById("csvFileInput").value = "";
    document.getElementById("filterStartDate").value = "";
    document.getElementById("filterEndDate").value = "";
    feedback.textContent = "Dataset cleared. Upload your 8 CSV files to analyze.";
    await fetchStatus();
  });
  document.getElementById("syncFirebaseBtn").addEventListener("click", async () => {
    const fbEl = document.getElementById("firebaseStatusText");
    fbEl.textContent = "Syncing to Firebase...";
    const res = await fetch("/api/firebase/sync", { method: "POST" });
    const fb = await res.json();
    if (fb.synced) {
      fbEl.textContent = `Connected & Synced (${fb.database_url})`;
    } else if (window.firebaseClient) {
      const anRes = await fetch("/api/analytics");
      if (anRes.ok) {
        const an = await anRes.json();
        const webRes = await window.firebaseClient.syncSnapshot({ kpis: an.module1_overall });
        fbEl.textContent = webRes.ok ? "Synced via Web SDK!" : `Sync error: ${webRes.error || fb.error}`;
        return;
      }
      fbEl.textContent = `Sync error: ${fb.error || "Unknown"}`;
    }
  });

  document.getElementById("quickExportCsvBtn").addEventListener("click", () => triggerExport("csv"));
  document.getElementById("quickExportPdfBtn").addEventListener("click", () => triggerExport("pdf"));
  document.getElementById("exportCsvCardBtn").addEventListener("click", () => triggerExport("csv"));
  document.getElementById("exportPdfCardBtn").addEventListener("click", () => triggerExport("pdf"));
  document.getElementById("exportMdCardBtn").addEventListener("click", () => triggerExport("markdown"));

  initializeDashboardData();
});
