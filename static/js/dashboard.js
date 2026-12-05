/* dashboard.js - draws charts from the JSON written by prepare_data.py / train_model.py. */
(function () {
  "use strict";
  var data = JSON.parse(document.getElementById("dash-data").textContent);
  var s = data.summary, m = data.metrics, charts = [];

  if (typeof Chart === "undefined") {           /* CDN blocked or offline: tables and images still work */
    var note = document.createElement("div");
    note.className = "notice warn";
    note.textContent = "Interactive charts could not be loaded (Chart.js needs an internet connection). The tables and images on this page are still accurate.";
    var lead = document.querySelector(".page-title + .lead");
    if (lead) lead.insertAdjacentElement("afterend", note);
    /* Swap empty chart areas for the PNG versions drawn by train_model.py where they exist. */
    var png = { chClass: "class_distribution.png", chModels: "model_comparison.png", chImportance: "feature_importance.png" };
    document.querySelectorAll(".chart-box").forEach(function (box) {
      var cv = box.querySelector("canvas"), file = cv && png[cv.id];
      if (file) {
        var fig = document.createElement("div"); fig.className = "figure";
        var img = document.createElement("img"); img.src = "/reports/visualizations/" + file; img.alt = cv.getAttribute("aria-label") || "";
        fig.appendChild(img); box.replaceWith(fig);
      } else { box.style.display = "none"; }
    });
    return;
  }

  function css(v) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim(); }
  function base(extra) {
    var o = {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: css("--muted") }, grid: { color: css("--chart-grid") } },
        y: { ticks: { color: css("--muted") }, grid: { color: css("--chart-grid") }, beginAtZero: true }
      }
    };
    return Object.assign(o, extra || {});
  }
  function make(id, cfg) {
    var el = document.getElementById(id);
    if (!el) return;
    charts.push({ id: id, cfg: cfg, chart: new Chart(el, cfg) });
  }

  var TEAL = "#0D9488", RED = "#DC2626", GREEN = "#22C55E", NAVY = "#3B82F6";

  if (s) {
    make("chClass", { type: "bar", data: { labels: ["Negative", "Positive"], datasets: [{ data: [s.negative, s.positive], backgroundColor: [TEAL, RED], borderRadius: 8 }] }, options: base() });

    var names = Object.keys(s.missing_percent);
    make("chMissing", { type: "bar", data: { labels: names, datasets: [{ data: names.map(function (n) { return s.missing_percent[n]; }), backgroundColor: TEAL, borderRadius: 6 }] },
      options: base({ indexAxis: "y", scales: { x: { beginAtZero: true, title: { display: true, text: "% missing", color: css("--muted") }, ticks: { color: css("--muted") }, grid: { color: css("--chart-grid") } }, y: { ticks: { color: css("--muted") }, grid: { display: false } } } }) });

    var host = document.getElementById("groupCharts");
    if (host) Object.keys(s.rate_by_group).forEach(function (key, i) {
      var g = s.rate_by_group[key];
      if (!g.groups.length) return;
      var card = document.createElement("div"); card.className = "card";
      var h = document.createElement("h3"); h.textContent = g.label; card.appendChild(h);
      var box = document.createElement("div"); box.className = "chart-box";
      box.style.height = Math.max(200, 30 * g.groups.length + 70) + "px";
      var cv = document.createElement("canvas"); cv.id = "chGroup" + i; cv.setAttribute("role", "img"); cv.setAttribute("aria-label", "Positive rate by " + g.label);
      box.appendChild(cv); card.appendChild(box); host.appendChild(card);
      make(cv.id, { type: "bar",
        data: { labels: g.groups.map(function (x) { return x.name + " (n=" + x.n + ")"; }), datasets: [{ data: g.groups.map(function (x) { return +(x.rate * 100).toFixed(1); }), backgroundColor: NAVY, borderRadius: 6 }] },
        options: base({ indexAxis: "y", scales: { x: { beginAtZero: true, title: { display: true, text: "% malaria-positive", color: css("--muted") }, ticks: { color: css("--muted") }, grid: { color: css("--chart-grid") } }, y: { ticks: { color: css("--muted") }, grid: { display: false } } } }) });
    });
  }

  if (m) {
    make("chModels", { type: "bar",
      data: { labels: m.models.map(function (d) { return d.name; }), datasets: [{ data: m.models.map(function (d) { return +d.val.roc_auc.toFixed(3); }), backgroundColor: m.models.map(function (d) { return d.selected ? GREEN : TEAL; }), borderRadius: 8 }] },
      options: base({ scales: { x: { ticks: { color: css("--muted") }, grid: { display: false } }, y: { min: 0.4, max: 1, title: { display: true, text: "Validation ROC-AUC (0.5 = random)", color: css("--muted") }, ticks: { color: css("--muted") }, grid: { color: css("--chart-grid") } } } }) });

    var imp = m.feature_importance;
    make("chImportance", { type: "bar",
      data: { labels: imp.map(function (d) { return d.label; }), datasets: [{ data: imp.map(function (d) { return +d.importance.toFixed(4); }), backgroundColor: TEAL, borderRadius: 6 }] },
      options: base({ indexAxis: "y", scales: { x: { title: { display: true, text: "Drop in ROC-AUC when shuffled", color: css("--muted") }, ticks: { color: css("--muted") }, grid: { color: css("--chart-grid") } }, y: { ticks: { color: css("--muted") }, grid: { display: false } } } }) });
  }

  /* Re-colour axes when the theme switches. */
  document.addEventListener("themechange", function () {
    charts.forEach(function (c) {
      Object.keys(c.chart.options.scales).forEach(function (k) {
        var sc = c.chart.options.scales[k];
        if (sc.ticks) sc.ticks.color = css("--muted");
        if (sc.title) sc.title.color = css("--muted");
        if (sc.grid && sc.grid.display !== false) sc.grid.color = css("--chart-grid");
      });
      c.chart.update();
    });
  });
})();
