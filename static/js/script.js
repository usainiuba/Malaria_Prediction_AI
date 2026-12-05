/* script.js - theme toggle, mobile menu, scroll reveal, toasts, and the risk-check form. */
(function () {
  "use strict";
  var root = document.documentElement;

  /* ---------- Toasts ---------- */
  window.toast = function (msg, type) {
    var box = document.getElementById("toasts");
    if (!box) return;
    var el = document.createElement("div");
    el.className = "toast" + (type === "error" ? " error" : "");
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(function () { el.remove(); }, 5000);
  };

  /* ---------- Theme ---------- */
  var themeBtn = document.getElementById("themeBtn");
  function syncThemeLabel() {
    if (!themeBtn) return;
    var dark = root.getAttribute("data-theme") === "dark";
    themeBtn.setAttribute("aria-label", dark ? "Switch to light mode" : "Switch to dark mode");
  }
  syncThemeLabel();
  if (themeBtn) themeBtn.addEventListener("click", function () {
    var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("theme", next); } catch (e) {}
    syncThemeLabel();
    document.dispatchEvent(new CustomEvent("themechange"));
  });

  /* ---------- Mobile menu ---------- */
  var menuBtn = document.getElementById("menuBtn"), links = document.getElementById("navLinks");
  if (menuBtn && links) {
    menuBtn.addEventListener("click", function () {
      var open = links.classList.toggle("open");
      menuBtn.setAttribute("aria-expanded", open ? "true" : "false");
      menuBtn.setAttribute("aria-label", open ? "Close menu" : "Open menu");
    });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && links.classList.contains("open")) { menuBtn.click(); menuBtn.focus(); }
    });
  }

  /* ---------- Scroll reveal ---------- */
  var items = document.querySelectorAll(".reveal");
  if ("IntersectionObserver" in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) { if (en.isIntersecting) { en.target.classList.add("in"); io.unobserve(en.target); } });
    }, { threshold: 0.12 });
    items.forEach(function (el) { io.observe(el); });
  } else { items.forEach(function (el) { el.classList.add("in"); }); }

  /* ---------- Risk-check form ---------- */
  var form = document.getElementById("riskForm");
  if (!form) return;
  var btn = document.getElementById("submitBtn"), box = document.getElementById("result");

  function clearErrors() {
    form.querySelectorAll(".err").forEach(function (e) { e.textContent = ""; });
    form.querySelectorAll("[aria-invalid]").forEach(function (e) { e.removeAttribute("aria-invalid"); });
  }
  function showErrors(errors) {
    var first = null;
    Object.keys(errors).forEach(function (name) {
      var input = form.elements[name], msg = document.getElementById("e_" + name);
      if (input) { input.setAttribute("aria-invalid", "true"); if (!first) first = input; }
      if (msg) msg.textContent = errors[name];
    });
    if (first) first.focus();
  }
  function setLoading(on) {
    btn.classList.toggle("loading", on);
    btn.disabled = on;
    btn.querySelector(".label").textContent = on ? "Calculating…" : "Estimate risk score";
  }
  function render(r) {
    document.getElementById("resHeadline").textContent = r.headline;
    document.getElementById("resMessage").textContent = r.message;
    var d = document.getElementById("resDanger"); d.textContent = r.danger_signs;
    var pct = Math.round(r.score * 100), thr = Math.round(r.threshold * 100);
    document.getElementById("resScore").textContent =
      "Model score " + pct + " / 100 (screening threshold " + thr + "). This is a model score, not the probability of malaria.";
    document.getElementById("resModel").textContent =
      "Model: " + r.model + " · held-out test ROC-AUC " + (r.test_roc_auc != null ? r.test_roc_auc.toFixed(2) : "n/a") +
      " · test recall " + (r.test_recall != null ? Math.round(r.test_recall * 100) + "%" : "n/a") +
      (r.weak_model ? " · WEAK MODEL - do not rely on this result." : "");
    box.classList.toggle("flag", r.flagged);
    document.getElementById("meterThr").style.left = "calc(" + thr + "% - 1px)";
    box.hidden = false;
    var bar = document.getElementById("meterBar"); bar.style.width = "0";
    requestAnimationFrame(function () { requestAnimationFrame(function () { bar.style.width = pct + "%"; }); });
    box.scrollIntoView({ behavior: "smooth", block: "nearest" });
    box.focus({ preventScroll: true });
  }

  form.addEventListener("submit", function (e) {
    e.preventDefault();
    clearErrors();
    var payload = {};
    new FormData(form).forEach(function (v, k) { payload[k] = v; });
    setLoading(true);
    fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) })
      .then(function (res) { return res.json().then(function (j) { return { status: res.status, body: j }; }); })
      .then(function (o) {
        if (o.status === 200 && o.body.ok) { render(o.body); window.toast("Risk score calculated."); }
        else if (o.body.errors) { showErrors(o.body.errors); window.toast("Please fix the highlighted fields.", "error"); }
        else { window.toast(o.body.error || "Something went wrong.", "error"); }
      })
      .catch(function () { window.toast("Could not reach the server. Check your connection and try again.", "error"); })
      .then(function () { setLoading(false); });
  });

  form.addEventListener("reset", function () { clearErrors(); box.hidden = true; });
})();
