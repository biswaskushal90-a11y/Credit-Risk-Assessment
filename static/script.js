(() => {
  "use strict";

  // Same-origin by default (FastAPI serves this page). Change if the API lives elsewhere.
  const API_URL = "/predict";

  const $  = (sel, el = document) => el.querySelector(sel);
  const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  const form       = $("#loanForm");
  const submitBtn  = $("#submitBtn");
  const resultCard = $("#resultCard");
  const incomeEl   = $("#person_income");
  const amountEl   = $("#loan_amnt");
  const ltiBox     = $("#lti");
  const ltiValue   = $("#ltiValue");
  const ltiBar     = $("#ltiBar");
  const toastEl    = $("#toast");

  const CIRC = 2 * Math.PI * 84; // gauge circumference (r = 84)
  let toastTimer;

  /* ---------------- Sliders ---------------- */
  function paintSlider(range) {
    const min = +range.min, max = +range.max, val = +range.value;
    range.style.setProperty("--pct", `${((val - min) / (max - min)) * 100}%`);

    const out = $(`output[for="${range.id}"]`);
    if (out) {
      const dec = parseInt(out.dataset.decimals || "0", 10);
      const suffix = out.dataset.suffix || "";
      out.textContent = (dec ? val.toFixed(dec) : String(val)) + suffix;
    }
  }

  /* ---------------- Loan-to-income ---------------- */
  function ratio() {
    const inc = parseFloat(incomeEl.value);
    const amt = parseFloat(amountEl.value);
    if (!(inc > 0) || !(amt >= 0)) return null;
    return amt / inc;
  }

  function updateLTI() {
    const r = ratio();
    if (r === null) {
      ltiValue.textContent = "–";
      ltiBar.style.width = "0%";
      return;
    }
    const pct = r * 100;
    ltiValue.textContent = `${pct.toFixed(0)}%`;
    ltiBar.style.width = `${Math.min(100, pct)}%`;
    ltiBox.classList.toggle("warn", pct >= 30 && pct < 50);
    ltiBox.classList.toggle("danger", pct >= 50);
  }

  function refreshAll() {
    $$('input[type="range"]').forEach(paintSlider);
    updateLTI();
  }

  $$('input[type="range"]').forEach((r) => r.addEventListener("input", () => paintSlider(r)));
  [incomeEl, amountEl].forEach((el) => el.addEventListener("input", updateLTI));

  /* ---------------- Samples ---------------- */
  const SAMPLES = {
    safe: {
      person_age: 36, person_income: 92000, person_home_ownership: "MORTGAGE", person_emp_length: 9,
      loan_intent: "EDUCATION", loan_amnt: 8000, loan_int_rate: 7.5, loan_grade: "A",
      cb_person_default_on_file: "N", cb_person_cred_hist_length: 12,
    },
    risky: {
      person_age: 23, person_income: 24000, person_home_ownership: "RENT", person_emp_length: 1,
      loan_intent: "MEDICAL", loan_amnt: 15000, loan_int_rate: 18.5, loan_grade: "E",
      cb_person_default_on_file: "Y", cb_person_cred_hist_length: 2,
    },
  };

  function applySample(s) {
    Object.entries(s).forEach(([key, value]) => {
      const radios = $$(`input[type="radio"][name="${key}"]`);
      if (radios.length) {
        radios.forEach((r) => (r.checked = r.value === value));
      } else {
        const el = $(`#${key}`);
        if (el) el.value = value;
      }
    });
    refreshAll();
  }

  $$("[data-sample]").forEach((btn) =>
    btn.addEventListener("click", () => applySample(SAMPLES[btn.dataset.sample]))
  );

  /* ---------------- Payload ---------------- */
  const checked = (name) => $(`input[name="${name}"]:checked`, form).value;

  function buildPayload() {
    const income = parseFloat(incomeEl.value);
    const amount = parseFloat(amountEl.value);
    return {
      person_age: parseInt($("#person_age").value, 10),
      person_income: income,
      person_home_ownership: checked("person_home_ownership"),
      person_emp_length: parseFloat($("#person_emp_length").value),
      loan_intent: checked("loan_intent"),
      loan_grade: checked("loan_grade"),
      loan_amnt: Math.round(amount),
      loan_int_rate: parseFloat($("#loan_int_rate").value),
      loan_percent_income: Math.round((amount / income) * 100) / 100,
      cb_person_default_on_file: checked("cb_person_default_on_file"),
      cb_person_cred_hist_length: parseInt($("#cb_person_cred_hist_length").value, 10),
    };
  }

  /* ---------------- UI helpers ---------------- */
  function setState(state) {
    resultCard.dataset.state = state;
  }

  function toast(message) {
    toastEl.textContent = message;
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("show"), 5000);
  }

  function countUp(el, to, duration = 1500) {
    const start = performance.now();
    const ease = (t) => 1 - Math.pow(1 - t, 3);
    const tick = (now) => {
      const t = Math.min(1, (now - start) / duration);
      el.textContent = (to * ease(t)).toFixed(1);
      if (t < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  function burst(container, colors) {
    for (let i = 0; i < 18; i++) {
      const p = document.createElement("span");
      const angle = (Math.PI * 2 * i) / 18 + Math.random() * 0.4;
      const dist = 110 + Math.random() * 70;
      p.className = "particle";
      p.style.setProperty("--dx", `${Math.cos(angle) * dist}px`);
      p.style.setProperty("--dy", `${Math.sin(angle) * dist}px`);
      p.style.setProperty("--c", colors[i % colors.length]);
      p.style.width = p.style.height = `${6 + Math.random() * 8}px`;
      p.addEventListener("animationend", () => p.remove());
      container.appendChild(p);
    }
  }

  /* ---------------- Render result ---------------- */
  function showResult(data, payload) {
    const prob = Number(data.default_probability);
    const thr  = Number(data.threshold);
    const isHigh = Number(data.default_prediction) === 1;
    const probPct = prob * 100;
    const thrPct  = thr * 100;

    const fill  = $("#gaugeFill");
    const tick  = $("#thresholdTick");
    const badge = $("#riskBadge");

    setState("result");

    // Reset gauge (no transition) then animate to the new value
    fill.style.transition = "none";
    fill.style.strokeDashoffset = CIRC;
    fill.style.stroke = isHigh ? "url(#gradHigh)" : "url(#gradLow)";
    void fill.getBoundingClientRect(); // force reflow
    fill.style.transition = "";
    fill.style.strokeDashoffset = CIRC * (1 - Math.min(1, Math.max(0, prob)));

    tick.style.transformOrigin = "100px 100px";
    tick.setAttribute("transform", `rotate(${Math.min(1, Math.max(0, thr)) * 360} 100 100)`);

    countUp($("#probValue"), probPct);

    badge.textContent = isHigh ? "High Risk" : "Low Risk";
    badge.className = `badge ${isHigh ? "high" : "low"}`;

    $("#riskText").textContent = isHigh
      ? `The estimated default probability of ${probPct.toFixed(1)}% is at or above the model's cut-off of ${thrPct.toFixed(1)}%, so this application is flagged as high risk.`
      : `The estimated default probability of ${probPct.toFixed(1)}% is below the model's cut-off of ${thrPct.toFixed(1)}%, so this application looks like a low risk.`;

    $("#statProb").textContent = `${probPct.toFixed(1)}%`;
    $("#statThr").textContent  = `${thrPct.toFixed(1)}%`;
    $("#statLti").textContent  = `${Math.round(payload.loan_percent_income * 100)}%`;

    if (!isHigh) {
      burst($("#gaugeWrap"), ["#b6efd6", "#b9dcff", "#c9b6ff", "#ffd8bd", "#ffc2d9"]);
    }

    if (window.matchMedia("(max-width: 980px)").matches) {
      resultCard.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  /* ---------------- Submit ---------------- */
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!form.reportValidity()) return;

    const payload = buildPayload();
    const started = Date.now();

    setState("loading");
    submitBtn.disabled = true;
    submitBtn.classList.add("is-loading");
    $(".btn-label", submitBtn).textContent = "Analysing…";

    if (window.matchMedia("(max-width: 980px)").matches) {
      resultCard.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    try {
      const res = await fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        let msg = `The server responded with status ${res.status}.`;
        try {
          const err = await res.json();
          if (typeof err.detail === "string") msg = err.detail;
          else if (Array.isArray(err.detail)) {
            msg = err.detail.map((d) => `${(d.loc || []).slice(-1)[0]}: ${d.msg}`).join(" · ");
          }
        } catch (_) { /* ignore non-JSON error bodies */ }
        throw new Error(msg);
      }

      const data = await res.json();
      await sleep(Math.max(0, 900 - (Date.now() - started))); // keep the loader visible briefly
      showResult(data, payload);
    } catch (err) {
      setState("idle");
      const offline = err instanceof TypeError;
      toast(offline ? "Could not reach the server. Please try again in a moment." : err.message);
    } finally {
      submitBtn.disabled = false;
      submitBtn.classList.remove("is-loading");
      $(".btn-label", submitBtn).textContent = "Analyse risk";
    }
  });

  form.addEventListener("reset", () => {
    setState("idle");
    setTimeout(refreshAll, 0);
  });

  refreshAll();
})();