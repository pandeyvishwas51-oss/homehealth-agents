(() => {
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const samples = ["warfarin", "ibuprofen", "insulin", "amoxicillin", "methotrexate", "vancomycin"];
  const pipelineStages = [
    { id: "normalize", label: "Normalize", hint: "RxNorm RxCUI" },
    { id: "fetch_label", label: "Fetch label", hint: "openFDA label" },
    { id: "fetch_recalls", label: "Fetch recalls", hint: "openFDA enforcement" },
    { id: "extract", label: "Extract + route", hint: "cited facts" },
  ];

  const $ = (id) => document.getElementById(id);
  const pills = $("sample-pills");
  samples.forEach((name) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "pill";
    btn.textContent = name;
    btn.addEventListener("click", () => {
      $("drug-input").value = name;
      document.querySelectorAll(".pill").forEach((el) => el.classList.remove("active"));
      btn.classList.add("active");
    });
    pills.appendChild(btn);
  });

  renderPipeline([]);
  $("lookup-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const name = $("drug-input").value.trim();
    if (!name) return;
    await runLookup(name);
  });
  $("heal-btn").addEventListener("click", runHeal);
  loadHealth();
  observeReveals();

  function renderPipeline(active) {
    const ol = $("pipeline");
    ol.innerHTML = "";
    pipelineStages.forEach((stage) => {
      const match = active.find((item) => item.stage === stage.id);
      const li = document.createElement("li");
      li.className = match ? (match.ok ? "ok" : "bad") : "pending";
      li.innerHTML = `<div class="stage">${stage.label}</div><div class="detail">${
        match ? match.detail : stage.hint
      }</div>`;
      ol.appendChild(li);
    });
  }

  async function runLookup(name) {
    const view = $("card-view");
    view.hidden = true;
    renderPipeline([]);
    await animateStages();
    const res = await fetch(`/api/rxsafety/drug/${encodeURIComponent(name)}`);
    if (!res.ok) {
      view.hidden = false;
      view.innerHTML = `<div class="glass-card"><p>Lookup failed. ${escapeHtml(await res.text())}</p></div>`;
      return;
    }
    const card = await res.json();
    renderPipeline(card.pipeline || []);
    view.hidden = false;
    view.innerHTML = renderCard(card);
    countUp(view);
  }

  async function animateStages() {
    if (reduced) return;
    const ol = $("pipeline");
    const items = [...ol.children];
    for (const item of items) {
      item.classList.remove("pending");
      item.classList.add("run");
      await wait(180);
    }
  }

  function renderCard(card) {
    const home = card.home_care_suitability || {};
    const boxed = card.boxed_warning || {};
    const admin = card.administration || {};
    const conf = Math.round(((card.confidence || {}).home_care_suitability || 0) * 100);
    const interactions = (card.interactions || [])
      .slice(0, 5)
      .map(
        (item) =>
          `<div class="fact"><p><strong>${escapeHtml(item.with_drug)}</strong> · ${escapeHtml(
            item.severity
          )} · ${escapeHtml(item.mechanism)}</p>${cite(item.cite)}</div>`
      )
      .join("") || `<p class="muted">No structured interaction partners extracted.</p>`;
    const recalls = (card.recalls || [])
      .slice(0, 3)
      .map(
        (item) =>
          `<div class="fact"><p>${escapeHtml(item.classification)} · ${escapeHtml(
            item.status
          )}<br />${escapeHtml(item.reason)}</p>${cite(item.cite)}</div>`
      )
      .join("") || `<p class="muted">No recall records in the fixture window.</p>`;
    const reasons = (home.reasons || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("");
    return `
      <article class="glass-card">
        <h3>${escapeHtml(card.name)} <span class="muted">RxCUI ${escapeHtml(card.rxcui || "-")} · ${escapeHtml(
      card.resolved_from || ""
    )}</span></h3>
        <p class="verdict ${escapeHtml(home.level || "")}">${labelLevel(home.level)}</p>
        <p class="muted">confidence <span class="metric" data-count="${conf}">0</span>%</p>
        <ul>${reasons}</ul>
        <div class="fact">
          <p><strong>Boxed warning:</strong> ${boxed.present ? "present" : "not present"}</p>
          <p>${escapeHtml((boxed.text || "").slice(0, 320))}</p>
          ${cite(boxed.cite)}
        </div>
        <div class="fact">
          <p><strong>Administration:</strong> ${escapeHtml(admin.route || "unknown")}
            · infusion ${admin.requires_infusion ? "yes" : "no"}
            · monitoring ${admin.requires_monitoring ? "yes" : "no"}</p>
          ${cite(admin.cite)}
        </div>
      </article>
      <div>
        <article class="glass-card">
          <h3>Interactions</h3>
          ${interactions}
        </article>
        <article class="glass-card" style="margin-top:12px">
          <h3>Recalls</h3>
          ${recalls}
        </article>
      </div>`;
  }

  function cite(c) {
    if (!c) return "";
    return `<span class="cite">${escapeHtml(c.source)} · ${escapeHtml(c.section)} · ${escapeHtml(
      c.url
    )}</span>`;
  }

  function labelLevel(level) {
    return (
      {
        home_ok: "Clear for home",
        nurse_supervised: "Nurse-supervised home care",
        clinician_only: "Escalate to a clinician",
        not_home: "Not for home delivery",
      }[level] || "Unscored"
    );
  }

  async function runHeal() {
    const btn = $("heal-btn");
    btn.disabled = true;
    $("heal-status").textContent = "Running detect → repair → validate → swap…";
    $("field-lamp").className = "lamp idle";
    $("field-lamp").textContent = "drug_interactions";
    const list = $("heal-steps");
    list.innerHTML = "";
    try {
      const res = await fetch("/api/rxsafety/demo/heal", { method: "POST" });
      const data = await res.json();
      const steps = data.steps || [];
      for (const step of steps) {
        const li = document.createElement("li");
        li.className = step.ok ? "ok" : "bad";
        li.textContent = `${step.stage} · ${step.ok ? "ok" : "break"}`;
        list.appendChild(li);
        if (step.stage === "detect_break") {
          $("field-lamp").className = "lamp break";
          $("field-lamp").textContent = "drug_interactions is empty";
        }
        if (step.stage === "validate_and_swap" && step.ok) {
          $("field-lamp").className = "lamp heal";
          $("field-lamp").textContent = "healed";
        }
        if (!reduced) await wait(240);
      }
      const oldLoc = (data.old_config || {}).locator;
      const newLoc = (data.new_config || {}).locator;
      $("config-diff").innerHTML = data.healed
        ? `<div class="old">- locator: ${escapeHtml(String(oldLoc))}</div><div class="new">+ locator: ${escapeHtml(
            String(newLoc)
          )}</div><div>version ${(data.new_config || {}).version || ""}</div>`
        : `<p>Escalated. ${escapeHtml((data.repair || {}).reason || data.reason || "")}</p>`;
      $("heal-status").textContent = data.healed
        ? "Healed and validated against golden expectations."
        : "Repair escalated. No bad extractor was shipped.";
      loadHealth();
    } catch (err) {
      $("heal-status").textContent = "Heal demo failed to run.";
    } finally {
      btn.disabled = false;
    }
  }

  async function loadHealth() {
    const board = $("health-board");
    try {
      const res = await fetch("/api/rxsafety/health");
      const data = await res.json();
      const sources = (data.sources || [])
        .map((src) => {
          const fields = (src.fields || [])
            .map(
              (f) =>
                `<div class="source-row"><span><span class="dot ${
                  f.status === "ok" ? "ok" : "bad"
                }"></span>${escapeHtml(f.field_name)}</span><span class="muted">${escapeHtml(
                  f.status
                )}</span></div>`
            )
            .join("");
          return `<article class="glass-card"><h3>${escapeHtml(src.source)}</h3>
            <p class="muted">canary ${escapeHtml(src.identifier || "")} · ${
            src.healthy ? "healthy" : "broken"
          }</p>${fields}</article>`;
        })
        .join("");
      const versions = Object.entries(data.extractor_versions || {})
        .map(([k, v]) => `<div class="source-row"><span>${escapeHtml(k)}</span><span>v${v}</span></div>`)
        .join("");
      const recalls = (data.recent_recalls || [])
        .map(
          (r) =>
            `<div class="fact"><p>${escapeHtml(r.drug)} · ${escapeHtml(
              r.classification || ""
            )} · ${escapeHtml(r.status || "")}</p><p class="muted">${escapeHtml(
              (r.reason || "").slice(0, 160)
            )}</p>${cite(r.cite)}</div>`
        )
        .join("");
      const last = (data.last_retrievals || [])
        .slice(-4)
        .map((ev) => `<div class="muted">${escapeHtml(ev.timestamp || "")} · ${escapeHtml(ev.source || "")}</div>`)
        .join("");
      board.innerHTML = `
        ${sources}
        <article class="glass-card"><h3>Extractor versions</h3>${versions || "<p class='muted'>No versions yet.</p>"}</article>
        <article class="glass-card"><h3>Recent recalls</h3>${recalls || "<p class='muted'>None.</p>"}
          <h3 style="margin-top:16px">Last retrieval</h3>${last || "<p class='muted'>No fetches logged yet.</p>"}</article>`;
    } catch (err) {
      board.innerHTML = `<p class="muted">Health board unavailable.</p>`;
    }
  }

  function countUp(root) {
    root.querySelectorAll("[data-count]").forEach((el) => {
      const target = Number(el.getAttribute("data-count") || 0);
      if (reduced) {
        el.textContent = String(target);
        return;
      }
      const start = performance.now();
      const dur = 700;
      const tick = (now) => {
        const t = Math.min(1, (now - start) / dur);
        el.textContent = String(Math.round(target * t));
        if (t < 1) requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    });
  }

  function observeReveals() {
    const nodes = document.querySelectorAll(".reveal");
    if (reduced) {
      nodes.forEach((n) => n.classList.add("in"));
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) entry.target.classList.add("in");
        });
      },
      { threshold: 0.12 }
    );
    nodes.forEach((n) => io.observe(n));
  }

  function wait(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }
})();
