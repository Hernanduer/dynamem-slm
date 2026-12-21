(() => {
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));

  const state = {
    overview: null,
    synthetics: [],
    synthGroup: "ALL",
    selectedSynth: null,
    mixes: [],
    selectedMix: null,
    mixDetail: null,
    realBadge: "ALL",
    selectedReal: null,
    realOffset: 0,
    realLimit: 10,
    transcripts: [],
    selectedTranscript: null,
    annotations: [],
    families: {},
    styleGuide: null,
    drawerCtx: null,
    drawerTurns: [],
    lintTimers: {},
  };

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  const BUILTIN_OPS = ["load", "read", "write", "append", "ls"];
  const PLANNED_OPS = ["web", "weather", "python", "calc"];
  const PRESET_OPS = [...BUILTIN_OPS, ...PLANNED_OPS];

  function renderToolStepsReadonly(calls, wantThink = "always") {
    if (!Array.isArray(calls) || !calls.length) return "";
    return calls.map((tc, ci) => {
      const op = tc.op || "tool";
      const isBi = BUILTIN_OPS.includes(op);
      const callTxt = tc.body ? `<${op}> ${tc.args || ""} <sep> ${tc.body} <end>` : (tc.args ? `<${op}> ${tc.args} <end>` : `<${op}><end>`);
      const ok = tc.ok !== false;
      return `
        <div class="tool-ro-card">
          <div class="block-lbl">
            <span>Tool #${ci + 1}</span>
            <span class="badge ${isBi ? "badge-green" : "badge-blue"}">${isBi ? "built-in" : "planned"}</span>
            <code>${esc(op)}</code>
          </div>
          <pre class="block-pre tool-call-pre">${esc(callTxt)}</pre>
          <pre class="block-pre ${ok ? "tool-res-pre" : "tool-err-pre"}">${ok ? "&lt;res&gt; " : "&lt;err&gt; "}${esc(tc.result || "")} &lt;end&gt;</pre>
          ${tc.sheet ? `
            <details style="margin-top:4px">
              <summary class="small muted" style="cursor:pointer">Loaded dM Sheet (${tc.sheet.length} chars — click to expand)</summary>
              <pre class="block-pre" style="margin-top:4px;max-height:240px;overflow:auto;opacity:0.9">${esc(tc.sheet)}</pre>
            </details>
          ` : ""}
          ${tc.post_think && wantThink !== "never" ? `
            <div style="margin-top:4px">
              <div class="block-lbl" style="color:var(--green)">Post-Tool #${ci + 1} &lt;think&gt;</div>
              <pre class="block-pre unified-box">${esc(tc.post_think)}</pre>
            </div>
          ` : ""}
        </div>
      `;
    }).join("");
  }

  function formatTurnWirePreview(t) {
    const lines = [];
    const wt = t.want_think || "conditional";
    if (wt !== "never" && (t.unified_think || "").trim()) {
      lines.push(`<think> ${t.unified_think.trim()} <end>`);
    }
    for (const tc of (t.tool_calls || [])) {
      const op = (tc.op || "tool").trim().toLowerCase() || "tool";
      const args = (tc.args || "").trim();
      const body = tc.body || "";
      if (body) lines.push(`<${op}> ${args} <sep> ${body} <end>`);
      else if (args) lines.push(`<${op}> ${args} <end>`);
      else lines.push(`<${op}><end>`);
      lines.push(`${tc.ok === false ? "<err>" : "<res>"} ${(tc.result || "").trim()} <end>`);
      if (wt !== "never" && (tc.post_think || "").trim()) {
        lines.push(`<think> ${tc.post_think.trim()} <end>`);
      }
    }
    const ans = (t.unified_answer || t.original_answer || "").trim();
    if (ans) lines.push(`${ans} <eot>`);
    return lines.join("\n");
  }

  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  let toastTimer = null;
  function toast(msg, isErr = false) {
    const el = $("#toast");
    el.textContent = msg;
    el.classList.toggle("err", isErr);
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 3200);
  }

  function badgeClass(b) {
    if (b === "BOILERPLATE" || b === "error") return "badge-red";
    if (b === "EXT_COT" || b === "MIXED_COT" || b === "warn") return "badge-amber";
    if (b === "DIRECT" || b === "clean") return "badge-green";
    if (b === "PROSE") return "badge-blue";
    if (b === "CODE") return "badge-purple";
    return "";
  }

  // ---------------- Navigation ----------------
  function switchTab(tab) {
    $$(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
    if (tab === "exemplars") renderExemplarsTab();
    if (tab === "style") renderStyleTab();
  }

  $$(".nav-btn").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
  $$("[data-jump]").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.jump)));

  // ---------------- Boot ----------------
  async function boot() {
    try {
      const [ov, syn, mixes, trs, anns, fams, guide, pools] = await Promise.all([
        api("/api/overview"),
        api("/api/synthetics"),
        api("/api/mixes"),
        api("/api/transcripts"),
        api("/api/annotations"),
        api("/api/families"),
        api("/api/style_guide"),
        api("/api/rlvr_pools"),
      ]);
      state.overview = ov;
      state.synthetics = syn.tasks || [];
      state.mixes = mixes.mixes || [];
      state.transcripts = trs.transcripts || [];
      state.annotations = anns.annotations || [];
      state.families = fams.families || {};
      state.styleGuide = guide;

      $("#tok-badge").textContent = ov.tokenizer;
      $("#store-hint").textContent = `Store: ${ov.store_dir}`;
      $("#nav-synth-count").textContent = state.synthetics.length;
      $("#nav-ann-count").textContent = state.annotations.length;
      $("#nav-tr-count").textContent = state.transcripts.length;

      renderOverview(pools.pools || {});
      renderSyntheticsList();
      renderMixSelector();
      renderTranscriptsList();
      renderStyleTab();

      if (state.mixes.length) {
        await loadMixDetail(state.mixes[0].name, true);
      }
      if (state.synthetics.length) {
        const first = state.synthetics.find((t) => t.name === "grid_steps") || state.synthetics[0];
        selectSynthetic(first.name);
      }
      if (state.transcripts.length) {
        selectTranscript(state.transcripts[0].id);
      }
    } catch (e) {
      toast(`Failed to load studio: ${e.message}`, true);
    }
  }

  async function refreshCounts() {
    const [ov, anns, fams, syn] = await Promise.all([
      api("/api/overview"),
      api("/api/annotations"),
      api("/api/families"),
      api("/api/synthetics"),
    ]);
    state.overview = ov;
    state.annotations = anns.annotations || [];
    state.families = fams.families || {};
    state.synthetics = syn.tasks || [];
    $("#nav-ann-count").textContent = state.annotations.length;
    renderOverviewKpis();
    renderRecentAnns();
    renderSyntheticsList();
    if (state.mixDetail) renderRealFileList();
  }

  // ---------------- Overview ----------------
  function renderOverviewKpis() {
    const ov = state.overview;
    if (!ov) return;
    const realCount = state.mixDetail ? state.mixDetail.parts.length : 0;
    const bpFiles = state.mixDetail
      ? state.mixDetail.parts.filter((p) => p.audit && p.audit.badge === "BOILERPLATE").length
      : "—";
    $("#overview-kpis").innerHTML = `
      <div class="kpi"><div class="kpi-val">${ov.n_synthetics}</div><div class="kpi-lbl">Synthetic Generators</div></div>
      <div class="kpi"><div class="kpi-val">${realCount}</div><div class="kpi-lbl">Real Sources (${esc(state.selectedMix || ov.default_mix || "")})</div></div>
      <div class="kpi"><div class="kpi-val" style="color:var(--red)">${bpFiles}</div><div class="kpi-lbl">Boilerplate External CoT Files</div></div>
      <div class="kpi"><div class="kpi-val" style="color:var(--green)">${state.annotations.length}</div><div class="kpi-lbl">Saved Unified CoT Exemplars</div></div>
      <div class="kpi"><div class="kpi-val" style="color:var(--accent)">${Object.keys(state.families).length}</div><div class="kpi-lbl">Configured Family Policies</div></div>
      <div class="kpi"><div class="kpi-val">${ov.n_transcripts}</div><div class="kpi-lbl">Chat Transcripts</div></div>
    `;
  }

  function renderRecentAnns() {
    const box = $("#ov-recent-anns");
    if (!state.annotations.length) {
      box.innerHTML = `<div class="muted small">No custom CoT exemplars saved yet. Browse <b>Synthetics</b>, <b>Real Data</b>, or <b>Chat Transcripts</b> and click <b>Insert / Edit Unified CoT</b> on any prompt!</div>`;
      return;
    }
    box.innerHTML = `<table><thead><tr><th>Family</th><th>Turns</th><th>Tools</th><th>Routing</th><th>Prompt</th><th>Unified &lt;think&gt;</th><th>Tok</th><th></th></tr></thead><tbody>` +
      state.annotations.slice(0, 8).map((a) => {
        const nTools = a.n_tool_calls || (a.lint && a.lint.n_tool_calls) || 0;
        return `
        <tr>
          <td><code>${esc(a.family_id)}</code></td>
          <td><span class="badge ${(a.n_turns || 1) > 1 ? "badge-blue" : ""}">${a.n_turns || (a.turns ? a.turns.length : 1)}t</span></td>
          <td>${nTools ? `<span class="badge badge-amber">${nTools} call${nTools === 1 ? "" : "s"}</span>` : `<span class="muted small">—</span>`}</td>
          <td><span class="badge ${a.want_think === "never" ? "badge-green" : "badge-purple"}">${esc(a.want_think)}</span></td>
          <td>${esc((a.prompt || "").slice(0, 62))}${(a.prompt || "").length > 62 ? "…" : ""}</td>
          <td>${esc((a.unified_think || "(direct)").slice(0, 68))}${(a.unified_think || "").length > 68 ? "…" : ""}</td>
          <td>${a.lint ? a.lint.think_toks : 0}t</td>
          <td><button class="btn btn-xs btn-ghost" data-edit-ann="${esc(a.id)}">Edit</button></td>
        </tr>
      `;
      }).join("") + `</tbody></table>`;
    box.querySelectorAll("[data-edit-ann]").forEach((b) =>
      b.addEventListener("click", () => {
        const ann = state.annotations.find((x) => x.id === b.dataset.editAnn);
        if (ann) openDrawerFromAnnotation(ann);
      })
    );
  }

  function renderOverview(pools) {
    renderOverviewKpis();
    renderRecentAnns();
    const pBox = $("#ov-rlvr-pools");
    const firstKey = Object.keys(pools)[0];
    if (!firstKey) return;
    const entries = Object.entries(pools[firstKey]).sort((a, b) => b[1] - a[1]);
    const maxW = Math.max(...entries.map((e) => e[1]), 1);
    pBox.innerHTML = `<div class="small muted" style="margin-bottom:8px"><b>${esc(firstKey)}</b> (total weight = ${entries.reduce((s, e) => s + e[1], 0)})</div>` +
      entries.map(([k, w]) => `
        <div class="pool-row">
          <span class="pool-name">${esc(k)}</span>
          <div class="pool-bar-bg"><div class="pool-bar" style="width:${(100 * w / maxW).toFixed(1)}%"></div></div>
          <span class="pool-val">${w}%</span>
        </div>
      `).join("");
  }

  function renderWatchlist() {
    if (!state.mixDetail) return;
    $("#ov-mix-name").textContent = state.mixDetail.name;
    const cotParts = state.mixDetail.parts
      .filter((p) => p.audit && (p.audit.cot_rate > 0 || p.audit.boilerplate_rate_in_cot > 0))
      .sort((a, b) => (b.audit.boilerplate_rate_in_cot - a.audit.boilerplate_rate_in_cot) || (b.share - a.share));
    const box = $("#ov-cot-watchlist");
    if (!cotParts.length) {
      box.innerHTML = `<div class="muted small">No external <code>&lt;|think|&gt;</code> files detected in this mix.</div>`;
      return;
    }
    box.innerHTML = `<table><thead><tr><th>File</th><th>Share</th><th>CoT%</th><th>Boilerplate%</th><th>Avg &lt;think&gt;</th><th>Status</th><th>Policy</th></tr></thead><tbody>` +
      cotParts.map((p) => {
        const a = p.audit;
        const pol = (state.families[p.family_id] || {}).postprocess_mode || "unset";
        return `
          <tr class="clickable" data-open-real="${esc(p.rel_path)}">
            <td><b>${esc(p.name)}</b><div class="small muted">${esc(p.rel_path)}</div></td>
            <td>${p.share.toFixed(2)}%</td>
            <td>${a.cot_rate}%</td>
            <td style="color:${a.boilerplate_rate_in_cot >= 15 ? "var(--red)" : "var(--text)"}"><b>${a.boilerplate_rate_in_cot}%</b></td>
            <td>${a.avg_think_toks}t</td>
            <td><span class="badge ${badgeClass(a.badge)}">${esc(a.badge)}</span></td>
            <td><span class="badge ${pol === "strip_external" || pol === "exclude" ? "badge-green" : ""}">${esc(pol)}</span></td>
          </tr>
        `;
      }).join("") + `</tbody></table>`;
    box.querySelectorAll("[data-open-real]").forEach((tr) =>
      tr.addEventListener("click", () => {
        const part = state.mixDetail.parts.find((x) => x.rel_path === tr.dataset.openReal);
        if (part) {
          switchTab("real");
          selectRealPart(part);
        }
      })
    );
  }

  $("#btn-run-full-audit").addEventListener("click", async () => {
    if (!state.selectedMix) return;
    toast("Auditing mix files...");
    await loadMixDetail(state.selectedMix, true);
    toast("CoT audit refreshed.");
  });

  // ---------------- Synthetics Tab ----------------
  function renderSyntheticsList() {
    const groups = ["ALL", ...new Set(state.synthetics.map((t) => t.group))];
    $("#synth-group-chips").innerHTML = groups.map((g) =>
      `<button class="chip ${state.synthGroup === g ? "active" : ""}" data-sg="${esc(g)}">${esc(g === "ALL" ? "All" : g.split(" ")[0])}</button>`
    ).join("");
    $$("[data-sg]").forEach((c) => c.addEventListener("click", () => {
      state.synthGroup = c.dataset.sg;
      renderSyntheticsList();
    }));

    const q = ($("#synth-search").value || "").trim().toLowerCase();
    const filtered = state.synthetics.filter((t) => {
      if (state.synthGroup !== "ALL" && t.group !== state.synthGroup) return false;
      if (q && !t.name.toLowerCase().includes(q) && !t.group.toLowerCase().includes(q) && !(t.doc || "").toLowerCase().includes(q)) return false;
      return true;
    });

    $("#synth-list").innerHTML = filtered.map((t) => {
      const rule = state.families[t.family_id];
      return `
        <div class="list-item ${state.selectedSynth === t.name ? "active" : ""}" data-synth="${esc(t.name)}">
          <div class="list-item-top">
            <span>${esc(t.name)}</span>
            <div class="controls-row">
              ${t.is_v2 ? `<span class="badge badge-purple">v2</span>` : ""}
              ${t.ann_count ? `<span class="badge badge-green">${t.ann_count} ex</span>` : ""}
            </div>
          </div>
          <div class="list-item-sub">
            <span>${esc(t.group)}</span>
            <span>train_w=${t.train_weight}</span>
            ${rule && rule.cot_policy ? `<span class="badge badge-blue">${esc(rule.cot_policy)}</span>` : ""}
          </div>
        </div>
      `;
    }).join("");

    $$("[data-synth]").forEach((el) => el.addEventListener("click", () => selectSynthetic(el.dataset.synth)));
  }

  $("#synth-search").addEventListener("input", renderSyntheticsList);

  async function selectSynthetic(name) {
    state.selectedSynth = name;
    renderSyntheticsList();
    await loadSynthSamples();
  }

  async function loadSynthSamples() {
    if (!state.selectedSynth) return;
    const seed = parseInt($("#sd-seed").value || "42", 10);
    const n = parseInt($("#sd-n").value || "6", 10);
    const split = $("#sd-split").value || "train";
    try {
      const data = await api(`/api/synthetics/sample?task=${encodeURIComponent(state.selectedSynth)}&n=${n}&seed=${seed}&split=${split}`);
      $("#synth-detail-empty").classList.add("hidden");
      $("#synth-detail").classList.remove("hidden");
      const t = data.task;
      $("#sd-name").textContent = t.name;
      $("#sd-group").textContent = t.group;
      $("#sd-weight").textContent = `train_w=${t.train_weight}`;
      $("#sd-loc").textContent = `${t.source_file}:${t.source_line} (${t.fn})`;
      $("#sd-doc").textContent = t.doc || "Synthetic task generator in slm/tasks.py";

      renderFamilyBar($("#sd-family-bar"), t.family_id, "synthetic", t.name, data.family_rule);

      const box = $("#sd-samples");
      box.innerHTML = data.samples.map((s) => {
        if (s.error) {
          return `<div class="sample-card"><div class="sample-body muted">${esc(s.error)}</div></div>`;
        }
        const setupHtml = (s.setup_turns || []).map((st) =>
          `<div class="setup-note"><b>Setup turn:</b> ${esc(st.prompt)} → <code>${esc(st.answer)}</code></div>`
        ).join("");
        const lint = s.lint || {};
        const nCalls = (s.tool_calls || []).length;
        return `
          <div class="sample-card">
            <div class="sample-head">
              <div class="controls-row">
                <b>Sample #${s.sample_idx + 1}</b>
                <span class="small muted">seed=${s.seed} · split=${esc(s.split)} · ${s.total_toks} tok</span>
                <span class="badge ${s.has_think ? "badge-purple" : "badge-green"}">${s.has_think ? `<think> ${lint.think_toks}t` : "direct (no <think>)"}</span>
                ${nCalls ? `<span class="badge badge-amber">${nCalls} tool call${nCalls === 1 ? "" : "s"}</span>` : ""}
                ${lint.status && lint.status !== "clean" ? `<span class="badge ${badgeClass(lint.status)}">${esc(lint.status)}</span>` : ""}
              </div>
              <button class="btn btn-primary btn-xs" data-author-synth="${s.sample_idx}">Insert / Edit Unified CoT</button>
            </div>
            <div class="sample-body">
              ${setupHtml}
              <div>
                <div class="block-lbl">Prompt (${lint.prompt_toks || 0} tok)</div>
                <pre class="block-pre">${esc(s.prompt)}</pre>
              </div>
              ${s.think ? `
                <div>
                  <div class="block-lbl">Current Generator &lt;think&gt; (${lint.think_toks || 0} tok)</div>
                  <pre class="block-pre think-box">${esc(s.think)}</pre>
                </div>
              ` : ""}
              ${nCalls ? renderToolStepsReadonly(s.tool_calls, "always") : ""}
              <div>
                <div class="block-lbl">Answer (${lint.answer_toks || 0} tok)</div>
                <pre class="block-pre">${esc(s.answer)}</pre>
              </div>
            </div>
          </div>
        `;
      }).join("");

      box.querySelectorAll("[data-author-synth]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const s = data.samples[parseInt(btn.dataset.authorSynth, 10)];
          const initTurns = (s.setup_turns || []).map((st) => ({
            prompt: st.prompt || "",
            original_think: st.think || "",
            original_answer: st.answer || "",
            unified_think: st.think || "",
            unified_answer: "",
            want_think: st.think ? "always" : "never",
            tool_calls: (st.tool_calls || []).map((c) => ({ ...c })),
          }));
          initTurns.push({
            prompt: s.prompt || "",
            original_think: s.think || "",
            original_answer: s.answer || "",
            unified_think: s.think || "",
            unified_answer: "",
            want_think: s.has_think ? "always" : "conditional",
            tool_calls: (s.tool_calls || []).map((c) => ({ ...c })),
          });
          openDrawer({
            family_id: t.family_id,
            source_type: "synthetic",
            source_ref: { task: t.name, seed: s.seed, split: s.split },
            turns: initTurns,
          });
        });
      });
    } catch (e) {
      toast(`Sample error: ${e.message}`, true);
    }
  }

  $("#sd-resample").addEventListener("click", loadSynthSamples);
  $("#sd-next-seed").addEventListener("click", () => {
    $("#sd-seed").value = String(parseInt($("#sd-seed").value || "42", 10) + 1);
    loadSynthSamples();
  });

  // ---------------- Family Policy Bar (Shared for Synthetic & Real) ----------------
  function renderFamilyBar(container, familyId, sourceType, label, existingRule) {
    const r = existingRule || state.families[familyId] || {};
    container.innerHTML = `
      <div class="row-between">
        <span class="small"><b>Family Policy</b> (<code>${esc(familyId)}</code>)</span>
        <span class="small muted">${r.updated_at ? `Updated ${esc(r.updated_at)}` : "Not configured yet"}</span>
      </div>
      <div class="family-bar-grid">
        <label class="field" style="margin:0">
          <span>&lt;think&gt; Policy</span>
          <select class="input input-sm fb-policy">
            <option value="unset" ${(r.cot_policy || "unset") === "unset" ? "selected" : ""}>unset</option>
            <option value="always" ${r.cot_policy === "always" ? "selected" : ""}>always &lt;think&gt;</option>
            <option value="conditional" ${r.cot_policy === "conditional" ? "selected" : ""}>conditional</option>
            <option value="never" ${r.cot_policy === "never" ? "selected" : ""}>never (direct / fast-path)</option>
          </select>
        </label>
        <label class="field" style="margin:0">
          <span>Post-Process Mode</span>
          <select class="input input-sm fb-mode">
            <option value="unset" ${(r.postprocess_mode || "unset") === "unset" ? "selected" : ""}>unset</option>
            <option value="synthetic_generator" ${r.postprocess_mode === "synthetic_generator" ? "selected" : ""}>build synthetic generator</option>
            <option value="cot_rewrite" ${r.postprocess_mode === "cot_rewrite" ? "selected" : ""}>rewrite CoT to unified style</option>
            <option value="strip_external" ${r.postprocess_mode === "strip_external" ? "selected" : ""}>strip external &lt;think&gt;</option>
            <option value="direct_only" ${r.postprocess_mode === "direct_only" ? "selected" : ""}>keep direct (no &lt;think&gt;)</option>
            <option value="exclude" ${r.postprocess_mode === "exclude" ? "selected" : ""}>exclude from next mix</option>
          </select>
        </label>
        <label class="field" style="margin:0">
          <span>Family Pattern / Unified Thinking Blueprint</span>
          <input type="text" class="input input-sm fb-pattern" style="width:100%" value="${esc(r.pattern_template || "")}" placeholder="e.g. List premises -> check entailment/contradiction -> state True/False/Uncertain">
        </label>
        <button class="btn btn-primary btn-sm fb-save">Save Policy</button>
      </div>
    `;
    container.querySelector(".fb-save").addEventListener("click", async () => {
      try {
        const res = await api("/api/families", {
          method: "POST",
          body: JSON.stringify({
            family_id: familyId,
            label,
            source_type: sourceType,
            cot_policy: container.querySelector(".fb-policy").value,
            postprocess_mode: container.querySelector(".fb-mode").value,
            pattern_template: container.querySelector(".fb-pattern").value,
          }),
        });
        state.families[familyId] = res.family;
        toast(`Saved policy for ${familyId}`);
        renderOverviewKpis();
        renderWatchlist();
        renderSyntheticsList();
        renderRealFileList();
      } catch (e) {
        toast(`Save failed: ${e.message}`, true);
      }
    });
  }

  // ---------------- Real Data & Mixes Tab ----------------
  function renderMixSelector() {
    const sel = $("#real-mix-select");
    sel.innerHTML = state.mixes.map((m) =>
      `<option value="${esc(m.name)}">${esc(m.name)} (${m.n_parts})</option>`
    ).join("");
    sel.onchange = () => loadMixDetail(sel.value, true);
  }

  async function loadMixDetail(mixName, runAudit = true) {
    state.selectedMix = mixName;
    $("#real-mix-select").value = mixName;
    const d = await api(`/api/mixes/${encodeURIComponent(mixName)}?audit=${runAudit ? 1 : 0}`);
    state.mixDetail = d;
    $("#nav-real-count").textContent = d.parts.length;
    renderOverviewKpis();
    renderWatchlist();
    renderRealFileList();
  }

  $$("#real-badge-chips .chip").forEach((c) => c.addEventListener("click", () => {
    state.realBadge = c.dataset.badge;
    $$("#real-badge-chips .chip").forEach((x) => x.classList.toggle("active", x === c));
    renderRealFileList();
  }));
  $("#real-search").addEventListener("input", renderRealFileList);

  function renderRealFileList() {
    if (!state.mixDetail) return;
    const q = ($("#real-search").value || "").trim().toLowerCase();
    const parts = state.mixDetail.parts.filter((p) => {
      const b = p.audit ? p.audit.badge : "PROSE";
      const hasLoad = Boolean((p.dm_loads && p.dm_loads.rewritten_turns > 0) || (p.audit && p.audit.load_rate > 0));
      if (state.realBadge === "HAS_LOAD") {
        if (!hasLoad) return false;
      } else if (state.realBadge !== "ALL" && b !== state.realBadge) {
        return false;
      }
      if (q && !p.name.toLowerCase().includes(q) && !p.rel_path.toLowerCase().includes(q) && !(p.source || "").toLowerCase().includes(q)) return false;
      return true;
    });
    $("#real-file-list").innerHTML = parts.map((p) => {
      const a = p.audit;
      const dm = p.dm_loads;
      const rule = state.families[p.family_id];
      const active = state.selectedReal && state.selectedReal.rel_path === p.rel_path;
      const loadLabel = dm && dm.rewritten_turns > 0
        ? `<load> ${dm.rewritten_turns} (${dm.rate_pct}%)`
        : (a && a.load_rate > 0 ? `<load> ${a.load_rate}%` : "");
      return `
        <div class="list-item ${active ? "active" : ""}" data-rpath="${esc(p.rel_path)}">
          <div class="list-item-top">
            <span>${esc(p.name)}</span>
            <span class="badge ${a ? badgeClass(a.badge) : ""}">${a ? esc(a.badge) : esc(p.how)}</span>
          </div>
          <div class="list-item-sub">
            <span><b>${p.share.toFixed(2)}%</b></span>
            <span>${p.file_mb} MB</span>
            ${loadLabel ? `<span class="badge badge-amber">${esc(loadLabel)}</span>` : ""}
            ${a && a.cot_rate > 0 ? `<span>CoT ${a.cot_rate}% (${a.avg_think_toks}t)</span>` : ""}
            ${a && a.boilerplate_rate_in_cot > 0 ? `<span style="color:var(--red)">BP ${a.boilerplate_rate_in_cot}%</span>` : ""}
            ${p.ann_count ? `<span class="badge badge-green">${p.ann_count} ex</span>` : ""}
            ${rule && rule.postprocess_mode && rule.postprocess_mode !== "unset" ? `<span class="badge badge-blue">${esc(rule.postprocess_mode)}</span>` : ""}
          </div>
        </div>
      `;
    }).join("");
    $$("[data-rpath]").forEach((el) => el.addEventListener("click", () => {
      const part = state.mixDetail.parts.find((x) => x.rel_path === el.dataset.rpath);
      if (part) selectRealPart(part);
    }));
  }

  async function selectRealPart(part) {
    state.selectedReal = part;
    state.realOffset = 0;
    const hasLoads = Boolean((part.dm_loads && part.dm_loads.rewritten_turns > 0) || (part.audit && part.audit.load_rate > 0));
    $("#rd-filter").value = hasLoads
      ? "has_load"
      : ((part.audit && part.audit.boilerplate_rate_in_cot >= 15) ? "boilerplate" : "all");
    $("#rd-query").value = "";
    renderRealFileList();
    await loadRealItems();
  }

  async function loadRealItems() {
    const part = state.selectedReal;
    if (!part) return;
    const filter = $("#rd-filter").value;
    const q = $("#rd-query").value.trim();
    try {
      const data = await api(
        `/api/real/items?file=${encodeURIComponent(part.rel_path)}&how=${encodeURIComponent(part.how)}&offset=${state.realOffset}&limit=${state.realLimit}&filter=${encodeURIComponent(filter)}&q=${encodeURIComponent(q)}`
      );
      $("#real-detail-empty").classList.add("hidden");
      $("#real-detail").classList.remove("hidden");
      $("#rd-title").textContent = part.name;
      const b = part.audit ? part.audit.badge : part.how;
      $("#rd-badge").textContent = b;
      $("#rd-badge").className = `badge ${badgeClass(b)}`;
      $("#rd-share").textContent = `${part.share.toFixed(2)}% share · ${part.file_mb} MB`;
      $("#rd-meta").textContent = `${part.rel_path} · how=${part.how} · source=${part.source || "local"}` +
        (part.audit ? ` · CoT=${part.audit.cot_rate}% · Boilerplate=${part.audit.boilerplate_rate_in_cot}% · avg <think>=${part.audit.avg_think_toks}t` : "");

      renderFamilyBar($("#rd-family-bar"), part.family_id, "real", part.name, data.family_rule);

      const box = $("#rd-items");
      if (!data.items.length) {
        box.innerHTML = `<div class="empty-state">No matching items in the first ${data.scanned_records} records for filter "${esc(filter)}".</div>`;
      } else {
        box.innerHTML = data.items.map((it, idx) => {
          const ann = it.annotation;
          const recAnn = it.record_annotation;
          const hasBp = (it.boilerplate_hits || []).length > 0;
          const isMulti = it.n_turns_in_record > 1;
          const nCalls = (it.tool_calls || []).length;
          return `
            <div class="sample-card ${(ann || recAnn) ? "has-ann" : ""}">
              <div class="sample-head">
                <div class="controls-row">
                  <b>Rec #${it.record_idx} · Turn ${it.turn_idx + 1}/${it.n_turns_in_record}</b>
                  ${nCalls ? `<span class="badge badge-amber">${nCalls} &lt;load&gt; (dM)</span>` : ""}
                  ${it.think ? `<span class="badge ${hasBp ? "badge-red" : "badge-purple"}">${hasBp ? `BOILERPLATE (${it.boilerplate_hits.join(", ")})` : `<think> ${it.lint.think_toks}t`}</span>` : `<span class="badge badge-green">direct</span>`}
                  ${ann ? `<span class="badge badge-green">Turn Annotated (${ann.n_turns || 1}t · ${esc(ann.want_think)})</span>` : ""}
                  ${recAnn ? `<span class="badge badge-blue">Full Conv Saved (${recAnn.n_turns || 1}t)</span>` : ""}
                </div>
                <div class="controls-row">
                  ${isMulti ? `<button class="btn btn-ghost btn-xs" data-author-conv="${it.record_idx}">${recAnn ? "Edit Full Conv" : `Edit Full Conv (${it.n_turns_in_record}t)`}</button>` : ""}
                  <button class="btn btn-primary btn-xs" data-author-real="${idx}">${ann ? "Edit Saved CoT" : "Insert / Replace CoT"}</button>
                </div>
              </div>
              <div class="sample-body">
                <div>
                  <div class="block-lbl">Prompt (${it.lint.prompt_toks} tok)</div>
                  <pre class="block-pre">${esc(it.prompt)}</pre>
                </div>
                ${it.think ? `
                  <div>
                    <div class="block-lbl">${nCalls ? "Pre-Load &lt;think&gt;" : "External &lt;think&gt;"} (${it.lint.think_toks} tok)</div>
                    <pre class="block-pre ${hasBp ? "think-bp" : "think-box"}">${esc(it.think)}</pre>
                  </div>
                ` : ""}
                ${nCalls ? renderToolStepsReadonly(it.tool_calls, "always") : ""}
                ${ann ? `
                  <div>
                    <div class="block-lbl" style="color:var(--green)">Your Unified &lt;think&gt; (${ann.lint ? ann.lint.think_toks : 0} tok · ${esc(ann.want_think)}${(ann.n_turns || 1) > 1 ? ` · ${ann.n_turns} turns` : ""})</div>
                    <pre class="block-pre unified-box">${esc(ann.unified_think || "(no <think> — fast-path direct)")}</pre>
                  </div>
                ` : ""}
                <div>
                  <div class="block-lbl">Answer (${it.lint.answer_toks} tok)</div>
                  <pre class="block-pre">${esc(it.answer)}</pre>
                </div>
              </div>
            </div>
          `;
        }).join("");

        box.querySelectorAll("[data-author-conv]").forEach((btn) => {
          btn.addEventListener("click", async () => {
            const recIdx = parseInt(btn.dataset.authorConv, 10);
            try {
              const rd = await api(`/api/real/record?file=${encodeURIComponent(part.rel_path)}&record_idx=${recIdx}&how=${encodeURIComponent(part.how)}`);
              if (rd.record_annotation) {
                openDrawerFromAnnotation(rd.record_annotation);
              } else {
                openDrawer({
                  family_id: part.family_id,
                  source_type: "real",
                  source_ref: { file: part.rel_path, record_idx: recIdx, mode: "conversation" },
                  turns: rd.turns,
                });
              }
            } catch (e) {
              toast(`Load conversation failed: ${e.message}`, true);
            }
          });
        });

        box.querySelectorAll("[data-author-real]").forEach((btn) => {
          btn.addEventListener("click", () => {
            const it = data.items[parseInt(btn.dataset.authorReal, 10)];
            if (it.annotation) {
              openDrawerFromAnnotation(it.annotation);
            } else {
              openDrawer({
                family_id: part.family_id,
                source_type: "real",
                source_ref: { file: part.rel_path, record_idx: it.record_idx, turn_idx: it.turn_idx },
                turns: [{
                  prompt: it.prompt,
                  original_think: it.think || "",
                  original_answer: it.answer || "",
                  unified_think: it.think || "",
                  unified_answer: "",
                  want_think: (it.think || (it.tool_calls || []).length) ? "always" : "conditional",
                  tool_calls: (it.tool_calls || []).map((c) => ({ ...c })),
                }],
              });
            }
          });
        });
      }

      $("#rd-prev").disabled = state.realOffset <= 0;
      $("#rd-next").disabled = !data.has_more;
      $("#rd-page-info").textContent = `Showing ${state.realOffset + 1}–${state.realOffset + data.items.length} (scanned ${data.scanned_records} records)`;
    } catch (e) {
      toast(`Read error: ${e.message}`, true);
    }
  }

  $("#rd-apply").addEventListener("click", () => { state.realOffset = 0; loadRealItems(); });
  $("#rd-query").addEventListener("keydown", (e) => { if (e.key === "Enter") { state.realOffset = 0; loadRealItems(); } });
  $("#rd-prev").addEventListener("click", () => { state.realOffset = Math.max(0, state.realOffset - state.realLimit); loadRealItems(); });
  $("#rd-next").addEventListener("click", () => { state.realOffset += state.realLimit; loadRealItems(); });

  // ---------------- My Exemplars Tab ----------------
  function renderExemplarsTab() {
    const fams = Object.values(state.families);
    const ft = $("#ex-families-table");
    if (!fams.length) {
      ft.innerHTML = `<div class="muted small">No family policies saved yet. Configure policies on any Synthetic or Real dataset view.</div>`;
    } else {
      ft.innerHTML = `<table><thead><tr><th>Family</th><th>&lt;think&gt; Policy</th><th>Post-Process Mode</th><th>Pattern / Blueprint</th></tr></thead><tbody>` +
        fams.map((f) => `
          <tr>
            <td><code>${esc(f.family_id)}</code></td>
            <td><span class="badge badge-blue">${esc(f.cot_policy || "unset")}</span></td>
            <td><span class="badge badge-purple">${esc(f.postprocess_mode || "unset")}</span></td>
            <td>${esc(f.pattern_template || "—")}</td>
          </tr>
        `).join("") + `</tbody></table>`;
    }

    const famNames = ["ALL", ...new Set(state.annotations.map((a) => a.family_id))];
    const sel = $("#ex-family-filter");
    const prev = sel.value || "ALL";
    sel.innerHTML = famNames.map((f) => `<option value="${esc(f)}">${esc(f === "ALL" ? "All Families" : f)}</option>`).join("");
    sel.value = famNames.includes(prev) ? prev : "ALL";

    const rf = $("#ex-routing-filter").value;
    const list = state.annotations.filter((a) => {
      if (sel.value !== "ALL" && a.family_id !== sel.value) return false;
      if (rf !== "all" && a.want_think !== rf) return false;
      return true;
    });

    const box = $("#ex-list");
    if (!list.length) {
      box.innerHTML = `<div class="empty-state">No saved exemplars match this filter. Click <b>+ Add Custom</b> or author CoT from any Synthetic, Real dataset, or Chat transcript!</div>`;
      return;
    }
    box.innerHTML = list.map((a) => {
      const tList = (Array.isArray(a.turns) && a.turns.length) ? a.turns : [{
        prompt: a.prompt,
        unified_think: a.unified_think,
        unified_answer: a.unified_answer,
        original_answer: a.original_answer,
        want_think: a.want_think,
        tool_calls: a.tool_calls || [],
      }];
      const totalCalls = tList.reduce((s, t) => s + ((t.tool_calls || []).length), 0);
      return `
        <div class="sample-card has-ann">
          <div class="sample-head">
            <div class="controls-row">
              <code>${esc(a.family_id)}</code>
              <span class="badge ${tList.length > 1 ? "badge-blue" : ""}">${tList.length} ${tList.length === 1 ? "turn" : "turns"}</span>
              ${totalCalls ? `<span class="badge badge-amber">${totalCalls} tool call${totalCalls === 1 ? "" : "s"}</span>` : ""}
              <span class="badge ${a.want_think === "never" ? "badge-green" : "badge-purple"}">${esc(a.want_think)}</span>
              <span class="badge ${badgeClass((a.lint || {}).status || "clean")}">${esc((a.lint || {}).status || "clean")} · ${(a.lint || {}).think_toks || 0}t</span>
              <span class="small muted">${esc(a.source_type)} · ${esc(a.updated_at)}</span>
            </div>
            <div class="controls-row">
              <button class="btn btn-primary btn-xs" data-ex-edit="${esc(a.id)}">Edit / Add Turns</button>
            </div>
          </div>
          <div class="sample-body">
            ${tList.map((t, ti) => `
              <div class="${tList.length > 1 ? "mini-turn-block" : ""}">
                ${tList.length > 1 ? `<div class="block-lbl"><b>Turn ${ti + 1}</b> · <span class="badge ${t.want_think === "never" ? "badge-green" : "badge-purple"}">${esc(t.want_think || "always")}</span>${(t.tool_calls || []).length ? ` <span class="badge badge-amber">${t.tool_calls.length} tool${t.tool_calls.length === 1 ? "" : "s"}</span>` : ""}</div>` : ""}
                <div><div class="block-lbl">Prompt</div><pre class="block-pre">${esc(t.prompt)}</pre></div>
                ${(t.unified_think || !(t.tool_calls || []).length) ? `<div><div class="block-lbl" style="color:var(--green)">Unified &lt;think&gt;</div><pre class="block-pre unified-box">${esc(t.unified_think || "(direct — no <think>)")}</pre></div>` : ""}
                ${renderToolStepsReadonly(t.tool_calls || [], t.want_think || "always")}
                <div><div class="block-lbl">Answer</div><pre class="block-pre">${esc(t.unified_answer || t.original_answer)}</pre></div>
              </div>
            `).join("")}
            ${a.template_slots ? `<div class="setup-note"><b>Template Slots:</b> <code>${esc(a.template_slots)}</code></div>` : ""}
          </div>
        </div>
      `;
    }).join("");

    box.querySelectorAll("[data-ex-edit]").forEach((b) =>
      b.addEventListener("click", () => {
        const ann = state.annotations.find((x) => x.id === b.dataset.exEdit);
        if (ann) openDrawerFromAnnotation(ann);
      })
    );
  }

  $("#ex-family-filter").addEventListener("change", renderExemplarsTab);
  $("#ex-routing-filter").addEventListener("change", renderExemplarsTab);

  // ---------------- Chat Transcripts Tab ----------------
  function renderTranscriptsList() {
    $("#tr-list").innerHTML = state.transcripts.map((t) => `
      <div class="list-item ${state.selectedTranscript === t.id ? "active" : ""}" data-tid="${esc(t.id)}">
        <div class="list-item-top">
          <span>${esc(t.id)}</span>
          <span class="badge ${t.boilerplate_turns ? "badge-red" : "badge-green"}">${t.n_turns} turns</span>
        </div>
        <div class="list-item-sub">
          <span>${esc(t.ckpt || "local")}</span>
          ${t.boilerplate_turns ? `<span style="color:var(--red)">${t.boilerplate_turns} BP</span>` : ""}
          ${t.multi_think_turns ? `<span style="color:var(--amber)">${t.multi_think_turns} multi-th</span>` : ""}
        </div>
      </div>
    `).join("");
    $$("[data-tid]").forEach((el) => el.addEventListener("click", () => selectTranscript(el.dataset.tid)));
  }

  async function selectTranscript(tid) {
    state.selectedTranscript = tid;
    renderTranscriptsList();
    try {
      const d = await api(`/api/transcripts/${encodeURIComponent(tid)}`);
      $("#tr-detail-empty").classList.add("hidden");
      $("#tr-detail").classList.remove("hidden");
      $("#tr-title").textContent = d.id;
      $("#tr-meta").textContent = `${d.started || ""} · ckpt=${d.ckpt || ""} · temp=${d.temp} · bf16=${d.bf16}`;

      const box = $("#tr-turns");
      box.innerHTML = (d.turns || []).map((t) => {
        if (t.type !== "turn") {
          return `<div class="setup-note"><b>Command:</b> <code>${esc(t.input)}</code> → ${esc(t.output)}</div>`;
        }
        const thList = t.think || [];
        const lint = t.lint || {};
        const hasBp = (lint.boilerplate_hits || []).length > 0;
        return `
          <div class="sample-card">
            <div class="sample-head">
              <div class="controls-row">
                <b>Turn #${t.idx + 1}</b>
                <span class="small muted">${t.tokens || 0} tok · ${t.tok_per_s || 0} tok/s · ${t.loops_per_token || 1} loops/t · pos=${t.pos || 0}</span>
                ${t.multi_think ? `<span class="badge badge-red">MULTI &lt;think&gt; (${thList.length})</span>` : ""}
                ${hasBp ? `<span class="badge badge-red">BOILERPLATE</span>` : ""}
              </div>
              <div class="controls-row">
                <button class="btn btn-ghost btn-xs" data-branch-turn="${t.idx}">Branch Up To Here</button>
                <button class="btn btn-primary btn-xs" data-fix-turn="${t.idx}">Fix in CoT Studio →</button>
              </div>
            </div>
            <div class="sample-body">
              <div><div class="block-lbl">User</div><pre class="block-pre">${esc(t.input)}</pre></div>
              ${thList.map((b, bi) => `
                <div>
                  <div class="block-lbl">Model &lt;think&gt; #${bi + 1}</div>
                  <pre class="block-pre ${hasBp ? "think-bp" : "think-box"}">${esc(b)}</pre>
                </div>
              `).join("")}
              <div><div class="block-lbl">Model Answer</div><pre class="block-pre">${esc(t.answer)}</pre></div>
            </div>
          </div>
        `;
      }).join("");

      box.querySelectorAll("[data-branch-turn]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const idx = parseInt(btn.dataset.branchTurn, 10);
          // Collect all chat turns since the last /reset up to idx
          const slice = [];
          for (const item of d.turns) {
            if (item.idx > idx) break;
            if (item.type === "command" && (item.input || "").trim() === "/reset") {
              slice.length = 0;
              continue;
            }
            if (item.type === "turn") {
              slice.push({
                prompt: item.input || "",
                original_think: (item.think || []).join("\n---\n"),
                original_answer: item.answer || "",
                unified_think: "",
                unified_answer: "",
                want_think: "always",
              });
            }
          }
          if (!slice.length) return;
          openDrawer({
            family_id: "chat:transcript_fix",
            source_type: "chat_transcript",
            source_ref: { transcript_id: d.id, up_to_turn_idx: idx, mode: "conversation" },
            turns: slice,
            notes: `Branched multi-turn from ${d.id} through turn #${idx + 1}`,
          });
        });
      });

      box.querySelectorAll("[data-fix-turn]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const idx = parseInt(btn.dataset.fixTurn, 10);
          const t = d.turns.find((x) => x.idx === idx);
          if (!t) return;
          openDrawer({
            family_id: "chat:transcript_fix",
            source_type: "chat_transcript",
            source_ref: { transcript_id: d.id, turn_idx: idx },
            turns: [{
              prompt: t.input || "",
              original_think: (t.think || []).join("\n---\n"),
              original_answer: t.answer || "",
              unified_think: "",
              unified_answer: "",
              want_think: "always",
            }],
            notes: `Fixed from ${d.id} turn #${idx + 1}`,
          });
        });
      });
    } catch (e) {
      toast(`Transcript error: ${e.message}`, true);
    }
  }

  // ---------------- Unified Style & Export Tab ----------------
  function renderStyleTab() {
    const g = state.styleGuide;
    if (!g) return;
    $("#st-title").value = g.title || "";
    $("#st-tok-short").value = (g.target_tokens || {}).short ?? 40;
    $("#st-tok-med").value = (g.target_tokens || {}).medium ?? 90;
    $("#st-tok-deep").value = (g.target_tokens || {}).deep ?? 180;
    $("#st-principles").value = (g.principles || []).join("\n");
    $("#st-skeletons").value = JSON.stringify(g.skeletons || {}, null, 2);
  }

  $("#st-save-guide").addEventListener("click", async () => {
    try {
      const skels = JSON.parse($("#st-skeletons").value || "{}");
      const res = await api("/api/style_guide", {
        method: "POST",
        body: JSON.stringify({
          title: $("#st-title").value.trim(),
          target_tokens: {
            short: parseInt($("#st-tok-short").value || "40", 10),
            medium: parseInt($("#st-tok-med").value || "90", 10),
            deep: parseInt($("#st-tok-deep").value || "180", 10),
          },
          principles: $("#st-principles").value.split("\n").map((s) => s.trim()).filter(Boolean),
          skeletons: skels,
        }),
      });
      state.styleGuide = res.style_guide;
      renderStyleTab();
      toast("Unified style spec saved.");
    } catch (e) {
      toast(`Style save error: ${e.message}`, true);
    }
  });

  async function runExport() {
    try {
      const res = await api("/api/export", { method: "POST", body: "{}" });
      const exp = res.export;
      $("#st-export-out").textContent = JSON.stringify(exp, null, 2);
      toast(`Exported ${exp.n_sft_records} exemplars across ${exp.n_families} families.`);
    } catch (e) {
      toast(`Export error: ${e.message}`, true);
    }
  }

  $("#st-run-export").addEventListener("click", runExport);
  $("#btn-quick-export").addEventListener("click", () => { switchTab("style"); runExport(); });
  $("#ex-export-btn").addEventListener("click", () => { switchTab("style"); runExport(); });

  // ---------------- Multi-Turn + Tool-Call CoT Authoring Drawer ----------------
  function normalizeToolCalls(raw) {
    if (!Array.isArray(raw)) return [];
    return raw.map((c) => ({
      op: (c.op || "weather").trim().toLowerCase(),
      args: c.args || "",
      body: c.body || "",
      ok: c.ok !== false,
      result: c.result || "",
      post_think: c.post_think || "",
      _show_body: Boolean(c.body) || c.op === "write" || c.op === "append",
      _post_toks: 0,
    }));
  }

  function normalizeDrawerTurns(ctx) {
    if (Array.isArray(ctx.turns) && ctx.turns.length) {
      return ctx.turns.map((t) => ({
        prompt: t.prompt || "",
        original_think: t.original_think || "",
        original_answer: t.original_answer || "",
        unified_think: t.unified_think || "",
        unified_answer: t.unified_answer || "",
        want_think: t.want_think || (t.unified_think ? "always" : "conditional"),
        tool_calls: normalizeToolCalls(t.tool_calls),
        _toks: (t.lint && t.lint.think_toks) || 0,
      }));
    }
    return [{
      prompt: ctx.prompt || "",
      original_think: ctx.original_think || "",
      original_answer: ctx.original_answer || "",
      unified_think: ctx.unified_think || "",
      unified_answer: ctx.unified_answer || "",
      want_think: ctx.want_think || "always",
      tool_calls: normalizeToolCalls(ctx.tool_calls),
      _toks: (ctx.lint && ctx.lint.think_toks) || 0,
    }];
  }

  function updateDrawerSummary() {
    const n = state.drawerTurns.length;
    const tot = state.drawerTurns.reduce((s, t) => s + (t._toks || 0), 0);
    const nTools = state.drawerTurns.reduce((s, t) => s + ((t.tool_calls || []).length), 0);
    const toolTxt = nTools ? ` · ${nTools} tool${nTools === 1 ? "" : "s"}` : "";
    $("#dr-summary-pill").textContent = `${n} ${n === 1 ? "turn" : "turns"}${toolTxt} · ${tot} <think> tok`;
  }

  function renderToolStepsHtml(turnIdx, calls, skelOpts) {
    if (!calls.length) return "";
    return calls.map((tc, ci) => {
      const op = tc.op || "";
      const isPreset = PRESET_OPS.includes(op);
      const isBuiltin = BUILTIN_OPS.includes(op);
      const isLs = op === "ls";
      const needBody = op === "write" || op === "append" || tc._show_body || Boolean(tc.body);
      const isCode = op === "python";
      return `
        <div class="tool-step-card" data-cidx="${ci}">
          <div class="tool-step-head">
            <div class="controls-row">
              <b>Tool #${ci + 1}</b>
              <select class="input input-xs ts-op-sel">
                <optgroup label="Built-in Harness Ops (wired today)">
                  ${BUILTIN_OPS.map((o) => `<option value="${o}" ${op === o ? "selected" : ""}>&lt;${o}&gt;</option>`).join("")}
                </optgroup>
                <optgroup label="Planned / Future Tools">
                  ${PLANNED_OPS.map((o) => `<option value="${o}" ${op === o ? "selected" : ""}>&lt;${o}&gt;</option>`).join("")}
                  <option value="__custom__" ${!isPreset ? "selected" : ""}>custom...</option>
                </optgroup>
              </select>
              <input type="text" class="input input-xs mono ts-op-custom ${isPreset ? "hidden" : ""}" style="width:110px" value="${esc(!isPreset ? op : "")}" placeholder="tool_name">
              <span class="badge ${isBuiltin ? "badge-green" : "badge-blue"}">${isBuiltin ? "built-in" : "planned"}</span>
            </div>
            <div class="controls-row">
              ${!needBody && !isLs ? `<button class="btn btn-xs btn-ghost ts-add-body" title="Add <sep> body argument">+ &lt;sep&gt; body</button>` : ""}
              ${ci > 0 ? `<button class="btn btn-xs btn-ghost ts-up" title="Move tool up">↑</button>` : ""}
              ${ci < calls.length - 1 ? `<button class="btn btn-xs btn-ghost ts-dn" title="Move tool down">↓</button>` : ""}
              <button class="btn btn-xs btn-danger ts-del" title="Remove tool call">✕</button>
            </div>
          </div>
          <div class="tool-step-body">
            <div class="${needBody ? "two-col-tight" : ""}">
              <label class="field" style="margin-bottom:6px">
                <span>${isLs ? "Args (unused for <ls>)" : (isBuiltin ? "Name / Arg" : (isCode ? "Code / Expression" : "Args / Query"))}</span>
                ${isCode
                  ? `<textarea class="input textarea mono ts-args" rows="2" placeholder="Python snippet or expression...">${esc(tc.args)}</textarea>`
                  : `<input type="text" class="input mono ts-args" value="${esc(tc.args)}" ${isLs ? "disabled placeholder='(none — <ls> takes no args)'" : "placeholder='e.g. Austin, TX or notes.txt'"}>`
                }
              </label>
              ${needBody ? `
                <label class="field" style="margin-bottom:6px">
                  <span>Body (after &lt;sep&gt;)</span>
                  <input type="text" class="input mono ts-body" value="${esc(tc.body)}" placeholder="File contents or second argument...">
                </label>
              ` : ""}
            </div>
            <div class="tool-res-row">
              <label class="field" style="margin-bottom:6px;width:130px;flex-shrink:0">
                <span>Harness Return</span>
                <select class="input input-sm ts-ok">
                  <option value="ok" ${tc.ok !== false ? "selected" : ""}>&lt;res&gt; ok</option>
                  <option value="err" ${tc.ok === false ? "selected" : ""}>&lt;err&gt; error</option>
                </select>
              </label>
              <label class="field" style="margin-bottom:6px;flex:1">
                <span>Tool Result Output (harness injects &lt;res|err&gt;...&lt;end&gt;, max 280 chars)</span>
                <textarea class="input textarea mono ts-result" rows="2" placeholder="${tc.ok === false ? "e.g. offline: no internet tool available" : "e.g. 103°F, excessive heat warning until 8 PM"}">${esc(tc.result)}</textarea>
              </label>
            </div>
            <div class="field" style="margin-bottom:0">
              <div class="row-between" style="margin-bottom:4px">
                <span>Post-Tool &lt;think&gt; (optional thought after reading result)</span>
                <div class="controls-row">
                  <span class="tok-pill ts-ptok">${tc._post_toks || 0}t</span>
                  <select class="input input-xs ts-skel-pick">${skelOpts}</select>
                  <button class="btn btn-xs btn-ghost ts-insert-skel">Insert</button>
                </div>
              </div>
              <textarea class="input textarea mono ts-pthink" rows="2" placeholder="Digest tool result & decide next call or final answer (leave blank to skip)...">${esc(tc.post_think)}</textarea>
            </div>
          </div>
        </div>
      `;
    }).join("");
  }

  function renderDrawerTurns(focusIdx = -1) {
    const box = $("#dr-turns-list");
    const skels = ((state.styleGuide || {}).skeletons || {});
    const skelOpts = Object.keys(skels).map((k) => `<option value="${esc(k)}">${esc(k)}</option>`).join("");
    const n = state.drawerTurns.length;

    box.innerHTML = state.drawerTurns.map((t, i) => {
      const calls = t.tool_calls || [];
      return `
      <div class="turn-card" data-tidx="${i}">
        <div class="turn-card-head">
          <div class="controls-row">
            <b>Turn ${i + 1}</b>
            <select class="input input-xs tc-want">
              <option value="always" ${t.want_think === "always" ? "selected" : ""}>always &lt;think&gt;</option>
              <option value="conditional" ${t.want_think === "conditional" ? "selected" : ""}>conditional</option>
              <option value="never" ${t.want_think === "never" ? "selected" : ""}>never (fast-path)</option>
            </select>
            <span class="tok-pill tc-tok">${t._toks || 0} tok</span>
            ${calls.length ? `<span class="badge badge-amber">${calls.length} tool${calls.length === 1 ? "" : "s"}</span>` : ""}
          </div>
          <div class="controls-row">
            ${i > 0 ? `<button class="btn btn-xs btn-ghost tc-up" title="Move up">↑</button>` : ""}
            ${i < n - 1 ? `<button class="btn btn-xs btn-ghost tc-dn" title="Move down">↓</button>` : ""}
            <button class="btn btn-xs btn-ghost tc-ins" title="Insert turn after">+ Below</button>
            ${n > 1 ? `<button class="btn btn-xs btn-danger tc-del" title="Remove turn">✕</button>` : ""}
          </div>
        </div>
        <div class="turn-card-body">
          <label class="field">
            <span>User Prompt</span>
            <textarea class="input textarea tc-prompt" rows="3" placeholder="User message for turn ${i + 1}...">${esc(t.prompt)}</textarea>
          </label>
          ${t.original_think.trim() ? `
            <div class="orig-box">
              <div class="orig-head">
                <span>Original / External &lt;think&gt;</span>
                <div class="controls-row">
                  <button class="btn btn-xs btn-ghost tc-copy-orig">Copy → Editor</button>
                  <button class="btn btn-xs btn-ghost tc-strip-bp">Strip Boilerplate → Editor</button>
                </div>
              </div>
              <pre class="orig-pre">${esc(t.original_think)}</pre>
            </div>
          ` : ""}
          <div class="field">
            <div class="row-between" style="margin-bottom:4px">
              <span>${calls.length ? "Initial Unified &lt;think&gt; (before Tool #1)" : "Your Unified &lt;think&gt;"}</span>
              <div class="controls-row">
                <select class="input input-xs tc-skel-pick">${skelOpts}</select>
                <button class="btn btn-xs btn-ghost tc-insert-skel">Insert Skeleton</button>
              </div>
            </div>
            <textarea class="input textarea mono tc-uthink" rows="4" placeholder="Concise, grounded reasoning (leave blank for fast-path 'never')...">${esc(t.unified_think)}</textarea>
          </div>

          <div class="tool-section">
            <div class="row-between" style="margin-bottom:${calls.length ? "8px" : "0"}">
              <span class="small muted"><b>Tool Calls</b> (${calls.length}/6) — closes &lt;think&gt;, runs op, injects &lt;res|err&gt;, then optional follow-up &lt;think&gt;</span>
              <button class="btn btn-xs btn-ghost tc-add-tool" ${calls.length >= 6 ? "disabled" : ""}>+ Add Tool Call</button>
            </div>
            <div class="tool-steps-stack">
              ${renderToolStepsHtml(i, calls, skelOpts)}
            </div>
          </div>

          ${calls.length ? `
            <div class="wire-preview-box">
              <div class="block-lbl">Live Harness Wire Sequence</div>
              <pre class="wire-preview-pre tc-wire-pre">${esc(formatTurnWirePreview(t))}</pre>
            </div>
          ` : ""}

          <div class="lint-box tc-lint"></div>
          <div class="two-col-tight">
            <label class="field" style="margin-bottom:0">
              <span>Original Answer (reference)</span>
              <textarea class="input textarea tc-oans" rows="3" placeholder="Original dataset reply (optional for new turns)">${esc(t.original_answer)}</textarea>
            </label>
            <label class="field" style="margin-bottom:0">
              <span>Unified Answer (override / new turn reply)</span>
              <textarea class="input textarea tc-uans" rows="3" placeholder="Leave blank to keep original answer">${esc(t.unified_answer)}</textarea>
            </label>
          </div>
        </div>
      </div>
      `;
    }).join("");

    box.querySelectorAll(".turn-card").forEach((card) => {
      const i = parseInt(card.dataset.tidx, 10);
      const t = state.drawerTurns[i];
      const refreshWire = () => {
        const wp = card.querySelector(".tc-wire-pre");
        if (wp) wp.textContent = formatTurnWirePreview(t);
      };
      const syncAndLint = () => {
        t.prompt = card.querySelector(".tc-prompt").value;
        t.unified_think = card.querySelector(".tc-uthink").value;
        t.original_answer = card.querySelector(".tc-oans").value;
        t.unified_answer = card.querySelector(".tc-uans").value;
        t.want_think = card.querySelector(".tc-want").value;
        refreshWire();
        scheduleTurnLint(i, card);
      };
      ["tc-prompt", "tc-uthink", "tc-oans", "tc-uans"].forEach((cls) =>
        card.querySelector(`.${cls}`).addEventListener("input", syncAndLint)
      );
      card.querySelector(".tc-want").addEventListener("change", () => {
        t.want_think = card.querySelector(".tc-want").value;
        refreshWire();
        runTurnLint(i, card);
      });
      const copyBtn = card.querySelector(".tc-copy-orig");
      if (copyBtn) {
        copyBtn.addEventListener("click", () => {
          card.querySelector(".tc-uthink").value = t.original_think;
          t.unified_think = t.original_think;
          refreshWire();
          runTurnLint(i, card);
        });
      }
      const stripBtn = card.querySelector(".tc-strip-bp");
      if (stripBtn) {
        stripBtn.addEventListener("click", async () => {
          try {
            const res = await api("/api/strip_boilerplate", {
              method: "POST",
              body: JSON.stringify({ text: t.original_think }),
            });
            card.querySelector(".tc-uthink").value = res.cleaned;
            t.unified_think = res.cleaned;
            refreshWire();
            runTurnLint(i, card);
            toast(`Turn ${i + 1}: stripped boilerplate (${res.tokens} tok left).`);
          } catch (e) {
            toast(e.message, true);
          }
        });
      }
      card.querySelector(".tc-insert-skel").addEventListener("click", () => {
        const k = card.querySelector(".tc-skel-pick").value;
        const sk = skels[k] || "";
        if (!sk) return;
        const el = card.querySelector(".tc-uthink");
        el.value = el.value.trim() ? `${el.value.trim()}\n${sk}` : sk;
        t.unified_think = el.value;
        refreshWire();
        runTurnLint(i, card);
      });

      // Tool Call Step Builder controls
      card.querySelector(".tc-add-tool").addEventListener("click", () => {
        t.tool_calls = t.tool_calls || [];
        if (t.tool_calls.length >= 6) return;
        t.tool_calls.push({
          op: "weather", args: "", body: "", ok: true, result: "", post_think: "", _show_body: false, _post_toks: 0,
        });
        renderDrawerTurns(i);
      });

      card.querySelectorAll(".tool-step-card").forEach((tcard) => {
        const ci = parseInt(tcard.dataset.cidx, 10);
        const tc = t.tool_calls[ci];
        const opSel = tcard.querySelector(".ts-op-sel");
        const opCust = tcard.querySelector(".ts-op-custom");
        opSel.addEventListener("change", () => {
          if (opSel.value === "__custom__") {
            tc.op = (opCust.value || "custom_tool").trim().toLowerCase();
          } else {
            tc.op = opSel.value;
            if (tc.op === "ls") { tc.args = ""; tc.body = ""; tc._show_body = false; }
            if (tc.op === "write" || tc.op === "append") tc._show_body = true;
          }
          renderDrawerTurns(i);
        });
        if (opCust) {
          opCust.addEventListener("input", () => {
            tc.op = opCust.value.trim().toLowerCase();
            refreshWire();
            scheduleTurnLint(i, card);
          });
        }
        const addBodyBtn = tcard.querySelector(".ts-add-body");
        if (addBodyBtn) {
          addBodyBtn.addEventListener("click", () => {
            tc._show_body = true;
            renderDrawerTurns(i);
          });
        }
        const argsEl = tcard.querySelector(".ts-args");
        if (argsEl) argsEl.addEventListener("input", () => {
          tc.args = argsEl.value;
          refreshWire();
          scheduleTurnLint(i, card);
        });
        const bodyEl = tcard.querySelector(".ts-body");
        if (bodyEl) bodyEl.addEventListener("input", () => {
          tc.body = bodyEl.value;
          refreshWire();
          scheduleTurnLint(i, card);
        });
        tcard.querySelector(".ts-ok").addEventListener("change", (e) => {
          tc.ok = e.target.value === "ok";
          refreshWire();
          runTurnLint(i, card);
        });
        tcard.querySelector(".ts-result").addEventListener("input", (e) => {
          tc.result = e.target.value;
          refreshWire();
          scheduleTurnLint(i, card);
        });
        const pthEl = tcard.querySelector(".ts-pthink");
        pthEl.addEventListener("input", () => {
          tc.post_think = pthEl.value;
          refreshWire();
          scheduleTurnLint(i, card);
        });
        tcard.querySelector(".ts-insert-skel").addEventListener("click", () => {
          const k = tcard.querySelector(".ts-skel-pick").value;
          const sk = skels[k] || "";
          if (!sk) return;
          pthEl.value = pthEl.value.trim() ? `${pthEl.value.trim()}\n${sk}` : sk;
          tc.post_think = pthEl.value;
          refreshWire();
          runTurnLint(i, card);
        });
        const upT = tcard.querySelector(".ts-up");
        if (upT) upT.addEventListener("click", () => {
          [t.tool_calls[ci - 1], t.tool_calls[ci]] = [t.tool_calls[ci], t.tool_calls[ci - 1]];
          renderDrawerTurns(i);
        });
        const dnT = tcard.querySelector(".ts-dn");
        if (dnT) dnT.addEventListener("click", () => {
          [t.tool_calls[ci + 1], t.tool_calls[ci]] = [t.tool_calls[ci], t.tool_calls[ci + 1]];
          renderDrawerTurns(i);
        });
        tcard.querySelector(".ts-del").addEventListener("click", () => {
          t.tool_calls.splice(ci, 1);
          renderDrawerTurns(i);
        });
      });

      const upBtn = card.querySelector(".tc-up");
      if (upBtn) upBtn.addEventListener("click", () => {
        [state.drawerTurns[i - 1], state.drawerTurns[i]] = [state.drawerTurns[i], state.drawerTurns[i - 1]];
        renderDrawerTurns(i - 1);
      });
      const dnBtn = card.querySelector(".tc-dn");
      if (dnBtn) dnBtn.addEventListener("click", () => {
        [state.drawerTurns[i + 1], state.drawerTurns[i]] = [state.drawerTurns[i], state.drawerTurns[i + 1]];
        renderDrawerTurns(i + 1);
      });
      card.querySelector(".tc-ins").addEventListener("click", () => {
        state.drawerTurns.splice(i + 1, 0, {
          prompt: "", original_think: "", original_answer: "",
          unified_think: "", unified_answer: "", want_think: "always", tool_calls: [], _toks: 0,
        });
        renderDrawerTurns(i + 1);
      });
      const delBtn = card.querySelector(".tc-del");
      if (delBtn) delBtn.addEventListener("click", () => {
        if (state.drawerTurns.length <= 1) return;
        state.drawerTurns.splice(i, 1);
        renderDrawerTurns();
      });
      runTurnLint(i, card);
    });

    updateDrawerSummary();
    if (focusIdx >= 0) {
      const targetCard = box.querySelector(`.turn-card[data-tidx="${focusIdx}"]`);
      if (targetCard) {
        targetCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    }
  }

  function scheduleTurnLint(idx, card) {
    clearTimeout(state.lintTimers[idx]);
    state.lintTimers[idx] = setTimeout(() => runTurnLint(idx, card), 220);
  }

  async function runTurnLint(idx, card) {
    const t = state.drawerTurns[idx];
    if (!t || !card || !card.isConnected) return;
    try {
      const res = await api("/api/lint", {
        method: "POST",
        body: JSON.stringify({
          prompt: t.prompt,
          think: t.unified_think,
          answer: t.unified_answer || t.original_answer,
          want_think: t.want_think,
          tool_calls: (t.tool_calls || []).map((c) => ({
            op: c.op, args: c.args, body: c.body, ok: c.ok, result: c.result, post_think: c.post_think,
          })),
        }),
      });
      t._toks = res.think_toks;
      const tokEl = card.querySelector(".tc-tok");
      if (tokEl) tokEl.textContent = `${res.think_toks} tok`;
      const ptoks = res.post_think_toks || [];
      card.querySelectorAll(".tool-step-card").forEach((tcEl, ci) => {
        if (t.tool_calls[ci]) t.tool_calls[ci]._post_toks = ptoks[ci] || 0;
        const pEl = tcEl.querySelector(".ts-ptok");
        if (pEl) pEl.textContent = `${ptoks[ci] || 0}t`;
      });
      const lbox = card.querySelector(".tc-lint");
      if (lbox) {
        if (!res.issues.length) {
          const toolInfo = res.n_tool_calls ? ` · ${res.n_tool_calls} tool${res.n_tool_calls === 1 ? "" : "s"} (${res.tool_toks || 0}t)` : "";
          lbox.innerHTML = `<div class="lint-item clean">✓ Clean (${res.think_toks}t &lt;think&gt;${toolInfo} · ${res.answer_toks}t answer)</div>`;
        } else {
          lbox.innerHTML = res.issues.map((iss) =>
            `<div class="lint-item ${esc(iss.severity)}"><b>${esc(iss.code)}:</b> ${esc(iss.msg)}</div>`
          ).join("");
        }
      }
      updateDrawerSummary();
    } catch {
      // ignore transient lint errors
    }
  }

  function openDrawer(ctx) {
    state.drawerCtx = ctx;
    state.drawerTurns = normalizeDrawerTurns(ctx);
    $("#dr-title").textContent = ctx.id ? "Edit Unified CoT Exemplar" : "Author Unified CoT Exemplar";
    $("#dr-sub").textContent = `${ctx.source_type || "custom"} · ${JSON.stringify(ctx.source_ref || {})}`;
    $("#dr-family").value = ctx.family_id || "custom";
    $("#dr-slots").value = ctx.template_slots || "";
    $("#dr-tags").value = (ctx.tags || []).join(", ");
    $("#dr-notes").value = ctx.notes || "";
    $("#dr-delete").classList.toggle("hidden", !ctx.id);

    $("#drawer-backdrop").classList.remove("hidden");
    $("#cot-drawer").classList.remove("hidden");
    renderDrawerTurns(0);
  }

  function openDrawerFromAnnotation(ann) {
    openDrawer({ ...ann });
  }

  function closeDrawer() {
    $("#drawer-backdrop").classList.add("hidden");
    $("#cot-drawer").classList.add("hidden");
    state.drawerCtx = null;
    state.drawerTurns = [];
  }

  $("#dr-close").addEventListener("click", closeDrawer);
  $("#dr-cancel").addEventListener("click", closeDrawer);
  $("#drawer-backdrop").addEventListener("click", closeDrawer);
  $("#dr-add-turn").addEventListener("click", () => {
    state.drawerTurns.push({
      prompt: "", original_think: "", original_answer: "",
      unified_think: "", unified_answer: "", want_think: "always", tool_calls: [], _toks: 0,
    });
    renderDrawerTurns(state.drawerTurns.length - 1);
  });

  function openNewCustom() {
    openDrawer({
      family_id: "custom:unified",
      source_type: "custom",
      source_ref: {},
      turns: [{
        prompt: "", original_think: "", original_answer: "",
        unified_think: "", unified_answer: "", want_think: "always", tool_calls: [],
      }],
    });
  }
  $("#btn-new-custom").addEventListener("click", openNewCustom);
  $("#ex-new-btn").addEventListener("click", openNewCustom);

  async function saveDrawer() {
    if (!state.drawerCtx || !state.drawerTurns.length) return;
    const turnsClean = state.drawerTurns.map((t) => ({
      prompt: t.prompt,
      original_think: t.original_think,
      original_answer: t.original_answer,
      unified_think: t.unified_think,
      unified_answer: t.unified_answer,
      want_think: t.want_think,
      tool_calls: (t.tool_calls || []).map((c) => ({
        op: c.op,
        args: c.args,
        body: c.body,
        ok: c.ok !== false,
        result: c.result,
        post_think: c.post_think,
      })),
    }));
    const payload = {
      id: state.drawerCtx.id || "",
      family_id: $("#dr-family").value.trim() || "custom",
      source_type: state.drawerCtx.source_type || "custom",
      source_ref: state.drawerCtx.source_ref || {},
      turns: turnsClean,
      template_slots: $("#dr-slots").value,
      tags: $("#dr-tags").value.split(",").map((s) => s.trim()).filter(Boolean),
      notes: $("#dr-notes").value,
    };
    try {
      await api("/api/annotations", { method: "POST", body: JSON.stringify(payload) });
      toast(`Saved ${turnsClean.length}-turn exemplar to ${payload.family_id}`);
      closeDrawer();
      await refreshCounts();
      if ($("#tab-exemplars").classList.contains("active")) renderExemplarsTab();
      if ($("#tab-real").classList.contains("active") && state.selectedReal) loadRealItems();
    } catch (e) {
      toast(`Save error: ${e.message}`, true);
    }
  }

  $("#dr-save").addEventListener("click", saveDrawer);
  $("#dr-delete").addEventListener("click", async () => {
    if (!state.drawerCtx || !state.drawerCtx.id) return;
    try {
      await api(`/api/annotations/${encodeURIComponent(state.drawerCtx.id)}`, { method: "DELETE" });
      toast("Deleted exemplar.");
      closeDrawer();
      await refreshCounts();
      if ($("#tab-exemplars").classList.contains("active")) renderExemplarsTab();
      if ($("#tab-real").classList.contains("active") && state.selectedReal) loadRealItems();
    } catch (e) {
      toast(`Delete error: ${e.message}`, true);
    }
  });

  document.addEventListener("keydown", (e) => {
    if ($("#cot-drawer").classList.contains("hidden")) return;
    if (e.key === "Escape") closeDrawer();
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      saveDrawer();
    }
  });

  boot();
})();
