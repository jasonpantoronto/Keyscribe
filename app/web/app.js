/* Keyscribe UI */
(() => {
  "use strict";

  // ------------------------------------------------------------------ helpers
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const icon = (name, cls = "i") => `<svg class="${cls}"><use href="#i-${name}"/></svg>`;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  const TOKEN = (() => {
    const m = /[#&]t=([^&]+)/.exec(location.hash || "");
    if (m) {
      try { sessionStorage.setItem("ks-token", m[1]); } catch (e) { /* ignore */ }
      history.replaceState(null, "", location.pathname);
      return m[1];
    }
    try { return sessionStorage.getItem("ks-token") || ""; } catch (e) { return ""; }
  })();

  async function api(path, body) {
    const opts = { method: body === undefined ? "GET" : "POST", headers: { "X-KS-Token": TOKEN } };
    if (body !== undefined) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    let res;
    try {
      res = await fetch(path, opts);
    } catch (e) {
      throw new Error("Keyscribe's engine isn't responding. Please restart the app.");
    }
    let data = null;
    try { data = await res.json(); } catch (e) { /* ignore */ }
    if (!res.ok) throw new Error((data && data.error) || `Request failed (${res.status})`);
    return data;
  }
  const media = (pid, rest, v) => `/media/${pid}/${rest}?t=${encodeURIComponent(TOKEN)}&v=${v || 0}`;

  function fmtTime(s) {
    if (!isFinite(s) || s < 0) s = 0;
    const m = Math.floor(s / 60), sec = Math.floor(s % 60);
    return `${m}:${String(sec).padStart(2, "0")}`;
  }
  function fmtBytes(n) {
    if (!n) return "";
    if (n >= 1e9) return (n / 1e9).toFixed(1) + " GB";
    if (n >= 1e6) return Math.round(n / 1e6) + " MB";
    return Math.round(n / 1e3) + " KB";
  }
  function fmtEta(s) {
    if (s == null) return "";
    if (s < 45) return "Less than a minute left";
    const m = Math.round(s / 60);
    return m <= 1 ? "About a minute left" : `About ${m} minutes left`;
  }
  function relDate(iso) {
    if (!iso) return "";
    const d = new Date(iso), now = new Date();
    const diff = (now - d) / 1000;
    if (diff < 60) return "Just now";
    if (diff < 3600) return `${Math.floor(diff / 60)} min ago`;
    if (d.toDateString() === now.toDateString()) return "Today " + d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
    const y = new Date(now); y.setDate(now.getDate() - 1);
    if (d.toDateString() === y.toDateString()) return "Yesterday";
    return d.toLocaleDateString([], { month: "short", day: "numeric", year: d.getFullYear() === now.getFullYear() ? undefined : "numeric" });
  }
  const native = () => window.pywebview && window.pywebview.api;
  async function waitNative(ms = 3000) {
    const t0 = Date.now();
    while (!native() && Date.now() - t0 < ms) await sleep(50);
    return native();
  }

  // ------------------------------------------------------------------ toasts
  function toast(title, text = "", { kind = "info", actions = [], timeout = 6000 } = {}) {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.innerHTML = `${icon(kind === "error" ? "alert" : kind === "ok" ? "check" : "sparkle")}
      <div class="t-body"><b>${esc(title)}</b>${text ? `<span>${esc(text)}</span>` : ""}
      ${actions.length ? `<div class="t-actions">${actions.map((a, i) => `<button data-i="${i}">${esc(a.label)}</button>`).join("")}</div>` : ""}</div>
      <button class="icon-btn" data-x>${icon("x")}</button>`;
    const close = () => { el.classList.add("out"); setTimeout(() => el.remove(), 220); };
    el.querySelector("[data-x]").onclick = close;
    el.querySelectorAll(".t-actions button").forEach((b) => (b.onclick = () => { actions[+b.dataset.i].run(); close(); }));
    $("#toasts").appendChild(el);
    if (timeout) setTimeout(close, timeout);
    return el;
  }
  const toastError = (e) => toast("Something went wrong", e && e.message ? e.message : String(e), { kind: "error", timeout: 9000 });

  // ------------------------------------------------------------------ state
  const S = {
    state: null,
    current: null,         // selected project id
    project: null,         // full project object (sheet view)
    pagesVersion: -1,
    view: null,
    measures: [],
    times: [],
    hlIndex: -1,
    hlRect: null,
    zoom: 1,
    drawer: null,
    pollFails: 0,
    pendingSettings: {},
    applying: false,
    lyricsJob: null,
    seenJobs: {},
  };
  try { S.zoom = parseFloat(localStorage.getItem("ks-zoom")) || 1; } catch (e) { /* ignore */ }

  const STAGES = [
    ["prepare", "Preparing audio"],
    ["vocals", "Separating the vocals"],
    ["piano", "Finding the piano"],
    ["transcribe", "Transcribing the piano"],
    ["rhythm", "Detecting tempo & time signature"],
    ["melody", "Tracing the vocal melody"],
    ["lyrics", "Reading the lyrics"],
    ["engrave", "Engraving the sheet music"],
  ];
  const LYRIC_STAGES = [["lyrics", "Matching the lyrics to the singing"], ["engrave", "Engraving the sheet music"]];

  function jobFor(pid) {
    if (!S.state) return null;
    const js = S.state.jobs.filter((j) => j.project_id === pid);
    return js.find((j) => j.status === "running") || js.find((j) => j.status === "queued") || js[js.length - 1] || null;
  }
  const libItem = (pid) => (S.state ? S.state.library.find((p) => p.id === pid) : null);
  const setupJob = () => (S.state ? S.state.jobs.find((j) => j.kind === "setup" && (j.status === "running" || j.status === "queued")) : null);
  const packJob = () => (S.state ? S.state.jobs.find((j) => j.kind === "models" && (j.status === "running" || j.status === "queued")) : null);
  const QUALITY_LABEL = { fast: "Fast", high: "High", max: "Maximum" };
  const QUALITY_DESC = {
    fast: "One AI model per step. Quickest.",
    high: "A stronger model pulls the piano out of the band, three transcription passes must agree on each note, and a second model sets note lengths. Takes longer.",
    max: "Everything in High, plus a second vocal-separation model and the large Aria-AMT model as an extra check on the notes. Slowest.",
  };
  const projectQuality = (o) => (o.quality && o.quality !== "auto" ? o.quality : resolvedQuality(S.state && S.state.settings.quality));
  const resolvedQuality = (q) => (!q || q === "auto" ? ((S.state && S.state.quality && S.state.quality.auto) || "fast") : q);

  // ------------------------------------------------------------------ polling
  async function poll() {
    try {
      const st = await api("/api/state");
      S.pollFails = 0;
      $("#offline").hidden = true;
      const first = !S.state;
      S.state = st;
      if (first) onFirstState();
      handleEvents(st.events || []);
      render();
    } catch (e) {
      S.pollFails++;
      if (S.pollFails >= 3) $("#offline").hidden = false;
    }
    const busy = S.state && S.state.jobs.some((j) => j.status === "running");
    setTimeout(poll, busy ? 600 : 1200);
  }

  function handleEvents(events) {
    for (const ev of events) {
      if (ev.type === "opened") {
        (ev.errors || []).forEach((m) => toast("Couldn't open a file", m, { kind: "error", timeout: 9000 }));
        if (ev.created && ev.created.length) select(ev.created[0]);
      }
    }
  }

  function onFirstState() {
    applyTheme(S.state.settings.theme);
    $("#app").classList.remove("booting");
    $("#s-version").textContent = "v" + S.state.version;
    buildKeySelect();
    buildLanguageSelect();
  }

  function applyTheme(t) {
    document.documentElement.dataset.theme = t === "light" ? "light" : "dark";
    waitNative(2000).then((n) => { if (n && n.set_theme) n.set_theme(t === "light" ? "light" : "dark"); }).catch(() => {});
  }

  // ------------------------------------------------------------------ routing
  function show(view) {
    if (S.view === view) return;
    S.view = view;
    for (const v of ["setup", "home", "process", "sheet"]) $(`#view-${v}`).hidden = v !== view;
    if (view !== "sheet") stopAudio();
  }

  function render() {
    renderSidebar();
    const st = S.state;
    if (!st) return;
    for (const j of st.jobs) {
      if (j.kind === "setup" && (j.status === "done" || j.status === "error") && !S.seenJobs[j.id]) {
        S.seenJobs[j.id] = true;
        if (j.status === "done" && st.engine.ready) toast("The AI engine is ready", "Drop a song to create your first sheet.", { kind: "ok" });
      }
      if (j.kind === "models" && (j.status === "done" || j.status === "error") && !S.seenJobs[j.id]) {
        S.seenJobs[j.id] = true;
        if (j.status === "done") toast(`${QUALITY_LABEL[j.pack] || "Extra"}-quality models installed`, "", { kind: "ok" });
        else toast("Couldn't download the extra models", (j.message || "") + " Songs are still processed with the models you have.", { kind: "error", timeout: 12000 });
      }
    }
    if (!$("#settings-modal").hidden) renderQuality();
    const ready = st.engine.ready;
    // a sheet written from scratch needs no AI engine: it can be opened while the engine installs
    const blankOpen = S.current && (libItem(S.current) || {}).blank;
    if ((!ready || setupJob()) && !blankOpen) {
      show("setup");
      renderSetup();
      return;
    }
    if (S.current) {
      const item = libItem(S.current);
      if (!item) { S.current = null; show("home"); renderHome(); return; }
      const job = jobFor(S.current);
      const active = job && (job.status === "running" || job.status === "queued");
      if (item.status === "ready" && !(active && job.mode === "full")) {
        show("sheet");
        renderSheet(item, job);
      } else {
        show("process");
        renderProcess(item, job);
      }
    } else {
      show("home");
      renderHome();
    }
  }

  function select(pid) {
    if (S.current !== pid) {
      S.current = pid;
      S.project = null;
      S.pagesVersion = -1;
      closeDrawers();
      stopAudio();
    }
    render();
  }

  // ------------------------------------------------------------------ sidebar
  let libSig = "";
  function renderSidebar() {
    const st = S.state;
    if (!st) return;
    const lib = st.library;
    const sig = JSON.stringify([lib.map((p) => [p.id, p.title, p.artist, p.status, p.key, p.bpm]), S.current,
      st.jobs.map((j) => [j.project_id, j.status, Math.round(j.progress * 100)])]);
    $("#lib-count").textContent = lib.length ? lib.length : "";
    if (sig !== libSig) {
      libSig = sig;
      const box = $("#library");
      if (!lib.length) {
        box.innerHTML = `<div class="lib-empty">Your sheets will appear here.</div>`;
      } else {
        box.innerHTML = lib.map((p) => {
          const job = jobFor(p.id);
          let thumb = icon("music"), sub = "", cls = "";
          if (job && job.status === "running") {
            const pct = Math.round(job.progress * 100);
            thumb = `<svg class="ring" viewBox="0 0 36 36"><circle cx="18" cy="18" r="14" fill="none" stroke="var(--line-2)" stroke-width="3"/>
              <circle cx="18" cy="18" r="14" fill="none" stroke="var(--accent)" stroke-width="3" stroke-linecap="round"
              stroke-dasharray="${(pct / 100) * 88} 88" transform="rotate(-90 18 18)"/></svg>`;
            sub = job.mode === "lyrics" ? "Updating lyrics…" : `Working… ${pct}%`;
          } else if (job && job.status === "queued") {
            sub = "Waiting…";
          } else if (p.status === "error") {
            thumb = icon("alert"); cls = "err"; sub = "Needs attention";
          } else if (p.status === "cancelled") {
            sub = "Cancelled";
          } else if (p.status === "ready") {
            sub = [p.artist, p.key, p.time_signature].filter(Boolean).join(" · ") || relDate(p.created);
          } else {
            sub = "Waiting…";
          }
          return `<div class="lib-item ${p.id === S.current ? "active" : ""}" data-id="${p.id}" role="listitem" title="${esc(p.title)}">
            <div class="lib-thumb ${cls}">${thumb}</div>
            <div class="lib-text"><div class="lib-title">${esc(p.title)}</div><div class="lib-sub">${esc(sub)}</div></div>
            <button class="icon-btn lib-del" data-del="${p.id}" title="Remove">${icon("trash")}</button></div>`;
        }).join("");
      }
    }
    // engine pill
    const pill = $("#engine-pill");
    const sj = setupJob();
    pill.classList.remove("ok", "warn");
    const pj = packJob();
    if (sj) {
      $("#engine-text").textContent = `Installing AI engine… ${Math.round(sj.progress * 100)}%`;
      pill.classList.add("warn");
    } else if (pj && st.engine.ready) {
      $("#engine-text").textContent = pj.status === "running" ? `Downloading models… ${Math.round(pj.progress * 100)}%` : "Downloading models…";
      pill.classList.add("warn");
    } else if (!st.engine.ready) {
      $("#engine-text").textContent = "AI engine not installed";
      pill.classList.add("warn");
    } else {
      const g = st.gpu || {};
      const v = st.engine.variant;
      $("#engine-text").textContent = v && v !== "cpu" && g.name ? `GPU · ${g.name.replace(/^NVIDIA\s+/i, "").replace(/GeForce\s+/i, "")}` : v === "cpu" ? "CPU mode" : "AI engine ready";
      pill.classList.add("ok");
    }
  }

  $("#library").addEventListener("click", (e) => {
    const del = e.target.closest("[data-del]");
    if (del) { e.stopPropagation(); confirmDelete(del.dataset.del); return; }
    const item = e.target.closest(".lib-item");
    if (item) select(item.dataset.id);
  });

  async function confirmDelete(pid) {
    const p = libItem(pid);
    const ok = await confirmDialog(`Remove “${p ? p.title : "this sheet"}”?`, "The sheet and its separated audio will be deleted from Keyscribe. Files you exported are kept.");
    if (!ok) return;
    try {
      await api(`/api/project/${pid}/delete`, {});
      if (S.current === pid) { S.current = null; S.project = null; }
      await refresh();
    } catch (e) { toastError(e); }
  }

  function confirmDialog(title, text, yes = "Remove") {
    return new Promise((resolve) => {
      $("#confirm-title").textContent = title;
      $("#confirm-text").textContent = text;
      $("#confirm-yes").textContent = yes;
      const m = $("#confirm-modal");
      m.hidden = false;
      const done = (v) => { m.hidden = true; resolve(v); };
      $("#confirm-yes").onclick = () => done(true);
      $("#confirm-no").onclick = () => done(false);
      m.onclick = (e) => { if (e.target === m) done(false); };
    });
  }

  async function refresh() {
    try { S.state = await api("/api/state"); render(); } catch (e) { /* poll will retry */ }
  }

  // ------------------------------------------------------------------ open files
  async function chooseFiles() {
    const n = await waitNative(1500);
    if (n) {
      try {
        const files = await n.pick_audio_files();
        if (files && files.length) await openPaths(files);
      } catch (e) { toastError(e); }
      return;
    }
    const p = prompt("Path to an audio file (development mode):");
    if (p) await openPaths([p]);
  }
  async function openPaths(paths) {
    try {
      const res = await api("/api/open", { paths });
      (res.errors || []).forEach((m) => toast("Couldn't open a file", m, { kind: "error", timeout: 9000 }));
      await refresh();
      if (res.created && res.created.length) {
        select(res.created[0]);
        if (res.created.length > 1) toast(`${res.created.length} songs added`, "They'll be processed one after another.");
      }
    } catch (e) { toastError(e); }
  }
  $("#btn-new").onclick = chooseFiles;
  $("#btn-choose").onclick = chooseFiles;

  // ------------------------------------------------------------------ blank sheets
  function newSheetDialog() {
    const m = $("#new-modal");
    if (!$("#n-key").options.length) $("#n-key").innerHTML = KEYS.map((k) => `<option value="${k}">${pretty(k)}</option>`).join("");
    $("#n-title").value = "";
    m.hidden = false;
    $("#n-title").focus();
  }
  async function createBlank() {
    const btn = $("#new-create");
    if (btn.disabled) return;
    btn.disabled = true;
    try {
      const res = await api("/api/new", {
        title: $("#n-title").value.trim(), composer: $("#n-composer").value.trim(), key: $("#n-key").value,
        time_signature: $("#n-ts").value, bpm: +$("#n-bpm").value || 100, bars: +$("#n-bars").value || 16,
        pickup_beats: +$("#n-pickup").value || 0, voice: !!$("#n-staves .on") && $("#n-staves .on").dataset.v === "voice",
      });
      $("#new-modal").hidden = true;
      await refresh();
      S.editWhenLoaded = res.created;      // open it ready to write
      select(res.created);
    } catch (e) { toastError(e); } finally { btn.disabled = false; }
  }
  for (const id of ["#btn-blank", "#btn-blank-home", "#btn-blank-setup"]) $(id).onclick = newSheetDialog;
  $("#new-create").onclick = createBlank;
  $$("#new-modal [data-close]").forEach((b) => (b.onclick = () => ($("#new-modal").hidden = true)));
  $("#new-modal").addEventListener("mousedown", (e) => { if (e.target === $("#new-modal")) $("#new-modal").hidden = true; });
  $("#new-modal").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && e.target.tagName !== "BUTTON") { e.preventDefault(); createBlank(); }
    if (e.key === "Escape") $("#new-modal").hidden = true;
    e.stopPropagation();
  });
  $$("#n-staves button").forEach((b) => (b.onclick = () => $$("#n-staves button").forEach((x) => x.classList.toggle("on", x === b))));
  $("#dropzone").addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); chooseFiles(); } });
  $("#dropzone").addEventListener("dblclick", chooseFiles);

  // drag & drop (paths are delivered to the backend by the native window)
  let dragDepth = 0;
  const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files");
  window.addEventListener("dragenter", (e) => { if (!hasFiles(e)) return; dragDepth++; $("#drop-overlay").hidden = false; });
  window.addEventListener("dragleave", () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) $("#drop-overlay").hidden = true; });
  window.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener("drop", (e) => {
    dragDepth = 0;
    $("#drop-overlay").hidden = true;
    if (!hasFiles(e)) return;
    e.preventDefault();
    if (!native()) toast("Drag & drop works in the desktop app", "Use “Choose a song” instead.");
    if (S.state && !S.state.engine.ready) toast("Almost there", "Install the AI engine first, then drop your song again.");
  });

  // ------------------------------------------------------------------ home
  let homeSig = "";
  function renderHome() {
    const lib = S.state.library.filter((p) => p.status === "ready").slice(0, 6);
    const sig = JSON.stringify(lib.map((p) => [p.id, p.title, p.key, p.bpm]));
    if (sig === homeSig) return;
    homeSig = sig;
    $("#recent").hidden = !lib.length;
    $("#recent-grid").innerHTML = lib.map((p) => `<div class="recent-card" data-id="${p.id}">
      <div class="rc-title">${esc(p.title)}</div><div class="rc-sub">${esc(p.artist || relDate(p.created))}</div>
      <div class="rc-chips">${p.key ? `<span class="chip">${esc(p.key)}</span>` : ""}${p.time_signature ? `<span class="chip">${esc(p.time_signature)}</span>` : ""}${p.bpm ? `<span class="chip">♩ ${p.bpm}</span>` : ""}</div></div>`).join("");
  }
  $("#recent-grid").addEventListener("click", (e) => { const c = e.target.closest(".recent-card"); if (c) select(c.dataset.id); });

  // ------------------------------------------------------------------ setup
  let setupBuilt = false;
  function renderSetup() {
    const st = S.state;
    const job = setupJob();
    const lastJob = [...st.jobs].reverse().find((j) => j.kind === "setup");
    const g = st.gpu || {};
    const gl = $("#setup-gpu");
    gl.classList.toggle("warn", !g.nvidia);
    gl.querySelector("span").textContent = st.variant_hint || "";
    const comps = [{ id: "torch", name: "PyTorch AI runtime", desc: g.nvidia ? "NVIDIA CUDA acceleration" : "CPU version", approx: g.nvidia ? 3.3e9 : 0.25e9, present: st.engine.torch }]
      .concat(st.engine.models.map((m) => ({ id: "model:" + m.id, name: m.name.split(" · ")[1] || m.name, desc: m.name.split(" · ")[0], approx: m.approx, present: m.present })));
    const total = comps.filter((c) => !c.present).reduce((a, c) => a + c.approx, 0);
    $("#setup-size").textContent = fmtBytes(total) || "a few MB";
    const done = new Set(job ? job.done_stages : []);
    const stage = job ? job.stage : null;
    $("#setup-components").innerHTML = comps.map((c) => {
      const isActive = job && (stage === c.id || (c.id === "torch" && stage === "torch_install"));
      const isDone = c.present || done.has(c.id) || (c.id === "torch" && done.has("torch_install"));
      return `<li class="${isDone ? "done" : isActive ? "active" : ""}">
        <span class="st-icon">${isDone ? icon("check") : isActive ? icon("spinner") : ""}</span>
        <div><div class="c-name">${esc(c.name)}</div><div class="c-desc">${esc(c.desc)}</div></div>
        <span class="c-size">${isDone ? "Ready" : "≈ " + fmtBytes(c.approx)}</span></li>`;
    }).join("");
    $("#setup-progress").hidden = !job;
    $("#btn-setup-start").hidden = !!job;
    $("#btn-setup-cancel").hidden = !job;
    if (job) {
      $("#setup-stage").textContent = job.stage_label || "Preparing…";
      $("#setup-pct").textContent = Math.round(job.progress * 100) + "%";
      $("#setup-bar").style.width = (job.progress * 100).toFixed(1) + "%";
      $("#setup-sub").textContent = job.stage_progress ? `${Math.round(job.stage_progress * 100)}% of this step · ${fmtEta(job.eta)}` : fmtEta(job.eta);
      $("#setup-error").hidden = true;
    } else if (lastJob && lastJob.status === "error") {
      $("#setup-error").hidden = false;
      $("#setup-error").textContent = lastJob.message || "The download was interrupted. Check your internet connection and try again.";
      $("#btn-setup-start").querySelector("span").textContent = "Try again";
    }
    setupBuilt = true;
  }
  $("#btn-setup-start").onclick = async () => {
    try { await api("/api/setup/start", {}); await refresh(); } catch (e) { toastError(e); }
  };
  $("#btn-setup-cancel").onclick = async () => {
    try { await api("/api/setup/cancel", {}); toast("Download paused", "Click “Install AI engine” to continue where you left off."); await refresh(); } catch (e) { toastError(e); }
  };
  $("#engine-pill").onclick = () => { if (S.state && !S.state.engine.ready) { S.current = null; render(); } else openSettings(); };

  // ------------------------------------------------------------------ processing
  function renderProcess(item, job) {
    $("#proc-title").textContent = item.title;
    const subParts = [item.artist, item.duration ? fmtTime(item.duration) : ""].filter(Boolean);
    $("#proc-sub").textContent = subParts.join(" · ");
    const running = job && job.status === "running";
    const queued = job && job.status === "queued";
    const failed = !running && !queued && (item.status === "error" || item.status === "cancelled");
    $(".proc-art").classList.toggle("still", !running);
    const stages = job && job.mode === "lyrics" ? LYRIC_STAGES : STAGES;
    const order = stages.map((s) => s[0]);
    const curIdx = running ? order.indexOf(job.stage) : -1;
    const done = new Set(job ? job.done_stages : []);
    $("#proc-stages").innerHTML = stages.map(([key, label], i) => {
      let cls = "", ic = "", pct = "";
      if (running && key === job.stage) { cls = "active"; ic = icon("spinner"); pct = Math.round(job.stage_progress * 100) + "%"; }
      else if (done.has(key)) { cls = "done"; ic = icon("check"); }
      else if (running && i < curIdx) { cls = "skipped"; }
      return `<li class="stage ${cls}"><span class="st-icon">${ic}</span><span>${esc(label)}</span><span class="st-pct">${pct}</span></li>`;
    }).join("");
    let pctv = job ? job.progress : 0;
    $("#proc-bar").style.width = (pctv * 100).toFixed(1) + "%";
    $("#proc-pct").textContent = failed ? "" : Math.round(pctv * 100) + "%";
    if (queued) {
      const before = S.state.jobs.filter((j) => (j.status === "running" || j.status === "queued") && j.created < job.created && j.id !== job.id);
      const pj = before.find((j) => j.kind === "models");
      const ahead = before.filter((j) => j.kind === "process").length;
      if (pj) $("#proc-status").textContent = `Downloading the extra AI models first… ${Math.round(pj.progress * 100)}%`;
      else $("#proc-status").textContent = ahead ? `Waiting for ${ahead} other ${ahead === 1 ? "song" : "songs"}…` : "Starting…";
    } else if (running) {
      $("#proc-status").textContent = job.stage_label || "Working…";
    } else if (item.status === "cancelled") {
      $("#proc-status").textContent = "Cancelled";
    } else if (item.status === "error") {
      $("#proc-status").textContent = "Stopped";
    } else {
      $("#proc-status").textContent = "Starting…";
    }
    $("#proc-eta").textContent = running ? fmtEta(job.eta) : "";
    const notes = [];
    if (job && job.info && job.info.piano_source) notes.push(`<div class="proc-note">${icon("keys")}<span>${esc(job.info.piano_source.note)}</span></div>`);
    if (job) (job.warnings || []).forEach((w) => notes.push(`<div class="proc-note warn">${icon("alert")}<span>${esc(w)}</span></div>`));
    $("#proc-notes").innerHTML = notes.join("");
    $("#proc-error").hidden = !failed;
    if (failed) $("#proc-error-msg").textContent = item.status === "cancelled" ? "You cancelled processing. You can start again at any time." : (item.error || "Unknown error.");
    $("#btn-proc-cancel").hidden = failed;
    $("#btn-proc-retry").hidden = !failed;
    $("#btn-proc-delete").hidden = !failed;
  }
  $("#btn-proc-cancel").onclick = async () => {
    if (!S.current) return;
    try { await api(`/api/project/${S.current}/cancel`, {}); await refresh(); } catch (e) { toastError(e); }
  };
  $("#btn-proc-retry").onclick = async () => {
    if (!S.current) return;
    try { await api(`/api/project/${S.current}/retry`, {}); await refresh(); } catch (e) { toastError(e); }
  };
  $("#btn-proc-delete").onclick = () => S.current && confirmDelete(S.current);

  // ------------------------------------------------------------------ sheet
  async function renderSheet(item, job) {
    const lyricsRunning = job && job.mode === "lyrics" && (job.status === "running" || job.status === "queued");
    $("#lyr-progress").hidden = !lyricsRunning;
    $("#btn-lyr-apply").disabled = !!lyricsRunning;
    $("#btn-lyr-auto").disabled = !!lyricsRunning;
    if (lyricsRunning) {
      $("#pages-busy").hidden = false;
      $("#pages-busy-text").textContent = `Matching lyrics… ${Math.round(job.progress * 100)}%`;
    } else if (!S.applying) {
      $("#pages-busy").hidden = true;
    }
    if (job && job.mode === "full" && (job.status === "error" || job.status === "cancelled") && !S.seenJobs[job.id]) {
      S.seenJobs[job.id] = true;
      if (job.status === "error") toast("Re-analysis didn't finish", (job.message || "") + " The previous sheet is still here.", { kind: "error", timeout: 10000 });
    }
    if (S.lyricsJob && job && job.id === S.lyricsJob && job.status === "done") {
      S.lyricsJob = null;
      toast("Lyrics updated", "The words are now matched to the melody.", { kind: "ok" });
    } else if (S.lyricsJob && job && job.id === S.lyricsJob && job.status === "error") {
      S.lyricsJob = null;
      toast("The lyrics couldn't be matched", job.message || "", { kind: "error", timeout: 9000 });
    }
    if (!S.project || S.project.id !== item.id || (item.version !== S.project.version)) {
      await loadProject(item.id);
    }
  }

  let loadingProject = null;
  async function loadProject(pid) {
    if (loadingProject === pid) return;
    loadingProject = pid;
    try {
      const p = await api(`/api/project/${pid}`);
      if (S.current !== pid) return;
      const prevVersion = S.project && S.project.id === pid ? S.project.version : -1;
      S.project = p;
      fillHeader();
      fillAdjust();
      fillLyrics();
      if (p.version !== S.pagesVersion || prevVersion === -1) await loadPages();
      setupAudio();
    } catch (e) {
      toastError(e);
    } finally {
      loadingProject = null;
    }
  }

  function fillHeader() {
    const p = S.project, a = p.analysis || {}, ov = p.overrides || {};
    $("#btn-lyrics").hidden = !!p.blank;      // lyrics of a written sheet are typed in the editor
    const ti = $("#sheet-title");
    if (document.activeElement !== ti) ti.value = ov.title || p.title || "";
    const chips = [];
    if (a.key) chips.push(`<span class="chip accent">${esc(a.key)}</span>`);
    if (a.bpm) chips.push(`<span class="chip">${a.beat_unit === "dotted-quarter" ? "♩." : a.beat_unit === "eighth" ? "♪" : a.beat_unit === "half" ? "𝅗𝅥" : "♩"} = ${a.bpm}</span>`);
    if (a.time_signature) chips.push(`<span class="chip">${esc(a.time_signature)}</span>`);
    if (a.measures) chips.push(`<span class="chip">${a.measures} bars</span>`);
    if (a.has_vocals) chips.push(`<span class="chip">${icon("lyrics")}${a.lyrics_source === "user" ? "Your lyrics" : a.lyrics_source === "auto" ? "Lyrics" : "Vocal melody"}</span>`);
    if (p.edited) chips.push(`<span class="chip edited" title="You corrected this sheet by hand">${icon("pencil")}Edited</span>`);
    const comp = ov.composer != null ? ov.composer : p.artist;
    if (comp) chips.unshift(`<span class="chip">${esc(comp)}</span>`);
    $("#sheet-meta").innerHTML = chips.join("");
  }

  async function loadPages() {
    const p = S.project;
    const box = $("#pages");
    const v = p.version;
    const texts = await Promise.all(Array.from({ length: p.pages }, (_, i) =>
      fetch(media(p.id, `page-${i + 1}.svg`, v), { headers: { "X-KS-Token": TOKEN } }).then((r) => (r.ok ? r.text() : ""))));
    if (!S.project || S.project.id !== p.id) return;
    const scroll = $("#pages-wrap").scrollTop;
    box.innerHTML = texts.length ? texts.map((t, i) => `<div class="page" data-page="${i + 1}">${t}</div>`).join("")
      : `<div class="empty-sheet">No notes were found in this song.</div>`;
    S.pagesVersion = v;
    S.measures = $$("#pages svg g.measure");
    S.times = (p.timing && p.timing.measure_times) || [];
    S.hlIndex = -1;
    S.hlRect = null;
    if (S.hoverReset) S.hoverReset();
    applyZoom();
    $("#pages-wrap").scrollTop = scroll;
    box.classList.remove("dim");
    if (S.onPages) S.onPages();
    if (S.editWhenLoaded === p.id) { S.editWhenLoaded = null; if (S.ed && S.ed.toggle && !S.ed.on) S.ed.toggle(true); }
  }

  function applyZoom() {
    $("#pages").style.setProperty("--zoom", S.zoom);
    $("#pages").classList.toggle("fit", S.zoom <= 1);
    $("#zoom-label").textContent = Math.round(S.zoom * 100) + "%";
    try { localStorage.setItem("ks-zoom", String(S.zoom)); } catch (e) { /* ignore */ }
  }
  const ZOOMS = [0.5, 0.6, 0.75, 0.9, 1, 1.15, 1.3, 1.5, 1.75, 2];
  function zoomStep(d) {
    let i = ZOOMS.findIndex((z) => z >= S.zoom - 0.001);
    if (i < 0) i = ZOOMS.length - 1;
    S.zoom = ZOOMS[clamp(i + d, 0, ZOOMS.length - 1)];
    applyZoom();
  }
  $("#btn-zoom-in").onclick = () => zoomStep(1);
  $("#btn-zoom-out").onclick = () => zoomStep(-1);
  $("#pages-wrap").addEventListener("wheel", (e) => { if (e.ctrlKey) { e.preventDefault(); zoomStep(e.deltaY < 0 ? 1 : -1); } }, { passive: false });

  // title editing
  $("#sheet-title").addEventListener("keydown", (e) => { if (e.key === "Enter") e.target.blur(); if (e.key === "Escape") { e.target.value = (S.project.overrides || {}).title || S.project.title; e.target.blur(); } });
  $("#sheet-title").addEventListener("change", (e) => {
    const v = e.target.value.trim();
    if (!S.project) return;
    applySettings({ overrides: { title: v || null } });
  });

  // ------------------------------------------------------------------ audio + score following
  const audio = new Audio();
  audio.preload = "auto";
  audio.preservesPitch = true;
  let audioSrc = "mix", rafId = 0, loadToken = 0;
  const SPEEDS = [1, 0.75, 0.5];
  S.speed = 1;
  const srcUrl = (p, src) => media(p.id, `audio/${src}.flac`, src === "notes" ? p.version : 0);
  const duration = () => (isFinite(audio.duration) && audio.duration > 0 ? audio.duration : (S.project && S.project.duration) || 0);

  // load a source, keeping the position and play state
  function loadSource(src, keep = true) {
    const p = S.project;
    if (!p) return;
    const t = keep ? audio.currentTime : 0, playing = keep && !audio.paused;
    audioSrc = src;
    $$("#play-source button").forEach((x) => x.classList.toggle("on", x.dataset.src === src));
    const my = ++loadToken;
    $("#player").classList.add("loading");
    audio.src = srcUrl(p, src);
    audio.defaultPlaybackRate = S.speed;
    audio.addEventListener("loadedmetadata", function once() {
      audio.removeEventListener("loadedmetadata", once);
      if (my !== loadToken) return;
      audio.playbackRate = S.speed;
      if (t) audio.currentTime = Math.min(t, Math.max(0, duration() - 0.05));
      if (playing) audio.play().catch(() => {});
      updateTime();
    });
    audio.load();
  }
  function setupAudio() {
    const p = S.project;
    if (!p) return;
    const avail = p.audio || [];
    $$("#play-source button").forEach((b) => { b.disabled = !avail.includes(b.dataset.src); });
    if (!avail.includes(audioSrc)) audioSrc = avail[0] || "mix";
    $$("#play-source button").forEach((b) => b.classList.toggle("on", b.dataset.src === audioSrc));
    const want = srcUrl(p, audioSrc);
    if (!audio.src.endsWith(want.slice(want.indexOf("/media")))) {
      // a different song starts from the top; a re-engraved sheet keeps its place
      const sameSong = audio.src.includes(`/media/${p.id}/`);
      loadSource(audioSrc, sameSong);
    }
    updateTime();
  }
  function stopAudio() { try { audio.pause(); } catch (e) { /* ignore */ } setPlayIcon(); }
  function setPlayIcon() {
    $("#btn-play").innerHTML = audio.paused ? icon("play") : icon("pause");
    $("#btn-play").setAttribute("aria-label", audio.paused ? "Play" : "Pause");
  }
  function updateTime() {
    if (S.scrubbing) return;
    const d = duration(), t = audio.currentTime;
    $("#play-pos").textContent = fmtTime(t);
    $("#play-dur").textContent = fmtTime(d);
    setScrub(d ? t / d : 0);
  }
  function setScrub(f) {
    f = clamp(f, 0, 1);
    $("#scrub-fill").style.width = (f * 100).toFixed(3) + "%";
    $("#scrub-thumb").style.left = (f * 100).toFixed(3) + "%";
  }
  async function play() {
    if (!S.project) return;
    try { await audio.play(); } catch (e) { if (e && e.name !== "AbortError") toast("Playback unavailable", "The audio for this sheet couldn't be played.", { kind: "error" }); }
  }
  async function togglePlay() {
    if (!S.project) return;
    if (audio.paused) await play(); else audio.pause();
  }
  function seek(t, startPlaying = false) {
    const d = duration();
    audio.currentTime = clamp(t, 0, d ? d - 0.05 : t);
    follow(audio.currentTime, true);
    updateTime();
    if (startPlaying && audio.paused) play();
  }
  function seekBar(i, startPlaying) {
    if (!S.times.length) return;
    i = clamp(i, 0, S.times.length - 1);
    seek(Math.max(0, S.times[i] - 0.02), startPlaying);
    highlight(i, true);
  }
  function stepBar(dir) {
    if (!S.times.length) { seek(audio.currentTime + dir * 5); return; }
    const t = audio.currentTime, i = measureAt(t);
    if (dir < 0) {
      // like a media player's "previous": back to the start of this bar, or the bar before
      const into = i >= 0 ? t - S.times[i] : 0;
      seekBar(i < 0 ? 0 : into > 0.8 ? i : i - 1, false);
    } else {
      seekBar(i + 1, false);
    }
  }
  $("#btn-play").onclick = togglePlay;
  $("#btn-prev-bar").onclick = () => stepBar(-1);
  $("#btn-next-bar").onclick = () => stepBar(1);
  $("#btn-speed").onclick = () => {
    S.speed = SPEEDS[(SPEEDS.indexOf(S.speed) + 1) % SPEEDS.length];
    audio.defaultPlaybackRate = S.speed;
    audio.playbackRate = S.speed;
    $("#btn-speed").textContent = `${S.speed}×`;
    $("#btn-speed").classList.toggle("slow", S.speed !== 1);
  };
  audio.addEventListener("play", () => { setPlayIcon(); loop(); });
  audio.addEventListener("pause", () => { setPlayIcon(); cancelAnimationFrame(rafId); updateTime(); });
  audio.addEventListener("ended", () => { setPlayIcon(); highlight(-1); updateTime(); });
  audio.addEventListener("timeupdate", updateTime);
  audio.addEventListener("loadedmetadata", updateTime);
  audio.addEventListener("canplay", () => $("#player").classList.remove("loading"));
  audio.addEventListener("error", () => {
    $("#player").classList.remove("loading");
    if (!S.project || !audio.src) return;
    toast(audioSrc === "notes" ? "Couldn't play the notes" : "Playback unavailable",
      audioSrc === "notes" ? "The sheet's notes couldn't be turned into sound." : "The audio for this sheet couldn't be played.", { kind: "error" });
  });
  $("#play-source").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b || b.disabled || b.dataset.src === audioSrc) return;
    loadSource(b.dataset.src, true);
  });

  // scrubber: click or drag anywhere on the bar; hovering shows the bar number and time
  function scrubAt(e) {
    const r = $("#scrub").getBoundingClientRect();
    return clamp((e.clientX - r.left) / Math.max(1, r.width), 0, 1);
  }
  function tipAt(f) {
    const t = f * duration(), i = measureAt(t);
    const tip = $("#scrub-tip");
    tip.hidden = false;
    tip.style.left = (f * 100).toFixed(2) + "%";
    tip.textContent = (i >= 0 ? `Bar ${i + 1} · ` : "") + fmtTime(t);
  }
  let lastLiveSeek = 0;
  $("#scrub").addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || !S.project) return;
    e.preventDefault();
    const el = $("#scrub");
    el.setPointerCapture(e.pointerId);
    S.scrubbing = true;
    el.classList.add("drag");
    const f = scrubAt(e);
    setScrub(f); tipAt(f);
    $("#play-pos").textContent = fmtTime(f * duration());
  });
  $("#scrub").addEventListener("pointermove", (e) => {
    const f = scrubAt(e);
    tipAt(f);
    if (!S.scrubbing) return;
    setScrub(f);
    $("#play-pos").textContent = fmtTime(f * duration());
    follow(f * duration(), false);
    const now = performance.now();
    if (!audio.paused && now - lastLiveSeek > 150) { lastLiveSeek = now; audio.currentTime = f * duration(); }
  });
  const endScrub = (e) => {
    if (!S.scrubbing) return;
    S.scrubbing = false;
    $("#scrub").classList.remove("drag");
    seek(scrubAt(e) * duration());
  };
  $("#scrub").addEventListener("pointerup", endScrub);
  $("#scrub").addEventListener("pointercancel", endScrub);
  $("#scrub").addEventListener("pointerleave", () => { if (!S.scrubbing) $("#scrub-tip").hidden = true; });

  function loop() {
    cancelAnimationFrame(rafId);
    const tick = () => {
      follow(audio.currentTime);
      if (!S.scrubbing) { const d = duration(); setScrub(d ? audio.currentTime / d : 0); }
      if (!audio.paused) rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
  }
  function measureAt(t) {
    const ts = S.times;
    if (!ts.length || t < ts[0] - 0.05) return -1;
    let lo = 0, hi = ts.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (ts[mid] <= t + 0.03) lo = mid; else hi = mid - 1;
    }
    return lo;
  }
  function follow(t, scroll = true) {
    const i = measureAt(t);
    if (i !== S.hlIndex) highlight(i, scroll);
  }
  function barRect(g, pad, cls) {
    const bb = g.getBBox();
    const r = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    r.setAttribute("x", bb.x - pad / 2); r.setAttribute("y", bb.y - pad);
    r.setAttribute("width", bb.width + pad); r.setAttribute("height", bb.height + pad * 2);
    r.setAttribute("rx", 60);
    r.setAttribute("class", cls);
    g.insertBefore(r, g.firstChild);
    return r;
  }
  function highlight(i, scroll = false) {
    if (S.hlRect) { S.hlRect.remove(); S.hlRect = null; }
    S.hlIndex = i;
    const g = S.measures[i];
    if (!g) return;
    try {
      const r = barRect(g, 60, "measure-hl");
      S.hlRect = r;
      if (scroll) {
        const wrap = $("#pages-wrap");
        const rb = r.getBoundingClientRect(), wb = wrap.getBoundingClientRect();
        if (rb.top < wb.top + 40 || rb.bottom > wb.bottom - 110) {
          wrap.scrollTo({ top: wrap.scrollTop + rb.top - wb.top - wb.height * 0.28, behavior: "smooth" });
        }
      }
    } catch (e) { /* element not rendered */ }
  }
  // which bar is under the pointer? (bars are hit by their whole box, not only by their ink)
  function measureFromPoint(x, y) {
    let best = -1, bestD = Infinity;
    for (let i = 0; i < S.measures.length; i++) {
      const r = S.measures[i].getBoundingClientRect();
      if (x < r.left || x > r.right || y < r.top - 16 || y > r.bottom + 16) continue;
      const d = Math.abs(y - (r.top + r.bottom) / 2);
      if (d < bestD) { bestD = d; best = i; }
    }
    return best;
  }
  $("#pages").addEventListener("click", (e) => {
    if (e.button !== 0 || !S.times.length || (S.ed && S.ed.on)) return;
    let i = measureFromPoint(e.clientX, e.clientY);
    if (i < 0) { const g = e.target.closest && e.target.closest("g.measure"); i = g ? S.measures.indexOf(g) : -1; }
    if (i < 0 || i >= S.times.length) return;
    seekBar(i, true);
  });
  let hoverRaf = 0, hoverRect = null, hoverIdx = -1;
  $("#pages").addEventListener("mousemove", (e) => {
    if (hoverRaf) return;
    hoverRaf = requestAnimationFrame(() => {
      hoverRaf = 0;
      const i = S.times.length && !(S.ed && S.ed.on) ? measureFromPoint(e.clientX, e.clientY) : -1;
      $("#pages").classList.toggle("over-bar", i >= 0 && i < S.times.length);
      if (i === hoverIdx) return;
      if (hoverRect) { hoverRect.remove(); hoverRect = null; }
      hoverIdx = i;
      if (i >= 0 && i < S.times.length && i !== S.hlIndex) {
        try { hoverRect = barRect(S.measures[i], 60, "measure-hover"); } catch (err) { /* ignore */ }
      }
    });
  });
  S.hoverReset = () => {
    if (hoverRect) { hoverRect.remove(); hoverRect = null; }
    hoverIdx = -1;
    $("#pages").classList.remove("over-bar");
  };
  $("#pages").addEventListener("mouseleave", S.hoverReset);

  // ------------------------------------------------------------------ drawers
  function openDrawer(name) {
    const same = S.drawer === name;
    closeDrawers();
    if (same) return;
    S.drawer = name;
    $(`#drawer-${name}`).hidden = false;
    $(`#btn-${name}`).classList.add("on");
  }
  function closeDrawers() {
    S.drawer = null;
    S.reQuality = null;
    $$(".drawer").forEach((d) => (d.hidden = true));
    $("#btn-lyrics").classList.remove("on");
    $("#btn-adjust").classList.remove("on");
  }
  $("#btn-adjust").onclick = () => openDrawer("adjust");
  $("#btn-lyrics").onclick = () => openDrawer("lyrics");
  $$(".drawer [data-close]").forEach((b) => (b.onclick = closeDrawers));

  // ------------------------------------------------------------------ adjust
  const KEYS = (() => {
    const maj = ["C", "G", "D", "A", "E", "B", "F#", "Db", "Ab", "Eb", "Bb", "F"];
    const min = ["A", "E", "B", "F#", "C#", "G#", "D#", "Bb", "F", "C", "G", "D"];
    return maj.map((k) => `${k} major`).concat(min.map((k) => `${k} minor`));
  })();
  const pretty = (k) => k.replace(/b(?= |$)/, "♭").replace("#", "♯");
  function buildKeySelect() {
    $("#f-key").innerHTML = `<option value="">Automatic</option>` + KEYS.map((k) => `<option value="${k}">${pretty(k)}</option>`).join("");
  }
  const LANGS = [["", "Detect automatically"], ["en", "English"], ["es", "Spanish"], ["fr", "French"], ["de", "German"], ["it", "Italian"], ["pt", "Portuguese"], ["nl", "Dutch"], ["sv", "Swedish"], ["da", "Danish"], ["no", "Norwegian"], ["fi", "Finnish"], ["pl", "Polish"], ["cs", "Czech"], ["ru", "Russian"], ["uk", "Ukrainian"], ["tr", "Turkish"], ["el", "Greek"], ["ro", "Romanian"], ["hu", "Hungarian"], ["ar", "Arabic"], ["he", "Hebrew"], ["hi", "Hindi"], ["ja", "Japanese"], ["ko", "Korean"], ["zh", "Chinese"], ["vi", "Vietnamese"], ["th", "Thai"], ["id", "Indonesian"], ["tl", "Tagalog"]];
  function buildLanguageSelect() {
    $("#s-language").innerHTML = LANGS.map(([v, l]) => `<option value="${v}">${l}</option>`).join("");
  }
  function setSeg(sel, value) { $$(`${sel} button`).forEach((b) => b.classList.toggle("on", String(b.dataset.v) === String(value))); }

  function fillAdjust() {
    const p = S.project, o = p.options || {}, ov = p.overrides || {}, a = p.analysis || {};
    const act = document.activeElement;
    if (act !== $("#f-title")) $("#f-title").value = ov.title || p.title || "";
    if (act !== $("#f-artist")) $("#f-artist").value = ov.composer != null ? ov.composer : (p.artist || "");
    const keySel = $("#f-key");
    keySel.options[0].textContent = a.key && !ov.key ? `Automatic · ${a.key}` : "Automatic";
    keySel.value = ov.key || "";
    $("#f-transpose span").textContent = (ov.transpose > 0 ? "+" : "") + (ov.transpose || 0);
    if (act !== $("#f-bpm")) { $("#f-bpm").value = ov.bpm || ""; $("#f-bpm").placeholder = a.bpm ? String(a.bpm) : "Auto"; }
    $("#f-ts").value = ov.time_signature || "";
    $("#f-ts").options[0].textContent = a.time_signature && !ov.time_signature ? `Auto · ${a.time_signature}` : "Automatic";
    setSeg("#f-scale", ov.tempo_scale || 1);
    $("#f-baroffset span").textContent = ov.bar_offset || 0;
    setSeg("#f-layout", o.layout || "vocal_piano");
    $$("#f-layout button").forEach((b) => (b.disabled = !a.has_vocals));
    setSeg("#f-detail", o.detail || "full");
    $("#f-chords").checked = o.chords !== false;
    $("#f-pedal").checked = o.pedal !== false;
    $("#f-dynamics").checked = o.dynamics !== false;
    $("#f-consistency").checked = o.consistency !== false;
    $("#f-mix_check").checked = !!o.mix_check;
    $("#f-mixcheck-row").hidden = !a.mix_check;
    $("#f-mixcheck-help").hidden = !a.mix_check || !!o.mix_check;
    setSeg("#f-paper", o.paper || "letter");
    $("#f-source").value = o.source_mode || "auto";
    setSeg("#f-quality", S.reQuality || projectQuality(o));
    const q = a.quality;
    $("#f-quality-used").textContent = q ? `Last analysed at ${q.label}: ${(q.models || []).join(" · ")}` : "";
    $("#f-edits").hidden = !p.edited || !!p.blank;
    // a sheet written from scratch has no recording to analyse
    $$("#drawer-adjust .rec-only").forEach((el) => (el.hidden = !!p.blank));
    if (p.blank) {
      keySel.options[0].textContent = a.key ? `As written · ${a.key}` : "As written";
      $("#f-ts").options[0].textContent = a.time_signature ? `As written · ${a.time_signature}` : "As written";
      $$("#f-layout button").forEach((b) => (b.disabled = !a.voice_staff));
    }
  }
  $("#btn-revert").onclick = async () => {
    if (!S.project) return;
    const ok = await confirmDialog("Revert to the transcription?", "Your hand corrections to this sheet are replaced by the automatic transcription. You can undo this in the editor.", "Revert");
    if (!ok) return;
    try {
      const res = await api(`/api/project/${S.project.id}/reset_edits`, {});
      if (S.ed) S.ed.doc = res.doc;
      S.pagesVersion = -2;
      await loadProject(S.project.id);
      await refresh();
      toast("Back to the transcription", "Press Ctrl+Z in the editor to bring your edits back.", { kind: "ok" });
    } catch (e) { toastError(e); }
  };

  let applyTimer = 0;
  function queueSettings(change, delay = 0) {
    for (const k of ["options", "overrides"]) {
      if (change[k]) S.pendingSettings[k] = { ...(S.pendingSettings[k] || {}), ...change[k] };
    }
    clearTimeout(applyTimer);
    applyTimer = setTimeout(flushSettings, delay);
  }
  async function flushSettings() {
    const body = S.pendingSettings;
    S.pendingSettings = {};
    if (!S.project || (!body.options && !body.overrides)) return;
    await applySettings(body);
  }
  async function applySettings(body) {
    const pid = S.project && S.project.id;
    if (!pid) return;
    S.applying = true;
    $("#pages-busy").hidden = false;
    $("#pages-busy-text").textContent = "Updating sheet…";
    $("#pages").classList.add("dim");
    try {
      // optimistic local update so the controls stay in sync
      S.project.options = { ...(S.project.options || {}), ...(body.options || {}) };
      S.project.overrides = { ...(S.project.overrides || {}), ...(body.overrides || {}) };
      fillAdjust();
      let res = await api(`/api/project/${pid}/settings`, body);
      if (res.needs_confirm === "discard_edits") {
        const ok = await confirmDialog("Replace your edits?",
          body.reprocess ? "Re-analysing transcribes the song again, so the notes you corrected by hand are replaced. You can undo this in the editor."
            : "This setting rebuilds the rhythm of the sheet from the recording, so the notes you corrected by hand are replaced. You can undo this in the editor.",
          body.reprocess ? "Re-analyse" : "Replace edits");
        if (!ok) { await loadProject(pid); return; }
        res = await api(`/api/project/${pid}/settings`, { ...body, discard_edits: true });
      }
      if (res.queued) { toast("Re-analysing the song", "This takes about as long as the first time."); await refresh(); return; }
      if (res.doc && S.ed) S.ed.doc = res.doc;
      S.pagesVersion = -2;
      await loadProject(pid);
      await refresh();
    } catch (e) {
      toastError(e);
    } finally {
      S.applying = false;
      $("#pages-busy").hidden = true;
      $("#pages").classList.remove("dim");
    }
  }

  $("#f-title").addEventListener("change", (e) => queueSettings({ overrides: { title: e.target.value.trim() || null } }));
  $("#f-artist").addEventListener("change", (e) => queueSettings({ overrides: { composer: e.target.value.trim() } }));
  $("#f-key").addEventListener("change", (e) => queueSettings({ overrides: { key: e.target.value || null } }));
  $("#f-transpose").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    const cur = (S.project.overrides || {}).transpose || 0;
    const v = clamp(cur + (+b.dataset.d), -12, 12);
    $("#f-transpose span").textContent = (v > 0 ? "+" : "") + v;
    queueSettings({ overrides: { transpose: v || null } }, 350);
  });
  $("#f-bpm").addEventListener("change", (e) => {
    const v = parseFloat(e.target.value);
    queueSettings({ overrides: { bpm: isFinite(v) && v >= 20 && v <= 300 ? Math.round(v) : null } });
  });
  $("#f-bpm-auto").onclick = () => { $("#f-bpm").value = ""; queueSettings({ overrides: { bpm: null } }); };
  $("#f-ts").addEventListener("change", (e) => queueSettings({ overrides: { time_signature: e.target.value || null } }));
  $("#f-scale").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    setSeg("#f-scale", b.dataset.v);
    queueSettings({ overrides: { tempo_scale: b.dataset.v === "1" ? null : parseFloat(b.dataset.v), bar_offset: null } });
  });
  $("#f-baroffset").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    const cur = (S.project.overrides || {}).bar_offset || 0;
    const v = clamp(cur + (+b.dataset.d), -11, 11);
    $("#f-baroffset span").textContent = v;
    queueSettings({ overrides: { bar_offset: v || null } }, 350);
  });
  for (const [sel, key] of [["#f-layout", "layout"], ["#f-detail", "detail"], ["#f-paper", "paper"]]) {
    $(sel).addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b || b.disabled) return;
      setSeg(sel, b.dataset.v);
      queueSettings({ options: { [key]: b.dataset.v } });
    });
  }
  for (const key of ["chords", "pedal", "dynamics", "consistency", "mix_check"]) {
    $(`#f-${key}`).addEventListener("change", (e) => queueSettings({ options: { [key]: e.target.checked } }));
  }
  $("#f-quality").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    S.reQuality = b.dataset.v;
    setSeg("#f-quality", b.dataset.v);
  });
  $("#btn-reanalyse").onclick = async () => {
    const q = S.reQuality || projectQuality(S.project.options || {});
    const pack = q !== "fast" && S.state.engine.packs ? S.state.engine.packs[q] : null;
    const extra = pack && !pack.ready ? ` The ${QUALITY_LABEL[q]} setting first downloads ${fmtBytes(pack.bytes)} of extra models (one time only).` : "";
    const ok = await confirmDialog("Re-analyse this song?", `Keyscribe will separate and transcribe the audio again at ${QUALITY_LABEL[q]} accuracy. Your title, key and other adjustments are kept.${extra}`, "Re-analyse");
    if (!ok) return;
    closeDrawers();
    S.reQuality = null;
    await applySettings({ options: { source_mode: $("#f-source").value, quality: q }, reprocess: true });
  };

  // ------------------------------------------------------------------ lyrics
  function fillLyrics() {
    const p = S.project, a = p.analysis || {};
    let status;
    if (!a.has_vocals) status = `${icon("mic-off")}<span>No singing was detected in this song.</span>`;
    else if (a.lyrics_source === "user") status = `${icon("check")}<span>Your lyrics, matched to the singing.</span>`;
    else if (a.lyrics_source === "auto" && (p.lyrics_text || "").trim()) status = `${icon("sparkle")}<span>Detected automatically${a.language ? " · " + esc(langName(a.language)) : ""}. Edit or replace them below.</span>`;
    else status = `${icon("alert")}<span>No words could be recognised. Paste the lyrics to add them.</span>`;
    $("#lyr-status").innerHTML = status;
    const ta = $("#lyr-text");
    if (document.activeElement !== ta) ta.value = p.lyrics_text || "";
    const off = !a.has_vocals;
    ta.disabled = off;
    $("#btn-lyr-apply").disabled = off;
    $("#btn-lyr-auto").disabled = off;
  }
  const langName = (c) => (LANGS.find((l) => l[0] === c) || [c, c.toUpperCase()])[1];
  async function sendLyrics(text) {
    try {
      const res = await api(`/api/project/${S.project.id}/lyrics`, { text });
      S.lyricsJob = res.job;
      $("#lyr-progress").hidden = false;
      await refresh();
    } catch (e) { toastError(e); }
  }
  $("#btn-lyr-apply").onclick = () => {
    const t = $("#lyr-text").value.trim();
    if (!t) { toast("Paste some lyrics first", "Or click “Detect lyrics automatically”."); return; }
    sendLyrics(t);
  };
  $("#btn-lyr-auto").onclick = () => sendLyrics("");

  // ------------------------------------------------------------------ export
  $("#btn-export").onclick = (e) => { e.stopPropagation(); $("#export-menu").hidden = !$("#export-menu").hidden; };
  document.addEventListener("click", (e) => { if (!e.target.closest(".menu-wrap")) $("#export-menu").hidden = true; });
  $("#export-menu").addEventListener("click", async (e) => {
    const b = e.target.closest("button"); if (!b) return;
    $("#export-menu").hidden = true;
    await doExport(b.dataset.kind, !!b.dataset.saveas);
  });
  async function doExport(kind, saveAs = false) {
    if (!S.project) return;
    let dest;
    const title = ((S.project.overrides || {}).title || S.project.title || "Sheet").replace(/[<>:"/\\|?*]/g, " ").trim();
    if (saveAs) {
      const n = await waitNative(1000);
      if (!n) { toast("Save as… needs the desktop app"); return; }
      const ext = { pdf: "pdf", musicxml: "musicxml", midi: "mid", midi_perf: "mid" }[kind] || "pdf";
      dest = await n.save_file(`${title}.${ext}`, kind);
      if (!dest) return;
    }
    const t = toast("Exporting…", labelFor(kind), { timeout: 0 });
    try {
      const res = await api(`/api/project/${S.project.id}/export`, { kind, dest });
      t.remove();
      const acts = [];
      if (S.state.native) {
        if (kind !== "stems") acts.push({ label: "Open", run: () => api("/api/open-path", { path: res.path }).catch(toastError) });
        acts.push({ label: "Show in folder", run: () => api("/api/reveal", { path: res.path }).catch(toastError) });
      }
      toast(`Saved ${res.name}`, res.path, { kind: "ok", actions: acts, timeout: 9000 });
    } catch (e) { t.remove(); toastError(e); }
  }
  const labelFor = (k) => ({ pdf: "PDF sheet music", musicxml: "MusicXML", midi: "MIDI", midi_perf: "MIDI performance", stems: "Audio stems" }[k] || k);

  // ------------------------------------------------------------------ settings
  function openSettings() {
    const st = S.state; if (!st) return;
    const s = st.settings;
    $("#s-export-dir").textContent = st.export_dir;
    setSeg("#s-paper", s.paper); setSeg("#s-layout", s.layout); setSeg("#s-detail", s.detail);
    setSeg("#s-device", s.device); setSeg("#s-theme", s.theme);
    $("#s-chords").checked = s.chords; $("#s-pedal").checked = s.pedal; $("#s-dynamics").checked = s.dynamics;
    $("#s-language").value = s.language || "";
    const g = st.gpu || {};
    $("#s-gpu-line").textContent = g.nvidia ? `${g.name} · ${g.vram_gb} GB` : "No NVIDIA GPU detected — using the CPU";
    $("#s-engine-line").textContent = st.engine.ready ? (st.engine.variant === "cpu" ? "Installed (CPU)" : `Installed (${(st.engine.variant || "CUDA").toUpperCase()})`) : "Not installed";
    renderQuality();
    $("#settings-modal").hidden = false;
  }
  function renderQuality() {
    const st = S.state; if (!st || !st.quality) return;
    const auto = st.settings.quality === "auto" || !st.settings.quality;
    const cur = resolvedQuality(st.settings.quality);
    setSeg("#s-quality", cur);
    $("#s-quality-desc").textContent = QUALITY_DESC[cur] + (auto && cur === st.quality.auto ? " Recommended for this PC." : "");
    const box = $("#s-quality-status"), bar = $("#s-quality-bar"), dl = $("#s-quality-dl");
    const pj = packJob();
    const pack = cur === "fast" ? null : (st.engine.packs || {})[cur];
    box.classList.remove("ok");
    bar.hidden = true; dl.hidden = true;
    box.querySelector("use").setAttribute("href", pack && pack.ready && !pj ? "#i-check" : "#i-download");
    if (pj) {
      box.hidden = false;
      const pct = Math.round(pj.progress * 100);
      $("#s-quality-text").textContent = pj.status === "running" ? `Downloading ${QUALITY_LABEL[pj.pack] || ""}-quality models… ${pct}%` : "Download queued…";
      bar.hidden = false; bar.firstElementChild.style.width = pct + "%";
    } else if (!pack || !st.engine.ready) {
      box.hidden = true;
    } else if (pack.ready) {
      box.hidden = false; box.classList.add("ok");
      $("#s-quality-text").textContent = `Extra models installed (${fmtBytes(pack.total_bytes)}).`;
    } else {
      box.hidden = false;
      $("#s-quality-text").textContent = `Needs a one-time ${fmtBytes(pack.bytes)} download. It starts by itself before the next song.`;
      dl.hidden = false;
    }
  }
  $("#s-quality").addEventListener("click", async (e) => {
    const b = e.target.closest("button"); if (!b) return;
    setSeg("#s-quality", b.dataset.v);
    await saveSetting({ quality: b.dataset.v });
    await refresh();
    renderQuality();
  });
  $("#s-quality-dl").onclick = async () => {
    try { await api("/api/models/download", { pack: resolvedQuality(S.state.settings.quality) }); await refresh(); renderQuality(); } catch (e) { toastError(e); }
  };
  async function saveSetting(obj) {
    try {
      const res = await api("/api/settings", obj);
      S.state.settings = res.settings;
      S.state.export_dir = res.export_dir;
      $("#s-export-dir").textContent = res.export_dir;
      if (obj.theme) applyTheme(obj.theme);
    } catch (e) { toastError(e); }
  }
  $("#btn-settings").onclick = openSettings;
  $$("#settings-modal [data-close]").forEach((b) => (b.onclick = () => ($("#settings-modal").hidden = true)));
  $("#settings-modal").addEventListener("click", (e) => { if (e.target.id === "settings-modal") e.target.hidden = true; });
  for (const [sel, key] of [["#s-paper", "paper"], ["#s-layout", "layout"], ["#s-detail", "detail"], ["#s-device", "device"], ["#s-theme", "theme"]]) {
    $(sel).addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      setSeg(sel, b.dataset.v);
      saveSetting({ [key]: b.dataset.v });
    });
  }
  for (const key of ["chords", "pedal", "dynamics"]) $(`#s-${key}`).addEventListener("change", (e) => saveSetting({ [key]: e.target.checked }));
  $("#s-language").addEventListener("change", (e) => saveSetting({ language: e.target.value || null }));
  $("#s-export-change").onclick = async () => {
    const n = await waitNative(1000);
    if (!n) { toast("Folder picker needs the desktop app"); return; }
    const f = await n.pick_folder(S.state.export_dir);
    if (f) saveSetting({ export_dir: f });
  };
  $("#s-engine-repair").onclick = async () => {
    const ok = await confirmDialog("Repair the AI engine?", "Keyscribe will check its AI components and download anything that is missing or damaged.", "Repair");
    if (!ok) return;
    $("#settings-modal").hidden = true;
    try { await api("/api/setup/start", { repair: true }); await refresh(); } catch (e) { toastError(e); }
  };

  // ------------------------------------------------------------------ keyboard
  document.addEventListener("keydown", (e) => {
    if (e.key === "F5" || ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "r")) { e.preventDefault(); return; }
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement && document.activeElement.tagName);
    if (e.key === "Escape") {
      if (!$("#settings-modal").hidden) { $("#settings-modal").hidden = true; return; }
      if (!$("#export-menu").hidden) { $("#export-menu").hidden = true; return; }
      if (S.drawer) { closeDrawers(); return; }
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "o") { e.preventDefault(); chooseFiles(); return; }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "n" && !(S.ed && S.ed.on)) { e.preventDefault(); newSheetDialog(); return; }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "p") { e.preventDefault(); if (S.view === "sheet") doExport("pdf"); return; }
    if (S.view !== "sheet" || typing) return;
    if (S.ed && S.ed.on && S.ed.key && S.ed.key(e)) return;
    if (e.key.toLowerCase() === "e" && !e.ctrlKey && !e.metaKey && !e.altKey && S.ed && S.ed.toggle) { e.preventDefault(); S.ed.toggle(true); return; }
    if (e.code === "Space") { e.preventDefault(); togglePlay(); }
    else if (e.key === "ArrowLeft" && !e.ctrlKey && !e.metaKey) { e.preventDefault(); if (e.shiftKey) seek(audio.currentTime - 5); else stepBar(-1); }
    else if (e.key === "ArrowRight" && !e.ctrlKey && !e.metaKey) { e.preventDefault(); if (e.shiftKey) seek(audio.currentTime + 5); else stepBar(1); }
    else if (e.key === "Home") { e.preventDefault(); seek(0); }
    else if ((e.ctrlKey || e.metaKey) && (e.key === "=" || e.key === "+")) { e.preventDefault(); zoomStep(1); }
    else if ((e.ctrlKey || e.metaKey) && e.key === "-") { e.preventDefault(); zoomStep(-1); }
    else if ((e.ctrlKey || e.metaKey) && (e.key.toLowerCase() === "p" || e.key.toLowerCase() === "e")) { e.preventDefault(); doExport("pdf"); }
  });
  window.addEventListener("contextmenu", (e) => { if (!/^(INPUT|TEXTAREA)$/.test(e.target.tagName)) e.preventDefault(); });

  // expose a tiny hook for automated UI tests
  window.__ks = { S, select, refresh, openPaths };
  // what the sheet editor (editor.js) needs from the app
  window.KS = { S, $, $$, api, toast, toastError, confirmDialog, esc, icon, clamp, fmtTime, loadProject, refresh, audio,
    seek, togglePlay, closeDrawers, applySettings };

  poll();
})();
