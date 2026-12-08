/* Keyscribe sheet editor: select, drag, add and delete everything on the sheet.
 *
 * The sheet is drawn by Verovio from the score doc (music/score.py). Every element in the SVG
 * carries the id of its doc element (notes "n12" or "n12~3/2" for a tied continuation, rests
 * "r_rh1_9/2" = staff, voice, position), so a click maps straight back to the doc. Edits are sent
 * to the backend as small operations; it validates them, saves, re-engraves and returns the new doc.
 */
(() => {
  "use strict";
  const K = window.KS;
  if (!K) return;
  const { S, $, $$, api, toast, toastError, esc, clamp } = K;

  // ---------------------------------------------------------------- positions (quarter notes)
  const GRID = 24;
  const gcd = (a, b) => (b ? gcd(b, a % b) : Math.abs(a));
  const fr = (s) => {
    if (typeof s === "number") return s;
    const t = String(s);
    const i = t.indexOf("/");
    return i < 0 ? +t : +t.slice(0, i) / +t.slice(i + 1);
  };
  const fs = (x) => {
    let n = Math.round(x * GRID), d = GRID;
    const g = gcd(n, d) || 1;
    n /= g; d /= g;
    return d === 1 ? String(n) : `${n}/${d}`;
  };
  const near = (a, b) => Math.abs(a - b) < 1e-6;
  const posFromId = (s) => fr(String(s).replace("-", "/"));

  // ---------------------------------------------------------------- the doc (mirrors music/score.py)
  const isCompound = (n, d) => d === 8 && n % 3 === 0 && n > 3;
  const barLen = (n, d) => (4 * n) / d;
  const beatLen = (n, d) => (isCompound(n, d) ? 1.5 : 4 / d);
  const changes = (doc, type) => (doc.changes || []).filter((c) => c.type === type).sort((a, b) => fr(a.at) - fr(b.at));
  function measures(doc) {
    const total = fr(doc.total), pickup = fr(doc.pickup || 0);
    let num = +doc.time.num, den = +doc.time.den;
    const tch = changes(doc, "time").map((c) => [fr(c.at), +c.num, +c.den]);
    const out = [];
    let pos = 0;
    if (pickup > 0) { out.push({ start: 0, end: pickup, num, den }); pos = pickup; }
    let guard = 0;
    while (pos < total - 1e-9 && guard++ < 20000) {
      while (tch.length && tch[0][0] <= pos + 1e-9) { [, num, den] = tch.shift(); }
      const len = barLen(num, den);
      out.push({ start: pos, end: pos + len, num, den });
      pos += len;
    }
    return out;
  }
  function measureIndexAt(pos) {
    const ms = E.meas;
    for (let i = 0; i < ms.length; i++) if (ms[i].start <= pos + 1e-9 && pos < ms[i].end - 1e-9) return i;
    return ms.length - 1;
  }
  function keyAt(pos) {
    let f = +E.doc.key.fifths, m = E.doc.key.mode || "major";
    for (const c of changes(E.doc, "key")) if (fr(c.at) <= pos + 1e-9) { f = +c.fifths; m = c.mode || "major"; }
    return [f, m];
  }
  function clefAt(staff, pos) {
    let c = (E.doc.clefs || {})[staff] || (staff === "lh" ? "F4" : "G2");
    for (const x of changes(E.doc, "clef")) if (x.staff === staff && fr(x.at) <= pos + 1e-9) c = x.clef;
    return c;
  }
  function ottavaAt(staff, pos) {
    for (const o of E.doc.ottavas || []) if (o.staff === staff && fr(o.start) <= pos + 1e-9 && pos < fr(o.end) - 1e-9) return +o.shift;
    return 0;
  }

  // ---------------------------------------------------------------- pitch spelling (mirrors theory.spell)
  const STEP_PC = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
  const LETTERS = "CDEFGAB";
  const LOF = ["F", "C", "G", "D", "A", "E", "B"];
  function spell(midi, fifths, mode) {
    const pc = ((midi % 12) + 12) % 12;
    const center = fifths + (mode === "minor" ? 3.5 : 2.0);
    let best = null;
    for (let p = -15; p < 20; p++) {
      if ((((p * 7) % 12) + 12) % 12 !== pc) continue;
      const letter = LOF[(((p + 1) % 7) + 7) % 7];
      const alter = Math.floor((p + 1) / 7);
      if (Math.abs(alter) > 1) continue;
      const diatonic = fifths - 1 <= p && p <= fifths + 5;
      let dist = Math.abs(p - center) - (diatonic ? 10 : 0);
      if (["C-1", "F-1", "E1", "B1"].includes(letter + alter) && !diatonic) dist += 1.5;
      if (mode === "major" && !diatonic) dist += alter > 0 ? 0.01 : 0;
      if (!best || dist < best[0]) best = [dist, letter, alter];
    }
    const [, step, alter] = best;
    return { step, alter, octave: Math.floor((midi - alter) / 12) - 1 };
  }
  function spelled(n) {
    if (n.spell) {
      const alter = +n.spell.alter || 0;
      return { step: n.spell.step, alter, octave: Math.floor((n.pitch - alter - STEP_PC[n.spell.step]) / 12) - 1 };
    }
    const [f, m] = keyAt(fr(n.on));
    return spell(n.pitch, f, m);
  }
  const ACC = { "-2": "𝄫", "-1": "♭", 0: "", 1: "♯", 2: "𝄪" };
  const nameOf = (n) => { const s = spelled(n); return `${s.step}${ACC[s.alter] || ""}${s.octave}`; };
  function keyAlters(fifths) {
    const a = { C: 0, D: 0, E: 0, F: 0, G: 0, A: 0, B: 0 };
    if (fifths > 0) for (const l of LOF.slice(0, fifths)) a[l] = 1;
    if (fifths < 0) for (const l of LOF.slice(7 + fifths)) a[l] = -1;
    return a;
  }
  // diatonic number: octave * 7 + letter index (C4 = 28)
  const dnOf = (step, octave) => octave * 7 + LETTERS.indexOf(step);
  function pitchOfDn(dn, fifths) {
    const letter = LETTERS[((dn % 7) + 7) % 7], octave = Math.floor(dn / 7);
    return 12 * (octave + 1) + STEP_PC[letter] + keyAlters(fifths)[letter];
  }
  const CLEF_TOP = { G2: dnOf("F", 5), F4: dnOf("A", 3), "G2-8": dnOf("F", 4), C3: dnOf("G", 4), C4: dnOf("E", 4) };
  function diatonicShift(n, k) {
    const s = spelled(n);
    const [f] = keyAt(fr(n.on));
    return pitchOfDn(dnOf(s.step, s.octave) + k, f);
  }
  const DUR_NAMES = { 4: "whole", 3: "dotted half", 2: "half", 1.5: "dotted quarter", 1: "quarter", 0.75: "dotted eighth",
    0.5: "eighth", 0.375: "dotted 16th", 0.25: "16th", 0.125: "32nd", [2 / 3]: "triplet quarter", [1 / 3]: "triplet eighth",
    [1 / 6]: "triplet 16th", 6: "dotted whole" };
  const durName = (d) => {
    for (const [k, v] of Object.entries(DUR_NAMES)) if (near(+k, d)) return v;
    return `${fs(d)} beat${d > 1 ? "s" : ""}`;
  };
  const STAFF_NAME = { vocal: "voice", rh: "right hand", lh: "left hand" };

  // ---------------------------------------------------------------- state
  const E = S.ed = {
    on: false, doc: null, meas: [], byId: new Map(), sel: [], mode: "select", dur: 1, dot: false, trip: false,
    rest: false, voice: 1, busy: false, pending: [], clip: null, cursor: null, map: new Map(), canUndo: false, canRedo: false,
  };
  const pid = () => S.project && S.project.id;
  const kindOf = (id) => (id === "tempo" ? "tempo" : id.startsWith("r_") ? "rest" :
    { n: "notes", c: "chords", d: "dynamics", h: "hairpins", p: "pedals", s: "slurs", o: "ottavas", t: "texts", x: "changes", b: "barlines", e: "endings", k: "breaks" }[id[0]]);
  const noteOf = (id) => E.byId.get(id);
  const selNotes = () => E.sel.filter((id) => kindOf(id) === "notes").map(noteOf).filter(Boolean);
  const inputDur = () => E.dur * (E.dot ? 1.5 : 1) * (E.trip ? 2 / 3 : 1);

  function setDoc(doc) {
    E.doc = doc;
    E.meas = measures(doc);
    E.byId = new Map();
    for (const kind of ["notes", "chords", "dynamics", "hairpins", "pedals", "slurs", "ottavas", "texts", "changes", "barlines", "endings", "breaks"]) {
      for (const e of doc[kind] || []) E.byId.set(e.id, e);
    }
    E.sel = E.sel.filter((id) => id.startsWith("r_") || id === "tempo" || E.byId.has(id));
  }
  function staffNames() {
    const a = (S.project && S.project.analysis) || {};
    return a.has_vocal_staff ? ["vocal", "rh", "lh"] : ["rh", "lh"];
  }
  function parseRest(id) {
    const m = /^r_(vocal|rh|lh)(\d)_(.+)$/.exec(id);
    return m ? { staff: m[1], voice: +m[2] >= 5 ? +m[2] - 4 : +m[2], on: posFromId(m[3]) } : null;
  }
  // position of an item for anchoring (notes, rests, other elements)
  function itemPos(id) {
    if (id.startsWith("r_")) { const r = parseRest(id); return r ? { staff: r.staff, on: r.on, end: r.on } : null; }
    const e = E.byId.get(id);
    if (!e) return null;
    if (e.pitch !== undefined) return { staff: e.staff, on: fr(e.on), end: fr(e.on) + fr(e.dur), voice: e.voice };
    if (e.at !== undefined) return { staff: e.staff || "rh", on: fr(e.at), end: fr(e.at) };
    if (e.start !== undefined) return { staff: e.staff || "lh", on: fr(e.start), end: fr(e.end) };
    if (e.from) { const a = noteOf(e.from), b = noteOf(e.to); return a && b ? { staff: a.staff, on: fr(a.on), end: fr(b.on) } : null; }
    return null;
  }
  function selSpan() {
    let on = Infinity, end = -Infinity, staff = null, voice = 1;
    for (const id of E.sel) {
      const p = itemPos(id);
      if (!p) continue;
      if (p.on < on) { on = p.on; staff = p.staff; voice = p.voice || 1; }
      end = Math.max(end, p.end, p.on);
    }
    return isFinite(on) ? { on, end, staff, voice } : null;
  }

  // ---------------------------------------------------------------- SVG <-> doc
  const SELECTABLE = new Set(["note", "rest", "harm", "dynam", "dir", "reh", "hairpin", "slur", "pedal", "octave", "tempo",
    "fing", "trill", "mordent", "turn", "arpeg", "fermata"]);
  // Verovio's class comes first; the editor adds ks-sel / ks-hover after it
  const cls0 = (g) => (g.getAttribute("class") || "").split(" ")[0];
  function baseOf(g) {
    const cls = cls0(g);
    if (!SELECTABLE.has(cls) || !g.id) return null;
    const id = g.id;
    if (cls === "note") return id.split("~")[0];
    if (cls === "rest") return id.startsWith("r_") ? id : null;
    if (cls === "tempo") return id === "tempo" ? "tempo" : null;
    if (["pedal", "fing", "trill", "mordent", "turn", "arpeg", "fermata"].includes(cls)) return id.includes(":") ? id.split(":")[0] : null;
    return E.byId.has(id) ? id : null;
  }
  function indexSvg() {
    E.map = new Map();
    for (const g of $$("#pages svg g[id]")) {
      const b = baseOf(g);
      if (!b) continue;
      if (!E.map.has(b)) E.map.set(b, []);
      E.map.get(b).push(g);
    }
  }
  function hitItem(target) {
    let g = target && target.closest ? target.closest("g") : null;
    while (g && g.tagName === "g") {
      const cls = cls0(g);
      if (cls === "artic" || cls === "accid" || cls === "stem" || cls === "dots" || cls === "flag") {
        const n = g.closest("g.note") || (g.closest("g.chord") && g.closest("g.chord").querySelector("g.note"));
        if (n) return { id: baseOf(n), g: n };
      }
      const b = baseOf(g);
      if (b) return { id: b, g };
      if (cls === "measure" || cls === "system" || cls === "page-margin") break;
      g = g.parentElement && g.parentElement.closest ? g.parentElement.closest("g") : null;
    }
    return null;
  }
  // the nearest selectable element to a point (noteheads are small: forgive a near miss)
  function nearestItem(cx, cy, radius = 9, notesOnly = false) {
    let best = null;
    const sel = notesOnly ? "g.note" : "g.note, g.rest, g.harm, g.dynam, g.dir, g.reh, g.hairpin, g.slur, g.pedal, g.octave, g.tempo, g.fing, g.trill, g.mordent, g.turn, g.fermata";
    for (const mg of S.measures || []) {
      const r = mg.getBoundingClientRect();
      if (cx < r.left - 40 || cx > r.right + 40 || cy < r.top - 80 || cy > r.bottom + 80) continue;
      for (const g of mg.querySelectorAll(sel)) {
        const id = baseOf(g);
        if (!id) continue;
        const b = g.getBoundingClientRect();
        const dx = Math.max(b.left - cx, 0, cx - b.right), dy = Math.max(b.top - cy, 0, cy - b.bottom);
        // notes: measure to the notehead (the bottom or top of the box, away from the stem)
        let d = Math.hypot(dx, dy);
        if (g.classList.contains("note")) {
          const head = g.querySelector("g.notehead, use") || g;
          const hb = head.getBoundingClientRect();
          d = Math.min(d + 2, Math.hypot(Math.max(hb.left - cx, 0, cx - hb.right), Math.max(hb.top - cy, 0, cy - hb.bottom)) * 0.8);
        }
        if (d <= radius && (!best || d < best.d)) best = { d, id, g };
      }
    }
    return best;
  }
  // what the pointer is on: a note wins over markings drawn on top of it
  function pickItem(e) {
    const direct = hitItem(e.target);
    if (direct && (kindOf(direct.id) === "notes" || direct.id.startsWith("r_"))) return direct;
    return nearestItem(e.clientX, e.clientY, 6, true) || direct || nearestItem(e.clientX, e.clientY);
  }
  function paint() {
    for (const g of $$("#pages svg .ks-sel")) g.classList.remove("ks-sel");
    for (const id of E.sel) for (const g of E.map.get(id) || []) g.classList.add("ks-sel");
    status();
    tools();
  }
  function select(ids, add = false) {
    if (!add) E.sel = [];
    for (const id of ids) {
      const i = E.sel.indexOf(id);
      if (add && i >= 0) E.sel.splice(i, 1); else if (i < 0) E.sel.push(id);
    }
    paint();
  }

  // geometry
  const toLocal = (el, x, y) => { const m = el.getScreenCTM(); return m ? new DOMPoint(x, y).matrixTransform(m.inverse()) : null; };
  const toClient = (el, x, y) => { const m = el.getScreenCTM(); return m ? new DOMPoint(x, y).matrixTransform(m) : null; };
  function staffLines(staffG) {
    const ys = [];
    let x1 = 0, x2 = 0;
    for (const p of staffG.children) {
      if (p.tagName !== "path") continue;
      const m = /M\s*([\d.]+)\s+([\d.]+)\s*L\s*([\d.]+)/.exec(p.getAttribute("d") || "");
      if (m) { ys.push(+m[2]); x1 = +m[1]; x2 = +m[3]; }
    }
    ys.sort((a, b) => a - b);
    return ys.length >= 5 ? { top: ys[0], step: (ys[ys.length - 1] - ys[0]) / 8, x1, x2 } : null;
  }
  // the staff (and measure) under a point, with enough room above and below for ledger lines
  function staffAt(cx, cy) {
    let best = null;
    for (const mg of S.measures || []) {
      const r = mg.getBoundingClientRect();
      if (cx < r.left - 2 || cx > r.right + 2 || cy < r.top - 140 || cy > r.bottom + 140) continue;
      for (const sg of mg.querySelectorAll(":scope > g.staff")) {
        const L = staffLines(sg);
        if (!L) continue;
        const p = toLocal(sg, cx, cy);
        if (!p || p.x < L.x1 - 20 || p.x > L.x2 + 20) continue;
        const mid = L.top + 4 * L.step, d = Math.abs(p.y - mid);
        if (d > 10 * L.step) continue;
        if (!best || d < best.d) best = { d, mg, sg, L, p };
      }
    }
    if (!best) return null;
    const mi = S.measures.indexOf(best.mg);
    const n = +best.sg.getAttribute("data-n");
    return { ...best, mi, staff: staffNames()[n - 1] || "rh" };
  }
  // x (local to the measure) <-> position in quarter notes, from the notes and rests drawn there
  function anchors(mg, mi) {
    const m = E.meas[mi];
    if (!m) return [];
    const pts = new Map();
    for (const g of mg.querySelectorAll("g.note, g.rest")) {
      let on = null;
      if (g.classList.contains("rest")) { const r = parseRest(g.id); if (r) on = r.on; }
      else if (g.id.includes("~")) on = posFromId(g.id.split("~")[1]);
      else { const n = noteOf(g.id); if (n) on = fr(n.on); }
      if (on === null) continue;
      let bb;
      try { bb = g.getBBox(); } catch (e) { continue; }
      const k = Math.round(on * GRID);
      if (!pts.has(k) || bb.x < pts.get(k)[1]) pts.set(k, [on, bb.x]);
    }
    const sg = mg.querySelector(":scope > g.staff");
    const L = sg && staffLines(sg);
    const out = [...pts.values()].sort((a, b) => a[0] - b[0]);
    if (L) {
      // an empty bar: the music starts after the clef, key and time signature (if the bar shows them)
      let free = L.x1;
      for (const g of mg.querySelectorAll("g.clef, g.keySig, g.meterSig")) {
        try { const bb = g.getBBox(); if (bb.width && bb.x + bb.width > free && bb.x < L.x1 + 0.6 * (L.x2 - L.x1)) free = bb.x + bb.width; } catch (e) { /* not drawn */ }
      }
      const x0 = free + 0.05 * (L.x2 - free);
      if (!out.length || out[0][0] > m.start + 1e-6) out.unshift([m.start, out.length ? Math.min(out[0][1] - 60, x0) : x0]);
      out.push([m.end, L.x2 - 40]);
    }
    return out;
  }
  function interp(pts, v, from, to) {
    if (!pts.length) return null;
    if (v <= pts[0][from]) return pts[0][to];
    for (let i = 1; i < pts.length; i++) {
      const a = pts[i - 1], b = pts[i];
      if (v <= b[from]) return b[from] === a[from] ? a[to] : a[to] + ((v - a[from]) * (b[to] - a[to])) / (b[from] - a[from]);
    }
    return pts[pts.length - 1][to];
  }
  // what a pointer position means on the staff: pitch (written + sounding) and snapped position
  function placeAt(cx, cy, step) {
    const st = staffAt(cx, cy);
    if (!st || st.mi < 0) return null;
    const m = E.meas[st.mi];
    const pts = anchors(st.mg, st.mi);
    const pm = toLocal(st.mg, cx, cy);
    let q = interp(pts, pm.x, 1, 0);
    if (q === null) q = m.start;
    q = clamp(m.start + Math.floor((q - m.start) / step + 0.5) * step, m.start, m.end - step);
    const k = Math.round((st.p.y - st.L.top) / st.L.step);
    const top = CLEF_TOP[clefAt(st.staff, q)] ?? CLEF_TOP.G2;
    const [f] = keyAt(q);
    const sounding = pitchOfDn(top - k, f) + 12 * Math.sign(ottavaAt(st.staff, q)) * (Math.abs(ottavaAt(st.staff, q)) === 15 ? 2 : 1);
    const x = interp(pts, q, 0, 1);
    const pc = toClient(st.sg, x, st.L.top + k * st.L.step);
    return { ...st, q, k, pitch: clamp(sounding, 21, 108), cx: pc ? pc.x : cx, cy: pc ? pc.y : cy };
  }

  // ---------------------------------------------------------------- sending edits
  async function send(ops, { selectCreated = false, keepSel = true } = {}) {
    if (!ops.length || !pid()) return null;
    if (E.busy) { E.pending.push({ ops, selectCreated }); return null; }
    E.busy = true;
    status("Updating the sheet…");
    let res = null;
    try {
      res = await api(`/api/project/${pid()}/edit`, { ops });
      afterEdit(res, selectCreated ? res.created : keepSel ? E.sel : []);
    } catch (e) {
      toastError(e);
    } finally {
      E.busy = false;
    }
    await K.loadProject(pid());
    if (E.pending.length) {
      const next = E.pending.splice(0);
      const allOps = next.flatMap((x) => x.ops);
      await send(allOps, { selectCreated: next.some((x) => x.selectCreated) });
    } else status();
    return res;
  }
  function afterEdit(res, sel) {
    if (!res) return;
    if (res.doc) setDoc(res.doc);
    E.canUndo = !!res.can_undo; E.canRedo = !!res.can_redo;
    if (S.project) { S.project.edited = res.edited; }
    E.sel = (sel || []).filter((id) => id.startsWith("r_") || id === "tempo" || E.byId.has(id));
  }
  async function undo(redo = false) {
    if (!pid() || E.busy) return;
    E.busy = true;
    try {
      const res = await api(`/api/project/${pid()}/${redo ? "redo" : "undo"}`, {});
      afterEdit(res, E.sel);
    } catch (e) { toast(redo ? "Nothing to redo" : "Nothing to undo", "", { timeout: 2500 }); } finally { E.busy = false; }
    await K.loadProject(pid());
  }

  // ---------------------------------------------------------------- actions on the selection
  function needNotes() {
    const ns = selNotes();
    if (!ns.length) toast("Select notes first", "Click a note, or click an empty part of a bar to select the whole bar.", { timeout: 3500 });
    return ns;
  }
  function needAnchor() {
    const sp = selSpan();
    if (!sp) toast("Select where it goes", "Click a note or a rest first, then choose this again.", { timeout: 3500 });
    return sp;
  }
  function nudgePitch(semis) {
    const ns = needNotes();
    if (!ns.length) return;
    const ops = ns.map((n) => {
      n.pitch = clamp(n.pitch + semis, 21, 108);
      n.spell = null;
      return { op: "update", id: n.id, set: { pitch: n.pitch } };
    });
    send(ops);
  }
  function setDuration(d) {
    const ns = selNotes();
    if (!ns.length) return false;
    send(ns.map((n) => ({ op: "update", id: n.id, set: { dur: fs(d) } })));
    return true;
  }
  function accidental(alter) {
    const ns = needNotes();
    if (!ns.length) return;
    const ops = ns.map((n) => {
      const s = spelled(n);
      const natural = 12 * (s.octave + 1) + STEP_PC[s.step];
      return { op: "update", id: n.id, set: { pitch: clamp(natural + alter, 21, 108), spell: { step: s.step, alter } } };
    });
    send(ops);
  }
  function toggleTie() {
    const ns = needNotes();
    if (ns.length) send(ns.map((n) => ({ op: "update", id: n.id, set: { tie: !n.tie } })));
  }
  function otherHand() {
    const ns = needNotes().filter((n) => n.staff !== "vocal");
    if (ns.length) send(ns.map((n) => ({ op: "update", id: n.id, set: { staff: n.staff === "rh" ? "lh" : "rh" } })));
  }
  function setVoice(v) {
    E.voice = v;
    const ns = selNotes();
    if (ns.length) send(ns.map((n) => ({ op: "update", id: n.id, set: { voice: v } })));
    tools();
  }
  function toggleArtic(a) {
    const ns = needNotes();
    if (!ns.length) return;
    const all = ns.every((n) => (n.artic || []).includes(a));
    send(ns.map((n) => ({ op: "update", id: n.id, set: { artic: all ? (n.artic || []).filter((x) => x !== a) : [...new Set([...(n.artic || []), a])] } })));
  }
  function setOrn(o) {
    const ns = needNotes();
    if (!ns.length) return;
    const all = ns.every((n) => n.orn === o);
    send(ns.map((n) => ({ op: "update", id: n.id, set: { orn: all ? null : o } })));
  }
  function toggleFlag(field) {
    const ns = needNotes();
    if (!ns.length) return;
    const all = ns.every((n) => n[field]);
    send(ns.map((n) => ({ op: "update", id: n.id, set: { [field]: !all } })));
  }
  function addGrace() {
    const ns = needNotes();
    if (!ns.length) return;
    const n = ns[0];
    send([{ op: "add", kind: "notes", item: { staff: n.staff, voice: n.voice, on: n.on, dur: "1/2", pitch: clamp(n.pitch + 2, 21, 108), grace: true } }], { selectCreated: true });
  }
  function del() {
    if (!E.sel.length) return;
    const ids = E.sel.filter((id) => E.byId.has(id));
    const ops = [];
    if (ids.length) ops.push({ op: "delete", ids });
    if (E.sel.includes("tempo")) ops.push({ op: "tempo", visible: false });
    if (!ops.length) { toast("Rests fill themselves in", "Add or move notes and the rests adjust automatically.", { timeout: 3500 }); return; }
    // keep working from the place we were: select the rest that appears there next time
    E.sel = [];
    send(ops, { keepSel: false });
  }
  function addSpanner(kind, item) {
    const sp = needAnchor();
    if (!sp) return;
    let end = sp.end > sp.on ? sp.end : sp.on + beatOf(sp.on);
    send([{ op: "add", kind, item: { staff: sp.staff === "vocal" && kind !== "pedals" ? "vocal" : sp.staff, start: fs(sp.on), end: fs(end), ...item } }], { selectCreated: true });
  }
  function beatOf(pos) { const m = E.meas[measureIndexAt(pos)]; return m ? beatLen(m.num, m.den) : 1; }
  function addAt(kind, item, { measureStart = false, measureEnd = false } = {}) {
    const sp = needAnchor();
    if (!sp) return;
    const m = E.meas[measureIndexAt(sp.on)];
    const at = measureEnd ? m.end : measureStart ? m.start : sp.on;
    send([{ op: "add", kind, item: { staff: sp.staff, at: fs(at), ...item } }], { selectCreated: true });
  }
  function addSlur() {
    const ns = needNotes();
    if (!ns.length) return;
    const sorted = [...ns].sort((a, b) => fr(a.on) - fr(b.on));
    let a = sorted[0], b = sorted[sorted.length - 1];
    if (near(fr(a.on), fr(b.on))) {
      // one note (or chord): slur to the next note in the same staff
      b = E.doc.notes.filter((n) => n.staff === a.staff && fr(n.on) > fr(a.on) + 1e-6 && !n.grace).sort((x, y) => fr(x.on) - fr(y.on))[0];
      if (!b) { toast("No note to slur to", "", { timeout: 2500 }); return; }
    }
    send([{ op: "add", kind: "slurs", item: { from: a.id, to: b.id } }], { selectCreated: true });
  }
  function addEnding(number) {
    const sp = needAnchor();
    if (!sp) return;
    const a = E.meas[measureIndexAt(sp.on)], b = E.meas[measureIndexAt(Math.max(sp.on, sp.end - 1e-6))];
    send([{ op: "add", kind: "endings", item: { start: fs(a.start), end: fs(b.end), number } }], { selectCreated: true });
  }

  // copy / paste (bars that should repeat exactly)
  function copySel() {
    const ns = selNotes();
    if (!ns.length) { toast("Select notes to copy", "", { timeout: 2500 }); return; }
    const sp = selSpan();
    const m0 = E.meas[measureIndexAt(sp.on)];
    const barMode = E.selBars !== undefined && E.selBars !== null;
    const origin = barMode ? m0.start : Math.min(...ns.map((n) => fr(n.on)));
    const end = barMode ? E.meas[E.selBars[1]].end : Math.max(...ns.map((n) => fr(n.on) + fr(n.dur)));
    E.clip = { origin, length: end - origin, notes: ns.map((n) => ({ ...n, rel: fr(n.on) - origin })) };
    toast("Copied", `${ns.length} note${ns.length > 1 ? "s" : ""}. Select where they go and press Ctrl+V.`, { kind: "ok", timeout: 2500 });
  }
  function paste() {
    if (!E.clip) { toast("Nothing copied yet", "Select notes or bars and press Ctrl+C.", { timeout: 3000 }); return; }
    const sp = needAnchor();
    if (!sp) return;
    const barMode = E.selBars !== undefined && E.selBars !== null;
    const target = barMode ? E.meas[E.selBars[0]].start : sp.on;
    const ops = [];
    const lanes = new Set(E.clip.notes.map((n) => `${n.staff}|${n.voice}`));
    for (const lane of lanes) {
      const [staff, voice] = lane.split("|");
      ops.push({ op: "clear", staff, voice: +voice, start: fs(target), end: fs(target + E.clip.length) });
    }
    for (const n of E.clip.notes) {
      const item = { staff: n.staff, voice: n.voice, on: fs(target + n.rel), dur: n.dur, pitch: n.pitch, vel: n.vel,
        tie: n.tie, spell: n.spell, artic: n.artic, orn: n.orn, fing: n.fing, grace: n.grace, arp: n.arp, lyric: n.staff === "vocal" ? n.lyric : null };
      ops.push({ op: "add", kind: "notes", item });
    }
    E.selBars = null;
    send(ops, { selectCreated: true });
  }

  // bars: click on an empty part of a bar selects all its notes (shift extends the range)
  function selectBars(a, b) {
    const lo = Math.min(a, b), hi = Math.max(a, b);
    const s = E.meas[lo].start, t = E.meas[hi].end;
    const ids = E.doc.notes.filter((n) => fr(n.on) >= s - 1e-9 && fr(n.on) < t - 1e-9).map((n) => n.id);
    E.selBars = [lo, hi];
    E.sel = ids;
    if (!ids.length) {
      // an empty bar: select its first rest so notes can be pasted or typed there
      const r = $$("#pages svg g.rest").find((g) => { const p = parseRest(g.id); return p && p.on >= s - 1e-9 && p.on < t - 1e-9; });
      if (r) E.sel = [r.id];
    }
    paint();
  }

  // ---------------------------------------------------------------- note input (keyboard)
  function cursorFromSel() {
    const sp = selSpan();
    if (sp) {
      // after a selected note; at a selected rest or bar (which typing fills)
      const onNote = !E.selBars && E.sel.some((id) => /^n\d/.test(id) && E.byId.has(id));
      return { staff: sp.staff, voice: sp.voice || E.voice, pos: onNote && sp.end > sp.on ? sp.end : sp.on };
    }
    return { staff: "rh", voice: E.voice, pos: E.meas.length ? E.meas[0].start : 0 };
  }
  function typeLetter(letter, addToChord) {
    const step = letter.toUpperCase();
    if (E.mode !== "note") {
      // change the pitch of the selected notes to this letter (nearest octave)
      const ns = needNotes();
      if (!ns.length) return;
      send(ns.map((n) => {
        const [f] = keyAt(fr(n.on));
        const s = spelled(n);
        let best = null;
        for (const o of [s.octave - 1, s.octave, s.octave + 1]) {
          const p = pitchOfDn(dnOf(step, o), f);
          if (!best || Math.abs(p - n.pitch) < Math.abs(best - n.pitch)) best = p;
        }
        return { op: "update", id: n.id, set: { pitch: clamp(best, 21, 108), spell: null } };
      }));
      return;
    }
    const c = E.cursor || (E.cursor = cursorFromSel());
    const pos = addToChord && E.lastAdd ? E.lastAdd.pos : c.pos;
    const [f] = keyAt(pos);
    const ref = addToChord && E.lastAdd ? E.lastAdd.pitch + 2 : (E.lastAdd ? E.lastAdd.pitch : c.staff === "lh" ? 50 : c.staff === "vocal" ? 67 : 69);
    let best = null;
    for (let o = 1; o <= 7; o++) {
      const p = pitchOfDn(dnOf(step, o), f);
      if (addToChord && p <= E.lastAdd.pitch) continue;
      if (!best || Math.abs(p - ref) < Math.abs(best - ref)) best = p;
    }
    const d = addToChord && E.lastAdd ? E.lastAdd.dur : inputDur();
    const item = { staff: c.staff, voice: c.voice, on: fs(pos), dur: fs(d), pitch: best };
    E.lastAdd = { pos, pitch: best, dur: d };
    if (!addToChord) c.pos = pos + d;
    send([{ op: "add", kind: "notes", item }], { selectCreated: true });
  }
  function typeRest() {
    const c = E.cursor || (E.cursor = cursorFromSel());
    const d = inputDur();
    send([{ op: "clear", staff: c.staff, voice: c.voice, start: fs(c.pos), end: fs(c.pos + d) }]);
    c.pos += d;
    status();
  }

  // ---------------------------------------------------------------- text entry (chords, lyrics, words)
  function textBox(cx, cy, value, { onCommit, onNext, onDash, placeholder = "" }) {
    const inp = $("#ed-text");
    const wrap = $("#pages-wrap");
    const r = wrap.getBoundingClientRect();
    inp.hidden = false;
    inp.value = value || "";
    inp.placeholder = placeholder;
    inp.style.left = `${cx - r.left + wrap.scrollLeft - 10}px`;
    inp.style.top = `${cy - r.top + wrap.scrollTop - 14}px`;
    inp.focus();
    inp.select();
    const done = (commit, how) => {
      inp.onkeydown = null; inp.onblur = null;
      inp.hidden = true;
      if (commit) onCommit(inp.value.trim(), how);
    };
    inp.onkeydown = (e) => {
      e.stopPropagation();
      if (e.key === "Escape") { e.preventDefault(); done(false); }
      else if (e.key === "Enter") { e.preventDefault(); done(true, "enter"); }
      else if ((e.key === " " || e.key === "Tab") && onNext) { e.preventDefault(); done(true, "next"); }
      else if (e.key === "-" && onDash) { e.preventDefault(); done(true, "dash"); }
    };
    inp.onblur = () => done(true, "blur");
  }
  function clientPosOf(id, below = false) {
    const gs = E.map.get(id) || [];
    if (!gs.length) return null;
    const r = gs[0].getBoundingClientRect();
    return { x: r.left, y: below ? r.bottom + 34 : r.top - 30 };
  }
  function editLyric(note) {
    if (!note || note.staff !== "vocal") { toast("Select a note in the voice part", "Lyrics belong under the sung notes.", { timeout: 3000 }); return; }
    select([note.id]);
    const p = clientPosOf(note.id, true);
    if (!p) return;
    const cur = note.lyric ? note.lyric.text : "";
    textBox(p.x, p.y, cur, {
      placeholder: "syllable",
      onCommit: async (text, how) => {
        // a "-" after the syllable means the word goes on under the next note
        const cont = ["begin", "middle"].includes(prevSyl(note));
        const syl = how === "dash" ? (cont ? "middle" : "begin") : (cont ? "end" : "single");
        await send([{ op: "update", id: note.id, set: { lyric: text ? { text, syllabic: syl, extend: false } : null } }]);
        if (how === "next" || how === "dash") {
          const nx = nextVocal(note);
          if (nx) setTimeout(() => editLyric(noteOf(nx.id)), 30);
        }
      },
      onNext: true, onDash: true,
    });
  }
  function prevSyl(note) {
    const vs = E.doc.notes.filter((n) => n.staff === "vocal" && fr(n.on) < fr(note.on) && n.lyric).sort((a, b) => fr(b.on) - fr(a.on));
    return vs.length ? vs[0].lyric.syllabic : null;
  }
  function nextVocal(note) {
    return E.doc.notes.filter((n) => n.staff === "vocal" && !n.grace && fr(n.on) > fr(note.on) + 1e-6).sort((a, b) => fr(a.on) - fr(b.on))[0];
  }
  function editText(kind, existing) {
    const sp = existing ? itemPos(existing.id) : needAnchor();
    if (!sp) return;
    const anchorId = existing ? existing.id : E.sel[0];
    const p = clientPosOf(anchorId) || { x: 300, y: 200 };
    const ph = { chords: "e.g. Am7, F#m/C#", texts: kind === "tempo" ? "e.g. rit., a tempo" : kind === "rehearsal" ? "e.g. Chorus" : "e.g. dolce, legato" }[kind === "chords" ? "chords" : "texts"];
    textBox(p.x, p.y, existing ? existing.text : "", {
      placeholder: ph,
      onCommit: (text) => {
        if (existing) {
          if (!text) send([{ op: "delete", ids: [existing.id] }]);
          else if (text !== existing.text) send([{ op: "update", id: existing.id, set: { text } }]);
          return;
        }
        if (!text) return;
        if (kind === "chords") send([{ op: "add", kind: "chords", item: { at: fs(sp.on), text } }], { selectCreated: true });
        else send([{ op: "add", kind: "texts", item: { staff: sp.staff, at: fs(sp.on), text, kind } }], { selectCreated: true });
      },
    });
  }

  // ---------------------------------------------------------------- menus and pickers
  // Unicode has no mordent sign (and few fonts draw the musical symbols), so it is drawn here
  const MORDENT_SVG = (line) => `<svg viewBox="0 0 20 12" width="18" height="11" aria-hidden="true"><path d="M1 8 L5 3.5 L8 8 L12 3.5 L15 8 L19 3.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/>${line ? '<path d="M10 0.5 V11.5" stroke="currentColor" stroke-width="1.4"/>' : ""}</svg>`;
  const MENUS = {
    artic: () => [
      ["label", "Articulation"],
      ["Staccato", "·", () => toggleArtic("staccato")], ["Staccatissimo", "▾", () => toggleArtic("staccatissimo")],
      ["Accent", ">", () => toggleArtic("accent")], ["Marcato", "^", () => toggleArtic("marcato")],
      ["Tenuto", "–", () => toggleArtic("tenuto")], ["Fermata", "𝄐", () => toggleArtic("fermata")],
      ["sep"], ["label", "Ornaments"],
      ["Trill", "tr", () => setOrn("trill")], ["Mordent", MORDENT_SVG(true), () => setOrn("mordent")],
      ["Inverted mordent", MORDENT_SVG(false), () => setOrn("inverted-mordent")], ["Turn", "𝆗", () => setOrn("turn")],
      ["Arpeggio", "⌇", () => toggleFlag("arp")], ["Grace note before", "♪", addGrace],
      ["Fingering…", "1", fingering],
    ],
    dyn: () => [
      ["label", "Dynamics"],
      ...[["ppp", "very, very soft"], ["pp", "very soft"], ["p", "soft"], ["mp", "medium soft"], ["mf", "medium loud"],
        ["f", "loud"], ["ff", "very loud"], ["fff", "very, very loud"], ["sf", "sudden accent"], ["sfz", "strong sudden accent"],
        ["fp", "loud, then at once soft"]].map(([m, name]) => [name, m, () => addAt("dynamics", { mark: m })]),
      ["sep"], ["label", "Hairpins (over the selection)"],
      ["Crescendo", "<", () => addSpanner("hairpins", { type: "cresc" })],
      ["Diminuendo", ">", () => addSpanner("hairpins", { type: "dim" })],
    ],
    lines: () => [
      ["Slur", "⌒", addSlur, "S"],
      ["Tie", "‿", toggleTie, "+"],
      ["Pedal (over the selection)", "𝆮", () => addSpanner("pedals", {})],
      ["8va (an octave higher)", "8va", () => addSpanner("ottavas", { shift: 8 })],
      ["8vb (an octave lower)", "8vb", () => addSpanner("ottavas", { shift: -8 })],
      ["15ma (two octaves higher)", "15ma", () => addSpanner("ottavas", { shift: 15 })],
    ],
    text: () => [
      ["Chord symbol", "C7", () => editText("chords"), "Ctrl+K"],
      ["Lyric syllable", "la", () => editLyric(selNotes()[0]), "Ctrl+L"],
      ["Expression text", "dolce", () => editText("expression")],
      ["Tempo text", "rit.", () => editText("tempo")],
      ["Rehearsal mark", "A", () => editText("rehearsal")],
      ["sep"],
      ["Show the tempo mark", "♩=", () => send([{ op: "tempo", visible: true }])],
    ],
    bars: () => [
      ["label", "Bars"],
      ["Add a bar at the end", "+1", () => addBars(1)], ["Add 4 bars at the end", "+4", () => addBars(4)],
      ["Insert a bar before this one", "⇥", insertBar],
      ["Delete the selected bars", "✕", deleteBars],
      ["sep"], ["label", "Bar lines"],
      ["Double bar line (end of bar)", "‖", () => addAt("barlines", { type: "double" }, { measureEnd: true })],
      ["Final bar line", "𝄂", () => addAt("barlines", { type: "final" }, { measureEnd: true })],
      ["Dashed bar line", "┆", () => addAt("barlines", { type: "dashed" }, { measureEnd: true })],
      ["Start repeat", "𝄆", () => addAt("barlines", { type: "repeat-start" }, { measureStart: true })],
      ["End repeat", "𝄇", () => addAt("barlines", { type: "repeat-end" }, { measureEnd: true })],
      ["1st ending", "1.", () => addEnding("1")], ["2nd ending", "2.", () => addEnding("2")],
      ["sep"], ["label", "Signatures and clefs"],
      ["Key change…", "♯♭", keyPicker],
      ["Time signature change…", "¾", timePicker],
      ["Treble clef here", "𝄞", () => clefHere("G2")], ["Bass clef here", "𝄢", () => clefHere("F4")],
      ["Treble 8vb clef here", "𝄠", () => clefHere("G2-8")],
      ["sep"], ["label", "Layout"],
      ["Start a new line after this bar", "↵", () => breakAfter("system")],
      ["Start a new page after this bar", "⤓", () => breakAfter("page")],
    ],
  };
  // whole bars: the selected bars, or the bars the selected notes are in
  function curBars() {
    if (E.selBars) return E.selBars;
    const sp = selSpan();
    if (!sp) { toast("Select a bar first", "Click an empty part of a bar, or a note in it.", { timeout: 3500 }); return null; }
    const a = measureIndexAt(sp.on), b = measureIndexAt(Math.max(sp.on, sp.end - 1e-6));
    return [a, Math.max(a, b)];
  }
  function addBars(n) { send([{ op: "bars", action: "insert", at: E.meas.length, count: n }]); }
  function insertBar() {
    const b = curBars();
    if (b) send([{ op: "bars", action: "insert", at: b[0], count: 1 }]);
  }
  function deleteBars() {
    const b = curBars();
    if (!b) return;
    E.sel = []; E.selBars = null;
    send([{ op: "bars", action: "delete", at: b[0], count: b[1] - b[0] + 1 }], { keepSel: false });
  }
  function openMenu(name, btn) {
    const menu = $("#ed-menu");
    if (!menu.hidden && menu.dataset.name === name) { closeMenu(); return; }
    menu.innerHTML = "";
    for (const it of MENUS[name]()) {
      if (it[0] === "sep") { menu.insertAdjacentHTML("beforeend", `<div class="menu-sep"></div>`); continue; }
      if (it[0] === "label") { menu.insertAdjacentHTML("beforeend", `<div class="menu-label">${esc(it[1])}</div>`); continue; }
      const b = document.createElement("button");
      const glyph = String(it[1]).startsWith("<svg") ? it[1] : esc(it[1]);   // built-in drawings only
      b.innerHTML = `<span class="glyph">${glyph}</span><span>${esc(it[0])}</span>${it[3] ? `<span class="key">${esc(it[3])}</span>` : ""}`;
      b.onclick = () => { closeMenu(); it[2](); };
      menu.appendChild(b);
    }
    const area = $(".pages-area").getBoundingClientRect(), r = btn.getBoundingClientRect();
    menu.style.left = `${Math.min(r.left - area.left, area.width - 260)}px`;
    menu.style.top = `${r.bottom - area.top + 6}px`;
    menu.dataset.name = name;
    menu.hidden = false;
  }
  function closeMenu() { $("#ed-menu").hidden = true; }
  function popover(html, btnRect, onOk) {
    const pop = $("#ed-pop");
    const area = $(".pages-area").getBoundingClientRect();
    pop.innerHTML = html + `<div class="actions"><button class="btn ghost small" data-x>Cancel</button><button class="btn primary small" data-ok>Add</button></div>`;
    pop.style.left = `${Math.max(10, Math.min((btnRect ? btnRect.left : area.left + 200) - area.left, area.width - 260))}px`;
    pop.style.top = `${(btnRect ? btnRect.bottom : area.top + 60) - area.top + 6}px`;
    pop.hidden = false;
    pop.querySelector("[data-x]").onclick = () => (pop.hidden = true);
    pop.querySelector("[data-ok]").onclick = () => { pop.hidden = true; onOk(pop); };
    const first = pop.querySelector("select, input");
    if (first) first.focus();
  }
  const KEYS = [[0, "C major / A minor"], [1, "G major / E minor"], [2, "D major / B minor"], [3, "A major / F♯ minor"],
    [4, "E major / C♯ minor"], [5, "B major / G♯ minor"], [6, "F♯ major / D♯ minor"], [-1, "F major / D minor"],
    [-2, "B♭ major / G minor"], [-3, "E♭ major / C minor"], [-4, "A♭ major / F minor"], [-5, "D♭ major / B♭ minor"], [-6, "G♭ major / E♭ minor"]];
  function keyPicker() {
    const sp = needAnchor();
    if (!sp) return;
    const [f] = keyAt(sp.on);
    popover(`<b>Key signature from this bar</b><div class="row"><select id="ed-key">${KEYS.map(([k, n]) => `<option value="${k}"${k === f ? " selected" : ""}>${n}</option>`).join("")}</select></div>`,
      $("[data-menu=bars]").getBoundingClientRect(), (pop) => {
        const m = E.meas[measureIndexAt(sp.on)];
        send([{ op: "add", kind: "changes", item: { type: "key", at: fs(m.start), fifths: +pop.querySelector("#ed-key").value, mode: "major" } }]);
      });
  }
  function timePicker() {
    const sp = needAnchor();
    if (!sp) return;
    const m = E.meas[measureIndexAt(sp.on)];
    popover(`<b>Time signature from this bar</b><div class="row"><select id="ed-tn">${[1, 2, 3, 4, 5, 6, 7, 9, 12].map((n) => `<option${n === m.num ? " selected" : ""}>${n}</option>`).join("")}</select>
      <span>/</span><select id="ed-td">${[2, 4, 8].map((d) => `<option${d === m.den ? " selected" : ""}>${d}</option>`).join("")}</select></div>`,
    $("[data-menu=bars]").getBoundingClientRect(), (pop) => {
      send([{ op: "add", kind: "changes", item: { type: "time", at: fs(m.start), num: +pop.querySelector("#ed-tn").value, den: +pop.querySelector("#ed-td").value } }]);
    });
  }
  function fingering() {
    const ns = needNotes();
    if (!ns.length) return;
    const p = clientPosOf(ns[0].id) || { x: 300, y: 200 };
    textBox(p.x, p.y, ns[0].fing || "", { placeholder: "1–5", onCommit: (t) => send(ns.map((n) => ({ op: "update", id: n.id, set: { fing: t || null } }))) });
  }
  function clefHere(clef) {
    const sp = needAnchor();
    if (!sp) return;
    send([{ op: "add", kind: "changes", item: { type: "clef", staff: sp.staff, at: fs(sp.on), clef } }]);
  }
  function breakAfter(type) {
    const sp = needAnchor();
    if (!sp) return;
    const m = E.meas[measureIndexAt(sp.on)];
    send([{ op: "add", kind: "breaks", item: { at: fs(m.end), type } }]);
  }

  // ---------------------------------------------------------------- toolbar + status
  function tools() {
    if (!E.on) return;
    $("#ed-undo").disabled = !E.canUndo;
    $("#ed-redo").disabled = !E.canRedo;
    $$("#ed-mode button").forEach((b) => b.classList.toggle("on", b.dataset.v === E.mode));
    $$("#ed-durs .dur").forEach((b) => b.classList.toggle("on", near(+b.dataset.d, E.dur)));
    $("#ed-dot").classList.toggle("on", E.dot);
    $("#ed-trip").classList.toggle("on", E.trip);
    $("#ed-rest").classList.toggle("on", E.rest);
    $("#ed-voice-n").textContent = `V${E.voice}`;
    document.body.classList.toggle("note-mode", E.mode === "note");
  }
  function status(msg) {
    if (!E.on) return;
    const el = $("#ed-status");
    if (msg) { el.textContent = msg; return; }
    const ns = selNotes();
    if (E.mode === "note") {
      const c = E.cursor;
      el.innerHTML = `<b>Adding notes</b> · ${esc(durName(inputDur()))}${E.rest ? " rest" : ""} · voice ${E.voice}. Click on a staff, or type <kbd>A</kbd>–<kbd>G</kbd>` +
        ` (<kbd>Shift</kbd> adds to the chord, <kbd>0</kbd> a rest)${c ? ` at bar ${measureIndexAt(c.pos) + 1}` : ""}. <kbd>Esc</kbd> to stop.`;
      return;
    }
    if (!E.sel.length) {
      el.innerHTML = "Click a note to select it, or an empty part of a bar for the whole bar. Drag notes to move them; <kbd>↑</kbd><kbd>↓</kbd> change the pitch; <kbd>N</kbd> adds notes.";
      return;
    }
    if (ns.length === 1 && E.sel.length === 1) {
      const n = ns[0];
      const bar = measureIndexAt(fr(n.on)) + 1;
      el.innerHTML = `<b>${esc(nameOf(n))}</b> · ${esc(durName(fr(n.dur)))}${n.grace ? " grace note" : ""} · ${STAFF_NAME[n.staff]}${n.voice === 2 ? " (voice 2)" : ""} · bar ${bar}` +
        `${n.lyric ? ` · “${esc(n.lyric.text)}”` : ""}${(n.artic || []).length ? " · " + esc(n.artic.join(", ")) : ""}`;
      return;
    }
    if (E.selBars) {
      const [a, b] = E.selBars;
      el.innerHTML = `<b>${a === b ? `Bar ${a + 1}` : `Bars ${a + 1}–${b + 1}`}</b> · ${ns.length} note${ns.length === 1 ? "" : "s"}. <kbd>Ctrl+C</kbd> copies, <kbd>Ctrl+V</kbd> pastes over the selected bars.`;
      return;
    }
    if (ns.length) { el.innerHTML = `<b>${ns.length} notes</b> selected`; return; }
    const id = E.sel[0], k = kindOf(id);
    const e = E.byId.get(id);
    const what = { chords: `Chord symbol <b>${esc(e && e.text)}</b> (double-click to change)`, dynamics: `Dynamic <b>${esc(e && e.mark)}</b>`,
      texts: `Text <b>${esc(e && e.text)}</b> (double-click to change)`, hairpins: e && e.type === "dim" ? "Diminuendo" : "Crescendo",
      pedals: "Pedal", slurs: "Slur", ottavas: "Octave line", tempo: "Tempo mark", rest: "Rest" }[k] || "Selected";
    el.innerHTML = `${what}. <kbd>Del</kbd> removes it.`;
  }

  // ---------------------------------------------------------------- pointer handling
  let drag = null;
  const pagesEl = () => $("#pages");
  function onDown(e) {
    if (!E.on || e.button !== 0) return;
    closeMenu();
    if (!$("#ed-pop").hidden) $("#ed-pop").hidden = true;
    const hit = pickItem(e);
    if (E.mode === "note") {
      e.preventDefault();
      const pl = placeAt(e.clientX, e.clientY, inputStep());
      if (pl) addByClick(pl);
      return;
    }
    if (hit && hit.id) {
      e.preventDefault();
      E.selBars = null;
      if (e.shiftKey || e.ctrlKey || e.metaKey) { select([hit.id], true); return; }
      if (!E.sel.includes(hit.id)) select([hit.id]);
      if (kindOf(hit.id) === "notes" || ["chords", "dynamics", "texts", "hairpins", "pedals", "ottavas"].includes(kindOf(hit.id))) {
        drag = { x0: e.clientX, y0: e.clientY, id: hit.id, moved: false, pointer: e.pointerId };
        pagesEl().setPointerCapture(e.pointerId);
      }
      return;
    }
    // empty space: a click selects the bar under it, a drag draws a selection box
    drag = { x0: e.clientX, y0: e.clientY, marquee: true, moved: false, pointer: e.pointerId, shift: e.shiftKey };
    pagesEl().setPointerCapture(e.pointerId);
  }
  function inputStep() { return E.dur * (E.trip ? 2 / 3 : 1) / (E.dot ? 2 : 1); }
  function onMove(e) {
    if (!E.on) return;
    if (E.mode === "note" && !drag) { ghost(e); return; }
    if (!drag) { hover(e); return; }
    const dx = e.clientX - drag.x0, dy = e.clientY - drag.y0;
    if (!drag.moved && Math.hypot(dx, dy) < 4) return;
    drag.moved = true;
    if (drag.marquee) {
      const box = $("#ed-marquee"), wrap = $("#pages-wrap"), r = wrap.getBoundingClientRect();
      const x = Math.min(e.clientX, drag.x0), y = Math.min(e.clientY, drag.y0);
      box.hidden = false;
      box.style.left = `${x - r.left + wrap.scrollLeft}px`; box.style.top = `${y - r.top + wrap.scrollTop}px`;
      box.style.width = `${Math.abs(dx)}px`; box.style.height = `${Math.abs(dy)}px`;
      return;
    }
    // dragging notes: show where they land
    const k = kindOf(drag.id);
    for (const id of E.sel) for (const g of E.map.get(id) || []) g.classList.add("ks-drag");
    const tip = $("#ed-ghost-tip"), gh = $("#ed-ghost");
    if (k === "notes") {
      const n = noteOf(drag.id);
      const pl = placeAt(e.clientX, e.clientY, moveStep(n));
      if (!pl) return;
      drag.place = pl;
      showGhost(pl.cx, pl.cy, `${pl.staff !== n.staff ? STAFF_NAME[pl.staff] + " · " : ""}${nameOfPitch(pl.pitch, pl.q)} · bar ${pl.mi + 1}, beat ${beatNumber(pl.q)}`);
    } else {
      const pl = placeAt(e.clientX, e.clientY, 0.5);
      drag.place = pl;
      if (pl) showGhost(pl.cx, pl.cy, `bar ${pl.mi + 1}, beat ${beatNumber(pl.q)}`, true);
    }
    gh.hidden = !drag.place;
    tip.hidden = false;
  }
  function moveStep(n) {
    const d = n ? fr(n.dur) : 1;
    return Math.abs(d * 3 - Math.round(d * 3)) < 1e-6 && Math.abs(d * 4 - Math.round(d * 4)) > 1e-6 ? 1 / 6 : 0.25;
  }
  function beatNumber(q) {
    const m = E.meas[measureIndexAt(q)];
    const b = beatLen(m.num, m.den);
    const x = (q - m.start) / b + 1;
    return Number.isInteger(Math.round(x * 100) / 100) ? String(Math.round(x)) : x.toFixed(2).replace(/0$/, "");
  }
  function nameOfPitch(p, q) { const [f, m] = keyAt(q); const s = spell(p, f, m); return `${s.step}${ACC[s.alter] || ""}${s.octave}`; }
  function showGhost(cx, cy, text, noHead) {
    const gh = $("#ed-ghost"), wrap = $("#pages-wrap"), r = wrap.getBoundingClientRect();
    gh.hidden = false;
    gh.style.left = `${cx - r.left + wrap.scrollLeft}px`;
    gh.style.top = `${cy - r.top + wrap.scrollTop}px`;
    gh.querySelector(".ed-ghost-head").style.display = noHead ? "none" : "";
    $("#ed-ghost-tip").textContent = text;
  }
  function hideGhost() { $("#ed-ghost").hidden = true; }
  function ghost(e) {
    const pl = placeAt(e.clientX, e.clientY, inputStep());
    if (!pl) { hideGhost(); return; }
    showGhost(pl.cx, pl.cy, E.rest ? `rest · ${durName(inputDur())}` : `${nameOfPitch(pl.pitch, pl.q)} · ${durName(inputDur())}`);
  }
  let hoverEl = null;
  function hover(e) {
    const hit = pickItem(e);
    const g = hit ? hit.g : null;
    if (g === hoverEl) return;
    if (hoverEl) hoverEl.classList.remove("ks-hover");
    hoverEl = g;
    if (g && !g.classList.contains("ks-sel")) g.classList.add("ks-hover");
  }
  function onUp(e) {
    if (!E.on || !drag) return;
    const d = drag;
    drag = null;
    try { pagesEl().releasePointerCapture(d.pointer); } catch (err) { /* ignore */ }
    $("#ed-marquee").hidden = true;
    hideGhost();
    for (const g of $$("#pages svg .ks-drag")) g.classList.remove("ks-drag");
    if (d.marquee) {
      if (!d.moved) {
        const st = staffAt(e.clientX, e.clientY);
        if (!st || st.mi < 0) { E.selBars = null; select([]); return; }
        if (d.shift && E.selBars) selectBars(E.selBars[0], st.mi); else selectBars(st.mi, st.mi);
        return;
      }
      const x1 = Math.min(d.x0, e.clientX), x2 = Math.max(d.x0, e.clientX), y1 = Math.min(d.y0, e.clientY), y2 = Math.max(d.y0, e.clientY);
      const ids = [];
      for (const [id, gs] of E.map) {
        if (kindOf(id) !== "notes") continue;
        if (gs.some((g) => { const r = g.getBoundingClientRect(); return r.right >= x1 && r.left <= x2 && r.bottom >= y1 && r.top <= y2; })) ids.push(id);
      }
      E.selBars = null;
      select(ids, d.shift);
      return;
    }
    if (!d.moved || !d.place) return;
    const pl = d.place;
    const k = kindOf(d.id);
    if (k === "notes") {
      const lead = noteOf(d.id);
      const dq = pl.q - fr(lead.on);
      // dragging into the other piano staff moves the notes to the other hand
      const changeStaff = pl.staff !== lead.staff && pl.staff !== "vocal" && lead.staff !== "vocal";
      const dp = pl.pitch - lead.pitch;
      const ops = selNotes().map((n) => {
        const set = { on: fs(Math.max(0, fr(n.on) + dq)) };
        if (changeStaff && n.staff !== "vocal") set.staff = pl.staff;
        set.pitch = clamp(n.pitch + dp, 21, 108);
        if (dp) set.spell = null;
        return { op: "update", id: n.id, set };
      });
      if (dq || dp || changeStaff) send(ops);
    } else if (pl) {
      const e0 = E.byId.get(d.id);
      const p0 = itemPos(d.id);
      const dq = pl.q - p0.on;
      if (!dq) return;
      if (e0.at !== undefined) send([{ op: "update", id: d.id, set: { at: fs(Math.max(0, fr(e0.at) + dq)) } }]);
      else send([{ op: "update", id: d.id, set: { start: fs(Math.max(0, fr(e0.start) + dq)), end: fs(Math.max(0.25, fr(e0.end) + dq)) } }]);
    }
  }
  function addByClick(pl) {
    const voice = E.voice;
    const d = inputDur();
    E.cursor = { staff: pl.staff, voice, pos: pl.q + d };
    if (E.rest) { send([{ op: "clear", staff: pl.staff, voice, start: fs(pl.q), end: fs(pl.q + d) }]); return; }
    // clicking where a chord starts adds to that chord (keeping its length)
    const chord = E.doc.notes.find((n) => n.staff === pl.staff && n.voice === voice && !n.grace && near(fr(n.on), pl.q));
    const dur = chord ? chord.dur : fs(d);
    if (chord && E.doc.notes.some((n) => n.staff === pl.staff && n.voice === voice && near(fr(n.on), pl.q) && n.pitch === pl.pitch)) return;
    E.lastAdd = { pos: pl.q, pitch: pl.pitch, dur: fr(dur) };
    send([{ op: "add", kind: "notes", item: { staff: pl.staff, voice, on: fs(pl.q), dur, pitch: pl.pitch } }], { selectCreated: true });
  }
  function onDbl(e) {
    if (!E.on) return;
    const hit = pickItem(e);
    if (!hit) return;
    const k = kindOf(hit.id), el = E.byId.get(hit.id);
    if (k === "chords") editText("chords", el);
    else if (k === "texts") editText(el.kind || "expression", el);
    else if (k === "notes" && el.staff === "vocal") editLyric(el);
  }

  // ---------------------------------------------------------------- keyboard
  E.key = (e) => {
    if (!E.on) return false;
    if (!$("#ed-text").hidden) return false;
    const k = e.key, ctrl = e.ctrlKey || e.metaKey;
    const stop = () => { e.preventDefault(); return true; };
    if (ctrl && k.toLowerCase() === "z") { undo(e.shiftKey); return stop(); }
    if (ctrl && k.toLowerCase() === "y") { undo(true); return stop(); }
    if (ctrl && k.toLowerCase() === "c") { copySel(); return stop(); }
    if (ctrl && k.toLowerCase() === "v") { paste(); return stop(); }
    if (ctrl && k.toLowerCase() === "a") { E.selBars = null; select(E.doc.notes.map((n) => n.id)); return stop(); }
    if (ctrl && k.toLowerCase() === "k") { editText("chords"); return stop(); }
    if (ctrl && k.toLowerCase() === "l") { editLyric(selNotes()[0]); return stop(); }
    if (ctrl && (k === "ArrowUp" || k === "ArrowDown")) { nudgePitch(k === "ArrowUp" ? 12 : -12); return stop(); }
    if (ctrl) return false;
    if (k === "Escape") {
      if (!$("#ed-menu").hidden) { closeMenu(); return stop(); }
      if (!$("#ed-pop").hidden) { $("#ed-pop").hidden = true; return stop(); }
      if (E.mode === "note") { setMode("select"); return stop(); }
      if (E.sel.length) { E.selBars = null; select([]); return stop(); }
      toggle(false);
      return stop();
    }
    if (k === "Delete" || k === "Backspace") { del(); return stop(); }
    if (k === "ArrowUp" || k === "ArrowDown") {
      const up = k === "ArrowUp";
      if (e.altKey) { const ns = needNotes(); if (ns.length) send(ns.map((n) => ({ op: "update", id: n.id, set: { pitch: clamp(diatonicShift(n, up ? 1 : -1), 21, 108), spell: null } }))); }
      else nudgePitch(up ? 1 : -1);
      return stop();
    }
    if (k === "ArrowLeft" || k === "ArrowRight") {
      const right = k === "ArrowRight";
      const ns = selNotes();
      if (e.shiftKey && ns.length) {
        const step = moveStep(ns[0]) * 2;
        send(ns.map((n) => ({ op: "update", id: n.id, set: { on: fs(Math.max(0, fr(n.on) + (right ? step : -step))) } })));
        return stop();
      }
      // walk from note to note in the same staff
      const cur = ns[0] || null;
      const staff = cur ? cur.staff : "rh";
      const list = E.doc.notes.filter((n) => n.staff === staff && !n.grace).sort((a, b) => fr(a.on) - fr(b.on) || b.pitch - a.pitch);
      if (!list.length) return stop();
      let i = cur ? list.findIndex((n) => n.id === cur.id) : -1;
      const on = cur ? fr(cur.on) : -1;
      if (right) { i = list.findIndex((n) => fr(n.on) > on + 1e-6); } else {
        const prev = list.filter((n) => fr(n.on) < on - 1e-6);
        i = prev.length ? list.indexOf(prev.filter((n) => near(fr(n.on), fr(prev[prev.length - 1].on)))[0]) : -1;
      }
      if (i >= 0) { E.selBars = null; select([list[i].id]); reveal(list[i].id); }
      return stop();
    }
    if (/^[a-gA-G]$/.test(k) && !e.altKey) { typeLetter(k, e.shiftKey); return stop(); }
    const DIGITS = { 2: 0.125, 3: 0.25, 4: 0.5, 5: 1, 6: 2, 7: 4 };
    if (DIGITS[k] !== undefined) { setDur(DIGITS[k]); return stop(); }
    if (k === "0") { if (E.mode === "note") typeRest(); else { E.rest = !E.rest; tools(); status(); } return stop(); }
    if (k === ".") { toggleDot(); return stop(); }
    if (k.toLowerCase() === "t") { E.trip = !E.trip; tools(); status(); return stop(); }
    if (k.toLowerCase() === "n") { setMode(E.mode === "note" ? "select" : "note"); return stop(); }
    if (k.toLowerCase() === "v") { setVoice(E.voice === 1 ? 2 : 1); return stop(); }
    if (k.toLowerCase() === "h") { otherHand(); return stop(); }
    if (k.toLowerCase() === "s") { addSlur(); return stop(); }
    if (k === "+") { toggleTie(); return stop(); }
    if (k === "e") { toggle(false); return stop(); }
    if (e.code === "Space") {
      e.preventDefault();
      const sp = selSpan();
      if (sp && K.audio.paused) K.seek(timeOf(sp.on), true); else K.togglePlay();
      return true;
    }
    return false;
  };
  function reveal(id) {
    const g = (E.map.get(id) || [])[0];
    if (!g) return;
    const wrap = $("#pages-wrap"), rb = g.getBoundingClientRect(), wb = wrap.getBoundingClientRect();
    if (rb.top < wb.top + 30 || rb.bottom > wb.bottom - 110) wrap.scrollTo({ top: wrap.scrollTop + rb.top - wb.top - wb.height * 0.35, behavior: "smooth" });
  }
  function timeOf(q) {
    const t = (S.project && S.project.timing) || {};
    const bq = t.beat_ql || 1, bt = t.beat_times || [];
    if (bt.length < 2) return 0;
    const x = q / bq, i = clamp(Math.floor(x), 0, bt.length - 2);
    return Math.max(0, bt[i] + (x - i) * (bt[i + 1] - bt[i]) - 0.02);
  }
  function setDur(d) {
    E.dur = d;
    E.dot = false;
    if (E.mode !== "note" && selNotes().length) setDuration(d * (E.trip ? 2 / 3 : 1));
    tools(); status();
  }
  function toggleDot() {
    E.dot = !E.dot;
    const ns = selNotes();
    if (E.mode !== "note" && ns.length) send(ns.map((n) => ({ op: "update", id: n.id, set: { dur: fs(E.dot ? fr(n.dur) * 1.5 : fr(n.dur) / 1.5) } })));
    tools(); status();
  }
  function setMode(m) {
    E.mode = m;
    if (m === "note") { E.cursor = cursorFromSel(); E.lastAdd = null; } else hideGhost();
    tools(); status();
  }

  // ---------------------------------------------------------------- enter / leave
  async function toggle(on) {
    if (on === undefined) on = !E.on;
    if (on && (!S.project || S.project.status !== "ready" || S.project.busy)) {
      toast("The sheet isn't ready yet", "You can edit it once it has been transcribed.", { timeout: 3000 });
      return;
    }
    if (on) {
      try { setDoc(await api(`/api/project/${pid()}/doc`)); } catch (e) { toastError(e); return; }
      E.canUndo = !!S.project.can_undo; E.canRedo = !!S.project.can_redo;
    }
    E.on = on;
    K.closeDrawers();
    $("#edit-bar").hidden = !on;
    $("#btn-edit").classList.toggle("on", on);
    $("#btn-edit span").textContent = on ? "Done" : "Edit";
    $("#btn-edit use").setAttribute("href", on ? "#i-check" : "#i-pencil");
    document.body.classList.toggle("editing", on);
    if (!on) {
      E.mode = "select"; E.sel = []; E.selBars = null;
      document.body.classList.remove("note-mode");
      hideGhost(); closeMenu(); $("#ed-pop").hidden = true;
      if (hoverEl) { hoverEl.classList.remove("ks-hover"); hoverEl = null; }
    }
    indexSvg();
    paint();
  }
  E.toggle = toggle;
  S.onPages = () => {
    if (!E.on) return;
    indexSvg();
    paint();
  };

  // wiring
  $("#btn-edit").onclick = () => toggle();
  $("#ed-undo").onclick = () => undo(false);
  $("#ed-redo").onclick = () => undo(true);
  $("#ed-mode").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setMode(b.dataset.v); });
  $("#ed-durs").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    if (b.classList.contains("dur")) setDur(+b.dataset.d);
  });
  $("#ed-dot").onclick = toggleDot;
  $("#ed-trip").onclick = () => { E.trip = !E.trip; if (E.mode !== "note" && selNotes().length) setDuration(E.dur * (E.trip ? 2 / 3 : 1)); tools(); status(); };
  $("#ed-rest").onclick = () => { E.rest = !E.rest; if (E.rest && E.mode !== "note") setMode("note"); tools(); status(); };
  $("#ed-sharp").onclick = () => accidental(1);
  $("#ed-flat").onclick = () => accidental(-1);
  $("#ed-natural").onclick = () => accidental(0);
  $("#ed-tie").onclick = toggleTie;
  $("#ed-voice").onclick = () => setVoice(E.voice === 1 ? 2 : 1);
  $("#ed-hand").onclick = otherHand;
  $("#ed-delete").onclick = del;
  $$("#edit-bar [data-menu]").forEach((b) => (b.onclick = (e) => { e.stopPropagation(); openMenu(b.dataset.menu, b); }));
  document.addEventListener("pointerdown", (e) => { if (!e.target.closest("#ed-menu") && !e.target.closest("[data-menu]")) closeMenu(); }, true);
  const pages = $("#pages");
  pages.addEventListener("pointerdown", onDown);
  pages.addEventListener("pointermove", onMove);
  pages.addEventListener("pointerup", onUp);
  pages.addEventListener("pointercancel", onUp);
  pages.addEventListener("dblclick", onDbl);
  pages.addEventListener("pointerleave", () => { if (E.on && E.mode === "note") hideGhost(); });

  // leaving the sheet (another song, the home screen) ends editing
  const obs = new MutationObserver(() => { if (E.on && ($("#view-sheet").hidden || (S.project && E.doc && S.current !== pid()))) toggle(false); });
  obs.observe($("#view-sheet"), { attributes: true, attributeFilter: ["hidden"] });
  window.__ks_editor = { E, measures, spell, placeAt, staffAt, anchors, send, nearestItem, hitItem };
})();
