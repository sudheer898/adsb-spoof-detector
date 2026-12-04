/* ADS-B Guard dashboard: replays a pre-computed scenario (web/data/scenario.json). */
(() => {
  "use strict";

  const state = {
    data: null, t: 0, playing: false, speed: 5, filter: "all", selected: null,
    truth: false, markers: new Map(), trails: new Map(), timer: null,
  };
  const $ = (s) => document.querySelector(s);
  const fmtT = (s) => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
  const cls = (v) => (v >= 70 ? "ok" : v >= 40 ? "warn" : "bad");
  const COLORS = { ok: "#34d399", warn: "#fbbf24", bad: "#f87171" };
  const ATTACK_NAMES = {
    ghost_ground: "Ghost aircraft (rooftop radio)", ghost_drone: "Ghost aircraft (drone radio)",
    teleport: "Teleport", drift: "Position drift", subtle_drift: "Subtle drift",
    altitude: "Altitude spoof", duplicate_icao: "Duplicate identity",
  };

  // ---------- data access ----------
  function frame(t) { return state.data.frames[t] || [t, [], [], [], [], [], [], [], [], []]; }
  function rows(t) {
    const [ , keys, lat, lon, alt, gs, trk, trust, why, ev] = frame(t);
    return keys.map((k, i) => ({ key: k, icao: k.replace("*", ""), lat: lat[i], lon: lon[i], alt: alt[i],
      gs: gs[i], trk: trk[i], trust: trust[i], why: why[i], ev: ev[i] }));
  }
  function reasonsOf(mask) {
    return state.data.meta.reasons.filter((_, i) => mask & (1 << i));
  }
  function callsign(icao) { return state.data.callsigns[icao] || icao; }

  // Latest known state of every aircraft up to time t (aircraft miss some seconds).
  function latest(t) {
    const seen = new Map();
    for (let s = Math.max(0, t - 8); s <= t; s++) for (const r of rows(s)) seen.set(r.key, { ...r, last: s });
    return [...seen.values()].filter((r) => t - r.last <= 8);
  }

  // ---------- map ----------
  let map;
  function initMap() {
    map = L.map("map", { zoomControl: true, attributionControl: true }).setView([48.85, 2.6], 7);
    // Esri dark-grey basemap: free to use with attribution, no API key needed.
    L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}", {
      maxZoom: 16,
      attribution: "Tiles &copy; Esri &mdash; Esri, HERE, Garmin, &copy; OpenStreetMap contributors",
    }).addTo(map);
    L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}", {
      maxZoom: 16, opacity: 0.7,
    }).addTo(map);
    for (const rx of state.data.meta.receivers) {
      L.marker([rx.lat, rx.lon], {
        icon: L.divIcon({ className: "", html: '<div class="rx-icon"></div>', iconSize: [14, 12], iconAnchor: [7, 6] }),
        interactive: true,
      }).bindTooltip(`Receiver ${rx.name}`).addTo(map);
    }
  }

  function planeSvg(color, trk) {
    return `<svg viewBox="0 0 24 24" style="transform:rotate(${trk}deg)"><path fill="${color}" stroke="#0b0f14" stroke-width="0.8"
      d="M12 2c.8 0 1.3.9 1.3 2v5.2l7.7 4.6v2l-7.7-2.3v4.6l2.2 1.7v1.6L12 20.6l-3.5.8v-1.6l2.2-1.7v-4.6L3 15.8v-2l7.7-4.6V4c0-1.1.5-2 1.3-2z"/></svg>`;
  }

  function drawMap(t) {
    const live = latest(t);
    const keys = new Set(live.map((r) => r.key));
    for (const [k, m] of state.markers) if (!keys.has(k)) { map.removeLayer(m); state.markers.delete(k); }
    for (const [k, l] of state.trails) if (!keys.has(k)) { map.removeLayer(l); state.trails.delete(k); }

    for (const r of live) {
      const c = cls(r.trust);
      const attacked = state.truth && r.ev >= 0;
      // Label only aircraft worth reading about, to keep the busy Paris area legible.
      const showLabel = r.trust < 70 || state.selected === r.icao || attacked;
      const label = showLabel ? `<span class="ac-label">${callsign(r.icao)}${r.key.endsWith("*") ? "′" : ""}</span>` : "";
      const html = `<div class="ac-icon ${attacked ? "ac-truth" : ""}">${planeSvg(COLORS[c], r.trk)}${label}</div>`;
      let m = state.markers.get(r.key);
      const icon = L.divIcon({ className: "", html, iconSize: [22, 22], iconAnchor: [11, 11] });
      if (!m) {
        m = L.marker([r.lat, r.lon], { icon, keyboard: false }).addTo(map);
        m.on("click", () => select(r.icao));
        state.markers.set(r.key, m);
      } else {
        m.setLatLng([r.lat, r.lon]);
        m.setIcon(icon);
      }
      m.setZIndexOffset(r.trust < 40 ? 1000 : r.trust < 70 ? 500 : 0);

      // 60-second trail
      const pts = [];
      for (let s = Math.max(0, t - 60); s <= t; s += 2) {
        const f = frame(s); const i = f[1].indexOf(r.key);
        if (i >= 0) pts.push([f[2][i], f[3][i]]);
      }
      let tr = state.trails.get(r.key);
      const style = { color: COLORS[c], weight: 1.5, opacity: 0.55 };
      if (!tr) { tr = L.polyline(pts, style).addTo(map); state.trails.set(r.key, tr); }
      else { tr.setLatLngs(pts); tr.setStyle(style); }
    }
  }

  // ---------- side panels ----------
  function drawFleet(t) {
    const byIcao = new Map();
    for (const r of latest(t)) {
      const prev = byIcao.get(r.icao);
      if (!prev || r.trust < prev.trust) byIcao.set(r.icao, r);
    }
    let list = [...byIcao.values()].sort((a, b) => a.trust - b.trust || callsign(a.icao).localeCompare(callsign(b.icao)));
    const atRisk = list.filter((r) => r.trust < 70).length;
    $("#fleet-count").textContent = `${list.length} · ${atRisk} at risk`;
    if (state.filter === "risk") list = list.filter((r) => r.trust < 70);
    $("#fleet").innerHTML = list.map((r) => {
      const c = cls(r.trust);
      const truth = state.truth && r.ev >= 0 ? '<span class="truth-tag">attacked</span>' : "";
      return `<li class="fleet-item ${state.selected === r.icao ? "sel" : ""}" data-icao="${r.icao}">
        <span class="cs">${callsign(r.icao)}${truth}</span>
        <span class="tr c-${c}">${r.trust}</span>
        <span class="sub">${r.icao} · FL${String(Math.round(r.alt / 100)).padStart(3, "0")} · ${r.gs} kt</span>
        <span class="bar"><i class="b-${c}" style="width:${r.trust}%"></i></span></li>`;
    }).join("") || '<li class="empty-note">No aircraft at risk right now.</li>';
  }

  function drawAlerts(t) {
    const al = state.data.alerts.filter((a) => a.t_open <= t).sort((a, b) => b.t_open - a.t_open);
    const open = al.filter((a) => a.t_close > t).length;
    $("#alert-count").textContent = `${open} open · ${al.length} total`;
    $("#alerts").innerHTML = al.map((a) => {
      const closed = a.t_close <= t;
      const why = a.reasons.split(",").filter(Boolean).map((x) => x.replace(/_/g, " ").toLowerCase()).join(" · ");
      return `<li class="alert ${closed ? "closed" : ""}" data-icao="${a.icao}">
        <div class="row"><b>${callsign(a.icao)}</b><span class="muted">${fmtT(a.t_open)}${closed ? "–" + fmtT(a.t_close) : " · open"}</span></div>
        <div class="why">${why}</div></li>`;
    }).join("") || '<li class="empty-note">No alerts yet.</li>';
  }

  function trustHistory(icao, t) {
    const pts = [];
    for (let s = Math.max(0, t - 120); s <= t; s++) {
      const f = frame(s);
      let best = null;
      f[1].forEach((k, i) => { if (k.replace("*", "") === icao) best = best === null ? f[7][i] : Math.min(best, f[7][i]); });
      if (best !== null) pts.push([s, best]);
    }
    return pts;
  }

  function drawDetail(t) {
    const el = $("#detail");
    if (!state.selected) { el.className = "detail empty"; el.textContent = "Click an aircraft on the map or in the list."; return; }
    const cur = latest(t).filter((r) => r.icao === state.selected).sort((a, b) => a.trust - b.trust)[0];
    if (!cur) { el.className = "detail empty"; el.textContent = `${callsign(state.selected)} is not currently visible.`; return; }
    const c = cls(cur.trust);
    const hist = trustHistory(state.selected, t);
    const w = 280, h = 60;
    const x0 = Math.max(0, t - 120);
    const path = hist.map(([s, v], i) => `${i ? "L" : "M"}${((s - x0) / 120 * w).toFixed(1)},${(h - v / 100 * h).toFixed(1)}`).join("");
    const reasons = reasonsOf(cur.why);
    const text = state.data.meta.reason_text;
    const ev = state.truth && cur.ev >= 0 ? state.data.events.find((e) => e.event_id === cur.ev) : null;
    const dup = latest(t).filter((r) => r.icao === state.selected).length > 1;
    el.className = "detail";
    el.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:baseline">
        <div><b style="font-size:16px">${callsign(cur.icao)}</b> <span class="muted">${cur.icao}</span></div>
        <div class="big c-${c}">${cur.trust}</div>
      </div>
      <svg class="spark" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
        <line x1="0" x2="${w}" y1="${h * 0.6}" y2="${h * 0.6}" stroke="#f87171" stroke-dasharray="3 3" stroke-width="1" opacity=".6"/>
        <path d="${path}" fill="none" stroke="${COLORS[c]}" stroke-width="2"/>
      </svg>
      <div class="muted" style="font-size:11px">Trust, last 2 minutes · dashed line = alert level 40</div>
      <dl>
        <dt>Altitude</dt><dd>${cur.alt.toLocaleString()} ft</dd>
        <dt>Ground speed</dt><dd>${cur.gs} kt</dd>
        <dt>Track</dt><dd>${cur.trk}°</dd>
        <dt>Position</dt><dd>${cur.lat.toFixed(3)}, ${cur.lon.toFixed(3)}</dd>
        ${dup ? "<dt>Identity</dt><dd class='c-bad'>Seen in two places</dd>" : ""}
        ${ev ? `<dt>Ground truth</dt><dd class="c-bad">${ATTACK_NAMES[ev.attack] || ev.attack}</dd>` : ""}
      </dl>
      <b style="font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.5px">Why (this second)</b>
      ${reasons.length ? `<ul class="reasons">${reasons.map((r) => `<li><b>${r.replace(/_/g, " ").toLowerCase()}</b><br><span class="muted">${text[r]}</span></li>`).join("")}</ul>`
        : '<div class="muted" style="margin-top:4px">No checks failed on the latest message.</div>'}`;
  }

  function drawKpisMini(t) {
    const al = state.data.alerts;
    const open = al.filter((a) => a.t_open <= t && a.t_close > t).length;
    const live = new Set(latest(t).map((r) => r.icao)).size;
    $("#kpis-mini").innerHTML = `<div><b>${live}</b><span>aircraft</span></div><div><b class="${open ? "c-bad" : ""}">${open}</b><span>open alerts</span></div>`;
  }

  function render() {
    const t = state.t;
    $("#scrub").value = t;
    $("#clock").textContent = fmtT(t);
    drawMap(t); drawFleet(t); drawAlerts(t); drawDetail(t); drawKpisMini(t);
  }

  function select(icao) {
    state.selected = icao;
    const r = latest(state.t).find((x) => x.icao === icao);
    if (r) map.panTo([r.lat, r.lon]);
    render();
  }

  // ---------- playback ----------
  function tick() {
    if (!state.playing) return;
    state.t = (state.t + 1) % state.data.meta.duration;
    render();
    state.timer = setTimeout(tick, 1000 / state.speed);
  }
  function setPlaying(p) {
    state.playing = p;
    $("#play").textContent = p ? "❚❚" : "▶";
    $("#play").setAttribute("aria-label", p ? "Pause" : "Play");
    clearTimeout(state.timer);
    if (p) tick();
  }

  // ---------- results & method pages ----------
  function pct(x) { const v = Math.round(x * 1000) / 10; return `${v}%`; }
  function buildResults() {
    const b = state.data.benchmark;
    if (b) {
      const f = b.fused;
      $("#kpis").innerHTML = [
        [pct(f.event_recall), "attacks detected (fused)"],
        [`${f.median_time_to_detect_s} s`, "median time to detect"],
        [f.false_alerts_per_scenario, "false alerts per 10-min scenario"],
        [f.message_f1.toFixed(2), "message-level F1"],
      ].map(([v, l]) => `<div class="kpi"><b>${v}</b><span>${l}</span></div>`).join("");

      const modes = [["rules", "Rules only"], ["ml", "ML only (LOF)"], ["fused", "Fused"]];
      const metrics = [
        ["event_recall", "Attacks detected", pct, "max"],
        ["median_time_to_detect_s", "Median time to detect", (v) => `${v} s`, "min"],
        ["false_alerts_per_scenario", "False alerts / scenario", (v) => v, "min"],
        ["message_precision", "Message precision", (v) => v.toFixed(3), "max"],
        ["message_recall", "Message recall", (v) => v.toFixed(3), "max"],
        ["message_f1", "Message F1", (v) => v.toFixed(3), "max"],
      ];
      $("#cmp").innerHTML = `<tr><th>Metric</th>${modes.map(([, n]) => `<th>${n}</th>`).join("")}</tr>` +
        metrics.map(([k, n, fmt, best]) => {
          const vals = modes.map(([mk]) => b[mk][k]);
          const target = best === "max" ? Math.max(...vals) : Math.min(...vals);
          return `<tr><td>${n}</td>${vals.map((v) => `<td class="${v === target ? "best" : ""}">${fmt(v)}</td>`).join("")}</tr>`;
        }).join("");

      const attacks = Object.keys(b.fused.detection_rate_by_attack);
      $("#by-attack").innerHTML = `<tr><th>Attack</th>${modes.map(([, n]) => `<th>${n}</th>`).join("")}</tr>` +
        attacks.map((a) => `<tr><td>${ATTACK_NAMES[a] || a}</td>${modes.map(([mk]) => {
          const r = b[mk].detection_rate_by_attack[a]; const ttd = b[mk].median_ttd_by_attack_s[a];
          return `<td>${pct(r)}${ttd !== undefined ? ` · ${ttd} s` : ""}</td>`;
        }).join("")}</tr>`).join("");
    }
    $("#events").innerHTML = "<tr><th>Attack</th><th>Callsign</th><th>Window</th><th>Detected</th><th>Time to detect</th><th>Evidence</th></tr>" +
      state.data.per_event.map((e) => `<tr><td>${ATTACK_NAMES[e.attack] || e.attack}</td><td>${e.callsign}</td>
        <td>${fmtT(e.t_start)}–${fmtT(e.t_end)}</td><td class="${e.detected ? "best" : ""}">${e.detected ? "Yes" : "No"}</td>
        <td>${e.time_to_detect_s ?? "—"}${e.time_to_detect_s !== null ? " s" : ""}</td>
        <td class="muted">${e.reasons.split(",").filter(Boolean).map((x) => x.replace(/_/g, " ").toLowerCase()).join(", ")}</td></tr>`).join("");

    const text = state.data.meta.reason_text;
    $("#rules").innerHTML = "<tr><th>Check</th><th>Fires when</th></tr>" +
      state.data.meta.reasons.map((r) => `<tr><td><code>${r}</code></td><td>${text[r]}</td></tr>`).join("");
  }

  // ---------- wiring ----------
  function wire() {
    document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
      document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${b.dataset.view}`));
      if (b.dataset.view === "live") setTimeout(() => map.invalidateSize(), 50);
    }));
    $("#play").addEventListener("click", () => setPlaying(!state.playing));
    document.querySelectorAll("[data-speed]").forEach((b) => b.addEventListener("click", () => {
      state.speed = +b.dataset.speed;
      document.querySelectorAll("[data-speed]").forEach((x) => x.classList.toggle("active", x === b));
    }));
    document.querySelectorAll("[data-filter]").forEach((b) => b.addEventListener("click", () => {
      state.filter = b.dataset.filter;
      document.querySelectorAll("[data-filter]").forEach((x) => x.classList.toggle("active", x === b));
      render();
    }));
    $("#scrub").addEventListener("input", (e) => { state.t = +e.target.value; render(); });
    $("#truth").addEventListener("change", (e) => { state.truth = e.target.checked; render(); });
    $("#fleet").addEventListener("click", (e) => { const li = e.target.closest("[data-icao]"); if (li) select(li.dataset.icao); });
    $("#alerts").addEventListener("click", (e) => {
      const li = e.target.closest("[data-icao]"); if (!li) return;
      const a = state.data.alerts.find((x) => x.icao === li.dataset.icao);
      if (a && state.t < a.t_open) state.t = a.t_open;
      select(li.dataset.icao);
    });
    document.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT" && e.target.type !== "range") return;
      if (e.code === "Space") { e.preventDefault(); setPlaying(!state.playing); }
    });
  }

  fetch("data/scenario.json").then((r) => r.json()).then((data) => {
    // Index frames by second so a missing second can never shift the timeline.
    const byT = [];
    for (const f of data.frames) byT[f[0]] = f;
    data.frames = byT;
    state.data = data;
    $("#scrub").max = data.meta.duration - 1;
    initMap(); wire(); buildResults();
    state.t = 60;
    render();
    $("#loading").classList.add("hide");
    setPlaying(true);
  }).catch((err) => {
    $("#loading").textContent = `Could not load scenario data (${err.message}). Run "python -m adsb_guard run" first.`;
  });
})();
