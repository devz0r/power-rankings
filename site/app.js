"use strict";

const TIERS = ["S", "A", "B", "C", "D", "E", "F"];
// Tiers split at natural gaps in the ratings, so the names describe standing
// relative to the league rather than fixed thresholds.
const TIER_NAMES = {
  S: "Lombardi or Bust",
  A: "Legit Threats",
  B: "Nobody Wants This Matchup",
  C: "Coin-Flip Club",
  D: "Hanging Around",
  E: "Scouting College QBs",
  F: "On the Clock",
};
const $ = (sel, root = document) => root.querySelector(sel);

const state = { data: null, sort: "rank", asc: true, notes: true, mode: "week", history: [], week: null, qbs: {} };
// The QB rankings site lives on the same domain; its ratings are shown for
// context only.
const QB_SITE = "/QBrankings/";
// Teams closer than this (in points) are shown as tied.
const NEAR_TIE = 0.5;

const fmt = {
  pts: (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(1),
  pct: (v) => (v >= 0.995 ? ">99%" : v < 0.005 ? "<1%" : Math.round(v * 100) + "%"),
  record: (t) => `${t.wins}-${t.losses}${t.ties ? "-" + t.ties : ""}`,
};

function el(tag, attrs = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const kid of kids) if (kid != null) node.append(kid);
  return node;
}

function logo(team, cls = "logo") {
  const img = el("img", { class: cls, src: `logos/${team.team}.png`, alt: "", loading: "lazy" });
  img.addEventListener("error", () => {
    // Bundled copy first, then the original URL, then a lettered circle.
    if (!img.dataset.retried) {
      img.dataset.retried = "1";
      img.src = team.logo;
      return;
    }
    const fallback = el("span", { class: "logo-fallback", text: team.abbr });
    fallback.style.background = team.color;
    img.replaceWith(fallback);
  });
  return img;
}

function change(t) {
  const n = t.rank_change;
  if (n > 0) return el("span", { class: "up", text: "▲" + n, title: `Up ${n} from #${t.previous_rank}` });
  if (n < 0) return el("span", { class: "down", text: "▼" + -n, title: `Down ${-n} from #${t.previous_rank}` });
  return el("span", { class: "flat", text: "–" });
}

// Rank labels, with near-ties sharing the first team's rank ("T22").
function rankLabels(teams, value) {
  const order = [...teams].sort((a, b) => value(b) - value(a) || a.rank - b.rank);
  const labels = {};
  for (let i = 0; i < order.length; ) {
    let j = i + 1;
    while (j < order.length && value(order[i]) - value(order[j]) < NEAR_TIE) j++;
    for (let k = i; k < j; k++) labels[order[k].team] = { rank: k + 1, text: (j - i > 1 ? "T" : "") + (i + 1) };
    i = j;
  }
  return labels;
}

function rangeBar(t, lo, hi) {
  const span = hi - lo;
  const pos = (v) => ((v - lo) / span) * 100;
  const bar = el("div", { class: "range", title: `80% range ${fmt.pts(t.range[0])} to ${fmt.pts(t.range[1])}` });
  const fill = el("i");
  fill.style.left = pos(t.range[0]) + "%";
  fill.style.width = pos(t.range[1]) - pos(t.range[0]) + "%";
  const dot = el("b");
  dot.style.left = pos(t.rating) + "%";
  bar.append(fill, dot);
  return bar;
}

const sorters = {
  rank: (t) => t.rank,
  name: (t) => t.name,
  rating: (t) => -t.rating,
  record: (t) => -(t.wins + t.ties / 2) / Math.max(1, t.wins + t.losses + t.ties),
  sor: (t) => t.strength_of_record_rank,
  playoffs: (t) => -t.odds.make_playoffs,
  sb: (t) => -t.odds.win_super_bowl,
  vegas: (t) => -(t.vegas_difference ?? 0),
};

function renderRankings() {
  const healthy = state.mode === "healthy";
  const value = (t) => (healthy ? t.healthy_rating : t.rating);
  const labels = rankLabels(state.data.teams, value);
  // In healthy mode show each team at its healthy strength, same uncertainty.
  const teams = state.data.teams.map((t) => {
    const shift = value(t) - t.rating;
    return { ...t, full: t, rank: labels[t.team].rank, rating: value(t), range: t.range.map((r) => r + shift) };
  });
  const showNotes = state.notes && !healthy;
  $("#healthy-note").hidden = !healthy;
  $("#show-notes").disabled = healthy;
  const lo = Math.min(...teams.map((t) => t.range[0]));
  const hi = Math.max(...teams.map((t) => t.range[1]));
  const key = sorters[state.sort];
  const rows = [...teams].sort((a, b) => {
    const x = key(a), y = key(b);
    const c = x < y ? -1 : x > y ? 1 : a.rank - b.rank;
    return state.asc ? c : -c;
  });

  document.querySelectorAll("#rank-table th[data-sort]").forEach((th) => {
    const active = th.dataset.sort === state.sort;
    th.classList.toggle("sorted", active);
    th.classList.toggle("asc", active && !state.asc);
    th.setAttribute("aria-sort", active ? (state.asc ? "ascending" : "descending") : "none");
  });

  const body = $("#rank-table tbody");
  body.replaceChildren(
    ...rows.flatMap((t) => {
      const vd = healthy ? null : t.vegas_difference; // Vegas prices this week's lineup
      const tr = el("tr", { class: "row" + (showNotes && t.note ? " has-note" : ""), tabindex: "0" });
      tr.append(
        el("td", { class: "num", text: labels[t.team].text }),
        el("td", { class: "chg" }, healthy ? null : change(t)),
        el("td", {}, el("div", { class: "team" }, logo(t), el("div", {}, t.name, el("small", {}, healthy ? "" : t.starter ?? "")))),
        el("td", { class: "num" }, healthy ? null : el("span", { class: `tier-chip tier-${t.tier}`, text: t.tier, title: TIER_NAMES[t.tier] }), el("span", { class: "rating", text: fmt.pts(t.rating) })),
        el("td", { class: "range-col" }, rangeBar(t, lo, hi)),
        el("td", { class: "num", text: fmt.record(t) }),
        el("td", { class: "num hide-sm", text: t.strength_of_record_rank }),
        el("td", { class: "num hide-sm", text: fmt.pct(t.odds.make_playoffs) }),
        el("td", { class: "num hide-sm", text: fmt.pct(t.odds.win_super_bowl) }),
        el("td", { class: "num hide-md " + (vd > 1 ? "up" : vd < -1 ? "down" : "flat"), text: vd == null ? "–" : fmt.pts(vd) }),
      );
      const open = () => showDetail(t.full);
      tr.addEventListener("click", open);
      tr.addEventListener("keydown", (e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), open()));
      if (!showNotes || !t.note) return [tr];
      const noteRow = el("tr", { class: "note-row" }, el("td", { colspan: "10", text: t.note }));
      noteRow.addEventListener("click", open);
      return [tr, noteRow];
    }),
  );
}

function renderTiers() {
  const { teams } = state.data;
  const list = $("#tier-list");
  list.replaceChildren(
    ...TIERS.map((tier) => {
      const members = teams.filter((t) => t.tier === tier).sort((a, b) => a.rank - b.rank);
      const label = el("div", { class: `tier-label tier-${tier}`, text: TIER_NAMES[tier] });
      const body = el("div", { class: "tier-body" });
      if (!members.length) body.append(el("span", { class: "empty", text: "No teams in this tier right now" }));
      for (const t of members) {
        const btn = el("button", { class: "logo-btn", title: `${t.rank}. ${t.name} (${fmt.pts(t.rating)})`, "aria-label": `${t.rank}. ${t.name}, rating ${fmt.pts(t.rating)}` });
        btn.append(logo(t, ""), el("span", { class: "abbr", text: t.abbr }));
        btn.addEventListener("click", () => showDetail(t));
        body.append(btn);
      }
      return el("div", { class: "tier-row" }, label, body);
    }),
  );
}

function renderGames() {
  const { games, next_week } = state.data;
  const byTeam = Object.fromEntries(state.data.teams.map((t) => [t.team, t]));
  const body = $("#games-table tbody");
  if (!games.length) {
    body.replaceChildren(el("tr", {}, el("td", { colspan: "7", text: "No games scheduled." })));
    return;
  }
  const rows = [...games].sort((a, b) => Math.abs(b.model_line - (b.market_line ?? b.model_line)) - Math.abs(a.model_line - (a.market_line ?? a.model_line)));
  body.replaceChildren(
    ...rows.map((g) => {
      const gap = g.market_line == null ? null : g.model_line - g.market_line;
      const away = byTeam[g.away], home = byTeam[g.home];
      const ps = g.projected_score;
      const projected = ps ? `${away.abbr} ${Math.round(ps.away)}, ${home.abbr} ${Math.round(ps.home)}` : "–";
      const total = g.model_total == null ? "–" : `${g.model_total.toFixed(1)} / ${g.market_total == null ? "–" : g.market_total.toFixed(1)}`;
      return el(
        "tr",
        {},
        el("td", {}, el("div", { class: "team" }, logo(away), `${away.abbr} @ ${home.abbr}`, logo(home), g.starter_warning ? el("span", { class: "warn", role: "img", title: g.starter_warning, "aria-label": g.starter_warning, text: "⚠" }) : null)),
        el("td", { class: "num", text: projected }),
        el("td", { class: "num", text: fmt.pts(g.model_line) }),
        el("td", { class: "num", text: g.market_line == null ? "–" : fmt.pts(g.market_line) }),
        el("td", { class: "num " + (gap == null ? "flat" : Math.abs(gap) >= 3 ? "up" : "flat"), text: gap == null ? "–" : fmt.pts(gap) }),
        el("td", { class: "num hide-md", text: total }),
        el("td", { class: "num hide-sm", text: fmt.pct(g.home_win_probability) }),
      );
    }),
  );
  $("#view-games .note").prepend(`Week ${next_week}, biggest model–Vegas disagreements first. `);
}

const BAR_LABELS = [
  ["offense", "Offense"], ["defense", "Defense"], ["special_teams", "Special teams"],
  ["scoring", "Scoring margin"], ["quarterback", "This week's QB"], ["injuries", "Injuries"],
];

function showDetail(t) {
  const d = $("#detail");
  d.style.setProperty("--team", t.color);
  const max = Math.max(4, ...BAR_LABELS.map(([k]) => Math.abs(t.breakdown[k])));
  const bars = BAR_LABELS.map(([k, name]) => {
    const v = t.breakdown[k];
    const fill = el("div", { class: "fill " + (v >= 0 ? "pos" : "neg") });
    fill.style.width = (Math.abs(v) / max) * 50 + "%";
    return el("div", { class: "bar" }, el("span", { text: name }), el("div", { class: "track" }, fill), el("span", { class: "val", text: fmt.pts(v) }));
  });

  const game = (g) =>
    g ? `${g.opponent_name} ${g.score}, week ${g.week}${g.opponent_starter ? ` (vs ${g.opponent_starter})` : ""}` : "–";
  const off = t.offseason;
  const why = [off.qb_changed && (off.veteran_qb ? "new veteran QB" : "new QB"), off.coach_changed && "new head coach"].filter(Boolean).join(", ");
  const kv = (rows) => el("div", { class: "kv" }, ...rows.map(([a, b]) => el("div", {}, el("span", { text: a }), el("span", { text: b }))));

  d.replaceChildren(
    el("div", { class: "d-head" },
      logo(t),
      el("div", {}, el("h2", { text: `#${t.rank} ${t.name}` }), el("p", { text: `${t.division} · ${fmt.record(t)} · ${t.starter ? "QB " + t.starter : ""}` })),
      el("button", { class: "d-close", "aria-label": "Close", text: "×", onclick: () => d.close() }),
    ),
    el("div", { class: "d-body" },
      t.note ? el("p", { class: "d-note", text: t.note }) : null,
      el("div", { class: "stats" },
        stat(fmt.pts(t.rating), "rating this week"),
        stat(fmt.pts(t.healthy_rating), "healthy, main QB"),
        stat(`${fmt.pts(t.range[0])} to ${fmt.pts(t.range[1])}`, "80% range"),
        stat(fmt.pct(t.chance_best), "chance truly #1"),
      ),
      el("div", {}, el("h3", { text: "Where the rating comes from" }), el("div", { class: "bars" }, ...bars)),
      cqrSection(t),
      el("div", {}, el("h3", { text: "Résumé (not part of the rank)" }),
        kv([
          ["Strength of record", `#${t.strength_of_record_rank} (${fmt.pct(t.strength_of_record)} of a playoff team would match it)`],
          ["Point differential", (t.point_diff > 0 ? "+" : "") + t.point_diff],
          ["Best win", game(t.best_win)],
          ["Worst loss", game(t.worst_loss)],
          ["Schedule left", t.remaining_schedule == null ? "–" : `${fmt.pts(t.remaining_schedule)} avg opponent (#${t.remaining_schedule_rank} hardest)`],
        ])),
      el("div", {}, el("h3", { text: "Rest of season" }),
        kv([
          ["Projected wins", t.odds.projected_wins.toFixed(1)],
          ["Make playoffs", fmt.pct(t.odds.make_playoffs)],
          ["Win division", fmt.pct(t.odds.win_division)],
          ["1 seed (bye)", fmt.pct(t.odds.top_seed)],
          ["Win conference", fmt.pct(t.odds.win_conference)],
          ["Win Super Bowl", fmt.pct(t.odds.win_super_bowl)],
        ])),
      el("div", {}, el("h3", { text: "Context" }),
        kv([
          ["Preseason rating", `${fmt.pts(t.preseason_rating)}${why ? " (" + why + ")" : ""}`],
          ["Change since last week", `${fmt.pts(t.rating_change)} points`],
          ["Vegas rating", t.vegas_rating == null ? "–" : `${fmt.pts(t.vegas_rating)} (model ${t.vegas_difference > 0 ? "higher" : "lower"} by ${Math.abs(t.vegas_difference).toFixed(1)})`],
        ])),
    ),
  );
  d.showModal();
}

// This week's starter on the CQR quarterback site, or null if they aren't rated.
function cqrSection(t) {
  const q = state.qbs[t.starter];
  if (!q) return null;
  const rows = [["CQR this season", `${q.cqr.toFixed(1)}${q.rank ? ` (#${q.rank} QB)` : " (too few dropbacks to rank)"}`]];
  if (q.range) rows.push(["Margin of error", `${Math.round(q.range[0])} to ${Math.round(q.range[1])}`]);
  return el("div", {},
    el("h3", { text: `${t.starter} (not part of the rank)` }),
    el("div", { class: "kv" }, ...rows.map(([a, b]) => el("div", {}, el("span", { text: a }), el("span", { text: b })))),
    el("p", { class: "note" }, "CQR runs from 0 to 100, and 50 is an average quarterback. See the ", el("a", { href: QB_SITE, text: "full QB rankings" }), "."));
}

function stat(value, label) {
  return el("div", { class: "stat" }, el("b", { text: value }), el("span", { text: label }));
}

const UNITS = ["offense", "defense", "special_teams", "scoring", "quarterback", "injuries", "rating"];
const unitState = { key: "offense", asc: false };

function unitValue(t, key) {
  return key === "rating" ? t.rating : t.breakdown[key];
}

function renderUnits() {
  const { teams } = state.data;
  const ranks = {};
  for (const key of UNITS) {
    const order = [...teams].sort((a, b) => unitValue(b, key) - unitValue(a, key));
    ranks[key] = Object.fromEntries(order.map((t, i) => [t.team, i + 1]));
  }
  const { key, asc } = unitState;
  const rows = [...teams].sort((a, b) => {
    const c = key === "name" ? a.name.localeCompare(b.name) : unitValue(b, key) - unitValue(a, key);
    return asc ? -c : c;
  });
  document.querySelectorAll("#units-table th[data-unit]").forEach((th) => {
    const active = th.dataset.unit === key;
    th.classList.toggle("sorted", active);
    th.classList.toggle("asc", active && asc);
    th.setAttribute("aria-sort", active ? (asc ? "ascending" : "descending") : "none");
  });
  $("#units-table tbody").replaceChildren(
    ...rows.map((t) => {
      const tr = el("tr", { class: "row", tabindex: "0" },
        el("td", {}, el("div", { class: "team" }, logo(t), t.name)),
        ...UNITS.map((k) => {
          const v = unitValue(t, k);
          const cls = "num " + (v > 0.05 ? "up" : v < -0.05 ? "down" : "flat") + (k === key ? " sorted-col" : "");
          return el("td", { class: cls }, fmt.pts(v), el("span", { class: "unit-rank", text: ranks[k][t.team] }));
        }),
      );
      const open = () => showDetail(t);
      tr.addEventListener("click", open);
      tr.addEventListener("keydown", (e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), open()));
      return tr;
    }),
  );
}

function grade(games) {
  const out = { n: games.length, model: 0, vegas: 0, decided: 0, missM: 0, missV: 0, w: 0, l: 0, p: 0 };
  for (const g of games) {
    const actual = g.home_score - g.away_score;
    out.missM += Math.abs(g.model_line - actual) / games.length;
    out.missV += Math.abs(g.market_line - actual) / games.length;
    if (actual !== 0) {
      out.decided++;
      out.model += g.model_line * actual > 0;
      out.vegas += g.market_line * actual > 0;
    }
    const side = (g.model_line - g.market_line) * (actual - g.market_line);
    if (side > 0) out.w++; else if (side < 0) out.l++; else out.p++;
  }
  return out;
}

const spreadRecord = (r) => `${r.w}-${r.l}${r.p ? "-" + r.p : ""}`;

function renderRecord() {
  const games = state.history.filter((g) => g.season === state.data.season && g.home_score != null && g.market_line != null);
  const summary = $("#record-summary");
  if (!games.length) {
    summary.replaceChildren(el("p", { class: "note", text: "No graded predictions yet this season." }));
    return;
  }
  const weeks = [...new Set(games.map((g) => g.week))].sort((a, b) => b - a);
  state.week ??= weeks[0];
  const share = (k, n) => Math.round((100 * k) / n) + "%";
  const all = grade(games);
  summary.replaceChildren(
    stat(`${share(all.model, all.decided)} vs ${share(all.vegas, all.decided)}`, "winners picked, model vs Vegas"),
    stat(`${all.missM.toFixed(2)} vs ${all.missV.toFixed(2)}`, "average miss in points"),
    stat(spreadRecord(all), "against the closing spread"),
    stat(String(all.n), "games graded"),
  );
  $("#record-weeks tbody").replaceChildren(
    ...weeks.map((week) => {
      const r = grade(games.filter((g) => g.week === week));
      const cell = (text, cls = "") => el("td", { class: "num " + cls, text });
      const tr = el("tr", { class: "row" + (week === state.week ? " picked" : ""), tabindex: "0" },
        el("td", { text: "Week " + week }), cell(r.n),
        cell(`${r.model}/${r.decided}`), cell(`${r.vegas}/${r.decided}`),
        cell(r.missM.toFixed(1), r.missM < r.missV ? "up" : ""), cell(r.missV.toFixed(1)), cell(spreadRecord(r)));
      const pick = () => { state.week = week; renderRecord(); };
      tr.addEventListener("click", pick);
      tr.addEventListener("keydown", (e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), pick()));
      return tr;
    }),
  );
  const abbr = Object.fromEntries(state.data.teams.map((t) => [t.team, t.abbr]));
  $("#record-title").textContent = `Week ${state.week} games`;
  $("#record-games tbody").replaceChildren(
    ...games.filter((g) => g.week === state.week).map((g) => {
      const actual = g.home_score - g.away_score;
      const m = Math.abs(g.model_line - actual), v = Math.abs(g.market_line - actual);
      return el("tr", {},
        el("td", { text: `${abbr[g.away]} ${g.away_score}, ${abbr[g.home]} ${g.home_score}` }),
        el("td", { class: "num", text: fmt.pts(g.model_line) }),
        el("td", { class: "num", text: fmt.pts(g.market_line) }),
        el("td", { class: "num", text: fmt.pts(actual) }),
        el("td", { class: "num " + (m < v ? "up" : ""), text: m < v ? "Model" : v < m ? "Vegas" : "Even" }));
    }),
  );
}

function setView(view) {
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.view === view)));
  document.querySelectorAll(".view").forEach((s) => (s.hidden = s.id !== "view-" + view));
  try { localStorage.setItem("view", view); } catch (e) { /* storage may be blocked */ }
  if (location.hash !== "#" + view) history.replaceState(null, "", "#" + view);
}

function init(data) {
  state.data = data;
  const when = new Date(data.generated).toLocaleDateString(undefined, { month: "long", day: "numeric" });
  $("#subtitle").textContent = `${data.season} season through week ${data.through_week} · updated ${when} · ratings are points vs. an average team, ±${data.rating_sd.toFixed(1)}`;
  renderRankings();
  renderTiers();
  renderGames();
  renderUnits();
  renderRecord();
  document.querySelectorAll(".segmented button").forEach((b) => b.addEventListener("click", () => {
    state.mode = b.dataset.mode;
    document.querySelectorAll(".segmented button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    renderRankings();
  }));
  document.querySelectorAll("#units-table th[data-unit]").forEach((th) => {
    const sort = () => {
      // Numbers start best-first, names A-Z; clicking again flips.
      unitState.asc = unitState.key === th.dataset.unit ? !unitState.asc : false;
      unitState.key = th.dataset.unit;
      renderUnits();
    };
    th.tabIndex = 0;
    th.addEventListener("click", sort);
    th.addEventListener("keydown", (e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), sort()));
  });

  document.querySelectorAll("#rank-table th[data-sort]").forEach((th) => {
    const sort = () => {
      state.asc = state.sort === th.dataset.sort ? !state.asc : true;
      state.sort = th.dataset.sort;
      renderRankings();
    };
    th.tabIndex = 0;
    th.addEventListener("click", sort);
    th.addEventListener("keydown", (e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), sort()));
  });
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
  try { state.notes = localStorage.getItem("notes") !== "off"; } catch (e) { /* ignore */ }
  const toggle = $("#show-notes");
  toggle.checked = state.notes;
  toggle.addEventListener("change", () => {
    state.notes = toggle.checked;
    try { localStorage.setItem("notes", state.notes ? "on" : "off"); } catch (e) { /* ignore */ }
    renderRankings();
  });
  renderRankings();
  $("#detail").addEventListener("click", (e) => e.target === e.currentTarget && e.currentTarget.close());

  let saved = null;
  try { saved = localStorage.getItem("view"); } catch (e) { /* ignore */ }
  const wanted = location.hash.slice(1) || saved;
  setView(["rankings", "tiers", "units", "games", "record", "method"].includes(wanted) ? wanted : "rankings");
}

fetch("rankings.json", { cache: "no-cache" })
  .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
  .then(async (data) => {
    // Optional: team cards simply leave CQR out if the QB site can't be read.
    fetch(`${QB_SITE}data/${data.season}.json`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => { if (d) state.qbs = Object.fromEntries(d.qbs.filter((q) => q.cqr != null).map((q) => [q.name, q])); })
      .catch(() => {});
    // The track record is extra: the page works without it.
    try {
      const r = await fetch("history.json", { cache: "no-cache" });
      if (r.ok) state.history = (await r.json()).games;
    } catch (e) { /* leave it empty */ }
    init(data);
  })
  .catch((err) => {
    $("#subtitle").textContent = "";
    const box = $("#error");
    box.hidden = false;
    box.textContent = `Couldn't load rankings.json (${err.message}). If you opened this file directly, serve the folder instead: python3 -m http.server -d site`;
  });
