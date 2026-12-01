'use strict';
// Therapist view: how the person is using EyeMeanIt on this computer, for the therapist or caregiver who sets it up.
// Counts, a slip map (which keys are missed, from what was typed against what was spoken) and suggested settings
// that the therapist applies with one tap; nothing changes by itself. Not a clinical assessment.
// Stored only in this browser (localStorage), never uploaded. Collect-mode practice rows count for the slip map only.

const USAGE_KEY = 'eyemeanit-usage';
const USAGE_MAX = 3000;   // events kept (oldest dropped first)
const MIN_MSGS = 5;       // typed messages needed before suggesting anything
const MIN_USES = 3;       // a key needs this many uses before its slip rate is shown
const CHANGED_KEY = 'eyemeanit-settings-changed';  // when a suggestion or preset was last applied

function usageRead() {
  try { return JSON.parse(localStorage.getItem(USAGE_KEY) || '[]'); } catch (e) { return []; }
}

function usageLog(ev) {
  const e = { t: Date.now(), ...ev };
  if (Array.isArray(e.cands)) { e.n = e.cands.length; delete e.cands; }
  const log = usageRead();
  log.push(e);
  try { localStorage.setItem(USAGE_KEY, JSON.stringify(log.slice(-USAGE_MAX))); } catch (err) { /* storage full or blocked */ }
}

// ---------- slips: what was meant against what was typed ----------

const KEYPOS = {};
ROWS.forEach((r, i) => [...r].forEach((ch, j) => { KEYPOS[ch] = [j + OFFSETS[i], i]; }));
const isNear = (a, b) => KEYPOS[a] && KEYPOS[b] &&
  Math.hypot(KEYPOS[a][0] - KEYPOS[b][0], KEYPOS[a][1] - KEYPOS[b][1]) <= 1.3;

function initials(text) {  // same rule as eyemeanit/abbreviate.py
  let out = '';
  for (let tok of String(text || '').toLowerCase().split(/\s+/)) {
    tok = tok.replace(/^[^a-z0-9]+/, '');
    if (tok && tok[0] >= 'a' && tok[0] <= 'z') out += tok[0];
  }
  return out;
}

function align(m, t) {  // edit-distance alignment: ok, sub, drop (meant key missing), extra / double (typed key added)
  const D = Array.from({ length: m.length + 1 }, (_, i) => Array.from({ length: t.length + 1 }, (_, j) => (i ? (j ? 0 : i) : j)));
  for (let i = 1; i <= m.length; i++) {
    for (let j = 1; j <= t.length; j++) {
      D[i][j] = Math.min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (m[i - 1] === t[j - 1] ? 0 : 1));
    }
  }
  const ops = [];
  let i = m.length, j = t.length;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && D[i][j] === D[i - 1][j - 1] + (m[i - 1] === t[j - 1] ? 0 : 1)) {
      ops.unshift(m[i - 1] === t[j - 1] ? { op: 'ok', m: m[i - 1] } : { op: 'sub', m: m[i - 1], t: t[j - 1] });
      i--; j--;
    } else if (i > 0 && D[i][j] === D[i - 1][j] + 1) {
      ops.unshift({ op: 'drop', m: m[i - 1] });
      i--;
    } else {
      const c = t[j - 1];
      ops.unshift({ op: c === t[j - 2] || c === t[j] ? 'double' : 'extra', t: c });
      j--;
    }
  }
  return { dist: D[m.length][t.length], ops };
}

function slipStats(events) {
  const keys = {};
  const pairs = {};
  const kinds = { near: 0, far: 0, drop: 0, double: 0, extra: 0 };
  let letters = 0, msgs = 0;
  const K = (c) => (keys[c] = keys[c] || { uses: 0, slips: 0 });
  const bump = (k) => { pairs[k] = (pairs[k] || 0) + 1; };
  for (const e of events) {
    const meant = initials(e.kind === 'practice' ? e.target : e.text);
    const typed = e.typed || '';
    if (!meant || !typed) continue;
    const { dist, ops } = align(meant, typed);
    if (dist > Math.max(2, Math.ceil(meant.length / 2))) continue;  // too far apart to say which key slipped
    msgs++;
    letters += meant.length;
    for (const o of ops) {
      if (o.op === 'ok') K(o.m).uses++;
      else if (o.op === 'sub') { K(o.m).uses++; K(o.m).slips++; kinds[isNear(o.m, o.t) ? 'near' : 'far']++; bump(`${o.m}>${o.t}`); }
      else if (o.op === 'drop') { K(o.m).uses++; K(o.m).slips++; kinds.drop++; bump(`${o.m}>`); }
      else { kinds[o.op]++; bump(`${o.t}+`); }
    }
  }
  const slips = kinds.near + kinds.far + kinds.drop + kinds.double + kinds.extra;
  return { keys, pairs, kinds, letters, msgs, slips };
}

// ---------- the report ----------

const median = (xs) => {
  const v = xs.filter((x) => x != null).sort((a, b) => a - b);
  return v.length ? v[Math.floor((v.length - 1) / 2)] : null;
};
const pct = (a, b) => (b ? `${Math.round((100 * a) / b)}%` : '–');

function since(range) {
  if (range === 'all') return 0;
  if (range === '7') return Date.now() - 7 * 864e5;
  const d = new Date(); d.setHours(0, 0, 0, 0); return d.getTime();
}

function summarize(range, from = 0) {
  const ev = usageRead().filter((e) => e.t >= Math.max(since(range), from));
  const spoke = ev.filter((e) => e.kind === 'spoke');
  const typed = spoke.filter((e) => e.source === 'typed');
  const none = ev.filter((e) => e.kind === 'none');
  const decoded = [...typed, ...none];
  const top = {};
  for (const e of spoke) if (e.text) top[e.text] = (top[e.text] || 0) + 1;
  const modes = {};
  for (const e of ev) if (e.mode) modes[e.mode] = (modes[e.mode] || 0) + 1;
  return {
    events: ev.length,
    spoke: spoke.length,
    typed: typed.length,
    quick: spoke.filter((e) => e.source === 'quick').length,
    repeat: spoke.filter((e) => e.source === 'repeat').length,
    first: typed.filter((e) => e.pick === 0).length,
    asked: decoded.filter((e) => e.asked).length,
    decoded: decoded.length,
    none: none.length,
    fail: ev.filter((e) => e.kind === 'fail').length,
    timeMs: median(typed.map((e) => e.totalMs)),
    dels: typed.length ? typed.reduce((a, e) => a + (e.dels || 0), 0) / typed.length : null,
    top: Object.entries(top).sort((a, b) => b[1] - a[1]).slice(0, 5),
    mode: Object.entries(modes).sort((a, b) => b[1] - a[1]).map(([m]) => m)[0] || S.mode,
    slip: slipStats([...typed, ...ev.filter((e) => e.kind === 'practice')]),
  };
}

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, Math.round(v * 100) / 100));

function setSettings(values, mode, label) {
  Object.assign(SET, values);
  applySettings();
  if (mode && S.mode !== mode) setMode(mode);
  // Suggestions start again from messages typed with the new settings, so one tap can't keep escalating them.
  try { localStorage.setItem(CHANGED_KEY, String(Date.now())); } catch (e) { /* not saved */ }
  usageLog({ kind: 'settings', label: label || 'Settings changed', values: { ...SET }, mode: mode || S.mode });
}

function lastChange() {
  try { return +localStorage.getItem(CHANGED_KEY) || 0; } catch (e) { return 0; }
}

function suggestions(range) {
  const changed = lastChange();
  const r = summarize(range, changed);
  const out = [];
  const sl = r.slip;
  const scan = r.mode === 'scan';
  if (r.typed < MIN_MSGS && sl.msgs < MIN_MSGS) {
    const n = Math.max(r.typed, sl.msgs);
    return [{ text: changed && changed >= since(range)
      ? `Settings were changed ${new Date(changed).toLocaleString()}. New suggestions appear after ${MIN_MSGS} messages with the new settings (${n} so far).`
      : `Not enough typed messages yet (${n} of ${MIN_MSGS}). Suggestions appear once there are more.` }];
  }
  const rate = sl.letters ? sl.slips / sl.letters : 0;
  if (sl.letters && rate >= 0.15 && sl.kinds.near >= Math.max(3, 0.4 * sl.slips) && SET.keyScale < 1.4) {
    const v = clamp(SET.keyScale + 0.1, 0.8, 1.4);
    out.push({ text: `${pct(sl.kinds.near, sl.letters)} of letters landed on a neighbouring key. Bigger keys may help.`,
               label: `Key size ${Math.round(v * 100)}%`, apply: (lab) => setSettings({ keyScale: v }, null, lab) });
  }
  if (sl.kinds.drop >= 3 && sl.kinds.drop >= 0.3 * sl.slips) {
    if (scan) {
      const v = clamp(SET.dwell + 200, 400, 2000);
      out.push({ text: `Letters were missed ${sl.kinds.drop} times. A slower scan gives more time to press.`,
                 label: `Scan step ${v} ms`, apply: (lab) => setSettings({ dwell: v }, null, lab) });
    } else {
      const v = clamp(SET.grace + 100, 100, 800);
      out.push({ text: `Letters were missed ${sl.kinds.drop} times: the eyes may leave the key before it is typed. A longer grace keeps the key while the eyes wander.`,
                 label: `Grace ${v} ms`, apply: (lab) => setSettings({ grace: v }, null, lab) });
    }
  }
  if (sl.kinds.double >= 3) {
    if (scan) {
      const v = clamp(SET.debounce + 150, 100, 1200);
      out.push({ text: `Letters were typed twice ${sl.kinds.double} times. Ignoring presses that come very close together may help.`,
                 label: `Ignore presses under ${v} ms`, apply: (lab) => setSettings({ debounce: v }, null, lab) });
    } else {
      const v = clamp(SET.dwell + 150, 400, 2000);
      out.push({ text: `Letters were typed twice ${sl.kinds.double} times. A slightly longer dwell may help.`,
                 label: `Dwell ${v} ms`, apply: (lab) => setSettings({ dwell: v }, null, lab) });
    }
  }
  if (r.typed >= MIN_MSGS && r.dels != null && r.dels >= 1.5 && !scan) {
    const v = clamp(SET.settle + 100, 0, 800);
    out.push({ text: `About ${r.dels.toFixed(1)} letters deleted per message. Ignoring quick glances over keys may reduce mistakes.`,
               label: `Settle time ${v} ms`, apply: (lab) => setSettings({ settle: v }, null, lab) });
  }
  if (r.decoded >= MIN_MSGS && r.none / r.decoded >= 0.4) {
    out.push({ text: `"None of these" was chosen on ${pct(r.none, r.decoded)} of messages. Adding the person's frequent messages to My phrases makes them come first.`,
               label: 'Open My phrases', apply: () => { closeTherapist(); openPersonal(); } });
  }
  if (!out.length) out.push({ text: 'No changes suggested: these settings look fine for the messages so far.' });
  return out;
}

const PRESETS = [
  ['Steady gaze', 'The default settings.', { keyScale: 1, settle: 0, grace: 180, debounce: 350, speak2: false, dwell: 900 }],
  ['Involuntary movement', 'Bigger keys, quick glances ignored, a longer grace, and Speak needs a longer look.',
   { keyScale: 1.25, settle: 300, grace: 400, speak2: true, dwell: 1200 }],
  ['Tires easily', 'Slightly bigger keys and a shorter dwell. Add frequent messages to My phrases too.',
   { keyScale: 1.1, settle: 100, grace: 250, speak2: false, dwell: 800 }],
  ['Switch user', 'Row-column scanning with a slower step; presses closer than half a second are ignored.',
   { debounce: 500, speak2: true, dwell: 1200 }, 'scan'],
];

// ---------- drawing ----------

function h(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

function button(label, fn, cls = 'tv-btn') {
  const b = h('button', cls, label);
  b.type = 'button';
  b.addEventListener('click', fn);
  return b;
}

function tile(label, num, sub) {
  const t = h('div', 'tv-tile');
  t.append(h('div', 'tv-label', label), h('div', 'tv-num', num), h('div', 'tv-sub', sub));
  return t;
}

const BINS = [0.05, 0.12, 0.2, 0.35];  // slip-rate steps for the heat map: s0 .. s4

function slipMap(sl) {
  const kb = h('div', 'tv-kb');
  ROWS.forEach((letters, i) => {
    const row = h('div', 'tv-row');
    row.style.paddingLeft = `${OFFSETS[i] * 58}px`;
    for (const ch of letters) {
      const k = sl.keys[ch] || { uses: 0, slips: 0 };
      const rate = k.uses ? k.slips / k.uses : 0;
      const few = k.uses < MIN_USES;
      const cell = h('div', `tv-key ${few ? 'few' : 's' + BINS.filter((b) => rate >= b).length}`);
      cell.append(h('b', null, ch), h('small', null, few ? (k.uses ? `${k.uses} use${k.uses > 1 ? 's' : ''}` : '') : `${k.slips}/${k.uses}`));
      cell.title = few ? `${ch}: too few uses to say` : `${ch}: meant ${k.uses} times, slipped ${k.slips} (${pct(k.slips, k.uses)})`;
      row.append(cell);
    }
    kb.append(row);
  });
  return kb;
}

function describePair(k) {
  if (k.endsWith('>')) return `${k[0]} missed`;
  if (k.endsWith('+')) return `${k[0]} typed twice or extra`;
  return `${k[0]} typed as ${k[2]}`;
}

// ---------- trends over time (2D small multiples, one axis each; markers = settings applied here) ----------

const DAY = 864e5;
const dayStart = (t) => { const d = new Date(t); d.setHours(0, 0, 0, 0); return d.getTime(); };
const SVGNS = 'http://www.w3.org/2000/svg';
function sv(tag, attrs, text) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  if (text != null) e.textContent = text;
  return e;
}

function dailySeries(range) {
  const ev = usageRead().filter((e) => e.t >= since(range));
  const days = new Map();
  for (const e of ev) {
    const d = dayStart(e.t);
    if (!days.has(d)) days.set(d, []);
    days.get(d).push(e);
  }
  const rows = [...days.keys()].sort((a, b) => a - b).map((d) => {
    const es = days.get(d);
    const typed = es.filter((e) => e.kind === 'spoke' && e.source === 'typed');
    const none = es.filter((e) => e.kind === 'none').length;
    const sl = slipStats([...typed, ...es.filter((e) => e.kind === 'practice')]);
    return {
      day: d,
      spoke: es.filter((e) => e.kind === 'spoke').length,
      slip: sl.letters >= 5 ? sl.slips / sl.letters : null,      // too few letters: no point, a gap
      none: typed.length + none >= 2 ? none / (typed.length + none) : null,
      time: median(typed.map((e) => e.totalMs)),
    };
  });
  const marks = ev.filter((e) => e.kind === 'settings').map((e) => ({ t: e.t, label: e.label || 'Settings changed' }));
  return { rows, marks };
}

function chart({ rows, marks }, key, { title, color, fmt, bar, max, pct }) {
  const W = 780, H = 150, L = 44, R = 12, T = 30, B = 24;
  const fig = h('figure', 'tv-chart');
  fig.append(h('figcaption', null, title));
  const svg = sv('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': title });
  const t0 = rows[0].day, t1 = rows[rows.length - 1].day + DAY;
  const x = (t) => L + ((t - t0) / (t1 - t0)) * (W - L - R);
  const vals = rows.map((r) => r[key]).filter((v) => v != null);
  const hi = Math.max(0, ...vals);
  // a round top value: percentages up to the next 10%, counts up to the next 5
  const top = max || (pct ? Math.max(0.1, Math.ceil(hi * 1.1 * 10) / 10) : Math.max(5, Math.ceil(hi * 1.1 / 5) * 5));
  const y = (v) => T + (1 - v / top) * (H - T - B);
  // recessive grid: zero line and one line at the top value
  for (const v of [0, top]) {
    svg.append(sv('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), class: 'tv-grid' }));
    svg.append(sv('text', { x: L - 6, y: y(v) + 4, 'text-anchor': 'end', class: 'tv-axis' }, fmt(v)));
  }
  const slot = (W - L - R) / rows.length;
  // settings markers: a dashed rule at the moment a change was applied, labelled
  marks.forEach((m, i) => {
    if (m.t < t0 || m.t > t1) return;
    const mx = x(m.t);
    svg.append(sv('line', { x1: mx, x2: mx, y1: T - 6, y2: H - B, class: 'tv-mark' }));
    svg.append(sv('text', { x: Math.min(mx + 4, W - R - 4), y: T - 10, 'text-anchor': mx > W - 160 ? 'end' : 'start', class: 'tv-mark-label' }, m.label));
  });
  if (bar) {
    rows.forEach((r) => {
      if (!r[key]) return;
      const cx = x(r.day + DAY / 2), bw = Math.min(28, slot * 0.6), yy = y(r[key]);
      svg.append(sv('path', { d: `M${cx - bw / 2},${H - B} V${yy + 4} q0,-4 4,-4 h${bw - 8} q4,0 4,4 V${H - B} Z`, fill: color }));
    });
  } else {
    let d = '';
    rows.forEach((r, i) => {
      if (r[key] == null) { d += ' '; return; }
      const cmd = i && rows[i - 1][key] != null ? 'L' : 'M';
      d += `${cmd}${x(r.day + DAY / 2).toFixed(1)},${y(r[key]).toFixed(1)} `;
    });
    svg.append(sv('path', { d, fill: 'none', stroke: color, 'stroke-width': 2, 'stroke-linejoin': 'round' }));
    rows.forEach((r) => {
      if (r[key] == null) return;
      svg.append(sv('circle', { cx: x(r.day + DAY / 2), cy: y(r[key]), r: 4.5, fill: color, class: 'tv-dot' }));
    });
  }
  // the last value is labelled directly; every day has a hover target with its value
  const last = [...rows].reverse().find((r) => r[key] != null);
  if (last) svg.append(sv('text', { x: x(last.day + DAY / 2), y: y(last[key]) - 9, 'text-anchor': 'middle', class: 'tv-value' }, fmt(last[key])));
  rows.forEach((r, i) => {
    const hit = sv('rect', { x: L + i * slot, y: T - 6, width: slot, height: H - T - B + 6, class: 'tv-hit' });
    hit.append(sv('title', null, `${new Date(r.day).toLocaleDateString()}: ${r[key] == null ? 'too few messages' : fmt(r[key])}`));
    svg.append(hit);
  });
  // day labels: first, last, and evenly between when there is room
  const every = Math.ceil(rows.length / 7);
  rows.forEach((r, i) => {
    if (i % every && i !== rows.length - 1) return;
    svg.append(sv('text', { x: x(r.day + DAY / 2), y: H - 6, 'text-anchor': 'middle', class: 'tv-axis' },
      new Date(r.day).toLocaleDateString(undefined, { day: 'numeric', month: 'short' })));
  });
  fig.append(svg);
  return fig;
}

function trends(range) {
  const sec = h('section', 'tv-section');
  sec.append(h('h3', null, 'Over time'));
  const data = dailySeries(range);
  if (data.rows.length < 2) {
    sec.append(h('p', 'tv-note', 'Trends appear after two days of use. Choose "Last 7 days" or "All time" to see them.'));
    return sec;
  }
  sec.append(h('p', 'tv-note', 'One point per day. Dashed lines mark settings applied from this view, so you can see whether a change helped.'));
  const pc = (v) => `${Math.round(v * 100)}%`;
  sec.append(
    chart(data, 'spoke', { title: 'Messages spoken per day', color: 'var(--ours)', fmt: (v) => String(Math.round(v)), bar: true }),
    chart(data, 'slip', { title: 'Letters that slipped', color: 'var(--slip-line)', fmt: pc, pct: true }),
    chart(data, 'none', { title: '"None of these" chosen', color: 'var(--ink)', fmt: pc, pct: true }),
  );
  const det = h('details', 'tv-table');
  det.append(h('summary', null, 'Show as a table'));
  const tb = h('table');
  const hr = h('tr');
  for (const c of ['Day', 'Messages', 'Slipped', '"None of these"', 'Median time', 'Settings applied']) hr.append(h('th', null, c));
  tb.append(hr);
  for (const r of data.rows) {
    const tr = h('tr');
    const applied = data.marks.filter((m) => dayStart(m.t) === r.day).map((m) => m.label).join('; ');
    for (const c of [new Date(r.day).toLocaleDateString(), String(r.spoke), r.slip == null ? '–' : pc(r.slip),
                     r.none == null ? '–' : pc(r.none), r.time == null ? '–' : `${Math.round(r.time / 1000)} s`, applied || '']) {
      tr.append(h('td', null, c));
    }
    tb.append(tr);
  }
  det.append(tb);
  sec.append(det);
  return sec;
}

function renderTherapist() {
  const range = $('tvRange') ? $('tvRange').value : 'today';
  const r = summarize(range);
  const box = $('tvBody');
  box.replaceChildren();

  if (!r.events) {
    box.append(h('p', 'tv-empty', range === 'all'
      ? 'Nothing recorded yet. Messages spoken with EyeMeanIt on this computer will appear here.'
      : 'Nothing recorded in this period. Try "All time".'));
  } else {
    const tiles = h('div', 'tv-tiles');
    tiles.append(
      tile('Messages spoken', String(r.spoke), `${r.typed} typed · ${r.quick} quick replies · ${r.repeat} repeated`),
      tile('First suggestion chosen', pct(r.first, r.typed), `of ${r.typed} typed messages`),
      tile('App asked first', String(r.asked), `${pct(r.asked, r.decoded)} of decoded messages: a slip could flip the meaning`),
      tile('"None of these"', String(r.none), `${pct(r.none, r.decoded)} of decoded messages`),
      tile('Time per typed message', r.timeMs == null ? '–' : `${(r.timeMs / 1000).toFixed(0)} s`, 'median, first letter to spoken'),
      tile('Corrections', r.dels == null ? '–' : r.dels.toFixed(1), 'letters deleted per typed message'),
    );
    box.append(tiles);
    box.append(trends(range));

    const sl = r.slip;
    const map = h('section', 'tv-section');
    map.append(h('h3', null, 'Slip map'));
    map.append(h('p', 'tv-note', sl.msgs
      ? `From ${sl.msgs} messages (${sl.letters} letters) where the typed letters can be matched to what was spoken. ` +
        `Each key shows slips / times meant. ${pct(sl.slips, sl.letters)} of letters slipped: ` +
        `${sl.kinds.near} on a neighbouring key, ${sl.kinds.far} further away, ${sl.kinds.drop} missed, ` +
        `${sl.kinds.double + sl.kinds.extra} typed twice or extra.`
      : 'No typed messages to compare yet.'));
    if (sl.msgs) {
      map.append(slipMap(sl));
      const legend = h('div', 'tv-legend');
      legend.append(h('span', null, 'Slip rate'));
      ['under 5%', '5–12%', '12–20%', '20–35%', '35% or more'].forEach((lab, i) => {
        const s = h('span', 'tv-sw'); s.append(h('i', `tv-key s${i}`), document.createTextNode(lab)); legend.append(s);
      });
      const f = h('span', 'tv-sw'); f.append(h('i', 'tv-key few'), document.createTextNode(`fewer than ${MIN_USES} uses`)); legend.append(f);
      map.append(legend);
      const worst = Object.entries(sl.pairs).sort((a, b) => b[1] - a[1]).slice(0, 5);
      if (worst.length) {
        map.append(h('p', 'tv-note', 'Most common: ' + worst.map(([k, n]) => `${describePair(k)} ×${n}`).join(' · ')));
      }
    }
    box.append(map);

    const sug = h('section', 'tv-section');
    sug.append(h('h3', null, 'Suggested changes'));
    sug.append(h('p', 'tv-note', 'Nothing changes until you apply it. Try one change at a time, then check again after a few messages.'));
    const ul = h('ul', 'tv-sugg');
    for (const s of suggestions(range)) {
      const li = h('li');
      li.append(h('span', null, s.text));
      if (s.apply) li.append(button(s.label, () => { s.apply(s.label); toast(`Applied: ${s.label}`); renderTherapist(); }, 'tv-btn go no-print'));
      ul.append(li);
    }
    sug.append(ul);
    box.append(sug);

    if (r.top.length) {
      const top = h('section', 'tv-section');
      top.append(h('h3', null, 'Most spoken'));
      const ol = h('ol', 'tv-top');
      for (const [text, n] of r.top) ol.append(h('li', null, `${text} (${n})`));
      top.append(ol);
      box.append(top);
    }
  }

  box.append(noteEditor());

  const pre = h('section', 'tv-section no-print');
  pre.append(h('h3', null, 'Starting points'));
  pre.append(h('p', 'tv-note', 'Presets for common needs. They are only a start: adjust them with the person in Movement settings.'));
  const row = h('div', 'tv-presets');
  for (const [name, desc, values, mode] of PRESETS) {
    const b = button(name, () => { setSettings(values, mode, `Preset: ${name}`); toast(`Preset applied: ${name}`); renderTherapist(); });
    b.title = desc;
    row.append(b);
  }
  pre.append(row);
  box.append(pre);

  const cur = h('p', 'tv-note');
  cur.textContent = `Current settings: ${S.mode === 'scan' ? 'switch scanning, step' : 'dwell'} ${SET.dwell} ms · key size ${Math.round(SET.keyScale * 100)}% · ` +
    `settle ${SET.settle} ms · grace ${SET.grace} ms · switch filter ${SET.debounce} ms · Speak needs a longer look: ${SET.speak2 ? 'yes' : 'no'}.`;
  box.append(cur);
  $('tvDate').textContent = new Date().toLocaleString();
}

// The note for the person: written here by the therapist, shown to the person once when the app opens (app.js).
function noteEditor() {
  const sec = h('section', 'tv-section no-print');
  sec.append(h('h3', null, 'A note for the person'));
  sec.append(h('p', 'tv-note', 'Shown once, in large text, the next time the app opens, with your name and a "Read aloud" option. ' +
    'Never while they type. Kept on this computer.'));
  const n = noteRead() || {};
  const form = h('div', 'tv-note-form');
  const from = h('input'); from.id = 'tvNoteFrom'; from.maxLength = 40; from.placeholder = 'Your name, as the person knows you'; from.value = n.from || '';
  from.setAttribute('aria-label', 'Your name');
  const text = h('textarea'); text.id = 'tvNoteText'; text.rows = 3; text.maxLength = 280;
  text.placeholder = 'For example: Try resting your eyes between words. The bigger keys are working, well done this week.';
  text.setAttribute('aria-label', 'Note'); text.value = n.text || '';
  const count = h('span', 'tv-note', `${text.value.length} / 280`);
  text.addEventListener('input', () => { count.textContent = `${text.value.length} / 280`; });
  const status = h('span', 'tv-note', !n.text ? 'No note yet.'
    : n.read ? `Read ${new Date(n.read).toLocaleString()}.` : `Not read yet (written ${new Date(n.written).toLocaleString()}).`);
  const save = () => {
    const t = text.value.trim();
    if (!t) { toast('Write a note first'); return false; }
    noteWrite({ from: from.value.trim(), text: t, written: Date.now(), read: null });
    usageLog({ kind: 'note-written' });
    return true;
  };
  const row = h('div', 'tv-note-row');
  row.append(
    button('Save note', () => { if (save()) { toast('Note saved: shown when the app next opens'); renderTherapist(); } }, 'tv-btn go'),
    button('Save and show it now', () => { if (save()) { closeTherapist(); showNote(); } }),
    button('Remove note', () => { noteWrite(null); toast('Note removed'); renderTherapist(); }),
    count, status,
  );
  form.append(from, text, row);
  sec.append(form);
  return sec;
}

function openTherapist() {
  $('therapist').hidden = false;
  renderTherapist();
}

function closeTherapist() {
  $('therapist').hidden = true;
}

function downloadUsage() {
  const blob = new Blob([JSON.stringify({ exported: new Date().toISOString(), settings: SET, events: usageRead() }, null, 1)],
                        { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `eyemeanit-usage-${new Date().toISOString().slice(0, 10)}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function clearUsage() {
  if (!confirm('Delete everything recorded on this computer? This cannot be undone.')) return;
  try { localStorage.removeItem(USAGE_KEY); } catch (e) { /* nothing stored */ }
  renderTherapist();
}

$('therapistBtn').addEventListener('click', openTherapist);
$('tvRange').addEventListener('change', renderTherapist);
$('tvPrint').addEventListener('click', () => window.print());
$('tvDownload').addEventListener('click', downloadUsage);
$('tvClear').addEventListener('click', clearUsage);
$('tvClose').addEventListener('click', closeTherapist);
// While the report is open, keys belong to it: no typing into the keyboard behind it, Escape closes it.
document.addEventListener('keydown', (e) => {
  if ($('therapist').hidden || e.target.matches('input, select, textarea')) return;
  if (e.key === 'Escape') closeTherapist();
  e.stopImmediatePropagation();
}, true);
