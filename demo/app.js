'use strict';
// EyeMeanIt gaze keyboard. Dwell typing with webcam gaze (WebGazer.js), mouse dwell, or clicks.
// The model call goes to demo/server.py, which builds the prompt with eyemeanit/prompt.py.

const ROWS = ['qwertyuiop', 'asdfghjkl', 'zxcvbnm'];
const OFFSETS = [0, 0.25, 0.75];  // same row stagger as eyemeanit/keyboard.py
const GRACE_MS = 180;             // gaze may wander off a key this long without resetting it
const ARM_MS = 700;               // pause after a screen change before dwell counts again
const SMOOTH_MS = 300;            // gaze point = mean of predictions in this window
const MAX_TYPED = 20;

const $ = (id) => document.getElementById(id);
const S = {
  mode: 'mouse', dwell: 900, lang: 'en', typed: '', keys: [], t0: null,
  mouse: null, gaze: [], measure: null, gazeStarted: false, calibrated: false, calibErr: null,
  calibrating: false, armedAt: 0, busy: false,
  collect: false, prompts: [], savedIds: new Set(), pIdx: 0, saved: 0,
};

// ---------- building blocks ----------

function makeKey(label, data, cls = '') {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = ('key ' + cls).trim();
  b.dataset.dwell = '';
  Object.assign(b.dataset, data);
  const s = document.createElement('span');
  s.textContent = label;
  b.append(s);
  return b;
}

// Whole replies, spoken at once. data-hold = how many dwell times they need (a longer look).
const QUICK = {
  en: [['Yes', 'yes'], ['Wait', 'wait please'], ['Help', 'I need help'], ['No', 'no']],
  hinglish: [['Haan', 'haan'], ['Ruko', 'ruko'], ['Madad', 'mujhe madad chahiye'], ['Nahi', 'nahi']],
};

function buildQuick() {
  const q = $('quick');
  q.innerHTML = '';
  for (const [label, text] of QUICK[S.lang] || QUICK.en) {
    const cls = label === 'Help' || label === 'Madad' ? 'quick-key help' : 'quick-key';
    q.append(makeKey(label, { action: 'say', text, keep: '1', hold: '1.5' }, cls));
  }
}

function buildKeyboard() {
  const kb = $('keyboard');
  kb.innerHTML = '';
  ROWS.forEach((letters, i) => {
    const row = document.createElement('div');
    row.className = 'row';
    row.style.paddingLeft = `calc(var(--k) * ${OFFSETS[i] * 1.08})`;  // key pitch = 1.08 k
    for (const ch of letters) row.append(makeKey(ch, { key: ch }));
    kb.append(row);
  });
  const row = document.createElement('div');
  row.className = 'row';
  // Clear destroys everything typed, so it sits far from Speak and needs a 2x look.
  const spacer = document.createElement('div');
  spacer.className = 'spacer';
  row.append(
    makeKey('Clear all', { action: 'clear', hold: '2' }, 'action wide danger'),
    makeKey('⌫ Delete', { action: 'del' }, 'action wide'),
    makeKey('Skip', { action: 'skip' }, 'action wide'),
    spacer,
    makeKey('Speak ✓', { action: 'decode' }, 'go wider'),
  );
  kb.append(row);
}

const keyFor = (sel) => document.querySelector(`#keyboard [${sel}]`);

function toast(msg, ms = 3000) {
  const t = $('toast');
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.hidden = true; }, ms);
}

function flash(el) {
  el.classList.add('hit');
  setTimeout(() => el.classList.remove('hit'), 160);
}

function arm() {
  S.armedAt = performance.now() + ARM_MS;
  resetDwell();
}

function renderTyped() {
  $('typed').textContent = S.typed.split('').join(' ');
}

function resetTyping() {
  S.typed = '';
  S.keys = [];
  S.t0 = null;
  renderTyped();
}

function logKey(k, how) {
  if (S.t0 === null) S.t0 = performance.now();
  S.keys.push({ k, t: Math.round(performance.now() - S.t0), how });
}

// ---------- actions ----------

function activate(el, how) {
  if (S.busy) return;
  flash(el);
  const d = el.dataset;
  if (d.key) {
    if (S.typed.length < MAX_TYPED) { S.typed += d.key; logKey(d.key, how); }
  } else {
    switch (d.action) {
      case 'del': S.typed = S.typed.slice(0, -1); logKey('<del>', how); break;
      case 'clear': S.typed = ''; logKey('<clear>', how); break;
      case 'decode': S.collect ? saveCollect() : decode(); break;
      case 'skip': nextPrompt(); break;
      case 'say': say(d.text, d.keep === '1'); break;
      case 'retype': showKeyboard(); break;
    }
  }
  renderTyped();
}

function showKeyboard() {
  document.body.classList.remove('results-mode');
  $('results').hidden = true;
  $('board').hidden = false;
  arm();
}

function showResults() {
  document.body.classList.add('results-mode');  // the history row hides, so everything fits without scrolling
  $('board').hidden = true;
  $('results').hidden = false;
  arm();
}

async function decode() {
  if (!S.typed) { toast('Type some letters first'); return; }
  S.busy = true;
  $('ask').hidden = true;
  $('cands').innerHTML = '';
  $('meta').textContent = '';
  $('resultActions').hidden = true;
  $('waiting').hidden = false;
  $('waitTyped').textContent = S.typed.split('').join(' ');
  showResults();  // visible first: browsers don't animate an element that is still hidden
  const fill = $('waitFill');  // the bar runs for about as long as the last answer took
  fill.style.transition = 'none';
  fill.style.width = '0%';
  void fill.offsetWidth;
  fill.style.transition = `width ${S.lastMs || 6000}ms linear`;
  fill.style.width = '95%';
  const t0 = performance.now();
  try {
    const r = await fetch('/api/decode', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ context: [$('context').value], typed: S.typed, lang: S.lang, personal: !S.collect }),
    });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.status);
    S.lastMs = Math.round(performance.now() - t0);
    $('waiting').hidden = true;
    $('resultActions').hidden = false;
    renderResults(j);
  } catch (e) {
    $('waiting').hidden = true;
    $('resultActions').hidden = false;
    toast('Decode failed: ' + e.message, 5000);
    showKeyboard();
  } finally {
    S.busy = false;
  }
}

function renderResults(j) {
  const p = j.pred;
  MINE = new Set((p && p.personal) || []);
  const box = $('cands');
  const ask = $('ask');
  box.innerHTML = '';
  box.className = 'cands';
  if (!p || !p.candidates.length) {
    ask.hidden = false;
    ask.textContent = "Couldn't read that. Please retype.";
  } else if (p.safety_ambiguous && p.candidates.length >= 2) {
    // A slip could flip the meaning: ask, with one big button per option.
    const [a, b] = p.candidates;
    ask.hidden = false;
    ask.textContent = (p.ask || `${a}, or ${b}?`) + '  Look at the one you mean.';
    box.classList.add('choice');
    box.append(makeKey(star(a), { action: 'say', text: a }), makeKey(star(b), { action: 'say', text: b }));
    for (const c of p.candidates.slice(2)) box.append(makeKey(star(c), { action: 'say', text: c }, 'minor'));
  } else {
    ask.hidden = true;
    for (const c of p.candidates) box.append(makeKey(star(c), { action: 'say', text: c }));
  }
  $('meta').textContent = `typed "${S.typed.split('').join(' ')}" · ${j.backend} · ${j.ms} ms`;
  arm();
}

// Personal phrases are marked with a star (the text spoken is unchanged).
let MINE = new Set();
function star(c) { return MINE.has(c) ? '★ ' + c : c; }

async function openPersonal() {
  try {
    const j = await (await fetch('/api/personal')).json();
    $('personalText').value = j.phrases.map((p) => p.text).join('\n');
  } catch (e) { /* empty list */ }
  $('personal').hidden = false;
}

async function savePersonal() {
  const lines = $('personalText').value.split('\n').map((s) => s.trim()).filter(Boolean);
  try {
    const r = await fetch('/api/personal', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ phrases: lines.map((text) => ({ text, lang: S.lang })) }),
    });
    const j = await r.json();
    toast(`Saved ${j.phrases.length} phrase${j.phrases.length === 1 ? '' : 's'}`);
    $('personal').hidden = true;
  } catch (e) { toast('Could not save: ' + e.message, 4000); }
}

function say(text, keepTyping = false) {
  try {
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = S.lang === 'hinglish' ? 'hi-IN' : 'en-GB';
    speechSynthesis.speak(u);
  } catch (e) { /* no speech engine: still log it */ }
  const li = document.createElement('li');
  li.append(makeKey(text, { action: 'say', text, keep: '1', hold: '1.5' }, 'again'));
  $('history').prepend(li);
  while ($('history').children.length > 6) $('history').lastChild.remove();
  toast(`Said: “${text}”`, 2500);
  if (keepTyping) { arm(); return; }  // quick reply or repeat: what was typed stays
  resetTyping();
  showKeyboard();
}

// ---------- collect mode (real-gaze test set) ----------

const CONSENT = 'Before you start (please read):\n\n' +
  '• You will type short phrases with your eyes, using this laptop\'s webcam. About 15 minutes.\n' +
  '• The webcam image is processed only inside this browser. No video or photo is saved or sent anywhere.\n' +
  '• We save only: the letters you typed, timings, the calibration accuracy and your code (no name).\n' +
  '• The data becomes part of an open research test set for an eye-typing safety model.\n' +
  '• You can stop at any time, and ask for your data to be deleted later by giving your code.\n\n' +
  'Press OK if you agree to take part.';

async function startCollect() {
  const code = (prompt('Volunteer code (for example P01). No names, please:', S.participant || '') || '').trim().toUpperCase();
  if (!/^[A-Z0-9]{1,8}$/.test(code)) { toast('A code like P01 is needed to collect data'); return false; }
  if (!confirm(CONSENT)) { toast('No data collected: consent not given'); return false; }
  S.participant = code;
  S.consent = true;
  await loadPrompts();
  return true;
}

async function loadPrompts() {
  try {
    const j = await (await fetch('/api/prompts?participant=' + encodeURIComponent(S.participant || ''))).json();
    // Each volunteer starts at a different prompt (P01 at 1, P02 at 35, P03 at 69, ...): three volunteers
    // doing 34 phrases each cover all 100.
    const all = j.prompts || [];
    const n = parseInt((S.participant || '').replace(/\D/g, ''), 10) || 1;
    const off = all.length ? ((n - 1) * 34) % all.length : 0;
    S.prompts = all.slice(off).concat(all.slice(0, off));
    S.savedIds = new Set(j.saved_ids || []);
    S.saved = S.savedIds.size;
    S.pIdx = -1;
    nextPrompt();
  } catch (e) {
    toast('Could not load prompts: ' + e.message);
  }
}

function nextPrompt() {
  do { S.pIdx++; } while (S.pIdx < S.prompts.length && S.savedIds.has(S.prompts[S.pIdx].id));
  resetTyping();
  renderCollect();
  arm();
}

function renderCollect() {
  $('collectBanner').hidden = !S.collect;
  $('quick').hidden = S.collect;  // volunteers type every prompt; no shortcuts
  // Natural slips are what we measure: no correcting in collect mode.
  keyFor('data-action="del"').hidden = S.collect;
  keyFor('data-action="clear"').hidden = S.collect;
  keyFor('data-action="skip"').hidden = !S.collect;
  keyFor('data-action="decode"').firstChild.textContent = S.collect ? 'Save ✓' : 'Speak ✓';
  $('context').readOnly = S.collect;
  if (!S.collect) return;
  const p = S.prompts[S.pIdx];
  if (p) {
    $('collectTarget').textContent = p.target;
    $('context').value = p.context.join(' | ');
    S.lang = p.lang;
    $('lang').value = p.lang;
  } else {
    $('collectTarget').textContent = S.prompts.length ? 'All prompts done.' : 'No prompts yet: add them to data/real_gaze/prompts.json';
  }
  $('collectCount').textContent = `${S.participant} · ${S.saved}`;
  $('collectIdx').textContent = Math.min(S.pIdx + 1, S.prompts.length);
  $('collectTotal').textContent = S.prompts.length;
  $('collectWarn').textContent = S.mode === 'gaze' ? '' : ' · switch Input to Eye gaze: only gaze rows count as the real-gaze test set';
}

async function saveCollect() {
  const p = S.prompts[S.pIdx];
  if (!p) return;
  if (!S.typed) { toast('Type the letters first'); return; }
  S.busy = true;
  try {
    const r = await fetch('/api/collect', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        participant: S.participant, consent: S.consent === true,
        prompt_id: p.id, lang: p.lang, context: p.context, target: p.target, typed: S.typed,
        keys: S.keys, input_mode: S.mode, dwell_ms: S.dwell, calib_error_px: S.calibErr,
      }),
    });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.status);
    S.savedIds.add(p.id);
    S.saved = S.savedIds.size;
    toast(j.slips === 0 ? 'Saved: no slips' : j.slips == null ? 'Saved: far from the intended letters' : `Saved: ${j.slips} slip(s)`);
    nextPrompt();
  } catch (e) {
    toast('Save failed: ' + e.message, 5000);
  } finally {
    S.busy = false;
  }
}

// ---------- eye tracking ----------

function onGaze(data) {
  if (!data) return;
  const pt = { x: data.x, y: data.y, t: performance.now() };
  S.gaze.push(pt);
  if (S.gaze.length > 60) S.gaze.shift();
  if (S.measure) S.measure.push(pt);
}

async function startGaze() {
  if (!window.webgazer) { toast('WebGazer did not load'); return false; }
  try {
    if (!S.gazeStarted) {
      webgazer.params.videoViewerWidth = 240;
      webgazer.params.videoViewerHeight = 180;
      webgazer.saveDataAcrossSessions(false);  // calibration stays in this tab only
      await webgazer.setRegression('ridge').setGazeListener(onGaze)
        .begin(() => toast('Webcam not available. Allow camera access and reload.', 6000));
      webgazer.showPredictionPoints(false);
      webgazer.applyKalmanFilter(true);
      S.gazeStarted = true;
    } else {
      webgazer.resume();
    }
    return true;
  } catch (e) {
    toast('Eye tracker failed: ' + e.message, 6000);
    return false;
  }
}

function setVideo(on) {
  try { webgazer.showVideoPreview(on).showFaceOverlay(on).showFaceFeedbackBox(on); } catch (e) { /* not started */ }
}

function calibrate() {
  const c = $('calib');
  S.calibrating = true;
  c.hidden = false;
  c.querySelectorAll('.cdot').forEach((d) => d.remove());
  try { webgazer.clearData(); } catch (e) { /* nothing yet */ }
  setVideo(true);
  $('calibTitle').textContent = 'Calibration';
  $('calibText').textContent = 'Centre your face in the camera box. Look at each orange dot and click it 5 times while looking at it. Keep your head still.';
  $('calibCancel').textContent = 'Cancel';
  let left = 9;
  for (const y of [8, 50, 92]) {
    for (const x of [8, 50, 92]) {
      const d = document.createElement('button');
      d.type = 'button';
      d.className = 'cdot';
      d.style.left = x + '%';
      d.style.top = y + '%';
      let n = 0;
      d.addEventListener('click', () => {
        n += 1;
        d.style.setProperty('--n', n);
        if (n >= 5) { d.classList.add('done'); if (--left === 0) measureAccuracy(); }
      });
      c.append(d);
    }
  }
}

function measureAccuracy() {
  const c = $('calib');
  c.querySelectorAll('.cdot').forEach((d) => d.remove());
  const t = document.createElement('div');
  t.className = 'cdot target';
  t.style.left = '50%';
  t.style.top = '50%';
  c.append(t);
  $('calibTitle').textContent = 'Accuracy check';
  $('calibText').textContent = 'Look at the blue dot for 3 seconds. Do not move the mouse.';
  setTimeout(() => { S.measure = []; }, 700);
  setTimeout(() => {
    const pts = S.measure || [];
    S.measure = null;
    t.remove();
    const cx = innerWidth / 2;
    const cy = innerHeight / 2;
    const err = pts.length ? pts.reduce((s, p) => s + Math.hypot(p.x - cx, p.y - cy), 0) / pts.length : null;
    const keyEl = document.querySelector('#keyboard .key');
    const k = keyEl ? Math.round(keyEl.getBoundingClientRect().width) : 0;
    S.calibErr = err === null ? null : Math.round(err);
    S.calibrated = err !== null;
    $('calibTitle').textContent = err === null ? 'No gaze data' : `Average error: ${S.calibErr} px`;
    $('calibText').textContent = err === null
      ? 'The tracker did not see your face. Check the camera and lighting, then recalibrate.'
      : `A key is ${k} px wide. ` + (k && err < k * 0.6
        ? 'Good enough to type.'
        : 'That is large: recalibrate, sit closer, and light your face from the front.');
    $('calibCancel').textContent = 'Start typing';
  }, 3700);
}

function endCalibration() {
  $('calib').hidden = true;
  S.measure = null;
  S.calibrating = false;
  setVideo(false);
  arm();
}

async function setMode(m) {
  S.mode = m;
  $('mode').value = m;
  $('gazeDot').hidden = m !== 'gaze';
  if (m === 'gaze') {
    if (!(await startGaze())) { setMode('mouse'); return; }
    if (!S.calibrated) calibrate();
  } else if (S.gazeStarted) {
    webgazer.pause();
  }
  renderCollect();
  arm();
}

// ---------- dwell loop ----------

let cur = null;        // key currently being dwelt on
let curStart = 0;
let lastOn = 0;
let pending = null;    // {el, since}: where the pointer is, if not on `cur`

function setP(el, p) { if (el) el.style.setProperty('--p', p); }

function resetDwell() {
  setP(cur, 0);
  cur = null;
  pending = null;
}

function pointer(now) {
  if (S.mode === 'mouse') return S.mouse;
  if (S.mode === 'gaze') {
    const pts = S.gaze.filter((p) => now - p.t < SMOOTH_MS);
    if (!pts.length) return null;
    return { x: pts.reduce((s, p) => s + p.x, 0) / pts.length, y: pts.reduce((s, p) => s + p.y, 0) / pts.length };
  }
  return null;
}

function targetAt(p) {
  const el = document.elementFromPoint(p.x, p.y);
  return el ? el.closest('[data-dwell]') : null;
}

function frame(now) {
  requestAnimationFrame(frame);
  if (S.mode === 'click' || S.calibrating || S.busy) { resetDwell(); return; }
  const p = pointer(now);
  if (p && S.mode === 'gaze') $('gazeDot').style.transform = `translate(${p.x}px, ${p.y}px)`;
  if (now < S.armedAt) { resetDwell(); return; }
  const el = p ? targetAt(p) : null;
  if (el === cur) {
    lastOn = now;
    pending = null;
  } else {
    if (!pending || pending.el !== el) pending = { el, since: now };
    if (now - pending.since > GRACE_MS) {  // the move off `cur` is real, not jitter
      setP(cur, 0);
      cur = pending.el;
      curStart = pending.since;
      lastOn = now;
      pending = null;
    }
  }
  if (!cur) return;
  const prog = Math.min(1, (now - curStart) / (S.dwell * (parseFloat(cur.dataset.hold) || 1)));
  setP(cur, prog);
  if (prog >= 1) {
    const el2 = cur;
    curStart = now;  // keep looking to type the same key again (a real "double" slip)
    setP(el2, 0);
    activate(el2, S.mode);
  }
}

// ---------- wiring ----------

function init() {
  buildKeyboard();
  buildQuick();
  renderTyped();
  renderCollect();

  fetch('/api/config').then((r) => r.json()).then((j) => { $('backend').textContent = j.backend; })
    .catch(() => { $('backend').textContent = 'server offline'; });

  document.addEventListener('mousemove', (e) => { S.mouse = { x: e.clientX, y: e.clientY }; });
  document.addEventListener('mouseleave', () => { S.mouse = null; });
  document.addEventListener('click', (e) => {
    const el = e.target.closest('[data-dwell]');
    if (el && !S.calibrating) activate(el, 'click');
  });
  document.addEventListener('keydown', (e) => {
    if (e.target.matches('input, select') || S.calibrating) return;
    if (!$('results').hidden) {
      if (e.key === 'Escape') { showKeyboard(); e.preventDefault(); }
      return;
    }
    const k = e.key.toLowerCase();
    if (k.length === 1 && k >= 'a' && k <= 'z') activate(keyFor(`data-key="${k}"`), 'keyboard');
    else if (e.key === 'Backspace') activate(keyFor('data-action="del"'), 'keyboard');
    else if (e.key === 'Enter') activate(keyFor('data-action="decode"'), 'keyboard');
    else return;
    e.preventDefault();
  });

  $('mode').addEventListener('change', (e) => setMode(e.target.value));
  $('dwell').addEventListener('input', (e) => { S.dwell = +e.target.value; $('dwellOut').textContent = `${S.dwell} ms`; });
  $('lang').addEventListener('change', (e) => { S.lang = e.target.value; buildQuick(); });
  $('calibrateBtn').addEventListener('click', async () => {
    if (S.mode !== 'gaze') await setMode('gaze'); else calibrate();
  });
  $('calibCancel').addEventListener('click', endCalibration);
  $('personalBtn').addEventListener('click', openPersonal);
  $('personalSave').addEventListener('click', savePersonal);
  $('personalCancel').addEventListener('click', () => { $('personal').hidden = true; });
  $('collect').addEventListener('change', async (e) => {
    S.collect = e.target.checked;
    if (S.collect && !(await startCollect())) { S.collect = false; e.target.checked = false; }
    renderCollect();
    showKeyboard();
  });

  requestAnimationFrame(frame);
}

init();
