'use strict';
// EyeMeanIt gaze keyboard. Dwell typing with webcam gaze (WebGazer.js), mouse dwell, or clicks.
// The model call goes to demo/server.py, which builds the prompt with eyemeanit/prompt.py.

const ROWS = ['qwertyuiop', 'asdfghjkl', 'zxcvbnm'];
const OFFSETS = [0, 0.25, 0.75];  // same row stagger as eyemeanit/keyboard.py
// Movement settings (Settings panel; saved in localStorage). Defaults suit most users.
const SET = { keyScale: 1, settle: 0, grace: 180, debounce: 350, speak2: false, dwell: 900 };
try { Object.assign(SET, JSON.parse(localStorage.getItem('eyemeanit-settings') || '{}')); } catch (e) { /* defaults */ }
const ARM_MS = 700;               // pause after a screen change before dwell counts again
const SMOOTH_MS = 500;            // gaze point = median of predictions in this window (robust to single jumps)
const SNAP = 0.75;                // gaze snaps to the nearest key within this many key widths
const STICK = 0.3;                // ...but stays on the current key unless another is this many key widths closer
const MAX_TYPED = 20;

const $ = (id) => document.getElementById(id);
const S = {
  mode: 'mouse', dwell: 900, lang: 'en', typed: '', keys: [], t0: null,
  mouse: null, gaze: [], measure: null, gazeStarted: false, calibrated: false, calibErr: null,
  calibrating: false, armedAt: 0, busy: false,
  collect: false, prompts: [], savedIds: new Set(), pIdx: 0, saved: 0,
  cat: 'daily', mine: [],
};

// ---------- building blocks ----------

// Line icons (no emoji): one consistent set, drawn in the text colour so they work in light and dark.
const ICONS = {
  check: '<path d="M5 12l5 5L20 7"/>',
  x: '<path d="M6 6l12 12M18 6L6 18"/>',
  pause: '<path d="M9 5v14M15 5v14"/>',
  help: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4"/><path d="M5.6 5.6l3.6 3.6M14.8 14.8l3.6 3.6M18.4 5.6l-3.6 3.6M9.2 14.8l-3.6 3.6"/>',
  del: '<path d="M20 6H9l-5 6 5 6h11z"/><path d="M12 10l4 4M16 10l-4 4"/>',
  speak: '<path d="M8 5l11 7-11 7z"/>',
  sound: '<path d="M5 9v6h4l5 4V5L9 9z"/><path d="M17 9a4 4 0 0 1 0 6"/>',
  mic: '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>',
  stop: '<rect x="6" y="6" width="12" height="12" rx="2"/>',
  star: '<path d="M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1L3.2 9.5l6.1-.9z"/>',
  home: '<path d="M4 11l8-7 8 7v9H4z"/><path d="M10 20v-5h4v5"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  heart: '<path d="M12 20c-4-3-7-6-7-9.5A3.5 3.5 0 0 1 12 8a3.5 3.5 0 0 1 7 2.5C19 14 16 17 12 20z"/>',
  users: '<circle cx="9" cy="8" r="3"/><path d="M3 20a6 6 0 0 1 12 0"/><circle cx="17" cy="9" r="2.5"/><path d="M15.5 14.5A5 5 0 0 1 21 20"/>',
  eye: '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.5 1.5M17.5 17.5L19 19M5 19l1.5-1.5M17.5 6.5L19 5"/>',
  moon: '<path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z"/>',
};
const ico = (name) => `<svg class="ico" viewBox="0 0 24 24" aria-hidden="true">${ICONS[name] || ''}</svg>`;

function makeKey(label, data, cls = '', icon = null) {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = ('key ' + cls).trim();
  b.dataset.dwell = '';
  Object.assign(b.dataset, data);
  if (icon) b.insertAdjacentHTML('beforeend', ico(icon));
  const s = document.createElement('span');
  s.textContent = label;
  b.append(s);
  return b;
}

// Whole replies, spoken at once. data-hold = how many dwell times they need (a longer look).
const QUICK = {
  en: [['Yes', 'yes', 'yes', 'check'], ['Wait', 'wait please', 'wait', 'pause'], ['Help', 'I need help', 'help', 'help'], ['No', 'no', 'no', 'x']],
  hinglish: [['Haan', 'haan', 'yes', 'check'], ['Ruko', 'ruko', 'wait', 'pause'], ['Madad', 'mujhe madad chahiye', 'help', 'help'], ['Nahi', 'nahi', 'no', 'x']],
};

function buildQuick() {
  const q = $('quick');
  q.innerHTML = '';
  for (const [label, text, cls, icon] of QUICK[S.lang] || QUICK.en) {
    q.append(makeKey(label, { action: 'say', text, keep: '1', hold: '1.5' }, 'quick-key ' + cls, icon));
  }
}

// Whole phrases with pictures, by topic. The pictures are Mulberry Symbols (AAC symbols for adults; CC BY-SA 4.0,
// demo/vendor/symbols/LICENSE.txt), bundled so the app stays offline. A longer look (data-hold) speaks one.
const PHRASES = {
  en: {
    daily: [['water', 'Water please'], ['hungry', "I'm hungry"], ['tired', "I'm tired"], ['toilet', 'Toilet please'], ['pain', "I'm in pain"], ['okay', "I'm okay"]],
    medical: [['medicine', 'My medicine please'], ['nurse', 'Call the nurse'], ['sick', 'I feel sick'], ['hot', "I'm too hot"], ['cold', "I'm too cold"], ['breathe', "I can't breathe well"]],
    feelings: [['happy', "I'm happy"], ['sad', "I'm sad"], ['worried', "I'm worried"], ['angry', "I'm angry"], ['bored', "I'm bored"], ['thanks', 'Thank you']],
    people: [['mum', 'Call mum'], ['dad', 'Call dad'], ['friend', 'Call my friend'], ['grandma', 'Call grandma'], ['doctor', 'Call the doctor'], ['family', 'Call my family']],
  },
  hinglish: {
    daily: [['water', 'paani chahiye'], ['hungry', 'bhookh lagi hai'], ['tired', 'neend aa rahi hai'], ['toilet', 'bathroom jaana hai'], ['pain', 'dard ho raha hai'], ['okay', 'main theek hoon']],
    medical: [['medicine', 'dawai do'], ['nurse', 'nurse ko bulao'], ['sick', 'ulti jaisa lag raha hai'], ['hot', 'bahut garmi hai'], ['cold', 'bahut thand hai'], ['breathe', 'saans lene mein dikkat hai']],
    feelings: [['happy', 'main khush hoon'], ['sad', 'main udaas hoon'], ['worried', 'mujhe chinta hai'], ['angry', 'mujhe gussa hai'], ['bored', 'main bore ho raha hoon'], ['thanks', 'shukriya']],
    people: [['mum', 'mummy ko bulao'], ['dad', 'papa ko bulao'], ['friend', 'dost ko bulao'], ['grandma', 'dadi ko bulao'], ['doctor', 'doctor ko bulao'], ['family', 'ghar pe phone karo']],
  },
};
const CATS = [['daily', 'Daily', 'home'], ['medical', 'Medical', 'plus'], ['feelings', 'Feelings', 'heart'], ['people', 'People', 'users'], ['mine', 'My phrases', 'star']];

function buildPhrases() {
  const box = $('phrases');
  box.innerHTML = '';
  box.dataset.cat = S.cat;
  const items = S.cat === 'mine'
    ? S.mine.slice(0, 6).map((t) => [null, t])
    : ((PHRASES[S.lang] || PHRASES.en)[S.cat] || []);
  for (const [pic, text] of items) {
    const k = makeKey(text, { action: 'say', text: text.toLowerCase(), keep: '1', hold: '1.5' }, 'tile', pic ? null : 'star');
    if (pic) {
      const img = document.createElement('img');
      img.className = 'pic'; img.src = `vendor/symbols/${pic}.svg`; img.alt = ''; img.draggable = false;
      k.prepend(img);
    }
    box.append(k);
  }
  if (!items.length) {
    const e = document.createElement('div');
    e.className = 'key tile empty';
    e.textContent = 'No phrases yet: add them in My phrases (side panel)';
    e.style.gridColumn = '1 / -1';
    box.append(e);
  }
}

function buildCats() {
  const bar = $('cats');
  bar.innerHTML = '';
  const lab = document.createElement('span'); lab.className = 'say-label'; lab.textContent = 'Say it fast';
  bar.append(lab);
  for (const [id, label, icon] of CATS) bar.append(makeKey(label, { action: 'cat', cat: id }, S.cat === id ? 'on' : '', icon));
  const grow = document.createElement('span'); grow.className = 'grow';
  const guide = document.createElement('button');
  guide.type = 'button'; guide.className = 'guide-btn'; guide.id = 'guideBtn'; guide.innerHTML = ico('eye') + 'Set up eye tracking';
  guide.title = 'Set up eye control: calibrate, then a gaze test';
  guide.addEventListener('click', async () => { if (S.mode !== 'gaze') await setMode('gaze'); else calibrate(); });
  bar.append(grow, guide);
}

async function loadMine() {
  try { S.mine = (await (await fetch('/api/personal')).json()).phrases.map((p) => p.text); } catch (e) { S.mine = []; }
  if (S.cat === 'mine') buildPhrases();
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
    makeKey('Delete', { action: 'del' }, 'action wide', 'del'),
    makeKey('Skip', { action: 'skip' }, 'action wide'),
    spacer,
    makeKey('Speak', { action: 'decode' }, 'go wider', 'speak'),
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
  if (S.mode === 'scan') { scanReset(); restartScanTimer(); }  // a new screen starts scanning from the top
}

// Typed letters drawn as keycaps (the same motif as the README).
function keycaps(el, letters) {
  el.replaceChildren(...letters.split('').map((ch) => { const k = document.createElement('span'); k.className = 'kc'; k.textContent = ch; return k; }));
}

function renderTyped() {
  keycaps($('typed'), S.typed);
}

function resetTyping() {
  S.typed = '';
  S.keys = [];
  S.t0 = null;
  S.last = null;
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
      case 'say': say(d.text, d.keep === '1', el.closest('#quick') ? 'quick' : el.closest('#phrases') ? 'phrase' : el.closest('#history') ? 'repeat' : 'typed'); break;
      case 'cat': S.cat = d.cat; buildCats(); buildPhrases(); arm(); break;
      case 'retype': track({ kind: 'none' }); showKeyboard(); break;
      case 'note-ok':  // she nods, then the note closes
        if (S.noteClosing) break;
        S.noteClosing = true; avatar($('noteAvatar'), 'nod', 1);
        setTimeout(() => { S.noteClosing = false; closeNote(); }, 750);
        break;
      case 'note-read': readNote(); break;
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
  bgAnimate(true);
  keycaps($('waitTyped'), S.typed);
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
    bgAnimate(false);
    $('resultActions').hidden = false;
    renderResults(j);
  } catch (e) {
    $('waiting').hidden = true;
    bgAnimate(false);
    $('resultActions').hidden = false;
    track({ kind: 'fail' });
    toast('Decode failed: ' + e.message, 5000);
    showKeyboard();
  } finally {
    S.busy = false;
  }
}

function renderResults(j) {
  const p = j.pred;
  S.last = { cands: (p && p.candidates) || [], asked: !!(p && p.safety_ambiguous && p.candidates.length >= 2), ms: j.ms };
  MINE = new Set((p && p.personal) || []);
  const box = $('cands');
  const ask = $('ask');
  box.innerHTML = '';
  box.className = 'cands';
  // The banner says what kind of screen this is: a red "check" when a slip could flip the meaning,
  // a calm blue one otherwise.
  const banner = (danger, question, note) => {
    const q = document.createElement('p'); q.className = 'ask-q'; q.textContent = question;
    const n = document.createElement('p'); n.className = 'ask-note'; n.textContent = note;
    ask.replaceChildren(q, n);
    ask.classList.toggle('plain', !danger);
    ask.hidden = false;
  };
  if (!p || !p.candidates.length) {
    banner(false, "I couldn't read that.", 'Please type it again.');
  } else if (p.safety_ambiguous && p.candidates.length >= 2) {
    // A slip could flip the meaning: ask, with one big button per option.
    const [a, b] = p.candidates;
    banner(true, p.ask || `${a}, or ${b}?`, 'One slip could change the meaning. Look at the one you mean.');
    box.classList.add('choice');
    box.append(candKey(a), candKey(b));
    for (const c of p.candidates.slice(2)) box.append(candKey(c, 'minor'));
  } else {
    banner(false, 'Which did you mean?', '');
    for (const c of p.candidates) box.append(candKey(c));
  }
  $('meta').textContent = `typed "${S.typed.split('').join(' ')}" · ${j.backend} · ${j.ms} ms`;
  arm();
}

// Personal phrases are marked with a star (the text spoken is unchanged).
let MINE = new Set();
// the person's own phrase, marked with a star icon (the text spoken is unchanged)
function candKey(c, cls = '') { return makeKey(c, { action: 'say', text: c }, cls, MINE.has(c) ? 'star' : null); }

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
    S.mine = j.phrases.map((ph) => ph.text);
    if (S.cat === 'mine') buildPhrases();
    $('personal').hidden = true;
  } catch (e) { toast('Could not save: ' + e.message, 4000); }
}

// Usage log for the therapist view (demo/therapist.js): counts only, kept on this computer, never in collect mode.
function track(ev) {
  if (S.collect || typeof usageLog !== 'function') return;
  const dels = S.keys.filter((k) => k.k === '<del>').length;
  usageLog({ typed: S.typed, dels, mode: S.mode, lang: S.lang, ...(S.last || {}), ...ev });
}

function say(text, keepTyping = false, source = 'typed') {
  try {
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = S.lang === 'hinglish' ? 'hi-IN' : 'en-GB';
    const me = document.querySelector('.bubble.me');
    me.classList.add('speaking');
    const stop = () => me.classList.remove('speaking');
    u.onend = stop; u.onerror = stop;
    setTimeout(stop, 1500 + 90 * text.length);  // fallback if the engine never fires onend
    speechSynthesis.speak(u);
  } catch (e) { /* no speech engine: still log it */ }
  const li = document.createElement('li');
  li.append(makeKey(text, { action: 'say', text, keep: '1', hold: '1.5' }, 'again'));
  $('history').prepend(li);
  while ($('history').children.length > 6) $('history').lastChild.remove();
  if (source === 'typed') {
    track({ kind: 'spoke', source, text, pick: (S.last ? S.last.cands : []).indexOf(text), totalMs: S.t0 === null ? null : Math.round(performance.now() - S.t0) });
  } else if (!S.collect && typeof usageLog === 'function') {
    usageLog({ kind: 'spoke', source, text, mode: S.mode, lang: S.lang });
  }
  toast(`Said: “${text}”`, 2500);
  if (keepTyping) { arm(); return; }  // quick reply or repeat: what was typed stays
  resetTyping();
  showKeyboard();
}

// ---------- a note from the therapist ----------
// Written by the person's real therapist in the therapist view (therapist.js), shown once when the app opens,
// as a calm card with one large OK. Never shown while typing; no part of it is generated.

const NOTE_KEY = 'eyemeanit-note';
function noteRead() {
  try { return JSON.parse(localStorage.getItem(NOTE_KEY) || 'null'); } catch (e) { return null; }
}
function noteWrite(n) {
  try { if (n) localStorage.setItem(NOTE_KEY, JSON.stringify(n)); else localStorage.removeItem(NOTE_KEY); } catch (e) { /* not saved */ }
  $('noteBtn').hidden = !n;
}

// A calm pixel-art pond (third-party art, see vendor/scene/NOTICE.txt) behind the app, under a tint so text stays
// readable. Night scene in dark mode, day in light. Can be switched off in Setup.
const SCENE = {};
function sceneImg() {
  const k = document.documentElement.dataset.theme === 'light' ? 'day' : 'night';
  if (!SCENE[k]) { SCENE[k] = new Image(); SCENE[k].src = `vendor/scene/sakura_${k}.png`; }
  return SCENE[k];
}
function sceneStart(cv, frozen = false) {  // frozen: draw one frame and stop (the side-panel window)
  if (cv.dataset.run === '1') return;
  cv.dataset.run = '1';
  cv.width = 320; cv.height = 180;
  const ctx = cv.getContext('2d');
  ctx.imageSmoothingEnabled = false;
  const still = frozen || matchMedia('(prefers-reduced-motion: reduce)').matches;
  let f = frozen ? 40 : 0, last = -1e9;
  const tick = (t) => {
    if (cv.dataset.run !== '1') return;
    if (t - last > 110) {  // about 9 frames a second: cheap, so the model keeps the CPU
      last = t;
      const img = sceneImg();
      if (img.complete && img.naturalWidth) {
        ctx.drawImage(img, (f % 12) * 320, Math.floor(f / 12) * 180, 320, 180, 0, 0, 320, 180);
        if (frozen) { cv.dataset.run = '0'; return; }
        if (!still) f = (f + 1) % 96;
      }
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}
function sceneStop(cv) { cv.dataset.run = '0'; }
// The page background: a still frame while the person types (motion beside the keys pulls the eyes away), moving
// only while the model works, when nobody is aiming at a key.
function bgAnimate(on) {
  const cv = $('bgScene');
  sceneStop(cv);
  if (document.body.classList.contains('no-bg')) return;
  requestAnimationFrame(() => sceneStart(cv, !on));
}

function showNote() {
  const n = noteRead();
  if (!n || !n.text) return;
  $('noteName').textContent = n.from || 'your therapist';
  $('noteText').textContent = n.text;
  // Read aloud and OK at opposite ends, so a gaze slip can't pick the wrong one.
  $('noteActions').replaceChildren(
    makeKey('Read aloud', { action: 'note-read' }, 'action wide', 'sound'),
    makeKey('OK', { action: 'note-ok' }, 'go wider'),
  );
  $('note').hidden = false;
  sceneStart($('noteScene'));
  avatar($('noteAvatar'), 'wave', 2);
  arm();
}

// The therapist avatar (pixel art, demo/vendor/avatar/). Only where someone is talking to the person: their note and
// eye-tracking setup; never while typing. Plays a move a few times, then rests on a still frame (always still under
// "reduce motion"). loops = 0: keep moving until told to rest.
const AV_MS = { wave: 840, explain: 960, listen: 900, talk: 780, nod: 720 };
const avTimers = {};
function avatar(img, move, loops = 2) {
  clearTimeout(avTimers[img.id]);
  if (!move || matchMedia('(prefers-reduced-motion: reduce)').matches) { img.src = 'vendor/avatar/still.png'; return; }
  img.src = `vendor/avatar/${move}.gif?${Date.now()}`;  // a fresh URL starts the GIF from its first frame
  if (loops) avTimers[img.id] = setTimeout(() => { img.src = 'vendor/avatar/still.png'; }, AV_MS[move] * loops);
}

function readNote() {
  const n = noteRead();
  if (!n) return;
  try {
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(`A note from ${n.from || 'your therapist'}. ${n.text}`);
    u.lang = S.lang === 'hinglish' ? 'hi-IN' : 'en-GB';
    avatar($('noteAvatar'), 'talk', 0);  // talks while the note is read
    const rest = () => avatar($('noteAvatar'), null);
    u.onend = rest; u.onerror = rest;
    setTimeout(rest, 2000 + 80 * u.text.length);  // fallback if the engine never says it finished
    speechSynthesis.speak(u);
  } catch (e) { /* no speech engine */ }
  arm();
}

function closeNote() {
  const n = noteRead();
  if (n && !n.read) {
    noteWrite({ ...n, read: Date.now() });
    if (typeof usageLog === 'function') usageLog({ kind: 'note-read' });
  }
  try { speechSynthesis.cancel(); } catch (e) { /* nothing playing */ }
  $('note').hidden = true;
  sceneStop($('noteScene'));
  arm();
}

// ---------- Listen: the caregiver says their line instead of typing it ----------
// Recorded here, transcribed offline by the demo server (Whisper), never saved. A caregiver control: it is not a
// dwell key, so the person can't set it off by looking at it.

const LISTEN = { rec: null, chunks: [], stream: null, timer: null };

function listenUI(state) {
  const b = $('listenBtn');
  b.classList.toggle('rec', state === 'rec');
  b.disabled = state === 'busy';
  b.innerHTML = state === 'rec' ? ico('stop') + 'Stop' : state === 'busy' ? 'Writing…' : ico('mic') + 'Listen';
}

async function toggleListen() {
  if (LISTEN.rec) { LISTEN.rec.stop(); return; }
  if (S.lang !== 'en') { toast('Listening works in English for now', 3500); return; }
  try {
    LISTEN.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (e) { toast('No microphone: ' + e.message, 4000); return; }
  const rec = new MediaRecorder(LISTEN.stream);
  LISTEN.rec = rec;
  LISTEN.chunks = [];
  rec.ondataavailable = (e) => { if (e.data.size) LISTEN.chunks.push(e.data); };
  rec.onstop = async () => {
    clearTimeout(LISTEN.timer);
    LISTEN.stream.getTracks().forEach((t) => t.stop());
    LISTEN.rec = null;
    listenUI('busy');
    const blob = new Blob(LISTEN.chunks, { type: rec.mimeType || 'audio/webm' });
    try {
      const r = await fetch('/api/transcribe', { method: 'POST', headers: { 'Content-Type': blob.type }, body: blob });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || r.status);
      if (j.text) { $('context').value = j.text; toast(`Heard: “${j.text}”`, 2500); } else toast("Didn't catch that. Try again.");
    } catch (e) {
      toast('Listening failed: ' + e.message, 4000);
    } finally {
      listenUI('idle');
    }
  };
  rec.start();
  listenUI('rec');
  LISTEN.timer = setTimeout(() => { if (rec.state === 'recording') rec.stop(); }, 8000);  // a line is a few seconds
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
  document.querySelector('.phrase-panel').hidden = S.collect;
  $('cats').hidden = S.collect;
  // Natural slips are what we measure: no correcting in collect mode.
  keyFor('data-action="del"').hidden = S.collect;
  keyFor('data-action="clear"').hidden = S.collect;
  keyFor('data-action="skip"').hidden = !S.collect;
  keyFor('data-action="decode"').querySelector('span').textContent = S.collect ? 'Save' : 'Speak';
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
    if (typeof usageLog === 'function') usageLog({ kind: 'practice', typed: S.typed, target: p.target, mode: S.mode, lang: p.lang });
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
      // WebGazer trains on every mouse move and click by default, assuming the eyes follow the cursor. In eye
      // typing they don't, so that quietly feeds it wrong answers. It learns only from our calibration dots.
      webgazer.removeMouseEventListeners();
      // Its Kalman filter made the estimate trail the eyes by 1-1.5 s; our 500 ms median already removes jitter.
      webgazer.applyKalmanFilter(false);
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

// Hands-free calibration: one dot at a time moves round the screen (extra dots where the keyboard is). Each dot
// gives the eyes time to land, then records ~25 readings while the person looks at it. No clicking: someone with
// CP may not be able to click 45 times, and clicking pulls the eyes to the hand.
const CAL_DOTS = [[50, 50], [8, 8], [50, 8], [92, 8], [71, 30], [29, 30], [8, 50], [29, 71], [71, 71], [92, 50],
  [92, 92], [50, 92], [8, 92]];  // % of the screen
const CAL_SETTLE = 1000, CAL_RECORD = 1400, CAL_START = 3000;

function calibrate() {
  const c = $('calib');
  stopCalTimers();
  S.calibrating = true;
  c.hidden = false;
  c.querySelectorAll('.cdot').forEach((d) => d.remove());
  try { webgazer.clearData(); } catch (e) { /* nothing yet */ }
  S.gazeMap = null;
  setVideo(true);
  $('calibTitle').textContent = 'Calibration';
  $('calibText').textContent = 'Centre your face in the camera box and keep your head still. A dot will move round ' +
    'the screen: just follow it with your eyes. No clicking needed. About 35 seconds.';
  $('calibCancel').textContent = 'Cancel';
  $('calibAvatar').hidden = false;
  avatar($('calibAvatar'), 'explain', 3);
  const d = document.createElement('div');
  d.className = 'cdot cal';
  d.style.left = '50%'; d.style.top = '50%';
  c.append(d);
  let i = 0;
  const step = () => {
    if (!S.calibrating) return;
    if (i === CAL_DOTS.length) { d.remove(); measureAccuracy(); return; }
    $('calibAvatar').hidden = true;  // nothing else to look at while the dots run
    const [x, y] = CAL_DOTS[i++];
    d.classList.remove('rec');
    d.style.left = x + '%'; d.style.top = y + '%';
    S.calTimer = setTimeout(() => {
      d.classList.add('rec');
      const px = (x / 100) * innerWidth, py = (y / 100) * innerHeight;
      S.calRec = setInterval(() => { try { webgazer.recordScreenPosition(px, py, 'click'); } catch (e) { /* not ready */ } }, 60);
      S.calTimer = setTimeout(() => { clearInterval(S.calRec); S.calRec = null; step(); }, CAL_RECORD);
    }, CAL_SETTLE);
  };
  S.calTimer = setTimeout(step, CAL_START);  // time to read the line and centre the face
}

function stopCalTimers() {
  clearTimeout(S.calTimer); clearInterval(S.calRec);
  S.calTimer = null; S.calRec = null;
}

// Gaze test after calibration: 5 dots where the keyboard is, about 2.6 s each. From them we pick a correction (none,
// a shift, or a per-axis stretch and shift), judging each dot with a map fitted on the other four so the number isn't
// flattered, and keep it only if it beats no correction. Coordinates only (no video) go to
// data/personal/gaze_checks.jsonl for tuning. (A full affine map overfitted 5 dots and made typing worse.)
const CHECK_DOTS = [[50, 52], [14, 28], [86, 28], [14, 82], [86, 82]];  // % of the screen
const CHECK_MS = 2600, CHECK_SKIP = 1000;  // the estimate needs about a second to arrive at a new dot

function axisMap(pairs) {  // per-axis stretch + shift: 2 numbers per axis, stable with 4-5 dots
  const fit1 = (xs, ys) => {
    const n = xs.length, mx = xs.reduce((a, b) => a + b, 0) / n, my = ys.reduce((a, b) => a + b, 0) / n;
    const sxx = xs.reduce((a, x) => a + (x - mx) ** 2, 0), sxy = xs.reduce((a, x, k) => a + (x - mx) * (ys[k] - my), 0);
    if (sxx < 1) return null;
    const k = sxy / sxx;
    return k < 0.4 || k > 2.5 ? null : [k, my - k * mx];
  };
  const fx = fit1(pairs.map((p) => p.m.x), pairs.map((p) => p.t.x));
  const fy = fit1(pairs.map((p) => p.m.y), pairs.map((p) => p.t.y));
  if (!fx || !fy) return null;
  return { a: fx[0], b: 0, c: fx[1], d: 0, e: fy[0], f: fy[1] };
}

function offsetMap(pairs) {
  const dx = pairs.reduce((s, p) => s + p.t.x - p.m.x, 0) / pairs.length;
  const dy = pairs.reduce((s, p) => s + p.t.y - p.m.y, 0) / pairs.length;
  return { a: 1, b: 0, c: dx, d: 0, e: 1, f: dy };
}

const applyMap = (M, p) => (M ? { x: M.a * p.x + M.b * p.y + M.c, y: M.d * p.x + M.e * p.y + M.f } : p);

function smoothed(samples) {  // what typing sees: the median of each 500 ms window
  const med = (xs) => { const v = xs.slice().sort((a, b) => a - b); return v[Math.floor(v.length / 2)]; };
  return samples.map((s) => {
    const w = samples.filter((q) => q.t <= s.t && s.t - q.t < SMOOTH_MS);
    return { x: med(w.map((q) => q.x)), y: med(w.map((q) => q.y)) };
  });
}

function measureAccuracy() {
  const c = $('calib');
  c.querySelectorAll('.cdot').forEach((d) => d.remove());
  $('calibTitle').textContent = 'Gaze test';
  $('calibText').textContent = 'Look at each blue dot until it moves. Keep your head still. Do not move the mouse.';
  const dots = CHECK_DOTS.map(([x, y]) => ({ tx: (x / 100) * innerWidth, ty: (y / 100) * innerHeight, samples: [] }));
  let i = -1;
  const t = document.createElement('div');
  t.className = 'cdot target';
  c.append(t);
  const next = () => {
    if (i >= 0) { dots[i].samples = (S.measure || []).map((p) => ({ x: p.x, y: p.y, t: p.t })); S.measure = null; }
    i += 1;
    if (i === dots.length) { t.remove(); finishGazeTest(dots); return; }
    t.style.left = CHECK_DOTS[i][0] + '%';
    t.style.top = CHECK_DOTS[i][1] + '%';
    setTimeout(() => { S.measure = []; }, CHECK_SKIP);
    setTimeout(next, CHECK_MS);
  };
  next();
}

function finishGazeTest(dots) {
  const kw = keyWidth();
  const used = dots.filter((d) => d.samples.length >= 3);
  const mean = (ss) => ({ x: ss.reduce((a, p) => a + p.x, 0) / ss.length, y: ss.reduce((a, p) => a + p.y, 0) / ss.length });
  const pairs = used.map((d) => ({ m: mean(d.samples), t: { x: d.tx, y: d.ty }, d }));
  const dist = (p, q) => Math.hypot(p.x - q.x, p.y - q.y);
  const avg = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);
  // Raw: single predictions against the dot. Typing: smoothed, corrected by a map fitted WITHOUT this dot.
  const raw = avg(used.flatMap((d) => d.samples.map((p) => dist(p, { x: d.tx, y: d.ty }))));
  // Each candidate correction is scored leave-one-out; "none" competes too, so a map is used only if it helps.
  const fits = { none: () => null, shift: (ps) => (ps.length ? offsetMap(ps) : null),
                 stretch: (ps) => (ps.length >= 3 ? axisMap(ps) || offsetMap(ps) : offsetMap(ps)) };
  const score = (fit) => avg(pairs.flatMap((p, k) => {
    const M = fit(pairs.filter((_, j) => j !== k));
    return smoothed(p.d.samples).map((q) => dist(applyMap(M, q), p.t));
  }));
  let best = 'none', typing = score(fits.none);
  for (const k of ['shift', 'stretch']) { const e = score(fits[k]); if (e !== null && e < typing * 0.95) { best = k; typing = e; } }
  const fit = fits[best];
  const secs = used.reduce((a, d) => a + (d.samples.length ? (d.samples[d.samples.length - 1].t - d.samples[0].t) / 1000 : 0), 0);
  const rate = secs ? used.reduce((a, d) => a + d.samples.length, 0) / secs : 0;
  S.gazeMap = fit(pairs);
  S.calibErr = typing === null ? null : Math.round(typing);
  S.calibrated = typing !== null;
  const summary = { raw_px: raw && Math.round(raw), typing_px: S.calibErr, rate_hz: Math.round(rate * 10) / 10,
                    correction: best, map: S.gazeMap, dots_used: used.length, calibration: 'auto13', kalman: false };
  fetch('/api/gazecheck', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ screen: { w: innerWidth, h: innerHeight }, key_px: Math.round(kw), summary,
      targets: dots.map((d) => ({ tx: d.tx, ty: d.ty, samples: d.samples.map((p) => [p.x, p.y, p.t]) })) }),
  }).catch(() => { /* saving is optional */ });
  if (typing === null) {
    $('calibTitle').textContent = 'No gaze data';
    $('calibText').textContent = 'The tracker did not see your face. Check the camera and lighting, then recalibrate.';
  } else {
    $('calibAvatar').hidden = false;
    avatar($('calibAvatar'), S.calibErr < kw * 0.75 ? 'nod' : 'explain', 2);
    $('calibTitle').textContent = `Typing error: about ${S.calibErr} px`;
    $('calibText').textContent = `Single readings ${Math.round(raw)} px off; after smoothing` +
      (best === 'none' ? ' (no correction needed)' : ' and correction') + ` ${S.calibErr} px. ` +
      `A key is ${Math.round(kw)} px wide. ` +
      (rate < 8 ? `The tracker only gives ${rate.toFixed(0)} readings a second: close other programs. ` : '') +
      (S.calibErr < kw * 0.75 ? 'Good enough to type.' : 'Still large: recalibrate with your face lit from the front, sit closer, or make the keys bigger.');
  }
  $('calibCancel').textContent = 'Start typing';
}

function endCalibration() {
  stopCalTimers();
  $('calibAvatar').hidden = true;
  $('calib').hidden = true;
  S.measure = null;
  S.calibrating = false;
  setVideo(false);
  arm();
}

async function setMode(m) {
  S.mode = m;
  $('mode').value = m;
  $('dwellLabel').textContent = m === 'scan' ? 'Scan step' : 'Dwell time';
  scanReset();
  restartScanTimer();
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
    // Median, not mean: one wild webcam prediction can't drag the point off a key.
    const med = (xs) => { const v = xs.slice().sort((a, b) => a - b); return v[Math.floor(v.length / 2)]; };
    // corrected by the map fitted in the gaze test (shift, stretch and tilt of the tracker)
    return applyMap(S.gazeMap, { x: med(pts.map((p) => p.x)), y: med(pts.map((p) => p.y)) });
  }
  return null;
}

function targetAt(p) {
  if (S.mode === 'gaze') return nearestKey(p);
  const el = document.elementFromPoint(p.x, p.y);
  return el ? el.closest('[data-dwell]') : null;
}

// Webcam gaze is often a key-width off, so in gaze mode the point snaps to the nearest key (distance to the key's
// edge, 0 inside it) within SNAP key widths, and stays on the current key unless another is clearly closer.
function nearestKey(p) {
  const scope = !$('note').hidden ? '#noteActions' : !$('results').hidden ? '#results' : '#board, #history';
  if (document.querySelector('.personal:not([hidden])')) return null;  // dialogs are for the caregiver's mouse
  const sel = scope.split(',').map((x) => `${x.trim()} [data-dwell]`).join(', ');
  const keys = [...document.querySelectorAll(sel)].filter(visible);
  const kw = keyWidth();
  let best = null, bestD = Infinity, curD = Infinity;
  for (const k of keys) {
    const r = k.getBoundingClientRect();
    const d = Math.hypot(Math.max(r.left - p.x, 0, p.x - r.right), Math.max(r.top - p.y, 0, p.y - r.bottom));
    if (d < bestD) { best = k; bestD = d; }
    if (k === cur) curD = d;
  }
  if (cur && curD <= SNAP * kw && curD <= bestD + STICK * kw) return cur;
  return bestD <= SNAP * kw ? best : null;
}

function keyWidth() {
  const k = document.querySelector('#keyboard .key');
  return k ? k.getBoundingClientRect().width || 100 : 100;
}

function frame(now) {
  requestAnimationFrame(frame);
  if (S.mode === 'click' || S.mode === 'scan' || S.calibrating || S.busy) { resetDwell(); return; }
  const p = pointer(now);
  if (p && S.mode === 'gaze') $('gazeDot').style.transform = `translate(${p.x}px, ${p.y}px)`;
  if (now < S.armedAt) { resetDwell(); return; }
  const el = p ? targetAt(p) : null;
  if (el === cur) {
    lastOn = now;
    pending = null;
  } else {
    if (!pending || pending.el !== el) pending = { el, since: now };
    if (now - pending.since > SET.grace) {  // the move off `cur` is real, not jitter
      setP(cur, 0);
      cur = pending.el;
      curStart = pending.since;
      lastOn = now;
      pending = null;
    }
  }
  if (!cur) return;
  // Settle time: a quick glance passing over a key (involuntary movement) doesn't start the dwell.
  const prog = Math.max(0, Math.min(1, (now - curStart - SET.settle) / (S.dwell * (parseFloat(cur.dataset.hold) || 1))));
  setP(cur, prog);
  if (prog >= 1) {
    const el2 = cur;
    curStart = now;  // keep looking to type the same key again (a real "double" slip)
    setP(el2, 0);
    activate(el2, S.mode);
  }
}

// ---------- switch scanning (one switch: Space, Enter, or a click anywhere) ----------
// Rows are highlighted in turn; a press picks the row, then its keys are highlighted; a press types the key.
// Many people with cerebral palsy use switches instead of eye gaze. Keys that clear or speak at once
// (data-hold) need a second press to confirm, and presses closer than SET.debounce are ignored (switch bounce).

const SCAN = { level: 'row', groups: [], gi: -1, ii: -1, loops: 0, timer: null, lastPress: 0, confirm: null };
const visible = (el) => el && !el.hidden && el.offsetParent !== null;

function scanGroups() {
  if (!$('note').hidden) return [...document.querySelectorAll('#noteActions .key')].map((k) => [k]);  // the note first
  if (!$('results').hidden) {  // results: each option is its own stop
    return [...document.querySelectorAll('#cands .key, #resultActions .key')].filter(visible).map((k) => [k]);
  }
  const rows = [...document.querySelectorAll('#keyboard .row')].map((r) => [...r.querySelectorAll('.key')].filter(visible));
  const quick = [...document.querySelectorAll('#quick .key')].filter(visible);
  const phrases = [...document.querySelectorAll('#phrases .key[data-dwell]')].filter(visible);
  const cats = [...document.querySelectorAll('#cats .key')].filter(visible);
  const hist = [...document.querySelectorAll('#history .key')].filter(visible);
  return [...rows, quick, phrases, cats, hist].filter((g) => g.length);
}

function scanClear() {
  document.querySelectorAll('.scan-row, .scan-key, .scan-confirm').forEach((k) => k.classList.remove('scan-row', 'scan-key', 'scan-confirm'));
}

function scanShow() {
  scanClear();
  if (SCAN.level === 'row') (SCAN.groups[SCAN.gi] || []).forEach((k) => k.classList.add('scan-row'));
  else { const k = SCAN.groups[SCAN.gi][SCAN.ii]; if (k) k.classList.add('scan-key'); }
  if (SCAN.confirm) SCAN.confirm.classList.add('scan-confirm');
}

function scanTick() {
  if (S.mode !== 'scan' || S.busy || S.calibrating || performance.now() < S.armedAt) return;
  if (SCAN.confirm) { SCAN.confirm = null; }  // a confirm offer lasts one step
  if (SCAN.level === 'row') {
    SCAN.groups = scanGroups();
    if (!SCAN.groups.length) return;
    SCAN.gi = (SCAN.gi + 1) % SCAN.groups.length;
  } else {
    SCAN.ii += 1;
    if (SCAN.ii >= SCAN.groups[SCAN.gi].length) {  // two passes with no press: back to rows
      SCAN.ii = 0;
      if (++SCAN.loops >= 2) { SCAN.level = 'row'; SCAN.loops = 0; }
    }
  }
  scanShow();
}

function scanReset() {
  SCAN.level = 'row'; SCAN.gi = -1; SCAN.ii = -1; SCAN.loops = 0; SCAN.confirm = null;
  scanClear();
}

function scanPress() {
  const now = performance.now();
  // Switch bounce / tremor: ignore a press too soon after the last one, but never longer than most of a
  // scan step, or a fast scanner would swallow real presses.
  if (now - SCAN.lastPress < Math.min(SET.debounce, S.dwell * 0.8) || S.busy || S.calibrating) return;
  SCAN.lastPress = now;
  const group = SCAN.groups[SCAN.gi];
  if (!group) return;
  let key = null;
  if (SCAN.level === 'row') {
    if (group.length === 1) key = group[0];
    else { SCAN.level = 'key'; SCAN.ii = 0; SCAN.loops = 0; scanShow(); restartScanTimer(); return; }
  } else {
    key = group[SCAN.ii];
  }
  if (!key) return;
  if ((parseFloat(key.dataset.hold) || 1) > 1 && SCAN.confirm !== key) {  // clears or speaks at once: confirm
    SCAN.confirm = key; scanShow(); restartScanTimer(2); toast('Press again to confirm', 1500); return;
  }
  SCAN.confirm = null;
  activate(key, 'scan');
  scanReset();
  restartScanTimer();
}

function restartScanTimer(firstStepTimes = 1) {
  clearInterval(SCAN.timer);
  clearTimeout(SCAN.delay);
  if (S.mode !== 'scan') return;
  SCAN.delay = setTimeout(() => { scanTick(); SCAN.timer = setInterval(scanTick, S.dwell); }, S.dwell * firstStepTimes);
}

// ---------- settings ----------

function applySettings() {
  document.documentElement.style.setProperty('--kscale', SET.keyScale);
  const sp = keyFor('data-action="decode"');
  if (sp) { if (SET.speak2) sp.dataset.hold = '2'; else delete sp.dataset.hold; }
  for (const [id, key, fmt] of [['setKey', 'keyScale', (v) => `${Math.round(v * 100)}%`], ['setSettle', 'settle', (v) => `${v} ms`],
                                ['setGrace', 'grace', (v) => `${v} ms`], ['setDebounce', 'debounce', (v) => `${v} ms`]]) {
    $(id).value = SET[key];
    $(id + 'Out').textContent = fmt(SET[key]);
  }
  $('setSpeak2').checked = SET.speak2;
  S.dwell = SET.dwell;
  $('dwell').value = SET.dwell;
  $('dwellOut').textContent = `${SET.dwell} ms`;
  try { localStorage.setItem('eyemeanit-settings', JSON.stringify(SET)); } catch (e) { /* not saved */ }
}

// ---------- wiring ----------

function init() {
  buildKeyboard();
  buildQuick();
  buildCats();
  buildPhrases();
  loadMine();
  renderTyped();
  renderCollect();

  fetch('/api/config').then((r) => r.json()).then((j) => {
    $('backend').textContent = j.mock ? 'Demo mode · no model' : 'Model ready · offline';
    $('backend').title = j.backend;
    $('listenBtn').hidden = !j.listen;
  }).catch(() => { $('backend').textContent = 'Not connected'; $('backend').classList.add('off'); });

  document.addEventListener('mousemove', (e) => { S.mouse = { x: e.clientX, y: e.clientY }; });
  document.addEventListener('mouseleave', () => { S.mouse = null; });
  document.addEventListener('click', (e) => {
    if (S.mode === 'scan' && !e.target.closest('.bar, .side, .personal, .calib, .listen, .guide-btn')) { scanPress(); return; }  // a click = the switch
    const el = e.target.closest('[data-dwell]');
    if (el && !S.calibrating) activate(el, 'click');
  });
  document.addEventListener('keydown', (e) => {
    if (e.target.matches('input, select, textarea') || S.calibrating) return;
    if (S.mode === 'scan' && (e.key === ' ' || e.key === 'Enter')) { scanPress(); e.preventDefault(); return; }
    if (!$('note').hidden) {  // the note card has the keys: Enter or Escape closes it, nothing types behind it
      if (e.key === 'Enter' || e.key === 'Escape') closeNote();
      e.preventDefault();
      return;
    }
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
  $('dwell').addEventListener('input', (e) => { SET.dwell = +e.target.value; applySettings(); restartScanTimer(); });
  $('lang').addEventListener('change', (e) => { S.lang = e.target.value; buildQuick(); buildPhrases(); });
  $('calibrateBtn').addEventListener('click', async () => {
    if (S.mode !== 'gaze') await setMode('gaze'); else calibrate();
  });
  $('calibCancel').addEventListener('click', endCalibration);
  $('settingsBtn').addEventListener('click', () => { applySettings(); $('settings').hidden = false; });
  $('setupBtn').addEventListener('click', () => {
    const open = $('setup').hidden;
    $('setup').hidden = !open;
    $('setupBtn').setAttribute('aria-expanded', String(open));
  });
  $('settingsClose').addEventListener('click', () => { $('settings').hidden = true; });
  for (const [id, key] of [['setKey', 'keyScale'], ['setSettle', 'settle'], ['setGrace', 'grace'], ['setDebounce', 'debounce']]) {
    $(id).addEventListener('input', (e) => { SET[key] = +e.target.value; applySettings(); });
  }
  $('setSpeak2').addEventListener('change', (e) => { SET.speak2 = e.target.checked; applySettings(); });
  applySettings();
  $('personalBtn').addEventListener('click', openPersonal);
  $('personalSave').addEventListener('click', savePersonal);
  $('personalCancel').addEventListener('click', () => { $('personal').hidden = true; });
  $('collect').addEventListener('change', async (e) => {
    S.collect = e.target.checked;
    if (S.collect && !(await startCollect())) { S.collect = false; e.target.checked = false; }
    renderCollect();
    showKeyboard();
  });

  $('noteBtn').addEventListener('click', showNote);
  // Tabs: the main screen, and shortcuts into the caregiver and therapist views.
  const tvOpen = (sel) => { openTherapist(); if (sel) { const el = document.querySelector(sel); if (el) el.scrollIntoView({ block: 'start' }); } };
  $('tabCommunicate').addEventListener('click', () => { for (const d of document.querySelectorAll('.personal')) d.hidden = true; arm(); });
  $('tabPhrases').addEventListener('click', openPersonal);
  $('tabTherapy').addEventListener('click', () => tvOpen(null));
  $('tabProgress').addEventListener('click', () => tvOpen('.tv-chart'));
  $('tabNotes').addEventListener('click', () => tvOpen('#tvNoteText'));
  $('noteForBtn').addEventListener('click', () => tvOpen('#tvNoteText'));
  // Light or dark, and Focus (bigger keys, no side panel): remembered on this computer.
  const pref = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) { return null; } return null; };
  const setTheme = (t) => { document.documentElement.dataset.theme = t; $('themeBtn').innerHTML = ico(t === 'light' ? 'moon' : 'sun'); pref('eyemeanit-theme', t); bgAnimate(false); };
  const setBg = (on) => { document.body.classList.toggle('no-bg', !on); $('bgToggle').checked = on; pref('eyemeanit-bg', on ? '1' : '0'); bgAnimate(false); };
  setBg(pref('eyemeanit-bg') !== '0');
  $('bgToggle').addEventListener('change', (e) => setBg(e.target.checked));
  setTheme(pref('eyemeanit-theme') || 'dark');
  $('themeBtn').addEventListener('click', () => setTheme(document.documentElement.dataset.theme === 'light' ? 'dark' : 'light'));
  const setFocus = (on) => { document.body.classList.toggle('focus', on); $('focusBtn').setAttribute('aria-pressed', String(on)); pref('eyemeanit-focus', on ? '1' : '0'); };
  setFocus(pref('eyemeanit-focus') === '1');
  $('focusBtn').addEventListener('click', () => { setFocus(!document.body.classList.contains('focus')); arm(); });
  $('listenBtn').addEventListener('click', (e) => { e.preventDefault(); toggleListen(); });
  $('noteBtn').hidden = !noteRead();
  const n = noteRead();
  if (n && !n.read) showNote();  // a new note: shown once, when the app opens

  requestAnimationFrame(frame);
}

init();
