// Retake the README screenshots (assets/readme/screens/*-{light,dark}.png) from the running app.
//
//   python scripts/start.py                       # the real model, so the ask and plain screens are genuine
//   node scripts/readme_screens.mjs http://127.0.0.1:8000/
//
// Needs google-chrome. Uses its own throwaway browser profile, so your own browser's settings and history are
// untouched. The therapist screens use a made-up sample week (below), never real usage.
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const url = process.argv[2] || 'http://127.0.0.1:8000/';
const OUT = new URL('../assets/readme/screens/', import.meta.url).pathname;
const PORT = 9361;
const prof = mkdtempSync(join(tmpdir(), 'eyemeanit-shots-'));
const chrome = spawn('google-chrome', ['--headless=new', '--disable-gpu', '--no-sandbox', `--remote-debugging-port=${PORT}`,
  '--hide-scrollbars', '--window-size=1366,768', `--user-data-dir=${prof}`, 'about:blank'], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let ws;
for (let i = 0; i < 50 && !ws; i++) {
  try { const p = (await (await fetch(`http://127.0.0.1:${PORT}/json`)).json()).find((x) => x.type === 'page'); if (p) ws = new WebSocket(p.webSocketDebuggerUrl); } catch { /* not up yet */ }
  await sleep(200);
}
if (ws.readyState !== 1) await new Promise((r) => ws.addEventListener('open', r));
let id = 0; const pend = new Map(); const errs = [];
ws.addEventListener('message', (m) => {
  const d = JSON.parse(m.data);
  if (d.method === 'Runtime.exceptionThrown') errs.push(d.params.exceptionDetails.exception?.description);
  if (pend.has(d.id)) { pend.get(d.id)(d.result); pend.delete(d.id); }
});
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const ev = async (e) => (await send('Runtime.evaluate', { expression: e, awaitPromise: true, returnByValue: true })).result?.value;
const shot = async (name) => {
  await sleep(500);
  const s = await send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(`${OUT}${name}.png`, Buffer.from(s.data, 'base64'));
  console.log('wrote', `${name}.png`);
};
await send('Runtime.enable'); await send('Page.enable');
await send('Emulation.setDeviceMetricsOverride', { width: 1366, height: 625, deviceScaleFactor: 1, mobile: false });

// A made-up week for the therapist view: about 10 messages a day; the d/s and n/m slips drop after "Key size 110%".
const SAMPLE_WEEK = `(() => {
  const day = 864e5, now = Date.now(), start = new Date(now - 6 * day); start.setHours(9, 0, 0, 0);
  const said = ['no sugar please', 'i need water', 'my back hurts', 'turn the fan on', 'call my mother', 'i am tired',
    'more tea please', 'open the window', 'i want to sleep', 'thank you', 'not now', 'change the channel'];
  const NEXT = { d: 's', s: 'd', n: 'm', m: 'n', t: 'r', o: 'i', c: 'v', w: 'e', i: 'o' };
  const slip = (w, on) => {  // on: swap the first letter that has a neighbour for that neighbour (one gaze slip)
    const t = w.split(' ').map((x) => x[0]).join('');
    const k = [...t].findIndex((c) => NEXT[c]);
    return on && k >= 0 ? t.slice(0, k) + NEXT[t[k]] + t.slice(k + 1) : t;
  };
  let seed = 7; Math.random = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const log = [];
  for (let d = 0; d < 7; d++) {
    const t0 = start.getTime() + d * day, after = d >= 3, n = 8 + d;
    if (d === 3) log.push({ t: t0 - 3600e3, kind: 'settings', label: 'Key size 110%', mode: 'gaze' });
    for (let i = 0; i < n; i++) {
      const text = said[(d * 5 + i * 7) % said.length], t = t0 + i * 2400e3;
      const typed = slip(text, after ? i % 7 === 3 : i % 2 === 0);  // about 15% of letters before, 5% after
      if (after ? i % 10 === 6 : i % 4 === 1) log.push({ t, kind: 'none', typed, mode: 'gaze', lang: 'en' });
      log.push({ t: t + 60e3, kind: 'spoke', source: 'typed', text, typed, pick: Math.random() < 0.7 ? 0 : 1,
        totalMs: Math.round((after ? 21000 : 29000) + Math.random() * 6000), dels: Math.random() < 0.3 ? 1 : 0,
        mode: 'gaze', lang: 'en', asked: /sugar|fan|tea/.test(text) });
      if (i % 4 === 0) log.push({ t: t + 90e3, kind: 'spoke', source: 'quick', text: 'yes', mode: 'gaze', lang: 'en' });
    }
  }
  localStorage.setItem('eyemeanit-usage', JSON.stringify(log));
})()`;

const press = async (keys) => { for (const ch of keys) { await ev(`document.querySelector('#keyboard [data-key="${ch}"]').click()`); await sleep(120); } };
async function fresh(theme) {
  await send('Page.navigate', { url }); await sleep(1500);
  await ev(`localStorage.clear(); localStorage.setItem('eyemeanit-theme', '${theme}'); ${SAMPLE_WEEK}`);
  await send('Page.reload'); await sleep(2500);
  await ev(`(() => { const m = document.getElementById('mode'); m.value = 'click'; m.dispatchEvent(new Event('change')); })()`);
}
async function decode(context, keys) {
  await ev(`document.querySelector('[data-action="clear"]').click(); document.getElementById('context').value = ${JSON.stringify(context)}`);
  await press(keys);
  await ev(`document.querySelector('[data-action="decode"]').click()`);
  for (let i = 0; i < 150; i++) { if (await ev(`document.querySelector('#cands').children.length`)) break; await sleep(200); }
  await sleep(800);
}

for (const theme of ['light', 'dark']) {
  await fresh(theme);
  await ev(`document.getElementById('context').value = 'How much sugar in your tea?'`);
  await press('ms');
  await shot(`typing-${theme}`);
  await decode('How much sugar in your tea?', 'ms');
  console.log(' ask:', await ev(`[...document.querySelectorAll('#cands .key')].map((k) => k.textContent).join(' | ')`),
    '| asked:', await ev(`!document.getElementById('ask').hidden`));
  await shot(`ask-${theme}`);
  await ev(`document.querySelector('[data-action="retype"]').click()`); await sleep(300);
  await decode('Where does it hurt?', 'mbh');
  console.log(' plain:', await ev(`[...document.querySelectorAll('#cands .key')].map((k) => k.textContent).join(' | ')`));
  await shot(`plain-${theme}`);
  await ev(`document.querySelector('[data-action="retype"]').click()`); await sleep(300);
  await ev(`setMode('scan')`); await sleep(1600);
  await shot(`scan-${theme}`);
  await ev(`setMode('click')`); await sleep(300);
  await ev(`noteWrite({ from: 'Priya', text: 'Try resting your eyes between words. The bigger keys are working, well done this week.', t: Date.now() }); showNote()`);
  await sleep(800);
  await shot(`note-${theme}`);
  await ev(`closeNote()`); await sleep(300);
  await ev(SAMPLE_WEEK);  // drop what this run itself logged (its test messages and "None of these" clicks)
  await ev(`document.getElementById('tabTherapy').click()`); await sleep(500);
  await ev(`(() => { const r = document.getElementById('tvRange'); r.value = '7'; r.dispatchEvent(new Event('change')); })()`); await sleep(800);
  await shot(`therapist-${theme}`);
  await ev(`document.querySelector('.tv-chart').scrollIntoView({ block: 'start' })`); await sleep(500);
  await shot(`therapist-trends-${theme}`);
  await ev(`document.querySelector('.tv-kb').scrollIntoView({ block: 'center' })`); await sleep(500);
  await shot(`therapist-slips-${theme}`);
}
console.log('errors:', JSON.stringify(errs));
ws.close();
const exited = new Promise((r) => chrome.once('exit', r));
chrome.kill();
await exited;
try { rmSync(prof, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { /* temp dir; the OS clears it */ }
