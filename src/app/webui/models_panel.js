// ramyainfer: the "Models" button and window added to the llama.cpp web page (see cmake/embed_llama_ui.cmake).
// Four sections:
//   This computer - every model found (models folder, the ones you added, LM Studio / Hugging Face / Downloads folders):
//                   use one, show it in the file manager, add files and folders (system file picker).
//   Discover      - live Hugging Face search; files with their size against this computer's memory; download.
//   Downloads     - progress, cancel, resume, use.
//   Account       - a Hugging Face token for private and gated models (kept by ramyainfer on this computer).
// Talks to the /ramyainfer/ endpoints of src/app/server.cpp. Opens by itself when the page address ends in #models.
(function () {
  'use strict';
  if (window.__ramyainferModels) return;
  window.__ramyainferModels = true;

  var P = '#ri-m ';
  var css = [
    '#ri-models-btn{position:fixed;right:18px;bottom:18px;z-index:2147483000;border:1px solid var(--ri-border);',
    'background:var(--ri-bg);color:var(--ri-fg);border-radius:999px;padding:8px 15px 8px 12px;font:600 13px system-ui,sans-serif;',
    'cursor:pointer;box-shadow:0 4px 16px rgba(0,0,0,.16);display:flex;gap:7px;align-items:center}',
    '#ri-models-btn:hover{background:var(--ri-hover)}',
    '#ri-models-btn svg,#ri-m svg{width:16px;height:16px;flex:none}',
    '#ri-models-btn .ri-dot{width:7px;height:7px;border-radius:50%;background:var(--ri-accent);display:none}',
    '#ri-models-btn.ri-busy .ri-dot{display:block;animation:ri-pulse 1.2s infinite}',
    '@keyframes ri-pulse{50%{opacity:.25}}',
    '#ri-m-ov{position:fixed;inset:0;z-index:2147483001;background:rgba(10,10,14,.5);backdrop-filter:blur(3px);',
    'display:flex;align-items:center;justify-content:center}',
    '#ri-m{background:var(--ri-bg);color:var(--ri-fg);border:1px solid var(--ri-border);border-radius:16px;',
    'width:min(1060px,96vw);height:min(760px,92vh);display:grid;grid-template-columns:210px 1fr;overflow:hidden;',
    'font:14px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif;box-shadow:0 24px 70px rgba(0,0,0,.4)}',
    P + '*{box-sizing:border-box}',
    P + 'nav{background:var(--ri-side);border-right:1px solid var(--ri-border);padding:16px 10px;display:flex;flex-direction:column;gap:2px;min-width:0}',
    P + 'nav .ri-brand{font-weight:700;font-size:15px;padding:2px 10px 14px;display:flex;align-items:center;gap:8px}',
    P + 'nav button{all:unset;display:flex;align-items:center;gap:10px;padding:8px 10px;border-radius:9px;cursor:pointer;',
    'font-size:13.5px;color:var(--ri-fg);opacity:.85}',
    P + 'nav button:hover{background:var(--ri-hover);opacity:1}',
    P + 'nav button.ri-cur{background:var(--ri-sel);color:var(--ri-accent-fg);opacity:1;font-weight:600}',
    P + 'nav button:focus-visible{outline:2px solid var(--ri-accent)}',
    P + 'nav .ri-count{margin-left:auto;font-size:11px;background:var(--ri-accent);color:#fff;border-radius:999px;padding:0 7px}',
    P + 'nav .ri-foot{margin-top:auto;padding:10px;font-size:12px;line-height:1.5;color:var(--ri-mute)}',
    P + 'nav .ri-foot b{color:var(--ri-fg);font-weight:600;display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}',
    P + '.ri-pane{display:flex;flex-direction:column;min-width:0;min-height:0;position:relative}',
    P + '.ri-head{padding:18px 22px 12px;display:flex;align-items:flex-start;gap:12px}',
    P + '.ri-head h2{margin:0;font-size:19px;font-weight:650;letter-spacing:-.01em}',
    P + '.ri-head p{margin:3px 0 0;font-size:13px;color:var(--ri-mute)}',
    P + '.ri-x{all:unset;margin-left:auto;cursor:pointer;width:30px;height:30px;border-radius:8px;display:grid;place-items:center;color:var(--ri-mute)}',
    P + '.ri-x:hover{background:var(--ri-hover);color:var(--ri-fg)}',
    P + '.ri-tools{display:flex;flex-wrap:wrap;gap:8px;padding:0 22px 12px;align-items:center}',
    P + '.ri-scroll{flex:1;overflow:auto;padding:0 22px 22px}',
    P + '.ri-search{flex:1;min-width:200px;position:relative}',
    P + '.ri-search svg{position:absolute;left:10px;top:50%;transform:translateY(-50%);color:var(--ri-mute)}',
    P + '.ri-search input[type=search]{padding-left:34px}',
    P + 'input[type=search],' + P + 'input[type=password]{width:100%;border:1px solid var(--ri-border);background:var(--ri-bg2);',
    'color:var(--ri-fg);border-radius:9px;padding:8px 11px;font:inherit;font-size:13.5px;outline:none}',
    P + 'input:focus{border-color:var(--ri-accent);box-shadow:0 0 0 3px var(--ri-ring)}',
    P + '.ri-btn{border:1px solid var(--ri-border);background:var(--ri-bg);color:var(--ri-fg);border-radius:9px;padding:7px 12px;',
    'font:inherit;font-size:13px;font-weight:500;cursor:pointer;display:inline-flex;align-items:center;gap:6px;white-space:nowrap}',
    P + '.ri-btn:hover:not(:disabled){background:var(--ri-hover)}',
    P + '.ri-btn:disabled{opacity:.45;cursor:default}',
    P + '.ri-btn:focus-visible{outline:2px solid var(--ri-accent);outline-offset:1px}',
    P + '.ri-btn.ri-pri{background:var(--ri-accent);border-color:var(--ri-accent);color:#fff}',
    P + '.ri-btn.ri-pri:hover:not(:disabled){filter:brightness(1.1);background:var(--ri-accent)}',
    P + '.ri-btn.ri-ghost{border-color:transparent;background:transparent}',
    P + '.ri-btn.ri-ghost:hover:not(:disabled){background:var(--ri-hover)}',
    P + '.ri-btn.ri-sm{padding:5px 10px;font-size:12.5px}',
    P + '.ri-chips{display:flex;gap:6px;flex-wrap:wrap}',
    P + '.ri-chip{border:1px solid var(--ri-border);background:transparent;color:var(--ri-fg);border-radius:999px;padding:4px 11px;',
    'font:inherit;font-size:12.5px;cursor:pointer}',
    P + '.ri-chip:hover{background:var(--ri-hover)}',
    P + '.ri-chip.ri-cur{background:var(--ri-fg);color:var(--ri-bg);border-color:var(--ri-fg)}',
    P + '.ri-check{display:flex;gap:6px;align-items:center;font-size:13px;cursor:pointer;margin-left:4px}',
    P + '.ri-sec{font-size:11.5px;font-weight:650;text-transform:uppercase;letter-spacing:.06em;color:var(--ri-mute);margin:16px 0 8px}',
    P + '.ri-sec:first-child{margin-top:4px}',
    P + '.ri-card{border:1px solid var(--ri-border);border-radius:12px;padding:12px 14px;margin-bottom:8px;background:var(--ri-bg)}',
    P + '.ri-card:hover{border-color:var(--ri-border2)}',
    P + '.ri-card.ri-on{border-color:var(--ri-accent);background:var(--ri-sel)}',
    P + '.ri-row{display:flex;align-items:center;gap:12px}',
    P + '.ri-ico{width:36px;height:36px;border-radius:9px;display:grid;place-items:center;font-weight:700;font-size:13px;flex:none;color:#fff}',
    P + '.ri-main{flex:1;min-width:0}',
    P + '.ri-name{font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}',
    P + '.ri-name a{color:inherit;text-decoration:none}',
    P + '.ri-name a:hover{text-decoration:underline}',
    P + '.ri-sub{font-size:12.5px;color:var(--ri-mute);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;margin-top:1px}',
    P + '.ri-wrap{white-space:normal}',
    P + '.ri-meta{display:flex;flex-wrap:wrap;gap:5px;margin-top:6px}',
    P + '.ri-tag{font-size:11.5px;border-radius:6px;padding:1px 7px;background:var(--ri-bg2);border:1px solid var(--ri-border);white-space:nowrap}',
    P + '.ri-tag.ri-ok,' + P + '.ri-note.ri-ok{color:var(--ri-okc);background:var(--ri-okb);border-color:transparent}',
    P + '.ri-tag.ri-warn,' + P + '.ri-note.ri-warn{color:var(--ri-warnc);background:var(--ri-warnb);border-color:transparent}',
    P + '.ri-tag.ri-bad,' + P + '.ri-note.ri-bad{color:var(--ri-badc);background:var(--ri-badb);border-color:transparent}',
    P + '.ri-err{color:var(--ri-badc)}',
    P + '.ri-acts{display:flex;gap:6px;flex:none;align-items:center}',
    P + '.ri-files{margin-top:12px;border-top:1px solid var(--ri-border);padding-top:4px}',
    P + '.ri-file{display:grid;grid-template-columns:minmax(0,1fr) 160px 116px;gap:14px;align-items:center;padding:8px 0}',
    P + '.ri-file+.ri-file{border-top:1px solid var(--ri-border)}',
    P + '.ri-file>:last-child{justify-self:end}',
    P + '.ri-fit{font-size:11.5px}',
    P + '.ri-fit.ri-ok{color:var(--ri-okc)}' + P + '.ri-fit.ri-warn{color:var(--ri-warnc)}' + P + '.ri-fit.ri-bad{color:var(--ri-badc)}',
    P + '.ri-bar{height:5px;border-radius:3px;background:var(--ri-bg2);overflow:hidden;margin-top:4px}',
    P + '.ri-bar>div{height:100%;border-radius:3px;background:var(--ri-accent)}',
    P + '.ri-empty{text-align:center;padding:56px 20px;color:var(--ri-mute)}',
    P + '.ri-empty b{display:block;font-size:15px;margin-bottom:4px;color:var(--ri-fg)}',
    P + '.ri-note{font-size:12.5px;padding:10px 12px;border-radius:10px;background:var(--ri-bg2);margin-bottom:10px;line-height:1.5}',
    P + '.ri-form{display:flex;gap:8px;margin:12px 0 8px}',
    P + '.ri-toast{position:absolute;left:50%;bottom:18px;transform:translateX(-50%);background:var(--ri-fg);color:var(--ri-bg);',
    'padding:9px 15px;border-radius:10px;font-size:13px;max-width:85%;box-shadow:0 6px 20px rgba(0,0,0,.25);z-index:2}',
    P + '.ri-toast.ri-terr{background:#dc2626;color:#fff}',
    P + 'a.ri-link{color:var(--ri-accent-fg)}',
    '@media (max-width:720px){#ri-m{grid-template-columns:1fr;grid-template-rows:auto 1fr}',
    P + 'nav{flex-direction:row;overflow-x:auto;padding:8px;border-right:0;border-bottom:1px solid var(--ri-border)}',
    P + 'nav .ri-brand,' + P + 'nav .ri-foot,' + P + '.ri-fitc{display:none}' + P + '.ri-file{grid-template-columns:1fr auto}}'
  ].join('');

  function theme() {
    var d = document.documentElement.classList.contains('dark');
    var v = {
      bg: d ? '#18181b' : '#ffffff', bg2: d ? '#232327' : '#f4f4f6', side: d ? '#131316' : '#f7f7f9',
      fg: d ? '#ececf0' : '#18181b', mute: d ? '#a1a1aa' : '#62626b', border: d ? '#2e2e34' : '#e4e4e9', border2: d ? '#45454d' : '#c8c8d0',
      hover: d ? '#26262b' : '#eeeef2', sel: d ? '#1c2a45' : '#eaf1ff', accent: '#2563eb', 'accent-fg': d ? '#7aa7ff' : '#1d4ed8',
      ring: d ? 'rgba(37,99,235,.35)' : 'rgba(37,99,235,.2)',
      okc: d ? '#4ade80' : '#15803d', okb: d ? 'rgba(34,197,94,.14)' : '#dcfce7',
      warnc: d ? '#fbbf24' : '#b45309', warnb: d ? 'rgba(245,158,11,.14)' : '#fef3c7',
      badc: d ? '#f87171' : '#b91c1c', badb: d ? 'rgba(239,68,68,.14)' : '#fee2e2'
    };
    for (var k in v) document.documentElement.style.setProperty('--ri-' + k, v[k]);
  }

  var ICONS = {
    cube: 'M12 2 3 7v10l9 5 9-5V7l-9-5Zm0 2.3L18.7 8 12 11.7 5.3 8 12 4.3ZM5 9.7l6 3.3v6.7l-6-3.3V9.7Zm8 10V13l6-3.3v6.7l-6 3.3Z',
    pc: 'M4 4h16a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1h-6v2h3v2H7v-2h3v-2H4a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1Zm1 2v8h14V6H5Z',
    globe: 'M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20Zm6.9 9h-3a15.6 15.6 0 0 0-1.3-5.5A8 8 0 0 1 18.9 11ZM12 4c.9 1.2 1.8 3.6 2 7h-4c.2-3.4 1.1-5.8 2-7ZM9.4 5.5A15.6 15.6 0 0 0 8.1 11h-3a8 8 0 0 1 4.3-5.5ZM5.1 13h3a15.6 15.6 0 0 0 1.3 5.5A8 8 0 0 1 5.1 13Zm6.9 7c-.9-1.2-1.8-3.6-2-7h4c-.2 3.4-1.1 5.8-2 7Zm2.6-1.5a15.6 15.6 0 0 0 1.3-5.5h3a8 8 0 0 1-4.3 5.5Z',
    down: 'M11 3h2v9.2l3.3-3.3 1.4 1.4L12 16l-5.7-5.7 1.4-1.4 3.3 3.3V3ZM4 18h16v2H4v-2Z',
    key: 'M7 14a3 3 0 1 1 0-6 3 3 0 0 1 0 6Zm5.6-4A6 6 0 1 0 12.6 14H15v3h3v-3h3v-4h-8.4Z',
    search: 'M10 3a7 7 0 0 1 5.6 11.2l5.1 5.1-1.4 1.4-5.1-5.1A7 7 0 1 1 10 3Zm0 2a5 5 0 1 0 0 10 5 5 0 0 0 0-10Z',
    x: 'M6.4 5 12 10.6 17.6 5 19 6.4 13.4 12l5.6 5.6-1.4 1.4-5.6-5.6L6.4 19 5 17.6 10.6 12 5 6.4 6.4 5Z',
    folder: 'M3 5a1 1 0 0 1 1-1h6l2 2h8a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V5Z',
    plus: 'M11 5h2v6h6v2h-6v6h-2v-6H5v-2h6V5Z',
    lock: 'M7 10V8a5 5 0 0 1 10 0v2h1a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1v-9a1 1 0 0 1 1-1h1Zm2 0h6V8a3 3 0 0 0-6 0v2Z'
  };
  function icon(n) {
    var s = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    s.setAttribute('viewBox', '0 0 24 24');
    s.setAttribute('aria-hidden', 'true');
    var p = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    p.setAttribute('d', ICONS[n]);
    p.setAttribute('fill', 'currentColor');
    s.appendChild(p);
    return s;
  }

  function el(tag, props, kids) {
    var e = document.createElement(tag);
    if (props) for (var k in props) {
      var v = props[k];
      if (v === undefined || v === null || v === false) continue;
      if (k === 'text') e.textContent = v;
      else if (k === 'onclick') e.addEventListener('click', v);
      else e.setAttribute(k, v === true ? '' : v);
    }
    (kids || []).forEach(function (c) { if (c) e.appendChild(typeof c === 'string' ? document.createTextNode(c) : c); });
    return e;
  }
  function btn(text, cls, fn, ic, title) {
    return el('button', {class: 'ri-btn ' + (cls || ''), onclick: fn ? act(fn) : null, title: title, 'aria-label': text ? null : title},
      [ic ? icon(ic) : null, text || null]);
  }
  function tag(text, cls, title) { return el('span', {class: 'ri-tag ' + (cls || ''), text: text, title: title}); }
  function link(text, fn) { return el('a', {class: 'ri-link', href: '#', text: text, onclick: function (e) { e.preventDefault(); fn(); }}); }

  function api(path, body) {
    var opt = body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)};
    return fetch('/ramyainfer/' + path, opt).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (j) {
        if (!r.ok) throw new Error((j.error && (j.error.message || j.error)) || ('HTTP ' + r.status));
        return j;
      });
    });
  }

  // ---------------------------------------------------------------- state
  var ov = null, pane = null, toastEl = null, toastT = null, busy = false, lib = null;
  var view = 'local', localQ = '';
  var acct = null; // {token, source, user}
  var hub = {q: '', sort: 'downloads', runsOnly: true, results: null, open: {}, files: {}, dl: [], timer: null, poll: null, err: '', seq: 0};
  var HF = 'https://huggingface.co';
  var BAD_QUANT = /(^|[^A-Z0-9])(IQ1_|IQ2_|IQ3_|Q2_K|Q3_K|TQ1_0|TQ2_0)/;

  function toast(t, err) {
    if (!pane) return;
    if (toastEl) toastEl.remove();
    clearTimeout(toastT);
    toastEl = el('div', {class: 'ri-toast' + (err ? ' ri-terr' : ''), role: 'status', text: t});
    pane.appendChild(toastEl);
    toastT = setTimeout(function () { if (toastEl) toastEl.remove(); toastEl = null; }, err ? 9000 : 4500);
  }
  function act(fn) {
    return function (ev) {
      if (ev && ev.stopPropagation) ev.stopPropagation();
      if (busy) return;
      Promise.resolve().then(fn).catch(function (e) { busy = false; toast(e.message, true); });
    };
  }
  function close() {
    if (!ov || busy) return;
    ov.remove(); ov = null; pane = null;
    if (/^#models/.test(location.hash)) history.replaceState(null, '', location.pathname + location.search);
  }

  function gb(b) { return (b / 1e9).toFixed(b >= 1e10 ? 0 : 1) + ' GB'; }
  function params(n) { return !n ? '' : n >= 1e9 ? (n / 1e9).toFixed(n >= 1e10 ? 0 : 1) + 'B' : Math.round(n / 1e6) + 'M'; }
  function count(n) { return n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : n >= 1e3 ? Math.round(n / 1e3) + 'k' : String(n || 0); }
  function quantOf(name) {
    var m = name.replace(/\.(gguf|packed)$/i, '').replace(/-\d{5}-of-\d{5}$/, '')
      .match(/((UD-)?(I?Q\d[_A-Z0-9]*|BF16|F16|F32|MXFP4[_A-Z0-9]*|NVFP4|PQ2_0|PTQ1_0))$/i);
    return m ? m[1].toUpperCase() : '';
  }
  function ago(iso) {
    var d = (Date.now() - Date.parse(iso)) / 864e5;
    return !(d >= 0) ? '' : d < 1 ? 'today' : d < 2 ? 'yesterday' : d < 60 ? Math.floor(d) + ' days ago' :
      d < 730 ? Math.floor(d / 30) + ' months ago' : Math.floor(d / 365) + ' years ago';
  }
  function hue(s) { var h = 0; for (var i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) % 360; return h; }
  function avatar(name) {
    var words = name.split('/').pop().replace(/[^A-Za-z0-9.]/g, ' ').trim().split(/\s+/);
    var w = (words[0] || '?').replace(/[\d.]+$/, '') || words[0] || '?';
    var e = el('div', {class: 'ri-ico', 'aria-hidden': 'true', text: w.charAt(0).toUpperCase() + (w.charAt(1) || '').toLowerCase()});
    e.style.background = 'hsl(' + hue((words[0] || '').toLowerCase().replace(/[\d.]+$/, '')) + ' 52% 46%)';
    return e;
  }
  function fitInfo(bytes) {
    var ram = lib && lib.ram_gb, g = bytes / 1e9;
    if (!ram || !g) return null;
    var r = g / ram;
    return {pct: Math.max(3, Math.min(100, r * 100)), cls: r <= 0.7 ? 'ri-ok' : r <= 0.95 ? 'ri-warn' : 'ri-bad',
      text: r <= 0.7 ? 'Fits in memory' : r <= 0.95 ? 'Tight fit' : 'Bigger than memory (slow)',
      title: gb(bytes) + ' of ' + ram.toFixed(0) + ' GB memory'};
  }
  function active(d) { return d.state === 'downloading' || d.state === 'starting' || d.state === 'extras'; }
  function go(v) { view = v; render(); if (v === 'dl' || v === 'hub') pollDownloads(); }

  // ---------------------------------------------------------------- shell
  var VIEWS = [['local', 'This computer', 'pc'], ['hub', 'Discover', 'globe'], ['dl', 'Downloads', 'down'], ['acct', 'Account', 'key']];
  var TITLES = {local: ['On this computer', 'Every model ramyainfer found. Pick one to chat with it.'],
    hub: ['Discover on Hugging Face', 'Live search of GGUF models. Each file shows whether it fits this computer.'],
    dl: ['Downloads', 'Downloads keep going when you close this window.'],
    acct: ['Hugging Face account', 'Only needed for private models and gated models (ones that ask you to accept terms).']};

  function render() {
    if (!ov) return;
    var box = ov.querySelector('#ri-m');
    var keep = pane && pane.getAttribute('data-view') === view ? pane.querySelector('.ri-scroll').scrollTop : 0;
    var foc = document.activeElement && document.activeElement.getAttribute ? document.activeElement.getAttribute('data-keep') : null;
    box.textContent = '';
    toastEl = null;
    var running = lib && lib.models.find(function (m) { return m.loaded; });
    var nAct = hub.dl.filter(active).length;
    var nav = el('nav', {'aria-label': 'Sections'}, [el('div', {class: 'ri-brand'}, [icon('cube'), 'Models'])]);
    VIEWS.forEach(function (v) {
      nav.appendChild(el('button', {class: view === v[0] ? 'ri-cur' : '', 'aria-current': view === v[0] ? 'page' : null, onclick: function () { go(v[0]); }},
        [icon(v[2]), v[1], v[0] === 'dl' && nAct ? el('span', {class: 'ri-count', text: String(nAct)}) : null]));
    });
    nav.appendChild(el('div', {class: 'ri-foot'}, ['Chatting with', el('b', {text: running ? running.name.replace(/\.(gguf|packed)$/i, '') : lib ? lib.loaded_id : '...',
      title: running ? running.path || running.name : ''}), lib && lib.ram_gb ? lib.ram_gb.toFixed(0) + ' GB memory' : null]));
    pane = el('div', {class: 'ri-pane', 'data-view': view});
    box.appendChild(nav);
    box.appendChild(pane);
    pane.appendChild(el('div', {class: 'ri-head'}, [el('div', null, [el('h2', {text: TITLES[view][0]}), el('p', {text: TITLES[view][1]})]),
      el('button', {class: 'ri-x', 'aria-label': 'Close', title: 'Close (Esc)', onclick: close}, [icon('x')])]));
    var tools = el('div', {class: 'ri-tools'}), scroll = el('div', {class: 'ri-scroll'});
    pane.appendChild(tools);
    pane.appendChild(scroll);
    if (!lib) scroll.appendChild(el('div', {class: 'ri-empty'}, [el('b', {text: 'Looking for models ...'})]));
    else if (view === 'local') renderLocal(tools, scroll);
    else if (view === 'hub') renderHub(tools, scroll);
    else if (view === 'dl') renderDownloads(scroll, true);
    else renderAccount(scroll);
    if (!tools.firstChild) tools.remove();
    scroll.scrollTop = keep;
    if (foc) {
      var f = pane.querySelector('[data-keep="' + foc + '"]');
      if (f) { f.focus(); if (f.setSelectionRange) try { f.setSelectionRange(f.value.length, f.value.length); } catch (e) {} }
    }
  }

  function searchBox(key, value, ph, oninput) {
    var i = el('input', {type: 'search', placeholder: ph, 'data-keep': key, 'aria-label': ph, spellcheck: 'false'});
    i.value = value;
    i.addEventListener('input', function () { oninput(i.value); });
    return el('div', {class: 'ri-search'}, [icon('search'), i]);
  }

  // ---------------------------------------------------------------- this computer
  function useModel(m) {
    busy = true;
    toast('Loading ' + m.name + ' ... a big model can take a minute.');
    return api('use', {path: m.path}).then(function () {
      toast('Loaded ' + m.name + '. Reloading the page ...');
      setTimeout(function () { location.reload(); }, 400);
    });
  }

  function renderLocal(tools, scroll) {
    var manage = lib.can_manage;
    tools.appendChild(searchBox('lq', localQ, 'Filter models on this computer', function (v) { localQ = v; render(); }));
    if (manage) {
      if (lib.can_browse) {
        tools.appendChild(btn('Add file', 'ri-pri', function () {
          toast('A file window opened (it may be behind the browser).');
          return api('browse', {kind: 'file'}).then(function (j) { if (j.path) return refresh('Added ' + j.path); });
        }, 'plus', 'Pick a .gguf or .packed file'));
        tools.appendChild(btn('Add folder', '', function () {
          toast('A folder window opened (it may be behind the browser).');
          return api('browse', {kind: 'folder'}).then(function (j) { if (j.path) return refresh('Added the folder ' + j.path); });
        }, 'folder', 'Every model in a folder and its subfolders'));
      }
      tools.appendChild(btn('', 'ri-ghost', function () { return api('reveal', {path: ''}); }, 'folder', 'Open the models folder'));
    }
    var q = localQ.toLowerCase().trim();
    var list = lib.models.filter(function (m) { return !q || (m.name + ' ' + (m.folder || '')).toLowerCase().indexOf(q) >= 0; });
    if (!manage) scroll.appendChild(el('div', {class: 'ri-note', text: 'Models can be added and switched only on the computer ' +
      'that runs ramyainfer (server on 127.0.0.1, the default, and without --no-switch).'}));
    list.sort(function (a, b) { return (b.loaded - a.loaded) || a.name.localeCompare(b.name); });
    [['models', 'Models folder'], ['added', 'Added by you'], ['found', 'Found in other apps (LM Studio, Hugging Face, Downloads ...)']].forEach(function (g) {
      var part = list.filter(function (m) { return m.source === g[0]; });
      if (!part.length) return;
      scroll.appendChild(el('div', {class: 'ri-sec', text: g[1] + '  ·  ' + part.length}));
      part.forEach(function (m) { scroll.appendChild(localCard(m, manage)); });
    });
    if (!list.length) scroll.appendChild(el('div', {class: 'ri-empty'}, q ? [el('b', {text: 'No model matches "' + localQ.trim() + '"'})]
      : [el('b', {text: 'No models yet'}), 'Download one in ', link('Discover', function () { go('hub'); }), ', or add a file you already have.']));
    if (manage && lib.folders.length && !q) {
      scroll.appendChild(el('div', {class: 'ri-sec', text: 'Folders searched for models'}));
      lib.folders.forEach(function (f) {
        scroll.appendChild(el('div', {class: 'ri-card'}, [el('div', {class: 'ri-row'}, [icon('folder'),
          el('div', {class: 'ri-main'}, [el('div', {class: 'ri-name', style: 'font-weight:500', text: f, title: f})]),
          el('div', {class: 'ri-acts'}, [btn('Show', 'ri-sm', function () { return api('reveal', {path: f}); }),
            btn('Remove', 'ri-sm ri-ghost', function () { return api('remove', {path: f}).then(function () { return refresh('Stopped searching that folder.'); }); },
              null, 'Stop searching this folder (nothing is deleted)')])])]));
      });
    }
  }

  function localCard(m, manage) {
    var qn = quantOf(m.name), fit = fitInfo(m.size_gb * 1e9);
    var meta = el('div', {class: 'ri-meta'}, [
      m.loaded ? tag('Chatting with it now', 'ri-ok') : null, tag(m.size_gb.toFixed(1) + ' GB'), qn ? tag(qn) : null,
      /\.packed$/i.test(m.name) ? tag('Ready to run', '', 'Already in ramyainfer\'s fast format') : null,
      fit && fit.cls !== 'ri-ok' ? tag(fit.text, fit.cls, fit.title) : null]);
    var acts = [];
    if (manage) {
      var use = m.loaded ? btn('In use', 'ri-sm') : btn('Use', 'ri-pri ri-sm', function () { return useModel(m); });
      use.disabled = !!m.loaded;
      acts.push(use);
      acts.push(btn('', 'ri-sm ri-ghost', function () { return api('reveal', {path: m.path}); }, 'folder', 'Show in folder'));
      if (m.in_library) acts.push(btn('Remove', 'ri-sm ri-ghost', function () {
        return api('remove', {path: m.path}).then(function () { return refresh('Removed from the list (the file is still on disk).'); });
      }, null, 'Remove from this list (the file stays on disk)'));
    }
    return el('div', {class: 'ri-card' + (m.loaded ? ' ri-on' : '')}, [el('div', {class: 'ri-row'}, [avatar(m.name),
      el('div', {class: 'ri-main'}, [el('div', {class: 'ri-name', text: m.name.replace(/\.(gguf|packed)$/i, ''), title: m.path || m.name}),
        m.folder ? el('div', {class: 'ri-sub', text: m.folder, title: m.folder}) : null, meta]),
      el('div', {class: 'ri-acts'}, acts)])]);
  }

  function refresh(msg) {
    return api('library').then(function (d) { lib = d; render(); if (msg) toast(msg); });
  }

  // ---------------------------------------------------------------- Hugging Face
  // Signed in: through ramyainfer, which adds the token (so private models show). Otherwise straight from the browser.
  function hfGet(apiPath) {
    var signed = acct && acct.user;
    return fetch(signed ? '/ramyainfer/hf?p=' + encodeURIComponent(apiPath) : HF + apiPath).then(function (x) {
      if (x.status === 401 || x.status === 404) throw new Error('Not found on Hugging Face' + (signed ? '' : ' (if it is private, sign in under Account)'));
      if (!x.ok) throw new Error('Hugging Face answered ' + x.status);
      return x.json();
    });
  }

  function hubSearch() {
    var my = ++hub.seq;
    hub.timer = null;
    return hfGet('/api/models?filter=gguf&limit=40&direction=-1&sort=' + hub.sort +
      '&expand[]=gguf&expand[]=downloads&expand[]=likes&expand[]=lastModified&expand[]=gated&expand[]=private' +
      (hub.q ? '&search=' + encodeURIComponent(hub.q) : '')).then(function (list) {
      if (my !== hub.seq) return;
      hub.results = list;
      hub.err = '';
      if (view === 'hub') render();
    }).catch(function (e) {
      if (my !== hub.seq) return;
      hub.err = e.message + '. Is this computer online?';
      hub.results = hub.results || [];
      if (view === 'hub') render();
    });
  }

  function hubFiles(repo) {
    if (hub.files[repo]) return Promise.resolve();
    return hfGet('/api/models/' + repo + '?blobs=true').then(function (j) {
      var groups = {}, order = [], vision = false;
      (j.siblings || []).forEach(function (s) {
        var n = s.rfilename;
        if (!/\.gguf$/i.test(n)) return;
        if (/mmproj/i.test(n)) { vision = true; return; }
        var key = n.replace(/-\d{5}-of-\d{5}\.gguf$/i, '.gguf');
        if (!groups[key]) { groups[key] = {name: n, size: 0, parts: 0}; order.push(key); }
        groups[key].size += s.size || 0;
        groups[key].parts++;
        if (/-00001-of-/.test(n)) groups[key].name = n;
      });
      hub.files[repo] = {vision: vision, gated: j.gated, list: order.map(function (k) { return groups[k]; })
        .sort(function (a, b) { return a.size - b.size; })};
    });
  }

  function localByName(name) {
    if (!lib) return null;
    var stem = name.split('/').pop().replace(/\.gguf$/i, '').replace(/-\d{5}-of-\d{5}$/, '').toLowerCase();
    return lib.models.find(function (m) { return m.id.toLowerCase() === stem; }) || null;
  }
  function isDraft(name) { return /(^|\/)(dflash|mtp|draft|eagle\d?)[-_]/i.test(name) || /[-_](dflash|draft)[-_.]/i.test(name); }
  function runsHere(r) { var a = (r.gguf || {}).architecture; return !a || lib.archs.indexOf(a) >= 0; }

  function renderHub(tools, scroll) {
    tools.appendChild(searchBox('hq', hub.q, 'Search Hugging Face: qwen3.5, nanbeige, coder ...', function (v) {
      hub.q = v.trim();
      clearTimeout(hub.timer);
      hub.timer = setTimeout(hubSearch, 350);
    }));
    var chips = el('div', {class: 'ri-chips', role: 'group', 'aria-label': 'Sort by'});
    [['downloads', 'Popular'], ['trendingScore', 'Trending'], ['lastModified', 'Newest'], ['likes', 'Most liked']].forEach(function (o) {
      chips.appendChild(el('button', {class: 'ri-chip' + (hub.sort === o[0] ? ' ri-cur' : ''), 'aria-pressed': String(hub.sort === o[0]),
        text: o[1], onclick: function () { if (hub.sort === o[0]) return; hub.sort = o[0]; hub.results = null; render(); }}));
    });
    tools.appendChild(chips);
    var only = el('input', {type: 'checkbox', id: 'ri-runs'});
    only.checked = hub.runsOnly;
    only.addEventListener('change', function () { hub.runsOnly = only.checked; render(); });
    tools.appendChild(el('label', {for: 'ri-runs', class: 'ri-check'}, [only, 'Only models that run here']));

    if (hub.dl.some(active)) renderDownloads(scroll, false);
    if (!hub.results) {
      scroll.appendChild(el('div', {class: 'ri-empty'}, [el('b', {text: 'Searching Hugging Face ...'})]));
      if (!hub.timer) hub.timer = setTimeout(hubSearch, 0);
      return;
    }
    if (hub.err) scroll.appendChild(el('div', {class: 'ri-note ri-bad', text: hub.err}));
    var shown = hub.results.filter(function (r) { return !hub.runsOnly || runsHere(r); });
    var hidden = hub.results.length - shown.length;
    if (shown.length) scroll.appendChild(el('div', {class: 'ri-sec', text: (hub.q ? 'Results for "' + hub.q + '"' : 'GGUF models') + '  ·  ' + shown.length}));
    shown.forEach(function (r) { scroll.appendChild(hubCard(r)); });
    if (!shown.length && !hub.err) scroll.appendChild(el('div', {class: 'ri-empty'}, [el('b', {text: 'Nothing found'}),
      hidden ? hidden + ' result(s) use a model type ramyainfer does not run yet.' : 'Try another name.']));
    else if (hidden) scroll.appendChild(el('div', {class: 'ri-sub ri-wrap', style: 'text-align:center;margin-top:12px',
      text: hidden + ' more use a model type ramyainfer does not run yet. Untick "Only models that run here" to see them.'}));
  }

  function hubCard(r) {
    var g = r.gguf || {}, arch = g.architecture || '', ok = runsHere(r);
    var isOpen = !!hub.open[r.id], files = hub.files[r.id];
    var meta = el('div', {class: 'ri-meta'}, [
      arch ? tag(ok ? 'Runs here' : 'Not supported yet', ok ? 'ri-ok' : 'ri-bad', 'Model type: ' + arch) : null,
      g.total ? tag(params(g.total) + ' parameters') : null,
      g.context_length ? tag(count(g.context_length) + ' context') : null,
      r.private ? tag('Private', 'ri-warn') : null,
      r.gated ? tag('Gated', 'ri-warn', 'The owner asks you to accept terms on huggingface.co first') : null]);
    var head = el('div', {class: 'ri-row'}, [avatar(r.id),
      el('div', {class: 'ri-main'}, [
        el('div', {class: 'ri-name'}, [el('a', {href: HF + '/' + r.id, target: '_blank', rel: 'noopener', text: r.id, title: 'Open on huggingface.co'})]),
        el('div', {class: 'ri-sub', text: '↓ ' + count(r.downloads) + '    ♥ ' + count(r.likes) + (r.lastModified ? '    ·    updated ' + ago(r.lastModified) : '')}),
        meta]),
      el('div', {class: 'ri-acts'}, [btn(isOpen ? 'Hide files' : 'See files', 'ri-sm', function () {
        hub.open[r.id] = !hub.open[r.id];
        render();
        if (hub.open[r.id]) return hubFiles(r.id).then(render);
      })])]);
    var card = el('div', {class: 'ri-card'}, [head]);
    if (!isOpen) return card;
    var box = el('div', {class: 'ri-files'});
    card.appendChild(box);
    if (!files) { box.appendChild(el('div', {class: 'ri-sub', style: 'padding:8px 0', text: 'Reading the files ...'})); return card; }
    if (files.gated && !(acct && acct.user)) box.appendChild(el('div', {class: 'ri-note ri-warn', style: 'margin-top:8px'}, ['This model is gated: ',
      link('sign in', function () { go('acct'); }), ' and accept its terms on ',
      el('a', {class: 'ri-link', href: HF + '/' + r.id, target: '_blank', rel: 'noopener', text: 'its page'}), ' before downloading.']));
    if (files.vision) box.appendChild(el('div', {class: 'ri-sub', style: 'margin:6px 0 2px', text: 'Can look at pictures: its vision file downloads with it.'}));
    if (!files.list.length) box.appendChild(el('div', {class: 'ri-sub', style: 'padding:8px 0', text: 'No .gguf model files in this repository.'}));
    var best = null;
    files.list.forEach(function (f) {
      var q = quantOf(f.name), fi = fitInfo(f.size);
      if (/^(UD-)?Q4_K_M$/.test(q) && !isDraft(f.name) && (!fi || fi.cls !== 'ri-bad') && (!best || f.size < best.size)) best = f;
    });
    files.list.forEach(function (f) {
      var qn = quantOf(f.name), bad = BAD_QUANT.test(qn), fit = fitInfo(f.size), have = localByName(f.name);
      var nm = el('div', {class: 'ri-main'}, [
        el('div', {class: 'ri-name', style: 'font-weight:500', text: f.name.split('/').pop().replace(/-00001-of-(\d{5})/, ' ($1 parts)'), title: f.name}),
        el('div', {class: 'ri-meta', style: 'margin-top:3px'}, [qn ? tag(qn) : null, tag(gb(f.size)),
          f === best && ok ? tag('Recommended', 'ri-ok', 'Q4_K_M: small, close to full quality') : null,
          isDraft(f.name) ? tag('Draft helper', '', 'A small helper that makes the main model faster (speculative decoding); not a chat model') : null,
          bad ? tag('Format not supported yet', 'ri-bad') : null, have ? tag('Downloaded', 'ri-ok') : null])]);
      var fitc = el('div', {class: 'ri-fitc'}, fit ? [el('div', {class: 'ri-fit ' + fit.cls, text: fit.text, title: fit.title}),
        el('div', {class: 'ri-bar', title: fit.title}, [el('div', {style: 'width:' + fit.pct + '%;background:var(--ri-' + fit.cls.slice(3) + 'c)'})])] : []);
      var b = el('span');
      if (lib.can_manage) {
        if (have) { b = btn(have.loaded ? 'In use' : 'Use', have.loaded ? 'ri-sm' : 'ri-sm ri-pri', function () { return useModel(have); }); b.disabled = !!have.loaded; }
        else b = btn('Download', 'ri-sm' + (ok && !bad && f === best ? ' ri-pri' : ''), function () {
          return api('download', {repo: r.id, file: f.name}).then(function () { toast('Download started.'); return pollDownloads(); });
        }, 'down');
      }
      box.appendChild(el('div', {class: 'ri-file'}, [nm, fitc, b]));
    });
    return card;
  }

  // ---------------------------------------------------------------- downloads
  function pollDownloads() {
    return api('downloads').then(function (d) {
      var was = hub.dl.filter(active).length, wasLen = hub.dl.length;
      hub.dl = d;
      var now = d.filter(active).length;
      setBtnBusy(now > 0);
      if (was && !now) return refresh(); // one finished: it is in the model list now
      if (view === 'dl' || (view === 'hub' && (now || was)) || (ov && (was !== now || wasLen !== d.length))) render();
    }).then(function () {
      clearTimeout(hub.poll);
      if (hub.dl.some(active)) hub.poll = setTimeout(pollDownloads, 1000);
    }).catch(function () {});
  }

  function renderDownloads(scroll, full) {
    var list = hub.dl.slice().reverse().filter(function (d) { return full || active(d); });
    if (!full) scroll.appendChild(el('div', {class: 'ri-sec', text: 'Downloading'}));
    if (!list.length) {
      scroll.appendChild(el('div', {class: 'ri-empty'}, [el('b', {text: 'No downloads yet'}), 'Find a model in ', link('Discover', function () { go('hub'); }), '.']));
      return;
    }
    list.forEach(function (d) {
      var pct = d.total > 0 ? Math.min(100, 100 * d.done / d.total) : 0;
      var info = d.state === 'downloading' ? gb(d.done) + ' of ' + gb(d.total) + '  ·  ' + pct.toFixed(0) + '%'
        : d.state === 'extras' ? 'Getting its draft head (makes it faster) ...' : d.state === 'starting' ? 'Starting ...'
        : d.state === 'done' ? 'Downloaded' : d.state === 'cancelled' ? 'Cancelled' : 'Failed';
      var main = el('div', {class: 'ri-main'}, [el('div', {class: 'ri-name', text: d.file.split('/').pop(), title: d.repo + '/' + d.file}),
        el('div', {class: 'ri-sub', text: d.repo + '  ·  ' + info})]);
      if (d.state === 'downloading') main.appendChild(el('div', {class: 'ri-bar'}, [el('div', {style: 'width:' + pct + '%'})]));
      if (d.state === 'failed' && d.error) main.appendChild(el('div', {class: 'ri-sub ri-wrap ri-err', text: d.error}));
      var acts = [];
      if (d.state === 'downloading' || d.state === 'starting')
        acts.push(btn('Cancel', 'ri-sm', function () { return api('download/cancel', {id: d.id}).then(pollDownloads); }));
      if (d.state === 'failed' || d.state === 'cancelled')
        acts.push(btn(d.state === 'cancelled' ? 'Resume' : 'Retry', 'ri-sm', function () { return api('download', {repo: d.repo, file: d.file}).then(pollDownloads); }));
      if (d.state === 'done' && lib.can_manage)
        acts.push(btn('Use', 'ri-sm ri-pri', function () { return useModel({name: d.file.split('/').pop(), path: d.path}); }));
      scroll.appendChild(el('div', {class: 'ri-card'}, [el('div', {class: 'ri-row'}, [avatar(d.repo), main, el('div', {class: 'ri-acts'}, acts)])]));
    });
  }

  // ---------------------------------------------------------------- account
  function loadAccount() {
    if (!lib || !lib.can_manage) return Promise.resolve();
    return api('hf-account').then(function (a) {
      var was = acct && acct.user;
      acct = a;
      if (!was && a.user) { hub.results = null; hub.files = {}; } // search again, signed in: private models show
      if (view === 'acct' || view === 'hub') render();
    }).catch(function () {});
  }

  function renderAccount(scroll) {
    if (!lib.can_manage) {
      scroll.appendChild(el('div', {class: 'ri-note', text: 'The token can be set only on the computer that runs ramyainfer.'}));
      return;
    }
    if (!acct) { scroll.appendChild(el('div', {class: 'ri-empty'}, [el('b', {text: 'Checking ...'})])); return; }
    var src = {env: 'from the HF_TOKEN environment variable', saved: 'saved by ramyainfer', 'hf-cli': 'from the Hugging Face CLI'}[acct.source] || '';
    if (acct.user) {
      scroll.appendChild(el('div', {class: 'ri-card ri-on'}, [el('div', {class: 'ri-row'}, [avatar(acct.user),
        el('div', {class: 'ri-main'}, [el('div', {class: 'ri-name', text: 'Signed in as ' + acct.user}), el('div', {class: 'ri-sub', text: 'Token ' + src})]),
        acct.source === 'saved' ? btn('Sign out', 'ri-sm', function () {
          return api('hf-token', {token: ''}).then(function (a) { acct = a; hub.files = {}; hub.results = null; render(); toast('Signed out. The token was deleted.'); });
        }) : null])]));
      scroll.appendChild(el('div', {class: 'ri-note', text: 'Your private models now show up in Discover. Gated models download once you ' +
        'have accepted their terms on huggingface.co.'}));
      if (acct.source !== 'saved') scroll.appendChild(el('div', {class: 'ri-sub ri-wrap',
        text: acct.source === 'env' ? 'To sign out, remove the HF_TOKEN environment variable.' : 'To sign out, run: hf auth logout'}));
      return;
    }
    if (acct.token) scroll.appendChild(el('div', {class: 'ri-note ri-warn', text: 'A token is set (' + src + '), but Hugging Face did not accept it or could not be reached.'}));
    var inp = el('input', {type: 'password', placeholder: 'hf_...', autocomplete: 'off', spellcheck: 'false', 'aria-label': 'Hugging Face access token'});
    var save = function () {
      var t = inp.value.trim();
      if (!t) { inp.focus(); return; }
      return api('hf-token', {token: t}).then(function (a) { acct = a; hub.files = {}; hub.results = null; render(); toast('Signed in as ' + a.user + '.'); });
    };
    inp.addEventListener('keydown', function (e) { if (e.key === 'Enter') act(save)(); });
    scroll.appendChild(el('div', {class: 'ri-card'}, [
      el('div', {class: 'ri-row'}, [el('div', {class: 'ri-ico', style: 'background:#d97706'}, [icon('lock')]),
        el('div', {class: 'ri-main'}, [el('div', {class: 'ri-name', text: 'Sign in with an access token'}),
          el('div', {class: 'ri-sub ri-wrap'}, ['Make one at ',
            el('a', {class: 'ri-link', href: HF + '/settings/tokens', target: '_blank', rel: 'noopener', text: 'huggingface.co/settings/tokens'}),
            ' ("Read" access is enough), then paste it here.'])])]),
      el('div', {class: 'ri-form'}, [inp, btn('Sign in', 'ri-pri', save)]),
      el('div', {class: 'ri-sub ri-wrap', text: 'The token stays on this computer, in your user settings folder, and ramyainfer sends it only to ' +
        'huggingface.co. The command line way: ramyainfer login'})]));
  }

  // ---------------------------------------------------------------- open / button
  function setBtnBusy(on) { var b = document.getElementById('ri-models-btn'); if (b) b.classList.toggle('ri-busy', !!on); }

  function open(which) {
    if (which) view = which;
    if (ov) { render(); return; }
    theme();
    ov = el('div', {id: 'ri-m-ov'}, [el('div', {id: 'ri-m', role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Models'})]);
    ov.addEventListener('mousedown', function (e) { if (e.target === ov) close(); });
    document.body.appendChild(ov);
    render();
    refresh().then(function () { pollDownloads(); return loadAccount(); }).catch(function (e) { toast(e.message, true); });
  }

  function init() {
    if (document.getElementById('ri-models-css')) return;
    theme();
    document.head.appendChild(el('style', {id: 'ri-models-css', text: css}));
    addButton();
    new MutationObserver(theme).observe(document.documentElement, {attributes: true, attributeFilter: ['class']});
    document.addEventListener('keydown', function (e) { if (e.key === 'Escape' && ov) close(); });
    var fromHash = function () { var m = /^#models(?:\/(local|hub|dl|acct))?$/.exec(location.hash); if (m) open(m[1]); };
    window.addEventListener('hashchange', fromHash);
    fromHash();
  }

  function addButton() {
    if (document.getElementById('ri-models-btn') || !document.body) return;
    document.body.appendChild(el('button', {id: 'ri-models-btn', title: 'Models: pick, find and download models', onclick: function () { open(); }},
      [icon('cube'), 'Models', el('span', {class: 'ri-dot'})]));
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
  setInterval(addButton, 2000); // the page re-renders itself; put the button back if it was removed
})();
