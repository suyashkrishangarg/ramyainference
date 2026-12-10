// ramyainfer: the "Models" button and panel added to the llama.cpp web page (see cmake/embed_llama_ui.cmake).
// Lists every model on this computer (the models folder, the ones you added, LM Studio / Hugging Face / Downloads
// folders), opens the system file picker to add a model file or a folder, shows a model in the file manager, and
// switches the chat to another model. Talks to the /ramyainfer/ endpoints of src/app/server.cpp.
(function () {
  'use strict';
  if (window.__ramyainferModels) return;
  window.__ramyainferModels = true;

  var css = [
    '#ri-models-btn{position:fixed;right:16px;bottom:16px;z-index:2147483000;border:1px solid var(--ri-border);',
    'background:var(--ri-bg);color:var(--ri-fg);border-radius:999px;padding:7px 14px;font:500 13px system-ui,sans-serif;',
    'cursor:pointer;box-shadow:0 2px 10px rgba(0,0,0,.18);display:flex;gap:6px;align-items:center}',
    '#ri-models-btn:hover{background:var(--ri-hover)}',
    '#ri-models-ov{position:fixed;inset:0;z-index:2147483001;background:rgba(0,0,0,.45);display:flex;align-items:center;justify-content:center}',
    '#ri-models{background:var(--ri-bg);color:var(--ri-fg);border:1px solid var(--ri-border);border-radius:14px;width:min(820px,94vw);',
    'max-height:86vh;display:flex;flex-direction:column;font:14px system-ui,sans-serif;box-shadow:0 10px 40px rgba(0,0,0,.35)}',
    '#ri-models header{display:flex;align-items:center;justify-content:space-between;padding:14px 18px;border-bottom:1px solid var(--ri-border)}',
    '#ri-models h2{margin:0;font-size:16px;font-weight:600}',
    '#ri-models .ri-body{padding:12px 18px;overflow:auto}',
    '#ri-models .ri-bar{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px}',
    '#ri-models button{border:1px solid var(--ri-border);background:var(--ri-bg2);color:var(--ri-fg);border-radius:8px;',
    'padding:6px 11px;font:inherit;font-size:13px;cursor:pointer}',
    '#ri-models button:hover:not(:disabled){background:var(--ri-hover)}',
    '#ri-models button:disabled{opacity:.5;cursor:default}',
    '#ri-models button.ri-primary{background:var(--ri-accent);color:#fff;border-color:var(--ri-accent)}',
    '#ri-models input{flex:1;min-width:220px;border:1px solid var(--ri-border);background:var(--ri-bg2);color:var(--ri-fg);',
    'border-radius:8px;padding:6px 10px;font:inherit;font-size:13px}',
    '#ri-models .ri-row{display:flex;align-items:center;gap:10px;padding:9px 4px;border-top:1px solid var(--ri-border)}',
    '#ri-models .ri-row.ri-on{background:var(--ri-sel)}',
    '#ri-models .ri-main{flex:1;min-width:0}',
    '#ri-models .ri-name{font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}',
    '#ri-models .ri-sub{font-size:12px;opacity:.7;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}',
    '#ri-models .ri-tag{font-size:11px;border-radius:6px;padding:1px 6px;margin-left:6px;background:var(--ri-bg2);border:1px solid var(--ri-border)}',
    '#ri-models .ri-status{padding:10px 18px;border-top:1px solid var(--ri-border);font-size:13px;min-height:18px}',
    '#ri-models .ri-h{font-size:12px;font-weight:600;text-transform:uppercase;letter-spacing:.04em;opacity:.65;margin:14px 0 4px}',
    '#ri-models .ri-tabs{display:flex;gap:4px}',
    '#ri-models .ri-tabs button.ri-cur{background:var(--ri-accent);color:#fff;border-color:var(--ri-accent)}',
    '#ri-models select{border:1px solid var(--ri-border);background:var(--ri-bg2);color:var(--ri-fg);border-radius:8px;padding:6px;font:inherit;font-size:13px}',
    '#ri-models .ri-ok{color:#16a34a;border-color:#16a34a55}',
    '#ri-models .ri-warn{color:#d97706;border-color:#d9770655}',
    '#ri-models .ri-bad{color:#dc2626;border-color:#dc262655}',
    '#ri-models .ri-files{margin:0 0 6px 18px}',
    '#ri-models .ri-prog{height:6px;border-radius:3px;background:var(--ri-bg2);overflow:hidden;margin-top:4px}',
    '#ri-models .ri-prog>div{height:100%;background:var(--ri-accent)}',
    '#ri-models a{color:inherit}'
  ].join('');

  function theme() {
    var dark = document.documentElement.classList.contains('dark');
    var r = document.documentElement.style;
    r.setProperty('--ri-bg', dark ? '#1f1f22' : '#ffffff');
    r.setProperty('--ri-bg2', dark ? '#2a2a2e' : '#f4f4f5');
    r.setProperty('--ri-fg', dark ? '#ececec' : '#18181b');
    r.setProperty('--ri-border', dark ? '#3a3a3f' : '#dcdce0');
    r.setProperty('--ri-hover', dark ? '#34343a' : '#e8e8ec');
    r.setProperty('--ri-sel', dark ? '#25324a' : '#e8f0fe');
    r.setProperty('--ri-accent', '#2563eb');
  }

  function el(tag, props, kids) {
    var e = document.createElement(tag);
    if (props) for (var k in props) {
      if (k === 'text') e.textContent = props[k];
      else if (k === 'onclick') e.addEventListener('click', props[k]);
      else e.setAttribute(k, props[k]);
    }
    (kids || []).forEach(function (c) { if (c) e.appendChild(c); });
    return e;
  }

  function api(path, body) {
    var opt = body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)};
    return fetch('/ramyainfer/' + path, opt).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (j) {
        if (!r.ok) throw new Error((j.error && (j.error.message || j.error)) || ('HTTP ' + r.status));
        return j;
      });
    });
  }

  var ov = null, statusEl = null, busy = false, tab = 'local', lib = null;
  var hub = {q: '', sort: 'downloads', results: null, open: {}, files: {}, dl: [], timer: null, poll: null};

  function setStatus(t) { if (statusEl) statusEl.textContent = t || ''; }

  function close() { if (ov && !busy) { ov.remove(); ov = null; } }

  function act(fn, msg) {
    return function () {
      if (busy) return;
      setStatus(msg || '');
      Promise.resolve().then(fn).then(function () { if (!busy) setStatus(''); })
        .catch(function (e) { busy = false; setStatus('Error: ' + e.message); });
    };
  }

  function useModel(m) {
    busy = true;
    setStatus('Loading ' + m.name + ' ... (a big model can take a minute; the chat waits for it)');
    return api('use', {path: m.path}).then(function () {
      setStatus('Loaded ' + m.name + '. Reloading the page ...');
      setTimeout(function () { location.reload(); }, 400);
    });
  }

  function render(data) {
    var body = ov.querySelector('.ri-body');
    body.textContent = '';
    ov.querySelectorAll('.ri-tabs button').forEach(function (b) { b.classList.toggle('ri-cur', b.getAttribute('data-tab') === tab); });
    if (tab === 'hub') { renderHub(body, data); return; }
    var manage = data.can_manage;
    if (manage) {
      var pathIn = el('input', {type: 'text', placeholder: 'or paste the path of a .gguf / .packed file or a folder'});
      var add = function () {
        var p = pathIn.value.trim().replace(/^"(.*)"$/, '$1');
        if (!p) return;
        return api('add', {path: p}).then(function () { pathIn.value = ''; return refresh('Added.'); });
      };
      pathIn.addEventListener('keydown', function (e) { if (e.key === 'Enter') act(add)(); });
      var bar = el('div', {class: 'ri-bar'}, [
        data.can_browse ? el('button', {class: 'ri-primary', text: 'Open a model file...', onclick: act(function () {
          return api('browse', {kind: 'file'}).then(function (j) { return j.path ? refresh('Added ' + j.path) : null; });
        }, 'A file window opened (it may be behind this browser window).')}) : null,
        data.can_browse ? el('button', {text: 'Add a folder...', onclick: act(function () {
          return api('browse', {kind: 'folder'}).then(function (j) { return j.path ? refresh('Added the folder ' + j.path) : null; });
        }, 'A folder window opened (it may be behind this browser window).')}) : null,
        el('button', {text: 'Open the models folder', onclick: act(function () { return api('reveal', {path: ''}); })})
      ]);
      body.appendChild(bar);
      body.appendChild(el('div', {class: 'ri-bar'}, [pathIn, el('button', {text: 'Add', onclick: act(add)})]));
    } else {
      body.appendChild(el('div', {class: 'ri-sub', text: 'Models can be added and switched only from the computer that runs ' +
        'ramyainfer, with the server on 127.0.0.1 (the default) and without --no-switch.'}));
    }
    var groups = [['models', 'In the models folder'], ['added', 'Added by you'], ['found', 'Found in other apps\' folders (LM Studio, Hugging Face, Downloads ...)']];
    groups.forEach(function (g) {
      var list = data.models.filter(function (m) { return m.source === g[0]; });
      if (!list.length) return;
      body.appendChild(el('div', {class: 'ri-h', text: g[1]}));
      list.forEach(function (m) {
        var name = el('div', {class: 'ri-name', text: m.name, title: m.path || m.name});
        name.appendChild(el('span', {class: 'ri-tag', text: m.size_gb.toFixed(1) + ' GB'}));
        if (m.loaded) name.appendChild(el('span', {class: 'ri-tag', text: 'in use'}));
        var btns = [];
        if (manage) {
          btns.push(el('button', {class: m.loaded ? '' : 'ri-primary', text: m.loaded ? 'In use' : 'Use',
            onclick: act(function () { return useModel(m); })}));
          if (m.loaded) btns[0].disabled = true;
          btns.push(el('button', {text: 'Show in folder', onclick: act(function () { return api('reveal', {path: m.path}); })}));
          if (m.in_library) btns.push(el('button', {text: 'Remove', title: 'Remove from this list (the file stays on disk)',
            onclick: act(function () { return api('remove', {path: m.path}).then(function () { return refresh('Removed from the list.'); }); })}));
        }
        body.appendChild(el('div', {class: 'ri-row' + (m.loaded ? ' ri-on' : '')}, [
          el('div', {class: 'ri-main'}, [name, el('div', {class: 'ri-sub', text: m.folder || '', title: m.folder || ''})])
        ].concat(btns)));
      });
    });
    if (!data.models.length) body.appendChild(el('div', {class: 'ri-sub', text: 'No models found yet.'}));
    if (manage && data.folders.length) {
      body.appendChild(el('div', {class: 'ri-h', text: 'Folders you added (searched for models)'}));
      data.folders.forEach(function (f) {
        body.appendChild(el('div', {class: 'ri-row'}, [
          el('div', {class: 'ri-main'}, [el('div', {class: 'ri-name', text: f, title: f})]),
          el('button', {text: 'Show', onclick: act(function () { return api('reveal', {path: f}); })}),
          el('button', {text: 'Remove', title: 'Stop searching this folder (nothing is deleted)', onclick: act(function () {
            return api('remove', {path: f}).then(function () { return refresh('Removed the folder from the list.'); });
          })})
        ]));
      });
    }
  }

  function refresh(msg) {
    return api('library').then(function (d) { lib = d; if (ov) { render(d); setStatus(msg || ''); } });
  }

  // ---- Hugging Face: live search (the browser asks huggingface.co directly), downloads run in ramyainfer ----
  var HF = 'https://huggingface.co';
  var BAD_QUANT = /(^|[^A-Z0-9])(IQ1_|IQ2_|IQ3_|Q2_K|Q3_K|TQ1_0|TQ2_0)/;

  function gb(b) { return (b / 1e9).toFixed(b >= 1e10 ? 0 : 1) + ' GB'; }
  function params(n) { return !n ? '' : n >= 1e9 ? (n / 1e9).toFixed(n >= 1e10 ? 0 : 1) + 'B' : Math.round(n / 1e6) + 'M'; }
  function count(n) { return n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : n >= 1e3 ? Math.round(n / 1e3) + 'k' : String(n || 0); }
  function quantOf(name) {
    var m = name.replace(/\.gguf$/i, '').replace(/-\d{5}-of-\d{5}$/, '').match(/((UD-)?(I?Q\d[_A-Z0-9]*|BF16|F16|F32|MXFP4[_A-Z0-9]*|NVFP4|PQ2_0|PTQ1_0))$/i);
    return m ? m[1].toUpperCase() : '';
  }

  function hubSearch() {
    var u = HF + '/api/models?filter=gguf&limit=30&direction=-1&sort=' + hub.sort +
      '&expand[]=gguf&expand[]=downloads&expand[]=likes&expand[]=lastModified' + (hub.q ? '&search=' + encodeURIComponent(hub.q) : '');
    setStatus('Searching Hugging Face ...');
    return fetch(u).then(function (r) { if (!r.ok) throw new Error('Hugging Face answered ' + r.status); return r.json(); })
      .then(function (list) { hub.results = list; setStatus(list.length ? '' : 'Nothing found.'); if (ov && tab === 'hub') render(lib); });
  }

  function hubFiles(repo) {
    if (hub.files[repo]) return Promise.resolve();
    return fetch(HF + '/api/models/' + repo + '?blobs=true').then(function (r) {
      if (!r.ok) throw new Error('Hugging Face answered ' + r.status + ' for ' + repo);
      return r.json();
    }).then(function (j) {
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
      hub.files[repo] = {vision: vision, list: order.map(function (k) { return groups[k]; })
        .sort(function (a, b) { return a.size - b.size; })};
    });
  }

  function pollDownloads() {
    return api('downloads').then(function (d) {
      var was = hub.dl.filter(function (x) { return x.state === 'downloading' || x.state === 'starting' || x.state === 'extras'; }).length;
      hub.dl = d;
      var now = d.filter(function (x) { return x.state === 'downloading' || x.state === 'starting' || x.state === 'extras'; }).length;
      if (was && !now) return refresh();      // one finished: it is in the model list now
      if (ov && tab === 'hub') render(lib);
    }).then(function () {
      var active = hub.dl.some(function (x) { return x.state === 'downloading' || x.state === 'starting' || x.state === 'extras'; });
      clearTimeout(hub.poll);
      if (active && ov) hub.poll = setTimeout(pollDownloads, 1000);
    }).catch(function () {});
  }

  function localByName(name) {
    if (!lib) return null;
    var stem = name.split('/').pop().replace(/\.gguf$/i, '').replace(/-\d{5}-of-\d{5}$/, '').toLowerCase();
    return lib.models.find(function (m) { return m.id.toLowerCase() === stem; }) || null;
  }

  function renderHub(body, data) {
    var manage = data && data.can_manage;
    var q = el('input', {type: 'text', placeholder: 'Search Hugging Face models (e.g. qwen3.5, nanbeige, coder)'});
    q.value = hub.q;
    q.addEventListener('input', function () {
      hub.q = q.value.trim();
      clearTimeout(hub.timer);
      hub.timer = setTimeout(function () { hubSearch().catch(function (e) { setStatus('Error: ' + e.message); }); }, 350);
    });
    var sort = el('select', null, [['downloads', 'Most downloaded'], ['trendingScore', 'Trending'], ['lastModified', 'Newest'], ['likes', 'Most liked']]
      .map(function (o) { var x = el('option', {value: o[0], text: o[1]}); if (o[0] === hub.sort) x.selected = true; return x; }));
    sort.addEventListener('change', function () { hub.sort = sort.value; hubSearch().catch(function (e) { setStatus('Error: ' + e.message); }); });
    body.appendChild(el('div', {class: 'ri-bar'}, [q, sort]));
    if (document.activeElement === document.body) setTimeout(function () { q.focus(); q.setSelectionRange(q.value.length, q.value.length); }, 0);
    var ram = data ? data.ram_gb : 0;

    if (hub.dl.length) {
      body.appendChild(el('div', {class: 'ri-h', text: 'Downloads'}));
      hub.dl.slice().reverse().forEach(function (d) {
        var pct = d.total > 0 ? Math.min(100, 100 * d.done / d.total) : 0;
        var info = d.state === 'downloading' ? gb(d.done) + ' of ' + gb(d.total) + ' (' + pct.toFixed(0) + '%)'
          : d.state === 'extras' ? 'getting its draft head (makes it faster) ...'
          : d.state === 'starting' ? 'starting ...' : d.state === 'done' ? 'downloaded' : d.state + (d.error ? ': ' + d.error : '');
        var main = el('div', {class: 'ri-main'}, [el('div', {class: 'ri-name', text: d.file.split('/').pop(), title: d.repo + '/' + d.file}),
          el('div', {class: 'ri-sub', text: d.repo + '  ·  ' + info})]);
        if (d.state === 'downloading') main.appendChild(el('div', {class: 'ri-prog'}, [el('div', {style: 'width:' + pct + '%'})]));
        var btns = [];
        if (d.state === 'downloading' || d.state === 'starting')
          btns.push(el('button', {text: 'Cancel', onclick: act(function () { return api('download/cancel', {id: d.id}).then(pollDownloads); })}));
        if (d.state === 'failed' || d.state === 'cancelled')
          btns.push(el('button', {text: d.state === 'cancelled' ? 'Resume' : 'Retry', onclick: act(function () {
            return api('download', {repo: d.repo, file: d.file}).then(pollDownloads); })}));
        if (d.state === 'done' && manage)
          btns.push(el('button', {class: 'ri-primary', text: 'Use', onclick: act(function () {
            return useModel({name: d.file.split('/').pop(), path: d.path}); })}));
        body.appendChild(el('div', {class: 'ri-row'}, [main].concat(btns)));
      });
    }

    if (!hub.results) {
      body.appendChild(el('div', {class: 'ri-sub', text: 'Loading the most downloaded GGUF models ...'}));
      hubSearch().catch(function (e) { setStatus('Error: ' + e.message + ' (is this computer online?)'); });
      return;
    }
    body.appendChild(el('div', {class: 'ri-h', text: 'Models on Hugging Face (GGUF)'}));
    hub.results.forEach(function (r) {
      var g = r.gguf || {};
      var arch = g.architecture || '';
      var runs = data && data.archs.indexOf(arch) >= 0;
      var name = el('div', {class: 'ri-name'}, [el('a', {href: HF + '/' + r.id, target: '_blank', rel: 'noopener', text: r.id})]);
      if (arch) name.appendChild(el('span', {class: 'ri-tag ' + (runs ? 'ri-ok' : 'ri-bad'), text: runs ? arch + ' · runs here' : arch + ' · not supported yet'}));
      if (g.total) name.appendChild(el('span', {class: 'ri-tag', text: params(g.total)}));
      var sub = el('div', {class: 'ri-sub', text: '↓ ' + count(r.downloads) + '   ♥ ' + count(r.likes) +
        (r.lastModified ? '   updated ' + r.lastModified.slice(0, 10) : '') + (g.context_length ? '   context ' + count(g.context_length) : '')});
      var isOpen = !!hub.open[r.id];
      var toggle = el('button', {text: isOpen ? 'Hide files' : 'Files', onclick: act(function () {
        hub.open[r.id] = !hub.open[r.id];
        if (!hub.open[r.id]) { render(lib); return; }
        setStatus('Reading the files of ' + r.id + ' ...');
        return hubFiles(r.id).then(function () { setStatus(''); render(lib); });
      })});
      body.appendChild(el('div', {class: 'ri-row'}, [el('div', {class: 'ri-main'}, [name, sub]), toggle]));
      if (!isOpen || !hub.files[r.id]) return;
      var box = el('div', {class: 'ri-files'});
      var fl = hub.files[r.id];
      if (fl.vision) box.appendChild(el('div', {class: 'ri-sub', text: 'Can look at pictures: its vision file downloads with the model.'}));
      if (!fl.list.length) box.appendChild(el('div', {class: 'ri-sub', text: 'No .gguf model files in this repository.'}));
      fl.list.forEach(function (f) {
        var qn = quantOf(f.name);
        var bad = BAD_QUANT.test(qn);
        var fit = !ram ? '' : f.size / 1e9 <= ram * 0.75 ? 'fits in memory' : f.size / 1e9 <= ram ? 'tight fit' : 'bigger than memory (slow)';
        var nm = el('div', {class: 'ri-name', text: f.name.split('/').pop().replace(/-00001-of-(\d{5})/, ' ($1 parts)'), title: f.name});
        nm.appendChild(el('span', {class: 'ri-tag', text: gb(f.size)}));
        if (qn) nm.appendChild(el('span', {class: 'ri-tag', text: qn}));
        if (bad) nm.appendChild(el('span', {class: 'ri-tag ri-bad', text: 'format not supported yet'}));
        else if (fit) nm.appendChild(el('span', {class: 'ri-tag ' + (fit === 'fits in memory' ? 'ri-ok' : 'ri-warn'), text: fit}));
        var have = localByName(f.name);
        var btn;
        if (have && manage) btn = el('button', {class: have.loaded ? '' : 'ri-primary', text: have.loaded ? 'In use' : 'Use',
          onclick: act(function () { return useModel(have); })});
        else if (manage) btn = el('button', {class: runs && !bad ? 'ri-primary' : '', text: 'Download', onclick: act(function () {
          return api('download', {repo: r.id, file: f.name}).then(function () { setStatus('Download started.'); return pollDownloads(); });
        })});
        if (btn && have && have.loaded) btn.disabled = true;
        box.appendChild(el('div', {class: 'ri-row'}, [el('div', {class: 'ri-main'}, [nm])].concat(btn ? [btn] : [])));
      });
      body.appendChild(box);
    });
  }

  function open() {
    if (ov) return;
    theme();
    statusEl = el('div', {class: 'ri-status'});
    ov = el('div', {id: 'ri-models-ov'}, [el('div', {id: 'ri-models', role: 'dialog', 'aria-label': 'Models'}, [
      el('header', null, [el('h2', {text: 'Models'}), el('div', {class: 'ri-tabs'}, [
        el('button', {'data-tab': 'local', text: 'On this computer', onclick: function () { tab = 'local'; if (lib) render(lib); }}),
        el('button', {'data-tab': 'hub', text: 'Hugging Face', onclick: function () { tab = 'hub'; if (lib) render(lib); pollDownloads(); }})
      ]), el('button', {text: 'Close', onclick: close})]),
      el('div', {class: 'ri-body', text: 'Looking for models ...'}),
      statusEl
    ])]);
    ov.addEventListener('click', function (e) { if (e.target === ov) close(); });
    document.body.appendChild(ov);
    refresh().then(pollDownloads).catch(function (e) { setStatus('Error: ' + e.message); });
  }

  function init() {
    if (document.getElementById('ri-models-css')) return;
    theme();
    document.head.appendChild(el('style', {id: 'ri-models-css', text: css}));
    addButton();
    new MutationObserver(theme).observe(document.documentElement, {attributes: true, attributeFilter: ['class']});
    document.addEventListener('keydown', function (e) { if (e.key === 'Escape') close(); });
  }

  function addButton() {
    if (document.getElementById('ri-models-btn') || !document.body) return;
    var b = el('button', {id: 'ri-models-btn', title: 'Pick, add or find models on this computer', onclick: open});
    b.textContent = 'Models';
    document.body.appendChild(b);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
  setInterval(addButton, 2000); // the page re-renders itself; put the button back if it was removed
})();
