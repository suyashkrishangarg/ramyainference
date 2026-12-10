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
    '#ri-models .ri-h{font-size:12px;font-weight:600;text-transform:uppercase;letter-spacing:.04em;opacity:.65;margin:14px 0 4px}'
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

  var ov = null, statusEl = null, busy = false;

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
    return api('library').then(function (d) { if (ov) { render(d); setStatus(msg || ''); } });
  }

  function open() {
    if (ov) return;
    theme();
    statusEl = el('div', {class: 'ri-status'});
    ov = el('div', {id: 'ri-models-ov'}, [el('div', {id: 'ri-models', role: 'dialog', 'aria-label': 'Models'}, [
      el('header', null, [el('h2', {text: 'Models on this computer'}), el('button', {text: 'Close', onclick: close})]),
      el('div', {class: 'ri-body', text: 'Looking for models ...'}),
      statusEl
    ])]);
    ov.addEventListener('click', function (e) { if (e.target === ov) close(); });
    document.body.appendChild(ov);
    refresh().catch(function (e) { setStatus('Error: ' + e.message); });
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
