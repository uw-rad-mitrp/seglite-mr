// WebAssembly threads need a cross-origin isolated page, which takes two response headers. On a host
// that cannot send them (GitHub Pages), sw.js adds them to this site's own responses; the page is
// reloaded once so that it is served through it. Where the headers are sent (serve.py, _headers)
// nothing is registered. No file is cached and nothing leaves this origin.
(() => {
  if (self.crossOriginIsolated || !self.isSecureContext || !('serviceWorker' in navigator)) return;
  const KEY = 'seglite-mr-isolate';
  navigator.serviceWorker.register('sw.js').then(() => {
    const reload = () => {
      let tried = null;
      try { tried = sessionStorage.getItem(KEY); sessionStorage.setItem(KEY, '1'); } catch { tried = '1'; }
      if (!tried) location.reload();     // once per tab: if it did not help, the app runs on one thread
    };
    if (navigator.serviceWorker.controller) reload();
    else navigator.serviceWorker.addEventListener('controllerchange', reload, { once: true });
  }).catch(() => { /* no service worker (private window): one thread */ });
})();
