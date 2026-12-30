// Fullscreen belongs to the document that received the click. Keep that
// document mounted while the same-origin reader loads, with one history
// entry per paper. Direct links and modified clicks remain normal pages.
(() => {
  if (window !== window.top || !document.fullscreenEnabled) return;
  const prefix = document.body.dataset.base+'/article/';
  const essays = new Set(document.currentScript.dataset.essays.split(' '));
  const originalTitle = document.title;
  let host, opener;
  function paperLink(link) {
    if (link.origin !== location.origin || !link.pathname.startsWith(prefix)) return false;
    const slug = link.pathname.slice(prefix.length).replace(/\/$/,'');
    return /^(?:source\/)?[\w.-]+$/.test(slug) && !essays.has(slug);
  }
  function mount(url, from, clicked = false) {
    if (!host) {
      host = document.createElement('div');
      host.id = 'paper-stage';
      host.style.cssText = 'position:fixed;inset:0;z-index:2147483647;background:var(--bg)';
      document.body.append(host);
      for (const el of document.body.children) {
        if (el !== host && !el.inert && !el.matches('script,style,link,template')) {
          el.inert = true;
          el.dataset.paperInert = '';
        }
      }
    }
    // Request within the link's user gesture, before replacing the frame
    // that received it. History navigation must not force fullscreen.
    if (clicked && !document.fullscreenElement) {
      host.requestFullscreen({navigationUI:'hide'}).catch(() => {
        // The fixed reader still fills the viewport when permission is denied.
      });
    }
    const frame = document.createElement('iframe');
    frame.id = 'paper-frame';
    frame.title = '论文阅读';
    frame.dataset.from = from;
    frame.style.cssText = 'display:block;border:0;width:100%;height:100%';
    frame.src = url;
    frame.onload = () => {
      const doc = frame.contentDocument;
      if (!doc?.querySelector('.desk')) {
        location.replace(url);
        return;
      }
      document.title = doc.title;
      doc.addEventListener('click',open);
      frame.focus({preventScroll:true});
    };
    host.replaceChildren(frame);
  }
  function open(event) {
    const link = event.target.closest('a[href]');
    if (!link || (link.target && link.target !== '_self') || link.hasAttribute('download') || event.defaultPrevented || event.button ||
        event.ctrlKey || event.shiftKey || event.altKey || event.metaKey || link.getAttribute('href').startsWith('#')) return;
    if (!paperLink(link)) {
      if (host && link.ownerDocument !== document && link.origin === location.origin) {
        event.preventDefault();
        location.assign(link.href);
      }
      return;
    }
    const from = location.href;
    if (!host) opener = link;
    try { history.pushState({paperFrom:from},'',link.href); }
    catch { return; }
    event.preventDefault();
    mount(link.href,from,true);
  }
  document.addEventListener('click',open);
  window.addEventListener('popstate',event => {
    if (event.state?.paperFrom) {
      mount(location.href,event.state.paperFrom);
    } else if (host) {
      host.remove();
      host = null;
      document.title = originalTitle;
      for (const el of document.querySelectorAll('[data-paper-inert]')) {
        el.inert = false;
        delete el.dataset.paperInert;
      }
      opener?.focus({preventScroll:true});
      window.dispatchEvent(new Event('paperclose'));
    }
  });
})();
