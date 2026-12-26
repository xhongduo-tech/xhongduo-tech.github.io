// One rendering and version-checking path for annotated and independent reading.
export function createViewer({onBrowse, onPage, markPage, focusArea}) {
  const $ = id => document.getElementById(id);
  const viewer = $('viewer'), sheet = $('sheet'), status = $('paper-status');
  const doc = $('main').dataset.doc, count = Number($('main').dataset.pages);
  const url = $('pdf-link').href;
  let pdf, TextLayer, task, revision = 0, loadId = 0, page = 1;
  function message(s) {
    status.textContent = s;
    status.hidden = !s;
  }
  async function render() {
    if (!pdf) return;
    const width = Math.floor(viewer.clientWidth * Number($('zoom').value));
    if (!width) return;
    const id = ++revision;
    task?.cancel();
    const stamp = [loadId,page,width].join('/');
    if (sheet.dataset.stamp === stamp) { markPage(); focusArea(); return; }
    // Keep the current page visible during a resize. Never retain another page's pins.
    if (!sheet.dataset.stamp?.startsWith(loadId+'/'+page+'/')) {
      sheet.replaceChildren();
      delete sheet.dataset.stamp;
    }
    try {
      const pg = await pdf.getPage(page);
      if (id !== revision) return;
      const scale = width/pg.getViewport({scale:1}).width;
      const viewport = pg.getViewport({scale});
      const ratio = Math.min(Math.max(1.5,devicePixelRatio),2.5,Math.sqrt(14000000/(width*viewport.height)));
      const canvas = document.createElement('canvas');
      canvas.width = Math.ceil(width*ratio);
      canvas.height = Math.ceil(viewport.height*ratio);
      canvas.setAttribute('aria-label','原文第 '+page+' 页');
      task = pg.render({canvasContext:canvas.getContext('2d'), viewport,transform:[ratio,0,0,ratio,0,0]});
      await task.promise;
      if (id !== revision) return;
      message('');
      sheet.style.width = width+'px';
      sheet.dataset.stamp = stamp;
      const layer = document.createElement('div');
      layer.className = 'original-text';
      layer.style.setProperty('--total-scale-factor',scale);
      sheet.replaceChildren(canvas,layer);
      markPage();
      focusArea();
      // Keep the canvas and annotations usable even on scanned or malformed pages.
      try {
        const text = new TextLayer({textContentSource:pg.streamTextContent(),container:layer,viewport});
        await text.render();
        if (id === revision) markPage();
      } catch { layer.remove(); }
    } catch (e) {
      if (id === revision) message('本页显示失败，请点「原文」对照本页。');
    }
  }
  function turn(p) {
    page = Math.max(1,Math.min(count,Math.round(Number(p)) || page));
    $('page-num').value = page;
    $('page-back').disabled = page===1;
    $('page-next').disabled = page===count;
    $('pdf-link').href = url+'#page='+page;
    onPage(page);
    render();
  }
  $('page-back').onclick = () => onBrowse(page-1);
  $('page-next').onclick = () => onBrowse(page+1);
  $('page-num').onchange = e => onBrowse(e.target.value);
  $('page-num').onkeydown = e => { if (e.key==='Enter') e.target.blur(); };
  $('zoom').onchange = render;
  let viewerWidth = 0;
  new ResizeObserver(() => {
    if (viewer.clientWidth !== viewerWidth) {
      viewerWidth = viewer.clientWidth;
      render();
    } else if (pdf && sheet.dataset.stamp) focusArea();
  }).observe(viewer);
  async function openPaper(file) {
    const id = ++loadId;
    ++revision;
    task?.cancel();
    const old = pdf;
    pdf = null;
    sheet.replaceChildren();
    message(file ? '正在打开本地文件…' : '正在读取论文原文…');
    const timer = setTimeout(() => {
      if (id===loadId) message('加载较慢，可点「原文」下载 '+doc+'，再用「本地 PDF」打开。');
    },12000);
    try {
      const root = new URL('../vendor/pdfjs/',import.meta.url);
      const lib = await import(new URL('pdf.min.mjs',root));
      TextLayer = lib.TextLayer;
      lib.GlobalWorkerOptions.workerSrc = new URL('pdf.worker.min.mjs',root).href;
      const input = file ? {data:await file.arrayBuffer()} : {url};
      // PMLR URLs have no version suffix. Verify the bytes before placing any marks.
      if (!file && new URL(url).hostname === 'proceedings.mlr.press') {
        const response = await fetch(url);
        if (!response.ok) throw Error('fetch');
        delete input.url;
        input.data = await response.arrayBuffer();
      }
      if (input.data && crypto.subtle) {
        const bytes = new Uint8Array(await crypto.subtle.digest('SHA-256',input.data));
        const digest = [...bytes].map(n=>n.toString(16).padStart(2,'0')).join('');
        if (digest!==$('main').dataset.hash) throw Error('version');
      }
      const next = await lib.getDocument({...input, wasmUrl:new URL('wasm/',root).href,
        standardFontDataUrl:new URL('standard_fonts/',root).href, isEvalSupported:false,enableXfa:false}).promise;
      if (id!==loadId) { next.destroy(); return; }
      if (next.numPages!==count) { next.destroy(); throw Error('pages'); }
      pdf = next;
      message('');
      render();
    } catch (error) {
      if (id!==loadId) return;
      console.warn('PDF',error);
      if (old) { pdf = old; render(); alert('打开失败，请核对原文版本 '+doc+'，应有 '+count+' 页。'); return; }
      message((['pages','version'].includes(error.message)?'原文与批注版本不符。':'无法读取原文。')+'请点「原文」下载 '+doc+'，用「本地 PDF」打开同一版本。文件仅在浏览器内读取。');
    } finally {
      clearTimeout(timer);
      if (old && pdf!==old) old.destroy();
    }
  }
  $('local').onclick = () => $('file').click();
  $('file').onchange = e => {
    const file = e.target.files[0];
    if (file) openPaper(file);
    e.target.value = '';
  };
  openPaper();
  return turn;
}
