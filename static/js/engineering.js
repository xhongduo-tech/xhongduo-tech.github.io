// Store a chapter and a stable section anchor, independent of font size and device.
(() => {
  const book = document.querySelector('[data-book-chapter]');
  const sections = [...book.querySelectorAll('.lesson,#exercise')];
  const key = book.dataset.rsTopic;
  const t = book.querySelector('.rs-strip .crumbs a:last-child').textContent + '　' +
    book.querySelector('.chapter-number').textContent + ' ' + book.querySelector('h1').textContent;
  let last, frame;
  function record() {
    frame = null;
    const edge = Math.max(innerHeight * .35, 150);
    const current = scrollY > 0 && sections.filter(s => s.getBoundingClientRect().top <= edge).pop();
    const position = book.dataset.bookChapter + (current ? '#' + current.id : '');
    if (position === last) return;
    last = position;
    const slug = key + '/chapter-' + book.dataset.bookChapter + '/' + (current ? '#' + current.id : '');
    try {
      localStorage.setItem('xhd.book.' + key, position);
      localStorage.setItem('xhd.last.engineering', JSON.stringify({slug, t, at: Date.now()}));
    } catch { /* No storage available. */ }
  }
  addEventListener('scroll', () => { frame ||= requestAnimationFrame(record); }, {passive:true});
  addEventListener('pageshow', () => { last = null; record(); });
  addEventListener('pagehide', record);
})();
