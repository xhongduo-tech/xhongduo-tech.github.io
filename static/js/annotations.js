// 让原生脚注在没有脚本、打印和复制链接时也能独立使用。
(() => {
  function copyNote(ref, dest) {
    const note = ref.closest('article.page')?.querySelector('#' + CSS.escape(ref.hash.slice(1)));
    if (!note) return false;
    const copy = note.cloneNode(true);
    copy.querySelectorAll('.footnote-backref').forEach(a => a.remove());
    copy.querySelectorAll('[id]').forEach(el => el.removeAttribute('id'));
    dest.replaceChildren(...copy.childNodes);
    return true;
  }

  const rail = document.querySelector('.layout .rail-in');
  const marks = [...document.querySelectorAll('main .footnote-ref')];
  if (rail && marks.length && window.IntersectionObserver) {
    const side = document.createElement('section');
    side.className = 'margin-note';
    side.hidden = true;
    side.innerHTML = '<b></b><div></div>';
    rail.prepend(side);
    const visible = new Set();
    const observer = new IntersectionObserver(entries => {
      for (const e of entries) {
        if (e.isIntersecting) visible.add(e.target);
        else visible.delete(e.target);
      }
      const ref = marks.find(a => visible.has(a));
      side.hidden = !ref || !copyNote(ref, side.lastElementChild);
      if (ref) side.firstElementChild.textContent = '随文批注  ' + ref.textContent;
    }, { rootMargin: '-80px 0px -40px' });
    marks.forEach(a => observer.observe(a));
  }

  if (!window.HTMLDialogElement?.prototype.showModal) return;
  document.addEventListener('click', event => {
    const ref = event.target.closest('a.footnote-ref');
    if (!ref || event.button || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
    const dialog = document.createElement('dialog');
    dialog.className = 'note-dialog';
    dialog.setAttribute('aria-label', '脚注 ' + ref.textContent);
    dialog.innerHTML = '<header><b></b><button type="button" autofocus>返回正文</button></header><div></div>';
    if (!copyNote(ref, dialog.lastElementChild)) return;
    event.preventDefault();
    event.stopPropagation();
    dialog.querySelector('b').textContent = '随文批注  ' + ref.textContent;
    dialog.querySelector('button').onclick = () => dialog.close();
    dialog.onclick = e => {
      if (e.target !== dialog) return;
      const box = dialog.getBoundingClientRect();
      if (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom) dialog.close();
    };
    dialog.onclose = () => {
      dialog.remove();
      ref.focus({ preventScroll: true });
    };
    (document.fullscreenElement || document.body).append(dialog);
    dialog.showModal();
  }, true);
})();
