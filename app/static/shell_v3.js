(() => {
  const sidebar = document.getElementById('sidebar');
  const open = document.getElementById('open-menu');
  const close = document.getElementById('close-menu');
  const backdrop = document.getElementById('sidebar-backdrop');
  if (!sidebar || !open) return;
  const toggle = value => {
    sidebar.classList.toggle('is-open', value);
    backdrop.hidden = !value;
    open.setAttribute('aria-expanded', String(value));
    if (value) close.focus(); else open.focus();
  };
  open.addEventListener('click', () => toggle(true));
  close.addEventListener('click', () => toggle(false));
  backdrop.addEventListener('click', () => toggle(false));
  window.matchMedia('(min-width: 768px)').addEventListener('change', event => {
    if (event.matches) {
      sidebar.classList.remove('is-open');
      backdrop.hidden = true;
      open.setAttribute('aria-expanded', 'false');
    }
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !backdrop.hidden) toggle(false);
    if (event.key === 'Tab' && !backdrop.hidden) {
      const elements = [...sidebar.querySelectorAll('a,button')];
      if (event.shiftKey && document.activeElement === elements[0]) { event.preventDefault(); elements.at(-1).focus(); }
      else if (!event.shiftKey && document.activeElement === elements.at(-1)) { event.preventDefault(); elements[0].focus(); }
    }
  });
})();
