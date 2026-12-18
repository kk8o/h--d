// 站内小交互：实验档案按主题筛选（不开 JS 时全部显示）
(() => {
  const box = document.querySelector('.filters'); if (!box) return;
  const items = [...document.querySelectorAll('.archive > li')];
  box.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    for (const o of box.querySelectorAll('button')) o.setAttribute('aria-pressed', o === b);
    const t = b.dataset.tag;
    for (const li of items) li.hidden = !!t && !li.dataset.tags.split('|').includes(t);
  });
})();
