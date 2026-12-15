const tabs = document.querySelectorAll('.tab-btn');
const panels = document.querySelectorAll('.code-block');
const copyBtn = document.getElementById('copy-code');

tabs.forEach((tab) => {
  tab.addEventListener('click', () => {
    const target = tab.dataset.tab;
    tabs.forEach((btn) => {
      const isActive = btn === tab;
      btn.classList.toggle('active', isActive);
      btn.setAttribute('aria-selected', String(isActive));
    });
    panels.forEach((panel) => {
      panel.classList.toggle('active', panel.dataset.panel === target);
    });
  });
});

if (copyBtn) {
  copyBtn.addEventListener('click', async () => {
    const activePanel = document.querySelector('.code-block.active code');
    if (!activePanel) return;
    try {
      await navigator.clipboard.writeText(activePanel.textContent || '');
      const prev = copyBtn.textContent;
      copyBtn.textContent = 'Copied';
      setTimeout(() => {
        copyBtn.textContent = prev;
      }, 1500);
    } catch {
      copyBtn.textContent = 'Press Ctrl+C';
    }
  });
}
