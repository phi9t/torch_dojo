interface DividerOptions {
  axis: 'x' | 'y';
  label: string;
  first: HTMLElement;
  second: HTMLElement;
  container: HTMLElement;
  initial: number;
}

/** Resize two neighbouring panes, retaining their ratio through viewport changes. */
export function workspaceDivider({ axis, label, first, second, container, initial }: DividerOptions): HTMLElement {
  const bar = document.createElement('div');
  bar.className = 'dojo-divider dojo-divider-' + axis;
  bar.tabIndex = 0;
  bar.setAttribute('role', 'separator');
  bar.setAttribute('aria-label', label);
  bar.setAttribute('aria-orientation', axis === 'x' ? 'vertical' : 'horizontal');
  bar.setAttribute('aria-controls', first.id + ' ' + second.id);
  bar.setAttribute('aria-valuemin', '25');
  bar.setAttribute('aria-valuemax', '75');
  bar.title = label + '. Drag or use arrow keys. Double-click to restore.';
  const key = 'torch-dojo-pane-ratio-' + axis;
  function set(value: number) {
    const percent = Math.max(25, Math.min(75, Math.round(value)));
    bar.setAttribute('aria-valuenow', String(percent));
    bar.setAttribute('aria-valuetext', percent + '% for ' + (axis === 'x' ? 'the problem' : 'the editor'));
    if (axis === 'x') {
      container.style.setProperty('--dojo-problem-width', percent + 'fr');
      container.style.setProperty('--dojo-answer-width', (100 - percent) + 'fr');
    } else {
      container.style.setProperty('--dojo-editor-weight', String(percent));
      container.style.setProperty('--dojo-results-weight', String(100 - percent));
    }
  }
  function save() {
    try { localStorage.setItem(key, bar.getAttribute('aria-valuenow')!); } catch { /* Session only. */ }
  }
  let value = initial;
  try {
    const stored = localStorage.getItem(key);
    if (stored !== null && Number.isFinite(Number(stored))) value = Number(stored);
  } catch { /* Storage is optional. */ }
  set(value);
  bar.onkeydown = event => {
    const current = Number(bar.getAttribute('aria-valuenow'));
    const back = axis === 'x' ? 'ArrowLeft' : 'ArrowUp';
    const forward = axis === 'x' ? 'ArrowRight' : 'ArrowDown';
    const values: Record<string, number> = { [back]: current - 5, [forward]: current + 5, Home: 25, End: 75, Enter: initial };
    if (!(event.key in values)) return;
    event.preventDefault();
    event.stopPropagation();
    set(values[event.key]);
    save();
  };
  bar.ondblclick = () => { set(initial); save(); };
  let origin = 0;
  let firstSize = 0;
  let available = 0;
  bar.onpointerdown = event => {
    if (event.button !== 0 || !event.isPrimary) return;
    const dimension = axis === 'x' ? 'width' : 'height';
    origin = axis === 'x' ? event.clientX : event.clientY;
    firstSize = first.getBoundingClientRect()[dimension];
    available = firstSize + second.getBoundingClientRect()[dimension];
    bar.focus();
    bar.setPointerCapture(event.pointerId);
  };
  bar.onpointermove = event => {
    if (!available || !bar.hasPointerCapture(event.pointerId)) return;
    const delta = (axis === 'x' ? event.clientX : event.clientY) - origin;
    set(100 * (firstSize + delta) / available);
  };
  bar.onlostpointercapture = () => { available = 0; save(); };
  return bar;
}
