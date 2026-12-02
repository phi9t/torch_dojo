import type { CheckReceipt } from './attempts';
import { withShortcut } from './shortcuts';

type Pane = 'sidebar' | 'description' | 'results';
export type VisiblePanes = Record<Pane, boolean>;
interface Layout extends VisiblePanes { focus: boolean }

const STORAGE = 'torch-dojo-workspace-layout-v1';
const PANES: { key: Pane; label: string; id: string }[] = [
  { key: 'sidebar', label: 'Sidebar', id: 'dojo-workout-sidebar' },
  { key: 'description', label: 'Description', id: 'dojo-problem-pane' },
  { key: 'results', label: 'Results', id: 'torch-dojo-gym' }
];

function initialLayout(): Layout {
  const desktop = !window.matchMedia('(max-width: 680px)').matches;
  const defaults = { sidebar: desktop, description: desktop, results: true, focus: false };
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE) ?? 'null');
    if (saved && Object.keys(defaults).every(k => typeof saved[k] === 'boolean')) return saved;
    if (localStorage.getItem('torch-dojo-answer-expanded') === 'true') defaults.description = false;
  } catch { /* Keep the layout usable without storage. */ }
  return defaults;
}

function control(label: string, kind: string): HTMLButtonElement {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'dojo-layout-control';
  const icon = document.createElement('span');
  icon.className = 'dojo-layout-glyph dojo-glyph-' + kind;
  icon.setAttribute('aria-hidden', 'true');
  const caption = document.createElement('span');
  caption.textContent = label;
  button.append(icon, caption);
  return button;
}

/** Focus temporarily hides the three panes. Leaving focus restores the user's own combination. */
export class BenchLayout {
  readonly node = document.createElement('header');
  private state = initialLayout();
  private readonly buttons = new Map<Pane, HTMLButtonElement>();
  private readonly focus = control('Focus editor', 'focus');
  private readonly badge = document.createElement('span');
  private readonly announcement = document.createElement('span');
  private resultLabel = '';
  private resultDetail = '';

  constructor(
    id: string, title: string, homeHref: string,
    private apply: (panes: VisiblePanes, focus: boolean) => void,
    private focusAnswer: () => void
  ) {
    this.node.className = 'dojo-workspace-bar';
    const home = document.createElement('a');
    home.className = 'dojo-studio-brand';
    home.href = homeHref;
    home.setAttribute('aria-label', '← All workouts');
    home.title = 'All workouts';
    const mark = document.createElement('span');
    mark.className = 'dojo-studio-mark';
    mark.setAttribute('aria-hidden', 'true');
    mark.textContent = 'λ';
    home.append(mark, 'Torch Dojo');
    const crumb = document.createElement('div');
    crumb.className = 'dojo-workspace-crumb';
    const number = document.createElement('span');
    number.textContent = '#' + id;
    const name = document.createElement('strong');
    name.textContent = title;
    crumb.append(number, name);
    const controls = document.createElement('div');
    controls.className = 'dojo-layout-tools';
    controls.setAttribute('role', 'group');
    controls.setAttribute('aria-label', 'Workspace panes');
    for (const { key, label, id: target } of PANES) {
      const button = control(label, key);
      button.setAttribute('aria-controls', target);
      button.onclick = () => this.togglePane(key);
      this.buttons.set(key, button);
      controls.append(button);
    }
    const resultsButton = this.buttons.get('results')!;
    this.badge.className = 'dojo-check-badge';
    this.badge.setAttribute('aria-hidden', 'true');
    this.announcement.id = 'dojo-last-check';
    this.announcement.className = 'dojo-check-announcement';
    this.announcement.setAttribute('role', 'status');
    resultsButton.setAttribute('aria-describedby', this.announcement.id);
    resultsButton.append(this.badge);
    controls.append(this.announcement);
    this.focus.classList.add('dojo-focus-control');
    this.focus.onclick = () => this.toggleFocus();
    this.node.append(home, crumb, controls, this.focus);
  }

  private get visible(): VisiblePanes {
    if (this.state.focus) return { sidebar: false, description: false, results: false };
    const { sidebar, description, results } = this.state;
    return { sidebar, description, results };
  }

  private save(): void {
    try { localStorage.setItem(STORAGE, JSON.stringify(this.state)); } catch { /* Session only. */ }
    this.render();
  }

  private togglePane(key: Pane): void {
    const panes = this.visible;
    panes[key] = !panes[key];
    // If the last pane is folded, Exit focus can restore the preceding layout.
    this.state = Object.values(panes).some(Boolean) ? { ...panes, focus: false } : { ...this.state, focus: true };
    this.save();
  }

  showPane(key: Pane): void {
    if (!this.visible[key]) this.togglePane(key);
  }

  setCheckStatus(status?: CheckReceipt['status'] | 'checking', stage = '', earlier = false): void {
    const labels = { passed: 'Passed', failed: 'Failed', timeout: 'Timed out', stopped: 'Stopped', checking: 'Checking' };
    const label = status ? labels[status] : '';
    this.resultLabel = earlier && label ? `${label} · edited` : label;
    this.resultDetail = status === 'checking' ? `Checking ${stage.toLowerCase()}…`
      : status ? `${stage ? stage + ' ' : ''}check ${label.toLowerCase()}.${earlier ? ' The answer has changed since this check.' : ''}`
        : '';
    this.badge.dataset.status = status ?? '';
    this.renderBadge();
  }

  private renderBadge(): void {
    const show = !this.visible.results && Boolean(this.resultLabel);
    this.badge.hidden = !show;
    if (this.badge.textContent !== this.resultLabel) this.badge.textContent = this.resultLabel;
    const announced = show ? this.resultDetail : '';
    if (this.announcement.textContent !== announced) this.announcement.textContent = announced;
    this.buttons.get('results')!.title = this.visible.results ? 'Hide results'
      : announced ? 'Show results · ' + announced : 'Show results';
  }

  toggleFocus(): void {
    this.state.focus = !this.state.focus;
    this.save();
    if (this.state.focus) this.focusAnswer();
  }

  render(): void {
    const panes = this.visible;
    for (const { key, label } of PANES) {
      const btn = this.buttons.get(key)!;
      btn.setAttribute('aria-expanded', String(panes[key]));
      btn.title = (panes[key] ? 'Hide ' : 'Show ') + label.toLowerCase();
    }
    const label = this.state.focus ? 'Exit focus' : 'Focus editor';
    this.focus.lastElementChild!.textContent = label;
    this.focus.setAttribute('aria-pressed', String(this.state.focus));
    this.focus.title = withShortcut(label, 'Mod+Shift+E');
    this.renderBadge();
    this.apply(panes, this.state.focus);
  }
}
