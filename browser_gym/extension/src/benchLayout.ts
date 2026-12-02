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

  showDescription(): void {
    if (!this.visible.description) this.togglePane('description');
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
    this.apply(panes, this.state.focus);
  }
}
