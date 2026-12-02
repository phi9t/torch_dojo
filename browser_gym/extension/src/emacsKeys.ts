import { closeCompletion, completionStatus, moveCompletionSelection, startCompletion } from '@codemirror/autocomplete';
import {
  cursorCharBackwardLogical, cursorCharForwardLogical, cursorDocEnd, cursorDocStart,
  cursorLineDown, cursorLineEnd, cursorLineStart, cursorLineUp, cursorPageDown, cursorPageUp,
  deleteCharBackward, deleteCharForward, selectCharBackwardLogical, selectCharForwardLogical,
  selectDocEnd, selectDocStart, selectLineDown, selectLineEnd, selectLineStart, selectLineUp,
  selectPageDown, selectPageUp, undo
} from '@codemirror/commands';
import { EditorSelection, type Text } from '@codemirror/state';
import { EditorView, ViewPlugin, type Command, type ViewUpdate } from '@codemirror/view';

const STORAGE_KEY = 'torch-dojo-emacs-keys';
const isMac = () => /Mac|iPhone|iPad/.test(navigator.platform);
let override: boolean | undefined;

export function emacsKeysEnabled(): boolean {
  if (override !== undefined) return override;
  try {
    const value = window.localStorage.getItem(STORAGE_KEY);
    if (value === 'true' || value === 'false') return value === 'true';
  } catch { /* Private storage can be unavailable. */ }
  return isMac();
}

export function setEmacsKeys(enabled: boolean): void {
  override = enabled;
  try { window.localStorage.setItem(STORAGE_KEY, String(enabled)); }
  catch { /* The in-memory choice still applies. */ }
}

/** Word motion skips punctuation and stops at a Python identifier boundary. */
export function wordBoundary(doc: Text, head: number, forward: boolean): number {
  const step = forward ? 1 : -1;
  const start = doc.lineAt(head);
  for (let number = start.number; number >= 1 && number <= doc.lines; number += step) {
    const line = doc.line(number);
    const offset = number === start.number ? head - line.from : forward ? 0 : line.length;
    if (forward) {
      const match = /[\p{L}\p{N}\p{M}_]+/u.exec(line.text.slice(offset));
      if (match) return line.from + offset + match.index + match[0].length;
    } else {
      let last: RegExpMatchArray | undefined;
      for (const word of line.text.slice(0, offset).matchAll(/[\p{L}\p{N}\p{M}_]+/gu)) last = word;
      if (last) return line.from + last.index!;
    }
  }
  return forward ? doc.length : 0;
}

/** Shared by the answer and scratch buffers, confined to this page session. */
const ring: string[] = [];
const RING_LIMIT = 32;

const moves: Record<string, [Command, Command]> = {
  'C-f': [cursorCharForwardLogical, selectCharForwardLogical],
  'C-b': [cursorCharBackwardLogical, selectCharBackwardLogical],
  'C-n': [cursorLineDown, selectLineDown],
  'C-p': [cursorLineUp, selectLineUp],
  'C-a': [cursorLineStart, selectLineStart],
  'C-e': [cursorLineEnd, selectLineEnd],
  'C-v': [cursorPageDown, selectPageDown],
  'M-v': [cursorPageUp, selectPageUp],
  'M-<': [cursorDocStart, selectDocStart],
  'M->': [cursorDocEnd, selectDocEnd]
};
const editKeys = new Set(['C-space', 'C-g', 'C-w', 'M-w', 'C-k', 'M-d', 'M-backspace', 'C-y', 'M-y',
  'C-h', 'C-d', 'M-f', 'M-b', 'M-/', 'C-/']);

/** A Mac Option chord can report e.g. “ƒ” as event.key. Fall back to the physical key for these chords. */
function chord(event: KeyboardEvent): string | undefined {
  if (event.isComposing || event.metaKey || event.ctrlKey === event.altKey || event.getModifierState('AltGraph')) return;
  let key = event.key.toLowerCase();
  if (event.altKey && isMac() && key.length === 1 && !/^[ -~]$/.test(key)) {
    if (/^Key[A-Z]$/.test(event.code)) key = event.code.slice(3).toLowerCase();
    else if (event.code === 'Slash') key = '/';
    else if (event.shiftKey && event.code === 'Comma') key = '<';
    else if (event.shiftKey && event.code === 'Period') key = '>';
  }
  if (event.shiftKey && !(event.altKey && (key === '<' || key === '>'))) return;
  const name = (event.ctrlKey ? 'C-' : 'M-') + (key === ' ' ? 'space' : key);
  return Object.hasOwn(moves, name) || editKeys.has(name) ? name : undefined;
}

class EmacsBuffer {
  private marked = false;
  private chainingKills = false;
  private yanked?: { from: number; to: number; index: number };

  constructor(private readonly view: EditorView) {
    // Lumino processes notebook shortcuts in document capture. Handle only the registered
    // editor chords one level earlier; all other keys follow the notebook's normal route.
    view.dom.ownerDocument.defaultView?.addEventListener('keydown', this.onKey, true);
  }

  destroy(): void {
    this.view.dom.ownerDocument.defaultView?.removeEventListener('keydown', this.onKey, true);
  }

  update(update: ViewUpdate): void {
    if (update.docChanged || update.selectionSet || update.focusChanged) this.breakChain();
    if (update.docChanged || !update.view.hasFocus || update.transactions.some(tr => tr.isUserEvent('select.pointer'))) {
      this.marked = false;
    }
  }

  private breakChain(): void {
    this.chainingKills = false;
    this.yanked = undefined;
  }

  private onKey = (event: KeyboardEvent): void => {
    if (!(event.target instanceof Node) || !this.view.contentDOM.contains(event.target) ||
        !emacsKeysEnabled() || event.defaultPrevented || this.view.state.readOnly) return;
    const key = chord(event);
    if (!key) {
      // Even a key that leaves the cursor in place ends consecutive kills/yank-pop.
      if (!['Alt', 'Control', 'Shift', 'Meta'].includes(event.key)) this.breakChain();
      return;
    }
    event.preventDefault();
    event.stopPropagation();
    this.run(key);
  };

  private point(pos: number, extend = false): void {
    const { anchor } = this.view.state.selection.main;
    this.view.dispatch({ selection: EditorSelection.range(extend ? anchor : pos, pos), scrollIntoView: true, userEvent: 'select' });
  }

  private run(key: string): void {
    const view = this.view;
    const range = view.state.selection.main;
    const head = range.head;
    if (Object.hasOwn(moves, key)) {
      this.breakChain();
      if ((key === 'C-n' || key === 'C-p') && completionStatus(view.state) === 'active' && !this.marked) {
        moveCompletionSelection(key === 'C-n')(view);
      } else {
        moves[key][this.marked ? 1 : 0](view);
      }
      return;
    }
    switch (key) {
      case 'C-space':
        this.breakChain();
        this.point(head);
        this.marked = true;
        view.dispatch({ effects: EditorView.announce.of('Mark set') });
        break;
      case 'C-g':
        this.breakChain();
        this.marked = false;
        closeCompletion(view);
        this.point(head);
        view.dispatch({ effects: EditorView.announce.of('Canceled') });
        break;
      case 'M-b': case 'M-f':
        this.breakChain();
        this.point(wordBoundary(view.state.doc, head, key === 'M-f'), this.marked);
        break;
      case 'C-k': {
        const line = view.state.doc.lineAt(head);
        this.kill(head, head === line.to ? Math.min(line.to + 1, view.state.doc.length) : line.to);
        break;
      }
      case 'M-d': case 'M-backspace':
        this.kill(head, wordBoundary(view.state.doc, head, key === 'M-d'));
        break;
      case 'C-w':
        this.kill(head, range.anchor);
        break;
      case 'M-w':
        this.breakChain();
        if (!range.empty) {
          const copied = view.state.sliceDoc(range.from, range.to);
          this.remember(copied, false);
          // The internal ring also works in offline contexts with no clipboard permission.
          void navigator.clipboard?.writeText(copied).catch(() => undefined);
          this.marked = false;
          this.point(head);
        }
        break;
      case 'C-y': case 'M-y':
        this.yank(key === 'M-y');
        break;
      case 'C-h': case 'C-d':
        this.breakChain();
        (key === 'C-h' ? deleteCharBackward : deleteCharForward)(view);
        break;
      case 'M-/':
        this.breakChain();
        startCompletion(view);
        break;
      case 'C-/':
        this.breakChain();
        undo(view);
        break;
    }
  }

  private remember(text: string, prepend: boolean): void {
    if (this.chainingKills && ring.length) ring[0] = prepend ? text + ring[0] : ring[0] + text;
    else {
      ring.unshift(text);
      if (ring.length > RING_LIMIT) ring.pop();
    }
  }

  private kill(start: number, end: number): void {
    if (start === end) return;
    const from = Math.min(start, end), to = Math.max(start, end);
    this.remember(this.view.state.sliceDoc(from, to), end < start);
    this.view.dispatch({ changes: { from, to }, selection: { anchor: from }, scrollIntoView: true, userEvent: 'delete.cut' });
    this.chainingKills = true;
  }

  private yank(rotate: boolean): void {
    if (!ring.length || (rotate && !this.yanked)) return;
    const { from, to } = rotate && this.yanked ? this.yanked : this.view.state.selection.main;
    const index = rotate && this.yanked ? (this.yanked.index + 1) % ring.length : 0;
    const text = ring[index];
    this.view.dispatch({ changes: { from, to, insert: text }, selection: { anchor: from + text.length },
      scrollIntoView: true, userEvent: 'input.paste' });
    this.yanked = { from, to: from + text.length, index };
  }
}

export const emacsExtension = ViewPlugin.fromClass(EmacsBuffer);

/** Used by the page-wide workout switcher, which also listens in window capture. */
export function emacsOwnsKey(event: KeyboardEvent): boolean {
  if (!emacsKeysEnabled() || !chord(event) || !(event.target instanceof HTMLElement)) return false;
  const view = EditorView.findFromDOM(event.target);
  return Boolean(view?.contentDOM.contains(event.target) && view.plugin(emacsExtension) && !view.state.readOnly);
}
