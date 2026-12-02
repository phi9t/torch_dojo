/** The Bench's keyboard shortcuts, named the way this platform writes them. */
const MAC = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform);

/** `Mod` is ⌘ on a Mac and Ctrl elsewhere. */
export function keys(combo: string): string {
  return combo.replace(/Mod/g, MAC ? '⌘' : 'Ctrl');
}

export const SHORTCUTS: Array<{ combo: string; action: string }> = [
  { combo: 'Shift+Enter', action: 'Run the cell you are in' },
  { combo: 'Mod+Shift+Enter', action: 'Run the answer, then each scratch cell' },
  { combo: 'Mod+Enter', action: 'Check the answer at the selected stage' },
  { combo: 'Mod+.', action: 'Stop a running check' },
  { combo: 'Mod+Shift+E', action: 'Focus the editor, or restore the previous layout' },
  { combo: 'Mod+K', action: 'Switch to another workout' },
  { combo: 'Tab', action: 'Accept a completion' },
  { combo: 'Alt+/', action: 'Request completion with Emacs keys enabled (Ctrl+Space in standard mode)' },
  { combo: 'Ctrl+Space', action: 'Set the Emacs mark, then move to extend the region' },
  { combo: 'Alt+W', action: 'Copy the region to the Emacs kill ring' },
  { combo: 'Ctrl+W', action: 'Cut the region to the ring' },
  { combo: 'Ctrl+K', action: 'Kill to line end. Repeat to collect successive lines' },
  { combo: 'Ctrl+Y', action: 'Yank the newest kill. Alt+Y cycles earlier entries immediately after a yank' },
  { combo: 'Ctrl+G', action: 'Cancel the mark or completion' }
];

/** A tooltip that names the action and its shortcut. */
export function withShortcut(action: string, combo: string): string {
  return `${action} (${keys(combo)})`;
}
