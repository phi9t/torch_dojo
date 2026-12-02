import { acceptCompletion, autocompletion, startCompletion, type Completion, type CompletionContext } from '@codemirror/autocomplete';
import { Text } from '@jupyterlab/coreutils/lib/text';
import { numpyCompletions, numpyHighlighting, pythonCodeAt } from './numpyEditor';
import { Prec, type Extension } from '@codemirror/state';
import { keymap } from '@codemirror/view';
import { emacsExtension } from './emacsKeys';
export { emacsKeysEnabled, emacsOwnsKey, setEmacsKeys } from './emacsKeys';

/** The kernel request this module needs; a Jupyter kernel connection satisfies it. */
export interface CompletingKernel {
  requestComplete(content: { code: string; cursor_pos: number }): Promise<{
    content: {
      status: string;
      matches?: string[];
      cursor_start?: number;
      cursor_end?: number;
      metadata?: { _jupyter_types_experimental?: Array<{ text: string; type?: string; signature?: string }> };
    };
  }>;
}

const COMPLETION_TYPES: Record<string, string> = {
  function: 'function',
  method: 'method',
  class: 'class',
  module: 'namespace',
  instance: 'variable',
  statement: 'variable',
  keyword: 'keyword',
  param: 'variable',
  property: 'property',
  path: 'text'
};

/**
 * Completions from the notebook kernel, as you type code: after a dot, or
 * once a name has two characters (not in comments or strings), or on Ctrl+Space. The kernel knows the names
 * defined so far, including NumPy's API once `np` is imported.
 */
export function kernelCompletions(kernel: () => CompletingKernel | null | undefined) {
  return async (context: CompletionContext) => {
    const token = context.matchBefore(/\w*/);
    if (!token || !pythonCodeAt(context.state, context.pos)) return null;
    const afterDot = token.from > 0 && context.state.sliceDoc(token.from - 1, token.from) === '.';
    if (!context.explicit && !afterDot && token.text.length < 2) return null;
    const connection = kernel();
    if (!connection) return null;
    const code = context.state.doc.toString();
    let reply;
    try {
      reply = (await connection.requestComplete({ code, cursor_pos: Text.jsIndexToCharIndex(context.pos, code) })).content;
    } catch {
      return null;
    }
    if (context.aborted || reply.status !== 'ok' || !reply.matches?.length) return null;
    const types = reply.metadata?._jupyter_types_experimental ?? [];
    const local = new Set(numpyCompletions(context)?.options.map(option => option.label));
    const options: Completion[] = reply.matches.filter(label => !local.has(label)).map(label => {
      const info = types.find(item => item.text === label);
      return {
        label,
        type: COMPLETION_TYPES[info?.type ?? ''] ?? 'variable',
        ...(info?.signature ? { detail: info.signature } : {})
      };
    });
    if (!options.length) return null;
    const from = reply.cursor_start === undefined ? token.from : Text.charIndexToJsIndex(reply.cursor_start, code);
    const to = reply.cursor_end === undefined ? context.pos : Text.charIndexToJsIndex(reply.cursor_end, code);
    if (from < 0 || from > context.pos || to < context.pos || to > code.length) return null;
    const prefix = code.slice(from, context.pos);
    return { from, to, options, validFor: (text: string) => text.startsWith(prefix) && /^\w*$/.test(text) };
  };
}

/** Everything the gym adds to Python editors: kernel completion and optional Emacs keys. */
export function gymEditorExtension(kernel: () => CompletingKernel | null | undefined): Extension {
  return [
    // Tab accepts a visible suggestion at once, without CodeMirror's default grace period.
    numpyHighlighting,
    autocompletion({
      override: [numpyCompletions, kernelCompletions(kernel)],
      activateOnTyping: true, interactionDelay: 0, updateSyncTime: 0, maxRenderedOptions: 60,
      tooltipClass: () => 'dojo-completion-menu'
    }),
    Prec.highest(keymap.of([
      { key: 'Tab', run: acceptCompletion },
      { key: 'Ctrl-Space', run: startCompletion }
    ])),
    emacsExtension
  ];
}
