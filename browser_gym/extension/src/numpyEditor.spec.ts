import { CompletionContext } from '@codemirror/autocomplete';
import { python } from '@codemirror/lang-python';
import { EditorState } from '@codemirror/state';
import { describe, expect, it, vi } from 'vitest';
import { kernelCompletions } from './editor';
import { numpyCompletions } from './numpyEditor';

function atCursor(marked: string) {
  const pos = marked.indexOf('|');
  const state = EditorState.create({ doc: marked.replace('|', ''), extensions: [python()] });
  return new CompletionContext(state, pos, true);
}

describe('NumPy editor completions', () => {
  it.each([
    ['np.argm|', 'argmax', '(a, axis=None)'], ['numpy.linalg.sv|', 'svd', '(a, full_matrices=True, compute_uv=True, hermitian=False)'],
    ['np.random.|', 'default_rng', '(seed=None)'], ['np.add.|', 'at', '(a, indices, b)'],
    ['(np\n .fft\n .r|)', 'rfft', '(a, n=None, axis=-1)'], ['f"{np.sq|}"', 'sqrt', '(x)']
  ])('offers %s without a kernel', (code, label, detail) => {
    const context = atCursor(code);
    const result = numpyCompletions(context);
    expect(result?.options.find(option => option.label === label)).toMatchObject({ detail, info: expect.any(String) });
    expect(context.state.sliceDoc(0, result!.from).trimEnd().endsWith('.')).toBe(true);
  });

  it.each(['# np.a|', '"np.a|"', '"""np.\nnp.a|', 'f"literal np.a|', 'thing.np.a|', 'np.sum(x).a|',
    'np[0].a|', 'np.unknown.a|', 'other.linalg.sv|'])('does not attach the NumPy namespace to %s', code => {
    expect(numpyCompletions(atCursor(code))).toBeNull();
  });

  it('queries live names with Jupyter character offsets and preserves the source around Unicode', async () => {
    const context = atCursor('note = "🟢"\nweights.me|');
    const requestComplete = vi.fn().mockResolvedValue({ content: {
      status: 'ok', matches: ['mean'], cursor_start: 19, cursor_end: 21
    } });
    const result = await kernelCompletions(() => ({ requestComplete }))(context);
    expect(requestComplete).toHaveBeenCalledWith({
      code: context.state.doc.toString(), cursor_pos: [...context.state.doc.toString()].length
    });
    expect(result?.options.map(option => option.label)).toEqual(['mean']);
    expect(context.state.sliceDoc(result!.from, result!.to)).toBe('me');
  });

  it('merges live and local NumPy entries without duplicate labels', async () => {
    const context = atCursor('np.linalg.s|');
    const requestComplete = vi.fn().mockResolvedValue({ content: { status: 'ok', matches: ['solve', 'slogdet', 'svd'] } });
    const result = await kernelCompletions(() => ({ requestComplete }))(context);
    expect(result?.options.map(option => option.label)).toEqual(['slogdet']);
  });

  it('keeps explicit kernel completion out of strings and comments', async () => {
    const requestComplete = vi.fn();
    for (const input of ['# np.a|', '"""example np.a|', 'f"literal np.r|']) {
      expect(await kernelCompletions(() => ({ requestComplete }))(atCursor(input))).toBeNull();
    }
    expect(requestComplete).not.toHaveBeenCalled();
  });
});
