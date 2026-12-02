import { Text } from '@codemirror/state';
import { describe, expect, it } from 'vitest';
import { wordBoundary } from './emacsKeys';

describe('Emacs word motion', () => {
  const doc = Text.of(['np.全角_2', '', '  café!']);
  it('skips punctuation and crosses empty lines in both directions', () => {
    expect(wordBoundary(doc, 0, true)).toBe(2);
    expect(wordBoundary(doc, 2, true)).toBe(doc.line(1).to);
    expect(wordBoundary(doc, doc.line(1).to, true)).toBe(doc.length - 1);
    expect(wordBoundary(doc, doc.length, false)).toBe(doc.line(3).from + 2);
    expect(wordBoundary(doc, doc.line(3).from + 2, false)).toBe(3);
  });
  it('stops at the document boundaries', () => {
    expect(wordBoundary(doc, 0, false)).toBe(0);
    expect(wordBoundary(doc, doc.length, true)).toBe(doc.length);
  });
});
