import { expect, it } from 'vitest';
import { tensorFields } from './tensorInspector';

const values = { kind: 'list', items: [2, 9] };
const array = { kind: 'array', shape: [2], dtype: 'int64', data: values };
const base = { function: 'f', call: 1, args: {}, kwargs: {}, replayable: true };

it('pairs nested expected and actual outputs, including archives predating stride capture', () => {
  const expected = { kind: 'dict', items: { counts: array } };
  const actual = { kind: 'dict', items: { counts: { ...array, strides: [-8] } } };
  const args = { kind: 'tuple', items: [{ ...array, strides: [0] }] };
  const fields = tensorFields({ ...base, args, expected, actual, argument_names: ['mask'] });
  expect(fields.map(f => f.label)).toEqual(['Output["counts"]', 'mask']);
  expect(fields[0].actual?.strides).toEqual([-8]);
  expect(fields[0].expected?.values).toEqual([2, 9]);
  expect(fields[1].input?.strides).toEqual([0]);
});

it('distinguishes valid empty and scalar captures from truncated or preview-only snapshots', () => {
  const actual = { kind: 'tuple', items: [
    { ...array, shape: [0, 2], data: { kind: 'list', items: [] } },
    { ...array, shape: [], data: 4 }, { ...array, shape: [256, 256] },
    { ...array, data: { kind: 'preview' } }
  ] };
  expect(tensorFields({ ...base, actual }).map(f => f.actual?.values)).toEqual([[], [4]]);
});
