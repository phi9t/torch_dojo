import { describe, it, expect } from 'vitest';
import { mixAttention } from './playground';

describe('attention mixer', () => {
  it('mixes value vectors using row-normalized weights', () => {
    const { weights, rgb } = mixAttention([0, 0, 0], [true, true, false], 1, 0);
    expect(weights).toEqual([0.5, 0.5, 0]);
    expect(rgb).toEqual([163, 159.5, 126]);
  });

  it('preserves the mix under an extreme shift even when naïve softmax overflows', () => {
    const base = mixAttention([1, 0, -1], [true, true, true], 0.5, 0);
    const shifted = mixAttention([1, 0, -1], [true, true, true], 0.5, 1000);
    expect(shifted.weights).toEqual(base.weights);
    expect(shifted.rgb).toEqual(base.rgb);
    expect(shifted.naiveWeights.every(Number.isNaN)).toBe(true);
  });

  it('handles an empty row and ignores a high score on a masked key', () => {
    const empty = mixAttention([2, 1, 3], [false, false, false], 1, 1000);
    expect(empty.weights).toEqual([0, 0, 0]);
    expect(empty.rgb).toEqual([0, 0, 0]);
    const one = mixAttention([2, 1, 1000], [false, true, false], 1, 0);
    expect(one.weights).toEqual([0, 1, 0]);
    expect(one.naiveWeights).toEqual(one.weights);
    expect(one.centered).toEqual([-Infinity, 0, -Infinity]);
  });

  it('sharpens the strongest weight as temperature falls', () => {
    const mix = (t: number) => mixAttention([1, 0, -1], [true, true, true], t, 0);
    expect(mix(0.25).weights[0]).toBeGreaterThan(mix(3).weights[0]);
    expect(mix(3).weights.reduce((a, b) => a + b, 0)).toBeCloseTo(1);
  });
});
