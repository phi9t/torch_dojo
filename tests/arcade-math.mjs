import assert from 'node:assert/strict';
import { test } from 'node:test';
import { challenges, decks } from '../site/arcade/challenges.mjs';

const expected = {
  broadcast: ['(3, 4)', '(2, 3)', '(4, 2)'],
  transpose: ['(2, 4, 3, 5)', '(1, 3, 5, 2)', '(3, 5, 2, 4)'],
  matmul: ['(2, 3, 6)', '(1, 4, 5)', '(3, 2, 4)'],
  gather: ['[12, 20]', '[14, 25]', '[16, 27]'],
  scatter: [8, 7, 2],
  'last-token': ['3', '1', '3'],
  'stable-softmax': Array(3).fill('Same probabilities'),
  'uniform-loss': ['log(4)', 'log(3)', 'log(2)'],
  'token-mean': [2, 16 / 3, 5],
  'shared-gradient': [7, -2, 7],
  'bias-gradient': [6, 6, 5],
  'softmax-backward': [0.5, 0.75, -0.75],
  'visible-keys': [['0', '2', '3'], ['0', '1', '2'], ['1', '2', '3', '4']],
  'next-token': ['fox', 'the', 'comet'],
  'packed-mask': [['2', '3'], ['3', '4'], ['1', '2']],
  'mean-of-means': [4, 6, 1.5],
  leak: [1, 2, 0].map(i => `Logits at ${i} change`),
  'gradient-check': Array(3).fill('Backward summed the batch'),
};

test('the shelf includes every covered concept once, three rounds per topic', () => {
  assert.deepEqual(challenges.map(c => c.id).sort(), Object.keys(expected).sort());
  for (const deck of decks.keys()) assert.equal(challenges.filter(c => c.deck === deck).length, 3);
});

for (const challenge of challenges) {
  test(`${challenge.id}: hand-checked answers and playable replay cases`, () => {
    assert.deepEqual([0, 1, 2].map(v => challenge.build(v).answer), expected[challenge.id]);
    for (let v = 0; v < 24; v++) {
      const t = challenge.build(v);
      assert.deepEqual(t, challenge.build(v), 'shared links must have reproducible inputs');
      assert.notDeepEqual(t.board, challenge.build(v + 1).board, 'each replay changes the inputs');
      assert.ok(t.question.length && t.code.length && t.hint.length && t.why.length);
      if (t.mode === 'number') {
        assert.ok(Number.isFinite(t.answer));
      } else {
        assert.equal(new Set(t.options).size, t.options.length, 'options must be distinct');
        const answers = t.mode === 'set' ? t.answer : [t.answer];
        assert.ok(answers.length && answers.length < t.options.length);
        for (const answer of answers) assert.ok(t.options.includes(answer));
      }
      for (const item of t.board.filter(p => typeof p === 'object')) {
        assert.ok(item.label && item.rows.length && item.rows[0].length);
        assert.ok(item.rows.every(row => row.length === item.rows[0].length));
      }
    }
  });
}

test('revealed broadcast values are the outer sum for every board size', () => {
  const c = challenges.find(c => c.id === 'broadcast');
  for (let v = 0; v < 4; v++) {
    const { board, result } = c.build(v);
    assert.deepEqual(result.rows, board[0].rows.map(([a]) => board[2].rows[0].map(b => a + b)));
  }
});
