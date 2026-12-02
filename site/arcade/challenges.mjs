// Each diagram and answer derives from the same small inputs. Variant indices keep replays reproducible.
export const decks = ['Tensor shapes', 'Indexing', 'Probability & loss', 'Autograd', 'Causal modeling', 'Debugging'];
const row = (label, values) => ({ label, rows: [values] });
const column = (label, values) => ({ label, rows: values.map(value => [value]) });
const matrix = (label, rows) => ({ label, rows });
const block = (label, value) => row(label, [value]);
const numbers = (n, start = 1) => Array.from({ length: n }, (_, i) => start + i);
const tuple = (...s) => `(${s.join(', ')}${s.length === 1 ? ',' : ''})`;
const sum = xs => xs.reduce((a, b) => a + b, 0);
const choice = (answer, ...distractors) => ({ mode: 'choice', answer, options: [answer, ...distractors] });
const number = answer => ({ mode: 'number', answer });
const picks = (options, answer) => ({ mode: 'set', options, answer });
const workout = id => `../lab/?exercise=${id}`;
const model = '../lab/?exercise=microgpt';

export const challenges = [
  {
    id: 'broadcast',
    deck: 0,
    title: 'When a column meets a row',
    link: workout('0133'),
    build(v) {
      const [r, c] = [[3, 4], [2, 3], [4, 2], [3, 2]][v % 4];
      return {
        question: 'Add the tensors. What shape comes out?',
        board: [column(`A · ${tuple(r, 1)}`, numbers(r)), '+', row(`b · ${tuple(c)}`, numbers(c).map(x => x * 10))],
        result: matrix('C = A + b', numbers(r).map(a => numbers(c).map(x => a + 10*x))),
        code: 'C = A + b\nC.shape',
        ...choice(tuple(r, c), tuple(c, r), tuple(r, 1), 'Shape mismatch'),
        hint: 'Line up the trailing axes. A size-one axis can stretch.',
        why: `Treat b as a 1 × ${c} row. Each of the ${r} entries in A adds to all ${c} columns, so C has shape ${tuple(r, c)}.`,
      };
    },
  },
  {
    id: 'transpose',
    deck: 0,
    title: 'Deal the axes',
    link: workout('0136'),
    build(v) {
      const [b, t, h, d] = [[2, 3, 4, 5], [1, 5, 3, 2], [3, 2, 5, 4]][v % 3];
      return {
        question: 'Put heads before time. Which dimensions are in the result?',
        board: [row('X axes · B, T, H, D', [b, t, h, d])],
        code: 'heads = X.transpose(0, 2, 1, 3)\nheads.shape',
        ...choice(tuple(b, h, t, d), tuple(b, t, h, d), tuple(h, b, t, d), tuple(b, h, d, t)),
        hint: 'Read the arguments as the old axis numbers in their new order.',
        why: `The output axes are batch, heads, time, width: ${tuple(b, h, t, d)}. Transposing reassigns axes without changing the number of values.`,
      };
    },
  },
  {
    id: 'matmul',
    deck: 0,
    title: 'The disappearing dimension',
    link: workout('0136'),
    build(v) {
      const [b, t, d, f] = [[2, 3, 4, 6], [1, 4, 2, 5], [3, 2, 6, 4]][v % 3];
      return {
        question: 'Every token goes through one shared projection. Predict the output shape.',
        board: [row('X · batch, time, width', [b, t, d]), '@', row('W · width, features', [d, f])],
        code: 'Y = X @ W\nY.shape',
        ...choice(tuple(b, t, f), tuple(b, d, f), tuple(t, f), tuple(b, t, d, f)),
        hint: 'The two width axes contract. Batch and time survive.',
        why: `Each of the ${b * t} token vectors becomes a ${f}-vector. The shared matrix changes only the final dimension.`,
      };
    },
  },
  {
    id: 'gather',
    deck: 1,
    title: 'Pick the matching pairs',
    link: workout('0059'),
    build(v) {
      const a = 10 + 3 * (v % 4);
      const grid = [[a, a + 1, a + 2], [a + 10, a + 11, a + 12]];
      const ij = [[2, 0], [1, 2], [0, 1], [2, 1]][v % 4];
      const vals = [grid[0][ij[0]], grid[1][ij[1]]];
      return {
        question: 'Select one column per row. Which pair comes back?',
        board: [matrix('scores · rows 0, 1', grid), row('column IDs', ij)],
        code: 'scores[np.arange(2), column_ids]',
        ...choice(`[${vals.join(', ')}]`, `[${[...vals].reverse().join(', ')}]`, tuple(2, 2) + ' grid', `[${grid[0][0]}, ${grid[1][0]}]`),
        hint: 'Zip the two index arrays together before you look up the values.',
        why: `The coordinates are (0, ${ij[0]}) and (1, ${ij[1]}). They select ${vals[0]} and ${vals[1]} in that order.`,
      };
    },
  },
  {
    id: 'scatter',
    deck: 1,
    title: 'Two tokens, one embedding',
    link: model,
    build(v) {
      const id = [2, 4, 1][v % 3];
      const other = (id + 1) % 5;
      const g = [[3, 8, 5], [-2, 7, 9], [6, 1, -4]][v % 3];
      return {
        question: `Three lookups use a shared table of scalar embeddings. What gradient reaches row ${id}?`,
        board: [row('token IDs', [id, other, id]), row('upstream gradients', g)],
        code: 'Y = E[token_ids]\n# backpropagate dL/dY',
        ...number(g[0] + g[2]),
        hint: `Find every position that used row ${id}, then sum its upstream gradients.`,
        why: `Positions 0 and 2 read row ${id}. Their contributions add to ${g[0]} + (${g[2]}) = ${g[0] + g[2]}. This is a scatter-add in the backward pass.`,
      };
    },
  },
  {
    id: 'last-token',
    deck: 1,
    title: 'Find the last real token',
    link: model,
    build(v) {
      const ids = [['PAD', 8, 3, 4], [6, 2, 'PAD', 'PAD'], ['PAD', 'PAD', 5, 7]][v % 3];
      const index = ids.reduce((last, token, i) => token === 'PAD' ? last : i, -1);
      return {
        question: 'Which time index supplies the next-token logits for this sequence? Indices start at zero.',
        board: [row('input tokens', ids), row('valid mask', ids.map(x => x !== 'PAD' ? 1 : 0))],
        code: 'next_logits = logits[batch, time_index]',
        ...choice(String(index), ...numbers(4, 0).filter(i => i !== index).map(String)),
        hint: 'Scan the validity mask from the right. Padding can be on either side.',
        why: `The last valid input is token ${ids[index]} at position ${index}. Using length − 1 only works when the valid prefix starts at zero and is contiguous.`,
      };
    },
  },
  {
    id: 'stable-softmax',
    deck: 2,
    title: 'Cool down the logits',
    link: workout('0059'),
    build(v) {
      const offset = [1000, -1000, 800][v % 3];
      const high = [1, 2, 0][v % 3];
      const logits = numbers(3, 0).map(i => offset + (i === high ? 1 : 0));
      return {
        question: 'Subtract the largest logit from every entry. How does this affect the mathematical probabilities?',
        board: [row('original logits', logits), '→', row('shifted logits', logits.map(x => x - Math.max(...logits)))],
        code: 'q = logits - logits.max()\np = np.exp(q) / np.exp(q).sum()',
        ...choice('Same probabilities', 'Uniform probabilities', 'All mass on the maximum'),
        hint: 'A common shift multiplies every exponential by the same factor.',
        why: `Before normalizing, index ${high} has e times the weight of each other index. The common scale cancels in the ratio. The largest probability is e/(e + 2) ≈ 0.576.`,
      };
    },
  },
  {
    id: 'uniform-loss',
    deck: 2,
    title: 'The cost of a uniform guess',
    link: workout('0134'),
    build(v) {
      const n = [4, 3, 2, 5][v % 4];
      const target = (v + 1) % n;
      return {
        question: 'Using natural logarithms, what loss does this evenly split prediction incur?',
        board: [row('logits', Array(n).fill(0)), block('target ID', target)],
        code: 'loss = -log(p[target])',
        ...choice(`log(${n})`, `1/${n}`, '0', `−log(${n})`),
        hint: 'Equal logits make the target as likely as every other class.',
        why: `The target probability is 1/${n}. Its negative log is log(${n}) ≈ ${Math.log(n).toFixed(3)} nats. This is a useful baseline when checking a new language model.`,
      };
    },
  },
  {
    id: 'token-mean',
    deck: 2,
    title: 'Which losses count?',
    link: workout('0134'),
    build(v) {
      const xs = [[1, 8, 3, 6], [2, 6, 9, 8], [5, 7, 3, 5]][v % 3];
      const masks = [[1, 0, 1, 0], [1, 1, 0, 1], [0, 1, 1, 0]][v % 3];
      const picked = xs.filter((_, i) => masks[i]);
      const mean = sum(picked) / picked.length;
      return {
        question: 'What is the mean loss over scored tokens? Give a decimal or fraction.',
        board: [row('negative log-likelihood', xs), row('loss mask · 1 = scored', masks)],
        code: 'loss = token_nll[loss_mask].mean()  # boolean mask',
        ...number(mean),
        hint: 'Count the ones in the mask for your denominator.',
        why: `The scored losses are ${picked.join(' + ')}. Their sum is ${sum(picked)} and the count is ${picked.length}, giving ${sum(picked)}/${picked.length}.`,
      };
    },
  },
  {
    id: 'shared-gradient',
    deck: 3,
    title: 'Follow both paths',
    link: workout('0133'),
    build(v) {
      const x = [3, -2, 4, 0][v % 4];
      const k = [1, 2, -1, 3][v % 4];
      return {
        question: 'Trace the square and the skip connection. What is dL/dx?',
        board: [block('x', x), '→', block('x × x', x*x), '+', block(`${k} × x`, k*x)],
        code: `L = x*x + (${k})*x`,
        ...number(2*x+k),
        hint: 'The multiplication uses x twice. The skip contributes its own derivative.',
        why: `dL/dx = x + x + (${k}) = ${2*x+k}. In reverse mode all paths accumulate into the same input.`,
      };
    },
  },
  {
    id: 'bias-gradient',
    deck: 3,
    title: 'Undo a broadcast',
    link: workout('0133'),
    build(v) {
      const g = [[[2, 3], [4, -1]], [[3, 1], [-2, 5]], [[1, 6], [4, -3]]][v % 3];
      const j = v % 2;
      return {
        question: `A bias vector is added to every example. What is dL/db[${j}]?`,
        board: [matrix('dL/dY · batch × feature', g), row('bias b', [0, 0])],
        code: 'Y = X + b  # X: (2, 2), b: (2,)',
        ...number(g[0][j] + g[1][j]),
        hint: `Which outputs read b[${j}]? Follow that column down the batch.`,
        why: `Outputs Y[0, ${j}] and Y[1, ${j}] both read b[${j}]. Sum column ${j}: ${g[0][j]} + (${g[1][j]}) = ${g[0][j]+g[1][j]}.`,
      };
    },
  },
  {
    id: 'softmax-backward',
    deck: 3,
    title: 'Push a gradient through softmax',
    link: workout('0135'),
    build(v) {
      const p = [0.5, 0.25, 0.75][v % 3];
      const g = [[2, 0], [3, -1], [0, 4]][v % 3];
      const dot = p*g[0] + (1-p)*g[1];
      const d = p*(g[0]-dot);
      return {
        question: 'What gradient reaches the first input logit? Give a decimal or fraction.',
        board: [row('probabilities p', [p, 1-p]), row('upstream g', g)],
        code: 'dlogits = p * (g - (p * g).sum())',
        ...number(d),
        hint: `Start with the probability-weighted mean of g: ${p}×${g[0]} + ${1-p}×(${g[1]}).`,
        why: `The weighted mean is ${dot}. Multiply the excess at class 0 by its probability: ${p} × (${g[0]} − ${dot}) = ${d}. The other logit receives ${-d}.`,
      };
    },
  },
  {
    id: 'visible-keys',
    deck: 4,
    title: 'Who can this token see?',
    link: '../fundamentals/#masks',
    build(v) {
      const valid = [[1, 0, 1, 1, 1], [1, 1, 1, 0, 1], [0, 1, 1, 1, 1]][v % 3];
      const q = [3, 2, 4][v % 3];
      const labels = numbers(valid.length, 0).map(String);
      const answer = labels.filter((_, i) => valid[i] && i <= q);
      return {
        question: `Select every key position visible to query ${q} in causal attention.`,
        board: [row('key position', labels), row('valid mask', valid)],
        code: `allowed[j] = valid[j] and j <= ${q}`,
        ...picks(labels, answer),
        hint: 'The query sees itself and valid earlier positions. Skip every padded position.',
        why: `Visible key positions are ${answer.join(', ')}. Masked and future positions have exactly zero attention weight.`,
      };
    },
  },
  {
    id: 'next-token',
    deck: 4,
    title: 'Shift the target',
    link: workout('0134'),
    build(v) {
      const words = [['the', 'fox', 'ran', 'home'], ['rain', 'hit', 'the', 'roof'], ['we', 'saw', 'a', 'comet']][v % 3];
      const t = v % 3;
      return {
        question: `Under teacher forcing, which token should logits[${t}] predict?`,
        board: [row('token sequence', words)],
        code: 'inputs  = tokens[:-1]\ntargets = tokens[1:]',
        ...choice(words[t+1], ...words.filter(w=>w!==words[t+1])),
        hint: `The last token the model has seen at this step is “${words[t]}”.`,
        why: `Position ${t} ends with “${words[t]}” and predicts position ${t+1}, “${words[t+1]}”. Passing the current token as its own label would reward copying.`,
      };
    },
  },
  {
    id: 'packed-mask',
    deck: 4,
    title: 'Keep the stories apart',
    link: workout('0134'),
    build(v) {
      const split = [2, 3, 1][v % 3];
      const q = [3, 4, 2][v % 3];
      const ids = numbers(5,0).map(i => i < split ? 'A' : 'B');
      const labels = numbers(5,0).map(String);
      const answer = labels.filter((_,i) => i<=q && ids[i]===ids[q]);
      return {
        question: `Two independent documents are packed together. Select the keys that query ${q} may read.`,
        board: [row('key position', labels), row('document ID', ids)],
        code: 'allow = causal & same_document',
        ...picks(labels, answer),
        hint: 'A key must satisfy both the time boundary and the document boundary.',
        why: `Query ${q} belongs to document ${ids[q]}. Positions ${answer.join(', ')} share this document and do not lie in its future. Earlier tokens from the other document stay hidden.`,
      };
    },
  },
  {
    id: 'mean-of-means',
    deck: 5,
    title: 'Catch the mean of means',
    link: model,
    build(v) {
      const [a,b,n] = [[1,5,3], [2,8,2], [3,1,3]][v % 3];
      const answer = (a+b*n)/(1+n);
      return {
        question: 'The trainer gives each microbatch equal weight. What token-averaged loss should it report instead?',
        board: [row('batch A · token NLL', [a]), row('batch B · token NLL', Array(n).fill(b))],
        code: 'logged = (batch_A.mean() + batch_B.mean()) / 2',
        ...number(answer),
        hint: 'Put all scored tokens back into one batch before taking the mean.',
        why: `Sum the losses and divide by the total token count: (${a} + ${n}×${b})/${1+n} = ${answer}. Equal microbatch weights gave ${(a+b)/2}.`,
      };
    },
  },
  {
    id: 'leak',
    deck: 5,
    title: 'A peek into the future',
    link: workout('0136'),
    build(v) {
      const changed = [3,4,2][v % 3];
      const early = [1,2,0][v % 3];
      return {
        question: `One input at position ${changed} changes. Which observation proves this deterministic decoder leaks future information?`,
        board: [row('original tokens', [4,3,2,1,5]), row('edited tokens', [4,3,2,1,5].map((x,i) => i===changed?9:x))],
        code: 'model.eval()\n# compare full forward passes with the same weights',
        ...choice(`Logits at ${early} change`, `Logits at ${changed} change`, `Logits at ${early} agree`),
        hint: 'A causal output can depend only on tokens up to and including its own position.',
        why: `The prefix through position ${early} is identical, so its logits must agree. A difference there is evidence of a broken mask or another cross-position information leak.`,
      };
    },
  },
  {
    id: 'gradient-check',
    deck: 5,
    title: 'Interrogate a backward pass',
    link: workout('0135'),
    build(v) {
      const [n,m] = [[4,2], [3,4], [5,2]][v % 3];
      const h=0.001;
      return {
        question: 'A model returns a mean loss. Which bug best explains the scale of its analytic gradient?',
        board: [block('batch size',n),block('analytic ∇L · v',n*m)],
        code: `L(θ + εv) = ${(1+h*m).toFixed(3)}\nL(θ − εv) = ${(1-h*m).toFixed(3)}\nε = ${h}`,
        ...choice('Backward summed the batch', 'Gradient sign is reversed', 'Backward detached the graph'),
        hint: 'Compute the central difference by dividing the loss difference by 2ε.',
        why: `The numerical slope is ${m} but the analytic slope is ${n*m}: exactly ${n} times larger and the same sign. Check for a missing division by batch size in backward.`,
      };
    },
  },
];
