import '../style/playground.css';

const TOKENS = [
  { name: 'Coral', rgb: [248, 112, 84], score: 1 },
  { name: 'Mint', rgb: [78, 207, 168], score: 0 },
  { name: 'Iris', rgb: [154, 133, 247], score: -1 }
];

/** One query, three already-scaled attention scores and three RGB value vectors. */
export function mixAttention(scores: number[], allowed: boolean[], temperature: number, shift: number) {
  const logits = scores.map(score => score / temperature + shift);
  const maximum = Math.max(...logits.filter((_, i) => allowed[i]));
  const centered = logits.map((logit, i) => allowed[i] ? logit - maximum : -Infinity);
  const exps = centered.map(Math.exp);
  const total = exps.reduce((sum, value) => sum + value, 0);
  const weights = exps.map(value => total === 0 ? 0 : value / total);
  const rgb = [0, 1, 2].map(channel =>
    weights.reduce((sum, weight, i) => sum + weight * TOKENS[i].rgb[channel], 0)
  );
  const naiveExps = logits.map((logit, i) => allowed[i] ? Math.exp(logit) : 0);
  const naiveTotal = naiveExps.reduce((sum, value) => sum + value, 0);
  const naiveWeights = naiveExps.map(value => value / naiveTotal);
  return { logits, centered, weights, rgb, naiveWeights };
}

type Mix = ReturnType<typeof mixAttention>;

const CHALLENGES: { task: string; solved: (mix: Mix, allowed: boolean[]) => boolean }[] = [
  { task: 'Give Mint at least 80% of the weight.', solved: mix => mix.weights[1] >= 0.8 },
  { task: 'Mask Mint and give Coral and Iris equal weight.',
    solved: (mix, allowed) => !allowed[1] && mix.weights[0] === 0.5 && mix.weights[2] === 0.5 },
  { task: 'Overflow the naïve softmax while keeping a colored mix.',
    solved: mix => mix.naiveWeights.some(Number.isNaN) && mix.weights.some(weight => weight > 0) }
];

function el<K extends keyof HTMLElementTagNameMap>(tag: K, className = '', text = ''): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

function slider(label: string, min: string, max: string, step: string, value: string) {
  const input = el('input');
  input.type = 'range';
  Object.assign(input, { min, max, step, value });
  input.setAttribute('aria-label', label);
  return input;
}

function vector(values: number[], precision = 2): string {
  return '[' + values.map(value => value === -Infinity ? '−∞' : value.toFixed(precision)).join(', ') + ']';
}

export function createPlayground(workouts: readonly { id: string; href: string }[]): HTMLElement {
  const panel = el('section', 'dojo-playground');
  panel.id = 'dojo-playground';
  panel.setAttribute('aria-labelledby', 'dojo-mixer-title');
  panel.setAttribute('data-lm-suppress-shortcuts', '');
  const header = el('header', 'dojo-mixer-header');
  const title = el('h2', '', 'Attention mixer');
  title.id = 'dojo-mixer-title';
  const intro = el('p', '', 'One query, three colors. Raise a token’s score to give its color more of the mix.');
  header.append(title, intro);

  const desk = el('div', 'dojo-mixer-desk');
  const console = el('div', 'dojo-mixer-controls');
  const labels = el('div', 'dojo-mixer-row dojo-mixer-labels');
  labels.setAttribute('aria-hidden', 'true');
  labels.append(el('span', '', 'Token'), el('span', '', 'Score'), el('span', '', 'Weight'));
  console.append(labels);
  const rows = TOKENS.map(({ name, rgb, score }) => {
    const row = el('div', 'dojo-mixer-row');
    const label = el('label', 'dojo-mixer-token');
    const enabled = el('input');
    enabled.type = 'checkbox';
    enabled.checked = true;
    enabled.setAttribute('aria-label', 'Include ' + name);
    row.style.setProperty('--token-color', 'rgb(' + rgb.join(' ') + ')');
    label.append(enabled, el('span', 'dojo-mixer-chip'), name);
    const tuning = el('div', 'dojo-mixer-tuning');
    const control = slider(name + ' score', '-3', '3', '0.25', String(score));
    const value = el('span', 'dojo-mixer-number');
    tuning.append(control, value);
    const weight = el('span', 'dojo-mixer-percent');
    row.append(label, tuning, weight);
    console.append(row);
    return { row, control, enabled, value, weight };
  });

  const temperatureRow = el('div', 'dojo-mixer-temperature');
  const temperatureLabel = el('label', '', 'Temperature');
  const temperature = slider('Temperature', '0.25', '3', '0.25', '1');
  const temperatureValue = el('span', 'dojo-mixer-number');
  temperature.id = 'dojo-mixer-temperature';
  temperatureLabel.htmlFor = temperature.id;
  temperatureRow.append(temperatureLabel, temperature, temperatureValue);
  const stress = el('label', 'dojo-mixer-stress');
  const shift = el('input');
  shift.type = 'checkbox';
  stress.append(shift, 'Add 1000 to every scaled score');
  console.append(temperatureRow, stress);

  const preview = el('div', 'dojo-mixer-preview');
  const print = el('div', 'dojo-mixer-print');
  print.setAttribute('aria-hidden', 'true');
  const ring = el('div', 'dojo-mixer-ring');
  const sample = el('div', 'dojo-mixer-swatch');
  ring.append(sample);
  print.append(ring);
  const readout = el('div', 'dojo-mixer-readout');
  const caption = el('div', 'dojo-mixer-caption');
  const rgb = el('span', 'dojo-mixer-rgb');
  caption.append(el('span', '', 'Mixed value'), rgb);
  const bar = el('div', 'dojo-mixer-bar');
  bar.setAttribute('aria-hidden', 'true');
  const bands = TOKENS.map(token => {
    const band = el('span');
    band.style.backgroundColor = 'rgb(' + token.rgb.join(' ') + ')';
    bar.append(band);
    return band;
  });
  const explanation = el('p', 'dojo-mixer-explanation');
  readout.append(caption, bar, explanation);
  preview.append(print, readout);
  desk.append(console, preview);

  const footer = el('div', 'dojo-mixer-footer');
  const challengeButton = el('button', '', 'Try a mix challenge');
  challengeButton.type = 'button';
  const challenge = el('span', 'dojo-mixer-challenge');
  challenge.setAttribute('role', 'status');
  let challengeIndex = -1;
  const reset = el('button', 'dojo-mixer-reset', 'Reset mix');
  reset.type = 'button';
  footer.append(challengeButton, challenge, reset);

  const inspect = el('details', 'dojo-mixer-inspect');
  const summary = el('summary', '', 'Inspect the tensors');
  const trace = el('dl');
  const data = ['Scaled + shifted scores [1, 3]', 'Allowed keys [1, 3]', 'Centered, masked scores [1, 3]',
    'Naïve softmax [1, 3]', 'Stable softmax [1, 3]', 'Value vectors [3, 3]', 'Weights × values [1, 3]'].map(label => {
    const value = el('dd');
    trace.append(el('dt', '', label), value);
    return value;
  });
  inspect.append(summary, trace);
  const tools = el('div', 'dojo-mixer-tools');
  tools.append(inspect);
  const workout = workouts.find(item => item.id === '0059');
  if (workout) {
    const link = el('a', 'dojo-mixer-link', 'Explore softmax stability · Production #0059 →');
    const url = new URL(workout.href, document.baseURI);
    url.searchParams.set('view', 'production');
    link.href = url.href;
    tools.append(link);
  }

  const render = () => {
    const scores = rows.map(({ control }) => control.valueAsNumber);
    const allowed = rows.map(({ enabled }) => enabled.checked);
    const mix = mixAttention(scores, allowed, temperature.valueAsNumber, shift.checked ? 1000 : 0);
    rows.forEach(({ row, control, value, weight }, i) => {
      row.dataset.masked = String(!allowed[i]);
      control.disabled = !allowed[i];
      value.textContent = String(scores[i]);
      weight.textContent = allowed[i] ? (mix.weights[i] * 100).toFixed(1) + '%' : 'masked';
      bands[i].style.width = (mix.weights[i] * 100) + '%';
    });
    temperatureValue.textContent = temperature.valueAsNumber.toFixed(2);
    let end = 0;
    const arcs = TOKENS.map(({ rgb }, i) => {
      const start = end;
      end += mix.weights[i] * 100;
      return 'rgb(' + rgb.join(' ') + ') ' + start + '% ' + end + '%';
    });
    ring.style.background = end ? 'conic-gradient(' + arcs.join(', ') + ')' : 'transparent';
    sample.style.backgroundColor = 'rgb(' + mix.rgb.join(' ') + ')';
    rgb.textContent = 'RGB ' + vector(mix.rgb, 0);
    if (!allowed.some(Boolean)) {
      explanation.textContent = 'All keys are masked. The empty-row guard returns zero weights and a black output.';
    } else if (shift.checked) {
      explanation.textContent = 'Naïve softmax overflows. Subtracting the row maximum preserves the original weights and color.';
    } else {
      explanation.textContent = 'The output is a weighted average of the three RGB vectors.';
    }
    const vectors = [vector(mix.logits), '[' + allowed.join(', ') + ']', vector(mix.centered),
      vector(mix.naiveWeights, 3), vector(mix.weights, 3),
      '[' + TOKENS.map(token => vector(token.rgb, 0)).join(', ') + ']', vector(mix.rgb)];
    data.forEach((node, i) => { node.textContent = vectors[i]; });
    if (challengeIndex >= 0) {
      const current = CHALLENGES[challengeIndex];
      const solved = current.solved(mix, allowed);
      challenge.dataset.solved = String(solved);
      const message = (solved ? 'Matched! ' : '') + current.task;
      if (challenge.textContent !== message) challenge.textContent = message;
    }
  };

  panel.addEventListener('input', render);
  challengeButton.onclick = () => {
    challengeIndex = (challengeIndex + 1) % CHALLENGES.length;
    challengeButton.textContent = 'Next challenge';
    render();
  };
  reset.onclick = () => {
    rows.forEach(({ control, enabled }, i) => {
      control.value = String(TOKENS[i].score);
      enabled.checked = true;
    });
    temperature.value = '1';
    shift.checked = false;
    render();
  };
  panel.append(header, desk, footer, tools);
  render();
  return panel;
}
