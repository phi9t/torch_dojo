import { challenges, decks } from './challenges.mjs';

const byId = new Map(challenges.map(item => [item.id, item]));
const trail = ['broadcast', 'next-token', 'scatter', 'visible-keys', 'uniform-loss', 'shared-gradient',
  'gather', 'transpose', 'stable-softmax', 'bias-gradient', 'packed-mask', 'leak', 'matmul',
  'last-token', 'token-mean', 'softmax-backward', 'mean-of-means', 'gradient-check'];
const deckSymbols = ['⊞', '↳', 'Σ', '∇', '◩', '⌖'];
const $ = id => document.getElementById(id);
const progressKey = 'torch-dojo-arcade-v1';
const themeKey = 'torch-dojo-theme';
function read(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}
function write(key, value) {
  try { localStorage.setItem(key, value); } catch { return; }
}
function savedProgress() {
  try {
    const saved = JSON.parse(read(progressKey));
    return new Set(Array.isArray(saved) ? saved.filter(id => byId.has(id)) : []);
  } catch { return new Set(); }
}
const solved = savedProgress();
const scheme = matchMedia('(prefers-color-scheme: dark)');
function applyTheme() {
  const pref = read(themeKey);
  document.documentElement.dataset.theme = ['dark', 'light'].includes(pref) ? pref : (scheme.matches ? 'dark' : 'light');
}
applyTheme();
scheme.addEventListener('change', applyTheme);
$('theme').onclick = () => {
  const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = next;
  write(themeKey, next);
};

let current, variant, task, finished;
let selection = new Set();
const entryLinks = new Map();
const summaries = [];
function element(tag, className, value) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (value !== undefined) node.textContent = value;
  return node;
}
function urlFor(id, v = 0) {
  const url = new URL(location.href);
  url.hash = '';
  url.searchParams.set('challenge', id);
  if (v) url.searchParams.set('v', String(v));
  else url.searchParams.delete('v');
  return url;
}
function buildShelf() {
  decks.forEach((name, i) => {
    const group = element('details');
    const summary = element('summary');
    const icon = element('span', 'deck-icon', deckSymbols[i]);
    icon.setAttribute('aria-hidden', 'true');
    const count = element('span', 'deck-count');
    summary.append(icon, document.createTextNode(name), count);
    const list = element('div', 'deck-list');
    const entries = challenges.filter(item => item.deck === i);
    for (const item of entries) {
      const link = element('a');
      link.href = urlFor(item.id);
      const marker = element('span', 'deck-marker');
      marker.setAttribute('aria-hidden', 'true');
      link.append(marker, document.createTextNode(item.title));
      link.addEventListener('click', event => {
        if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        navigate(item.id, 0);
      });
      entryLinks.set(item.id, { link, marker });
      list.append(link);
    }
    group.append(summary, list);
    $('decks').append(group);
    summaries.push({ group, count, entries });
  });
}
function updateShelf() {
  $('score').textContent = `${solved.size} / ${challenges.length} solved`;
  $('progress').max = challenges.length;
  $('progress').value = solved.size;
  for (const { group, entries, count } of summaries) {
    count.textContent = `${entries.filter(item => solved.has(item.id)).length}/${entries.length}`;
    if (entries.includes(current)) group.open = true;
    for (const item of entries) {
      const { link, marker } = entryLinks.get(item.id);
      if (item === current) link.setAttribute('aria-current', 'true');
      else link.removeAttribute('aria-current');
      link.setAttribute('aria-label', item.title + (solved.has(item.id) ? ', solved' : ''));
      marker.textContent = solved.has(item.id) ? '✓' : (item === current ? '▸' : '·');
    }
  }
}
function drawBoard(showResult = false) {
  const board = $('board');
  board.replaceChildren();
  let index = 0;
  const parts = showResult && task.result ? [...task.board, '=', task.result] : task.board;
  for (const part of parts) {
    if (typeof part === 'string') {
      board.append(element('span', 'operator', part));
      continue;
    }
    const classes = ['', 'second', 'third'];
    const fig = element('figure', `operand ${classes[index++ % 3]}`);
    if (part === task.result) fig.classList.add('result');
    const caption = element('figcaption', '', part.label);
    const tiles = element('div', 'tiles');
    tiles.style.setProperty('--cols', part.rows[0].length);
    tiles.setAttribute('role', 'img');
    tiles.setAttribute('aria-label', part.rows.map(row => row.join(', ')).join(' / '));
    for (const row of part.rows) for (const value of row) tiles.append(element('span', 'tile', value));
    fig.append(caption, tiles);
    board.append(fig);
  }
  $('code').textContent = task.code;
}
function feedback(state, title, explanation) {
  const panel = $('feedback');
  panel.dataset.state = state;
  panel.replaceChildren(element('strong', '', title), document.createTextNode(explanation));
}
function closeRound(correct) {
  finished = true;
  if (task.result) drawBoard(true);
  if (correct) {
    for (const id of savedProgress()) solved.add(id);
    solved.add(current.id);
    write(progressKey, JSON.stringify(Array.from(solved)));
    updateShelf();
  }
  for (const control of $('answers').querySelectorAll('button,input')) control.setAttribute('aria-disabled', 'true');
  const field = $('estimate');
  if (field) field.readOnly = true;
  $('next').textContent = trail.indexOf(current.id) === trail.length - 1 ? 'Play another round →' : 'Next challenge →';
  $('next').classList.remove('secondary');
}
function check(correct, button) {
  if (finished) return;
  if (correct) {
    if (button) button.dataset.correct = '';
    closeRound(true);
    feedback('solved', solved.size === challenges.length ? 'Solved · full shelf cleared!' : 'Solved!', task.why);
  } else {
    if (button) button.dataset.wrong = '';
    feedback('retry', 'Try again', task.hint);
    const reveal = element('button', 'reveal', 'Show solution');
    reveal.type = 'button';
    reveal.onclick = () => {
      const answer = Array.isArray(task.answer) ? task.answer.join(', ') : Number.isFinite(task.answer) ? Number(task.answer.toFixed(6)) : task.answer;
      feedback('solution', `Answer · ${answer}`, task.why);
      closeRound(false);
      $('next').focus({ preventScroll: true });
    };
    $('feedback').append(reveal);
  }
}
function parseNumber(value) {
  const parts = value.trim().split('/').map(p => p.trim());
  if (parts.length > 2 || parts.some(p => !/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(p))) return NaN;
  return Number(parts[0]) / (parts.length === 2 ? Number(parts[1]) : 1);
}
function drawAnswers() {
  const container = $('answers');
  container.replaceChildren();
  if (task.mode === 'choice') {
    const box = element('div', 'choices');
    const options = [...task.options];
    const seed = (challenges.indexOf(current) + 1) * 17 + variant;
    const shift = 1 + seed % (options.length - 1);
    const ordered = options.slice(shift).concat(options.slice(0, shift));
    if (seed % 2) ordered.reverse();
    ordered.forEach((value, i) => {
      const button = element('button');
      button.type = 'button';
      button.setAttribute('aria-label', value);
      const key = element('span', 'choice-key', String.fromCharCode(65 + i));
      key.setAttribute('aria-hidden', 'true');
      button.append(key, document.createTextNode(value));
      button.onclick = () => check(value === task.answer, button);
      box.append(button);
    });
    container.append(box);
  } else {
    const numeric = task.mode === 'number';
    const label = element(numeric ? 'label' : 'p', 'answer-label',
      numeric ? 'Your prediction · decimal or fraction (round to 3 decimal places)' : 'Choose all visible key positions');
    const row = element('div', numeric ? 'input-row' : 'key-row');
    if (numeric) {
      const input = element('input', 'number-input');
      input.id = 'estimate';
      input.type = 'text';
      input.placeholder = 'Enter a value';
      input.autocomplete = 'off';
      input.spellcheck = false;
      input.required = true;
      label.htmlFor = input.id;
      row.append(input);
    } else {
      row.setAttribute('role', 'group');
      row.setAttribute('aria-label', 'Key positions');
      for (const value of task.options) {
        const key = element('button', 'key', value);
        key.type = 'button';
        key.setAttribute('aria-pressed', 'false');
        key.onclick = () => {
          if (finished) return;
          if (selection.has(value)) selection.delete(value);
          else selection.add(value);
          key.setAttribute('aria-pressed', String(selection.has(value)));
        };
        row.append(key);
      }
    }
    const submit = element('button', 'check', numeric ? 'Check value' : 'Check keys');
    submit.type = 'submit';
    row.append(submit);
    container.append(label, row);
  }
}
$('answer-form').onsubmit = event => {
  event.preventDefault();
  if (finished) return;
  if (task.mode === 'number') {
    const guess = parseNumber($('estimate').value);
    if (!Number.isFinite(guess)) {
      feedback('retry', 'Enter a number', 'Use a decimal or a fraction with a nonzero denominator.');
      return;
    }
    check(Math.abs(guess - task.answer) <= 0.000500001);
  } else if (task.mode === 'set') {
    check(selection.size === task.answer.length && task.answer.every(value => selection.has(value)));
  }
};
function render(focus = false) {
  const params = new URLSearchParams(location.search);
  current = byId.get(params.get('challenge')) ?? byId.get(trail[0]);
  const requested = Number(params.get('v'));
  variant = Number.isSafeInteger(requested) && requested >= 0 && requested < 100000 ? requested : 0;
  task = current.build(variant);
  finished = false;
  selection = new Set();
  $('topic').textContent = decks[current.deck];
  $('challenge-title').textContent = current.title;
  $('prompt').textContent = task.question;
  $('feedback').replaceChildren();
  $('next').textContent = 'Skip to next →';
  $('next').classList.add('secondary');
  const related = $('related');
  related.href = current.link;
  related.textContent = current.link.includes('workshop') ? 'Build it in the Workshop ↗' :
    current.link.includes('fundamentals') ? 'Explore the mask visualizer ↗' :
    current.link.includes('microgpt') ? 'Explore MicroGPT ↗' : 'Open related workout ↗';
  drawBoard();
  drawAnswers();
  updateShelf();
  if (focus) {
    $('challenge-title').focus({ preventScroll: true });
    $('round').scrollIntoView({ block: 'nearest' });
  }
}
function navigate(id, v, replace = false) {
  const url = urlFor(id, v);
  if (url.href !== location.href) history[replace ? 'replaceState' : 'pushState'](null, '', url);
  render(true);
}
$('variant').onclick = () => navigate(current.id, (variant + 1) % 100000, true);
$('next').onclick = () => {
  const next = (trail.indexOf(current.id) + 1) % trail.length;
  navigate(trail[next], next === 0 ? variant + 1 : 0);
};
window.addEventListener('popstate', () => render(true));
buildShelf();
render();
