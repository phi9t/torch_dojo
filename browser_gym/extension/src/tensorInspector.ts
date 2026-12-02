import type { CheckSample } from './checker';

interface Tensor {
  shape: number[];
  dtype: string;
  strides?: number[];
  values: Array<string | number | boolean>;
}
interface Field {
  label: string;
  actual?: Tensor;
  expected?: Tensor;
  input?: Tensor;
}

function record(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object';
}

/** Decode only complete bounded snapshots; archived preview-only values stay readable as text. */
function tensor(value: Record<string, unknown>): Tensor | undefined {
  if (value.kind !== 'array' || typeof value.dtype !== 'string' || !Array.isArray(value.shape)
    || !value.shape.every(x => Number.isSafeInteger(x) && x >= 0)) return;
  const shape: number[] = value.shape;
  const size = shape.reduce((n, width) => n * width, 1);
  if (size > 256) return;
  const values: Tensor['values'] = [];
  function read(node: unknown, axis: number): boolean {
    if (axis < shape.length) {
      return record(node) && node.kind === 'list' && Array.isArray(node.items) && node.items.length === shape[axis]
        && node.items.every(item => read(item, axis + 1));
    }
    if (typeof node === 'number' || typeof node === 'boolean' || typeof node === 'string') values.push(node);
    else if (record(node) && (node.kind === 'float' || node.kind === 'int') && typeof node.value === 'string') values.push(node.value);
    else return false;
    return true;
  }
  if (!read(value.data, 0) || values.length !== size) return;
  const strides = Array.isArray(value.strides) && value.strides.length === shape.length
    && value.strides.every(Number.isSafeInteger) ? value.strides : undefined;
  return { shape, dtype: value.dtype, strides, values };
}

export function tensorFields(sample: CheckSample): Field[] {
  const fields = new Map<string, Field>();
  function collect(value: unknown, label: string, side: 'actual' | 'expected' | 'input') {
    if (!record(value)) return;
    if (value.kind === 'array') {
      const view = tensor(value);
      if (!view) return;
      const key = (side === 'input' ? 'in:' : 'out:') + label;
      const field = fields.get(key) ?? { label };
      field[side] = view;
      fields.set(key, field);
    } else if ((value.kind === 'tuple' || value.kind === 'list') && Array.isArray(value.items)) {
      value.items.forEach((item, i) => collect(item, label + '[' + i + ']', side));
    } else if (value.kind === 'dict' && record(value.items)) {
      for (const [name, item] of Object.entries(value.items)) collect(item, label + '[' + JSON.stringify(name) + ']', side);
    }
  }
  collect(sample.expected, 'Output', 'expected');
  collect(sample.actual, 'Output', 'actual');
  if (record(sample.args) && Array.isArray(sample.args.items)) {
    sample.args.items.forEach((arg, i) => collect(arg, sample.argument_names?.[i] ?? 'arg ' + i, 'input'));
  }
  if (record(sample.kwargs) && record(sample.kwargs.items)) {
    for (const [name, arg] of Object.entries(sample.kwargs.items)) collect(arg, name, 'input');
  }
  return [...fields.values()];
}

function sameShape(a: Tensor, b: Tensor) {
  return a.shape.length === b.shape.length && a.shape.every((size, i) => b.shape[i] === size);
}

function position(i: number, shape: number[]) {
  const indices = [...shape];
  for (let axis = shape.length - 1; axis >= 0; axis--) {
    indices[axis] = i % shape[axis];
    i = Math.floor(i / shape[axis]);
  }
  return '[' + indices.join(', ') + ']';
}

function metadata(t: Tensor) {
  return 'shape [' + t.shape.join(', ') + '] · ' + t.dtype
    + (t.strides ? ' · byte strides [' + t.strides.join(', ') + ']' : '');
}

export function tensorInspector(sample: CheckSample): HTMLDetailsElement | undefined {
  const fields = tensorFields(sample);
  if (!fields.length) return;
  const details = document.createElement('details');
  details.className = 'dojo-tensor-inspector';
  const summary = document.createElement('summary');
  summary.textContent = 'Inspect tensors';
  details.append(summary);
  details.ontoggle = () => {
    if (!details.open || details.children.length > 1) return;
    const picker = document.createElement('select');
    picker.setAttribute('aria-label', 'Tensor to inspect');
    fields.forEach((f, i) => picker.add(new Option(f.label, String(i))));
    const meta = document.createElement('p');
    const grid = document.createElement('div');
    grid.className = 'dojo-tensor-grid';
    grid.setAttribute('role', 'group');
    grid.setAttribute('aria-label', 'Tensor elements in row-major order');
    const readout = document.createElement('output');
    const note = document.createElement('p');
    const next = document.createElement('button');
    next.type = 'button';
    next.textContent = 'Next difference';
    const render = () => {
      const { actual, expected, input } = fields[Number(picker.value)];
      const shown = input ?? actual ?? expected!;
      meta.textContent = input ? metadata(input)
        : [expected && 'Expected ' + metadata(expected), actual && 'Your output ' + metadata(actual)].filter(Boolean).join('\n');
      const compare = !!(actual && expected && sameShape(actual, expected));
      const changes: number[] = [];
      const buttons = shown.values.map((value, i) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.textContent = String(value);
        btn.setAttribute('aria-label', position(i, shown.shape) + ' ' + String(value));
        if (compare && actual!.values[i] !== expected!.values[i]) {
          changes.push(i);
          btn.dataset.different = 'true';
        }
        btn.tabIndex = -1;
        btn.onclick = () => select(i);
        btn.onkeydown = event => {
          const columns = Math.min(8, shown.shape.at(-1) || 1);
          const target: Record<string, number> = {
            ArrowRight: i + 1, ArrowLeft: i - 1, ArrowDown: i + columns, ArrowUp: i - columns,
            Home: 0, End: buttons.length - 1
          };
          if (!(event.key in target)) return;
          event.preventDefault();
          event.stopPropagation();
          const j = Math.max(0, Math.min(buttons.length - 1, target[event.key]));
          select(j);
          buttons[j].focus();
        };
        return btn;
      });
      let selected: number;
      function select(i: number) {
        if (buttons[selected]) {
          buttons[selected].tabIndex = -1;
          buttons[selected].setAttribute('aria-pressed', 'false');
        }
        selected = i;
        buttons[i].tabIndex = 0;
        buttons[i].setAttribute('aria-pressed', 'true');
        const prefix = position(i, shown.shape) + '  ';
        readout.textContent = compare ? prefix + 'Expected ' + expected!.values[i] + ' · Your output ' + actual!.values[i]
          : prefix + String(shown.values[i]);
      }
      grid.style.setProperty('--tensor-columns', String(Math.min(8, shown.shape.at(-1) || 1)));
      grid.replaceChildren(...buttons);
      note.textContent = compare ? changes.length + ' of ' + shown.values.length + ' values differ exactly. Each verifier applies its own acceptance criteria.'
        : actual && expected ? 'Shapes differ. The grid shows your output.' : '';
      next.hidden = changes.length < 2;
      next.onclick = () => select(changes.find(i => i > selected) ?? changes[0]);
      if (buttons.length) select(changes[0] ?? 0);
      else readout.textContent = 'Empty tensor';
    };
    picker.onchange = render;
    details.append(picker, meta, grid, readout, note, next);
    render();
  };
  return details;
}
