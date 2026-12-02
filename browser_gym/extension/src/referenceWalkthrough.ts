import { element } from './cases';

export interface ReferenceStep {
  /** One-based start line into the catalog's verbatim solution. */
  start: number;
  title: string;
  note?: string;
}

export class ReferenceWalkthrough {
  readonly node = element('section', 'dojo-production-reference');
  private readonly toggle = element('button', '', 'Reveal reference walkthrough');
  private readonly reader = element('div', 'dojo-production-reader');
  private version = 0;
  private busy = false;
  private locked = true;

  constructor(source: string, steps: ReferenceStep[], hints: string[], recordReveal: () => Promise<void>) {
    this.toggle.type = 'button';
    this.toggle.setAttribute('aria-controls', 'dojo-production-reader');
    this.reader.id = 'dojo-production-reader';
    this.setLocked(true);
    this.reset();
    const note = element('small', '', 'Opening this records a solution reveal for this rep.');
    this.node.append(this.toggle, note, this.reader);
    const lines = source.trimEnd().split('\n');
    const parts = steps.length ? steps : [{ start: 1, title: 'Reference implementation' }];
    const select = element('select', '');
    for (const [index, part] of parts.entries()) select.add(new Option(`${index + 1} · ${part.title}`, String(index)));
    const label = element('label', '', 'Implementation step');
    label.append(select);
    const detail = element('p', '');
    const block = element('pre', 'dojo-production-source');
    block.tabIndex = 0;
    const code = element('code', '');
    block.append(code);
    const next = element('button', '', 'Next step →');
    next.type = 'button';
    const update = () => {
      const index = select.selectedIndex;
      const part = parts[index];
      detail.textContent = part.note ?? '';
      detail.hidden = !part.note;
      code.textContent = lines.slice(part.start - 1, (parts[index + 1]?.start ?? lines.length + 1) - 1).join('\n').trimEnd();
      block.scrollTop = 0;
      block.scrollLeft = 0;
      next.disabled = index === parts.length - 1;
    };
    select.onchange = update;
    next.onclick = () => { select.selectedIndex += 1; update(); };
    this.reader.append(label, detail, block);
    if (parts.length > 1) this.reader.append(next);
    if (hints.length) {
      const notes = element('details', 'dojo-production-notes');
      const list = element('ul', '');
      list.append(...hints.map(hint => element('li', '', hint)));
      notes.append(element('summary', '', 'Implementation hints'), list);
      this.reader.append(notes);
    }
    this.toggle.onclick = async () => {
      if (!this.reader.hidden) {
        this.reset();
        return;
      }
      const version = ++this.version;
      this.busy = true;
      this.setLocked(this.locked);
      try {
        await recordReveal();
        if (version !== this.version) return;
        select.selectedIndex = 0;
        update();
        this.reader.hidden = false;
        this.toggle.textContent = 'Hide reference walkthrough';
        this.toggle.setAttribute('aria-expanded', 'true');
      } catch {
        if (version === this.version) note.textContent = 'Could not record this reveal. Try again once the rep is ready.';
      } finally {
        if (version === this.version) {
          this.busy = false;
          this.setLocked(this.locked);
        }
      }
    };
  }

  setLocked(locked: boolean): void {
    this.locked = locked;
    this.toggle.disabled = locked || this.busy;
  }

  reset(): void {
    this.version++;
    this.busy = false;
    this.reader.hidden = true;
    this.toggle.textContent = 'Reveal reference walkthrough';
    this.toggle.setAttribute('aria-expanded', 'false');
    this.setLocked(this.locked);
  }
}
