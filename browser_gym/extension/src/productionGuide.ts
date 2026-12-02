import { element } from './cases';
import '../style/productionGuide.css';
import { ReferenceWalkthrough, type ReferenceStep } from './referenceWalkthrough';

export interface ProductionCase {
  title: string;
  input: string;
  question: string;
  choices: string[];
  answer: number;
  why: string;
  /** Suffix of the matching canonical verify_production_ function. */
  verifier: string;
}

interface Verifier {
  name: string;
  source: string;
}

function button(text: string, action: () => void, cls = ''): HTMLButtonElement {
  const node = element('button', cls, text);
  node.type = 'button';
  node.onclick = action;
  return node;
}

/** A read-only, kernel-free walkthrough. Only the explicit stage button changes the bench. */
export class ProductionGuide {
  readonly trigger = button('Explore production', () => this.show(), 'dojo-production-trigger');
  private readonly stageButton: HTMLButtonElement;
  readonly reference?: ReferenceWalkthrough;
  private readonly dialog = element('dialog', 'dojo-production-guide dojo-gym-ui');
  private readonly checks = element('details', 'dojo-production-checks');
  private readonly checksSummary = element('summary', '', 'Inspect production checks');
  private readonly checksBody = element('div', 'dojo-production-checks-body');

  constructor(id: string, title: string, private readonly scenario: ProductionCase | undefined,
    solution: { source: string; steps: ReferenceStep[]; hints: string[]; recordReveal: () => Promise<void> },
    selectStage: () => void) {
    this.trigger.setAttribute('aria-haspopup', 'dialog');
    this.trigger.setAttribute('aria-controls', 'dojo-production-guide');
    this.dialog.id = 'dojo-production-guide';
    this.dialog.setAttribute('aria-labelledby', 'dojo-production-heading');
    this.dialog.setAttribute('data-lm-suppress-shortcuts', '');
    const header = element('header', 'dojo-production-head');
    const heading = element('h2', '', 'Production guide');
    heading.id = 'dojo-production-heading';
    const close = button('×', () => this.dialog.close(), 'dojo-production-close');
    close.setAttribute('aria-label', 'Close production guide');
    header.append(element('p', 'dojo-production-context', `#${id} · ${title}`), heading, close);

    const body = element('div', 'dojo-production-body');
    if (scenario) body.append(this.prediction(scenario));
    this.checksBody.textContent = 'Loading the checker…';
    this.checks.append(this.checksSummary, this.checksBody);
    this.checks.open = !scenario;
    body.append(this.checks);
    if (solution.source) {
      this.reference = new ReferenceWalkthrough(solution.source, solution.steps, solution.hints, solution.recordReveal);
      body.append(this.reference.node);
      this.dialog.addEventListener('close', () => this.reference?.reset());
    }

    const footer = element('footer', 'dojo-production-foot');
    this.stageButton = button('Practice this stage', () => {
      this.dialog.close();
      selectStage();
    }, 'dojo-primary-button');
    footer.append(element('p', '', 'The production check runs baseline and follow-up checks too.'), this.stageButton);
    this.dialog.append(header, body, footer);
    document.body.append(this.dialog);
  }

  setLocked(locked: boolean): void {
    this.stageButton.disabled = locked;
    this.reference?.setLocked(locked);
  }

  show(): void {
    if (!this.dialog.open) this.dialog.showModal();
  }

  setVerifiers(bundle?: Verifier[]): void {
    const checks = bundle?.filter(check => check.name.startsWith('verify_production_')) ?? [];
    if (!checks.length) {
      this.checksBody.textContent = 'Checker source is unavailable. Reload the workout to try again.';
      return;
    }
    this.checksSummary.textContent = `Inspect ${checks.length} production check${checks.length === 1 ? '' : 's'}`;
    const label = element('label', '', 'Read a check');
    const select = element('select', '');
    for (const check of checks) {
      const name = check.name.slice('verify_production_'.length).replace(/_/g, ' ');
      select.add(new Option(name[0].toUpperCase() + name.slice(1), check.name));
    }
    const featured = checks.find(check => check.name === `verify_production_${this.scenario?.verifier}`);
    if (featured) select.value = featured.name;
    const source = element('pre', 'dojo-production-source');
    source.tabIndex = 0;
    const code = element('code', '');
    source.append(code);
    const update = () => { code.textContent = checks[select.selectedIndex].source; };
    select.onchange = update;
    update();
    label.append(select);
    this.checksBody.replaceChildren(label, source);
  }

  private prediction(scenario: ProductionCase): HTMLElement {
    const section = element('section', 'dojo-production-prediction');
    const prompt = element('h3', '', scenario.title);
    const input = element('pre', 'dojo-production-input', scenario.input);
    const choices = element('fieldset', 'dojo-production-choices');
    choices.append(element('legend', '', scenario.question));
    const feedback = element('p', 'dojo-production-feedback');
    feedback.setAttribute('aria-live', 'polite');
    const options = scenario.choices.map((choice, index) => {
      const option = button(choice, () => {
        for (const item of options) item.setAttribute('aria-pressed', String(item === option));
        const correct = scenario.answer === index;
        feedback.dataset.correct = String(correct);
        feedback.replaceChildren(element('strong', '', correct ? 'Exactly. ' : `Expected: ${scenario.choices[scenario.answer]}. `), scenario.why);
      });
      option.setAttribute('aria-pressed', 'false');
      return option;
    });
    choices.append(...options);
    section.append(prompt, input, choices, feedback);
    return section;
  }
}
