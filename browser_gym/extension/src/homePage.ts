import { Widget } from '@lumino/widgets';
import { matchesWorkout, nextUp, sinceLastRep, topicOf, type WorkoutStats } from './home';
import { createPlayground } from './playground';
import { learningPaths } from './learningPaths';
import { formatDuration } from './splits';

export interface HomeWorkout {
  id: string;
  title: string;
  topics: string[];
  stats: WorkoutStats;
  href: string;
}

/** The parts of a workout's standing worth a line; none for a workout never repped. */
function statsLine(stats: WorkoutStats, now: Date): string {
  if (!stats.reps) return '';
  return [
    stats.best !== undefined ? `best ${formatDuration(stats.best)}` : '',
    `${stats.reps} rep${stats.reps === 1 ? '' : 's'}`,
    stats.highest ? `passed ${stats.highest}` : '',
    `last rep ${sinceLastRep(stats.lastRepAt, now)}`
  ].filter(Boolean).join(' · ');
}

/**
 * The practice library: a suggested rep, honest progress, and a searchable
 * catalog grouped by primary concept.
 */
export class HomePage extends Widget {
  constructor(workouts: HomeWorkout[], learningPath: string[], controls: HTMLElement[]) {
    super();
    this.id = 'torch-dojo-home';
    this.title.label = 'Workouts';
    // The gym's own controls (buttons, focus) look the same here as on the Bench.
    this.addClass('dojo-gym-ui');
    this.addClass('dojo-home');
    const now = new Date();
    // JupyterLab's dock panel is already the main landmark; the page is a region named by its heading.
    const page = document.createElement('section');
    page.className = 'dojo-home-page';
    page.setAttribute('aria-labelledby', 'torch-dojo-home-heading');

    const header = document.createElement('header');
    header.className = 'dojo-home-header';
    const brand = document.createElement('div');
    brand.className = 'dojo-eyebrow';
    brand.textContent = 'TORCH DOJO / PRACTICE STUDIO';
    const heading = document.createElement('h1');
    heading.id = 'torch-dojo-home-heading';
    heading.textContent = 'Workouts';
    const tip = document.createElement('p');
    tip.className = 'dojo-home-tip';
    tip.textContent = 'Play a quick fundamentals round, build a Transformer component, or train a tiny decoder.';
    const progress = document.createElement('div');
    progress.className = 'dojo-home-progress';
    const practiced = workouts.filter(workout => workout.stats.reps > 0).length;
    const progressLabel = document.createElement('span');
    progressLabel.textContent = `${practiced} of ${workouts.length} workouts practiced`;
    const meter = document.createElement('progress');
    meter.max = Math.max(1, workouts.length);
    meter.value = practiced;
    meter.setAttribute('aria-label', 'Workouts practiced');
    progress.append(progressLabel, meter);
    const actions = document.createElement('div');
    actions.className = 'dojo-home-controls';
    actions.append(...controls);
    const curriculum = document.createElement('nav');
    curriculum.className = 'dojo-curriculum';
    curriculum.setAttribute('aria-label', 'Transformer practice');
    for (const [label, href] of [
      ['Play the Fundamentals Arcade', '../arcade/'],
      ['Transformer Workshop', '../workshop/'],
      ['MicroGPT Lab', '?exercise=microgpt']
    ]) {
      const link = document.createElement('a');
      link.textContent = label;
      link.href = href;
      curriculum.append(link);
    }
    header.append(brand, heading, tip, curriculum, progress, actions);
    page.append(header);

    const playground = createPlayground(workouts);
    playground.id = 'dojo-playground';
    const paths = learningPaths(workouts);
    const nav = document.createElement('nav');
    nav.className = 'dojo-studio-nav';
    nav.setAttribute('aria-label', 'Practice studio');
    const destinations = [
      ['Playground', playground.id],
      ...(paths ? [['Learning paths', paths.id]] : []),
      ['Practice', 'dojo-practice'],
      ['Workout library', 'dojo-library']
    ];
    for (const [title, id] of destinations) {
      const jump = document.createElement('a');
      jump.textContent = title;
      jump.href = '#' + id;
      // Jupyter owns the URL fragment. Scroll its inner page without navigating its router.
      jump.onclick = event => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        const target = this.node.querySelector<HTMLElement>('#' + id);
        if (!target) return;
        target.tabIndex = -1;
        target.focus({ preventScroll: true });
        target.scrollIntoView({ block: 'start' });
      };
      nav.append(jump);
    }
    page.append(nav, playground);
    if (paths) page.append(paths);

    const featured = document.createElement('div');
    featured.id = 'dojo-practice';
    featured.className = 'dojo-home-featured';
    page.append(featured);
    const suggested = nextUp(workouts.map(workout => ({ ...workout, lastRepAt: workout.stats.lastRepAt })), learningPath);
    if (suggested) {
      const next = document.createElement('section');
      next.className = 'dojo-home-next';
      next.setAttribute('aria-labelledby', 'torch-dojo-next-up');
      const label = document.createElement('h2');
      label.id = 'torch-dojo-next-up';
      label.textContent = 'Next up';
      const link = document.createElement('a');
      link.href = suggested.href;
      link.textContent = `${suggested.id} · ${suggested.title}`;
      const why = document.createElement('p');
      why.textContent = suggested.stats.lastRepAt
        ? `Your last rep was ${sinceLastRep(suggested.stats.lastRepAt, now)}, longer ago than any other workout.`
        : 'You have not done a rep of this one yet.';
      link.className = 'dojo-next-link';
      const footer = document.createElement('span');
      footer.className = 'dojo-next-action';
      footer.textContent = 'Start practice →';
      footer.setAttribute('aria-hidden', 'true');
      next.append(label, link, why, footer);
      // The whole recommendation is a visual card; the real link remains the
      // only navigation target, including for keyboard users.
      featured.append(next);
    }

    const topics = [...new Set(workouts.map(topicOf))];
    const library = document.createElement('section');
    library.id = 'dojo-library';
    library.className = 'dojo-home-library';
    library.setAttribute('aria-labelledby', 'dojo-library-title');
    const libraryTitle = document.createElement('h2');
    libraryTitle.id = 'dojo-library-title';
    libraryTitle.textContent = 'Workout library';
    const toolbar = document.createElement('div');
    toolbar.className = 'dojo-library-toolbar';
    const search = document.createElement('input');
    search.type = 'search';
    search.placeholder = 'Search name, concept, or #';
    search.setAttribute('aria-label', 'Search workout library');
    search.setAttribute('data-lm-suppress-shortcuts', '');
    const category = document.createElement('select');
    category.setAttribute('aria-label', 'Filter by topic');
    for (const topic of ['', ...topics]) {
      const option = document.createElement('option');
      option.value = topic;
      option.textContent = topic ? topic[0].toUpperCase() + topic.slice(1) : 'All topics';
      category.append(option);
    }
    const status = document.createElement('select');
    status.setAttribute('aria-label', 'Filter by practice history');
    for (const [value, label] of [['all', 'All workouts'], ['fresh', 'Not practiced'], ['practiced', 'Practiced']]) {
      const option = document.createElement('option');
      option.value = value;
      option.textContent = label;
      status.append(option);
    }
    const reset = document.createElement('button');
    reset.type = 'button';
    reset.textContent = 'Clear filters';
    const count = document.createElement('p');
    count.className = 'dojo-library-count';
    count.setAttribute('role', 'status');
    const collection = document.createElement('div');
    collection.className = 'dojo-library-grid';
    const empty = document.createElement('p');
    empty.className = 'dojo-library-empty';
    empty.textContent = 'No workouts match. Try another concept or clear the filters.';
    empty.hidden = true;
    toolbar.append(search, category, status, reset);
    library.append(libraryTitle, toolbar, count, collection, empty);
    page.append(library);
    const groups = new Map<string, { section: HTMLElement; heading: HTMLElement; items: Array<{ workout: HomeWorkout; node: HTMLLIElement }> }>();
    for (const topic of topics) {
      const section = document.createElement('section');
      section.className = 'dojo-home-topic';
      const title = document.createElement('h2');
      title.id = `torch-dojo-topic-${topic.replace(/\W+/g, '-')}`;
      title.textContent = topic[0].toUpperCase() + topic.slice(1);
      section.setAttribute('aria-labelledby', title.id);
      const list = document.createElement('ul');
      const items: Array<{ workout: HomeWorkout; node: HTMLLIElement }> = [];
      for (const workout of workouts.filter(item => topicOf(item) === topic)) {
        const item = document.createElement('li');
        const link = document.createElement('a');
        link.href = workout.href;
        link.textContent = `${workout.id} · ${workout.title}`;
        item.dataset.practiced = String(workout.stats.reps > 0);
        item.append(link);
        items.push({ workout, node: item });
        const line = statsLine(workout.stats, now);
        if (line) {
          const stats = document.createElement('span');
          stats.className = 'dojo-home-stats';
          stats.textContent = line;
          item.append(stats);
        }
        list.append(item);
      }
      section.append(title, list);
      groups.set(topic, { section, heading: title, items });
      collection.append(section);
    }
    const filter = () => {
      let total = 0;
      for (const [topic, group] of groups) {
        let visible = 0;
        for (const { workout, node } of group.items) {
          const matches = (!category.value || category.value === topic)
            && matchesWorkout(workout, search.value.replace(/^\s*#/, ''))
            && (status.value === 'all' || (status.value === 'practiced') === (workout.stats.reps > 0));
          node.hidden = !matches;
          if (matches) visible++;
        }
        group.section.hidden = !visible;
        group.heading.dataset.count = String(visible);
        total += visible;
      }
      count.textContent = `${total} of ${workouts.length} workouts · Ctrl/⌘ K to jump`;
      empty.hidden = total !== 0;
      reset.disabled = !search.value && !category.value && status.value === 'all';
    };
    search.addEventListener('input', filter);
    category.addEventListener('change', filter);
    status.addEventListener('change', filter);
    reset.onclick = () => {
      search.value = '';
      category.value = '';
      status.value = 'all';
      filter();
      search.focus();
    };
    filter();
    this.node.append(page);
  }
}
