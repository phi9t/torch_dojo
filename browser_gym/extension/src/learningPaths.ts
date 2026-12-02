import type { HomeWorkout } from './homePage';

interface Route {
  name: string;
  lesson: string;
  lessonLabel: string;
  build: string;
  buildLabel: string;
  production: string;
  productionLabel: string;
}

const ROUTES: Route[] = [
  {
    name: 'Training a classifier', lesson: 'contrastive', lessonLabel: 'Change the temperature',
    build: '0059', buildLabel: 'Compute a stable loss',
    production: '0060', productionLabel: 'Stress-test a classifier update'
  },
  {
    name: 'Detecting objects', lesson: 'iou', lessonLabel: 'Move two boxes',
    build: '0062', buildLabel: 'Compute pairwise overlap',
    production: '0070', productionLabel: 'Inspect anchor matching'
  },
  {
    name: 'Pooling a point cloud', lesson: 'voxel', lessonLabel: 'Move points into voxels',
    build: '0061', buildLabel: 'Accumulate cluster members',
    production: '0066', productionLabel: 'Inspect sparse voxel pooling'
  }
];

/** A short path from a visual intuition to a real production contract. */
export function learningPaths(workouts: readonly HomeWorkout[]): HTMLElement | undefined {
  const byId = new Map(workouts.map(w => [w.id, w]));
  const routes = ROUTES.filter(route => byId.has(route.build) && byId.has(route.production));
  if (!routes.length) return;
  const section = document.createElement('section');
  section.className = 'dojo-routes';
  section.id = 'dojo-learning-paths';
  section.setAttribute('aria-labelledby', 'dojo-routes-heading');
  const header = document.createElement('div');
  header.className = 'dojo-routes-header';
  const title = document.createElement('h2');
  title.id = 'dojo-routes-heading';
  title.textContent = 'Learning paths';
  const picker = document.createElement('select');
  picker.setAttribute('aria-label', 'Choose a learning path');
  for (const route of routes) picker.add(new Option(route.name, route.production));
  const steps = document.createElement('ol');
  steps.className = 'dojo-route-steps';
  function render() {
    const route = routes.find(item => item.production === picker.value)!;
    const build = byId.get(route.build)!;
    const production = byId.get(route.production)!;
    const guide = new URL(production.href, document.baseURI);
    guide.searchParams.set('view', 'production');
    const destinations = [
      ['Play', route.lessonLabel, '../fundamentals/#' + route.lesson],
      ['Implement', route.buildLabel, build.href],
      ['Explore production', route.productionLabel, guide.href]
    ];
    steps.replaceChildren(...destinations.map(([action, label, href]) => {
      const item = document.createElement('li');
      const link = document.createElement('a');
      link.href = href;
      const kind = document.createElement('span');
      kind.textContent = action;
      const name = document.createElement('strong');
      name.textContent = label;
      link.append(kind, name);
      item.append(link);
      return item;
    }));
  }
  picker.onchange = render;
  render();
  header.append(title, picker);
  section.append(header, steps);
  return section;
}
