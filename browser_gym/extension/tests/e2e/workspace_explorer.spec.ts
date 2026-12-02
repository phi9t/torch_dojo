import { expect, test } from '@playwright/test';
import { answerEditor, problemPane, replaceAnswer } from './bench';

test('a learning path connects a visual lesson, a workout and its production destination', async ({ page }) => {
  await page.goto('lab/');
  const route = page.getByRole('region', { name: 'Learning paths' });
  await route.getByLabel('Choose a learning path').selectOption('0070', { timeout: 60_000 });
  await expect(route.getByRole('link', { name: /Move two boxes/ })).toHaveAttribute('href', '../fundamentals/#iou');
  await expect(route.getByRole('link', { name: /Compute pairwise overlap/ })).toHaveAttribute('href', /exercise=0062$/);
  await route.getByRole('link', { name: /Inspect anchor matching/ }).click();
  await expect(page.getByRole('dialog', { name: 'Production guide' })).toBeVisible({ timeout: 60_000 });
  await expect(page.getByRole('combobox', { name: 'Check stage', includeHidden: true })).toHaveValue('baseline');
});

test('pane sizes change by keyboard and pointer, survive reload and preserve the editor', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('lab/?exercise=0059');
  const horizontal = page.getByRole('separator', { name: 'Resize problem and answer' });
  const vertical = page.getByRole('separator', { name: 'Resize editor and results' });
  const results = page.getByRole('region', { name: 'Workout results' });
  await expect(page.getByRole('button', { name: 'Check baseline' })).toBeEnabled({ timeout: 60_000 });
  await replaceAnswer(page, '# workspace draft');
  const widthSetting = Number(await horizontal.getAttribute('aria-valuenow'));
  const before = (await problemPane(page).boundingBox())!;
  await horizontal.press('ArrowRight');
  expect((await problemPane(page).boundingBox())!.width).toBeGreaterThan(before.width + 20);
  const split = (await vertical.boundingBox())!;
  const resultHeight = (await results.boundingBox())!.height;
  await page.mouse.move(split.x + split.width / 2, split.y + 6);
  await page.mouse.down();
  await page.mouse.move(split.x + split.width / 2, split.y - 50, { steps: 4 });
  await page.mouse.up();
  expect((await results.boundingBox())!.height).toBeGreaterThan(resultHeight + 25);
  const heightSetting = await vertical.getAttribute('aria-valuenow');
  await expect(answerEditor(page)).toContainText('# workspace draft');
  await page.reload();
  await expect(page.getByRole('button', { name: 'Check baseline' })).toBeEnabled({ timeout: 60_000 });
  await expect(answerEditor(page)).toContainText('# workspace draft', { timeout: 60_000 });
  await expect(horizontal).toHaveAttribute('aria-valuenow', String(widthSetting + 5));
  await expect(vertical).toHaveAttribute('aria-valuenow', heightSetting!);
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(horizontal).toBeHidden();
  await expect(vertical).toBeVisible();
});

test('a failed gradient can be explored by coordinate in a captured checker sample', async ({ page }) => {
  await page.goto('lab/?exercise=0059');
  const check = page.getByRole('button', { name: 'Check baseline' });
  await expect(check).toBeEnabled({ timeout: 60_000 });
  await replaceAnswer(page, 'import numpy as np\ndef softmax_cross_entropy(logits, targets, ignore_index=-100):\n    return 0.0, np.zeros_like(logits)\n');
  await check.click();
  const sample = page.getByRole('region', { name: 'The failing example' });
  await sample.getByText('Inspect tensors', { exact: true }).click({ timeout: 120_000 });
  await expect(sample).toContainText('2 of 2 values differ exactly');
  await expect(sample.locator('output')).toHaveText('[0, 0]  Expected 0.5 · Your output 0');
  await sample.getByRole('button', { name: 'Next difference' }).click();
  await expect(sample.locator('output')).toHaveText('[0, 1]  Expected -0.5 · Your output 0');
  await sample.getByLabel('Tensor to inspect').selectOption({ label: 'logits' });
  await expect(sample).toContainText('shape [1, 2] · float64 · byte strides [16, 8]');
});
