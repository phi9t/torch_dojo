import { test, expect } from '@playwright/test';
import { answerEditor, answerPane, problemPane, replaceAnswer } from './bench';

test('fold panes independently and return from focus to the same draft and layout', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('lab/?exercise=0060');
  await expect(page.getByRole('button', { name: 'Check baseline' })).toBeEnabled({ timeout: 90_000 });
  const sidebar = page.getByRole('complementary', { name: 'Workout' });
  const results = page.getByRole('region', { name: 'Workout results' });
  const paneButton = (name: string) => page.getByRole('button', { name, exact: true });
  const editor = answerEditor(page);
  await replaceAnswer(page, 'import numpy as np\n# focus draft');
  await expect(answerPane(page).locator('.dojo-answer-cell .cm-lineNumbers')).toBeVisible();
  await paneButton('Sidebar').click();
  await expect(sidebar).toBeHidden();
  await expect(problemPane(page)).toBeVisible();
  await paneButton('Description').click();
  await expect(problemPane(page)).toBeHidden();
  await expect(results).toBeVisible();
  await paneButton('Sidebar').click();
  await paneButton('Focus editor').click();
  await expect(sidebar).toBeHidden();
  await expect(results).toBeHidden();
  await expect(editor).toBeFocused();
  const writingArea = (await editor.boundingBox())!;
  expect(writingArea.width).toBeGreaterThan(1350);
  expect(writingArea.y + writingArea.height).toBeGreaterThan(875);
  expect((await answerPane(page).boundingBox())!.width).toBeGreaterThan(1400);
  await page.reload();
  await expect(page.getByRole('button', { name: 'Check baseline' })).toBeEnabled({ timeout: 90_000 });
  await expect(paneButton('Exit focus')).toHaveAttribute('aria-pressed', 'true');
  await paneButton('Exit focus').click();
  await expect(sidebar).toBeVisible();
  await expect(problemPane(page)).toBeHidden();
  await expect(results).toBeVisible();
  await expect(editor).toContainText('# focus draft');
  await paneButton('Description').click();
  await expect(problemPane(page)).toBeVisible();
});

test('a phone opens at the editor and can bring back either left pane', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('lab/?exercise=0060');
  await expect(page.getByRole('button', { name: 'Check baseline' })).toBeEnabled({ timeout: 90_000 });
  const editor = answerEditor(page);
  expect((await editor.boundingBox())!.y).toBeLessThan(320);
  await expect(answerPane(page).getByText('One honest classifier update', { exact: true })).toBeVisible();
  const sidebar = page.getByRole('button', { name: 'Sidebar', exact: true });
  const description = page.getByRole('button', { name: 'Description', exact: true });
  await expect(sidebar).toHaveAttribute('aria-expanded', 'false');
  await expect(description).toHaveAttribute('aria-expanded', 'false');
  await description.click();
  await expect(problemPane(page)).toBeVisible();
  await description.click();
  await sidebar.click();
  await expect(page.getByRole('button', { name: 'Find workout' })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test('asking for help in the brief opens the folded results pane', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('lab/?exercise=0059');
  const hint = page.getByRole('button', { name: 'Show a hint', exact: true });
  await expect(hint).toBeEnabled({ timeout: 90_000 });
  const toggle = page.getByRole('button', { name: 'Results', exact: true });
  const results = page.getByRole('region', { name: 'Workout results' });
  await toggle.click();
  await hint.click();
  await expect(results.getByText('Subtract each row maximum before exponentiating logits.')).toBeVisible();
  await toggle.click();
  await page.getByRole('button', { name: 'See the reference solution' }).click();
  await expect(results.getByRole('button', { name: 'Hide solution', exact: true })).toBeVisible();
  await expect(results.locator('pre').filter({ hasText: 'def softmax_cross_entropy' })).toBeVisible();
});

test('a focused check reports its outcome without unfolding results', async ({ page }) => {
  await page.goto('lab/?exercise=0059');
  await expect(page.getByRole('button', { name: 'Check baseline' })).toBeEnabled({ timeout: 90_000 });
  await page.getByRole('button', { name: 'Focus editor', exact: true }).click();
  await page.keyboard.press('ControlOrMeta+Enter');
  const results = page.getByRole('button', { name: 'Results', exact: true });
  await expect(results).toHaveAccessibleDescription('Baseline check failed.', { timeout: 90_000 });
  await expect(results.getByText('Failed', { exact: true })).toBeVisible();
  await expect(results).toHaveAttribute('aria-expanded', 'false');
  await expect(page.getByRole('button', { name: 'Exit focus' })).toHaveAttribute('aria-pressed', 'true');
  await results.click();
  await expect(page.getByRole('region', { name: 'Workout results' })).toBeVisible();
  await expect(results.getByText('Failed', { exact: true })).toBeHidden();
});
