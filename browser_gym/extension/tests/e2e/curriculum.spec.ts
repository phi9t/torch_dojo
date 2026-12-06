import { expect, test } from '@playwright/test';
import { replaceAnswer, runExplorePanel } from './bench';

test('the lightweight entry leads through the workshop to a working decoder', async ({ page }) => {
  await page.goto('./');
  await expect(page).toHaveURL(/\/arcade\/$/);
  await page.locator('a[href="../workshop/"]').first().click();
  await expect(page.getByRole('heading', { name: 'Transformer Workshop' })).toBeVisible();
  for (const id of ['0133', '0134', '0135', '0136', '0137', '0138', '0139', '0140', '0141', '0142', '0143', '0144', '0145', '0146', '0147', '0148']) {
    await expect(page.locator(`article a[href="../lab/?exercise=${id}"]`)).toBeVisible();
    await expect(page.locator(`article a[href="../lab/?exercise=${id}&view=production"]`)).toBeVisible();
  }
  await page.setViewportSize({ width: 375, height: 812 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.getByRole('link', { name: 'Open MicroGPT' }).click();
  await expect(page.getByLabel('Check stage')).toHaveValue('shift', { timeout: 90_000 });
  const description = page.getByRole('button', { name: 'Description', exact: true });
  await expect(description).toHaveAttribute('aria-expanded', 'false');
  await page.setViewportSize({ width: 1280, height: 850 });
  await description.click();
  const explorer = await runExplorePanel(page);
  await expect(explorer).toContainText('After 40 updates', { timeout: 90_000 });
  await expect(explorer.getByRole('img', { name: 'Mean training loss over 40 updates' })).toBeVisible();
  const slider = explorer.getByRole('slider', { name: 'Training update' });
  await slider.press('Home');
  await expect(explorer.locator('[data-step]')).toHaveText('0');
  await expect(explorer.locator('[data-loss]')).toHaveText('1.5021');
  await slider.press('End');
  await expect(explorer.locator('[data-step]')).toHaveText('40');
});

test('a learner can fix a single MicroGPT checkpoint in the fresh worker', async ({ page }) => {
  await page.goto('lab/?exercise=microgpt');
  const check = page.getByRole('button', { name: 'Check shift', exact: true });
  await expect(check).toBeEnabled({ timeout: 90_000 });
  await check.click();
  const status = page.locator('#torch-dojo-gym [role="status"]');
  await expect(status).toContainText('FAILED · source SHA-256', { timeout: 120_000 });
  await replaceAnswer(page, [
    'import numpy as np',
    'def next_token_pairs(tokens, valid):',
    '    return tokens[:, :-1].copy(), np.where(valid[:, :-1] & valid[:, 1:], tokens[:, 1:], -100)'
  ].join('\n'));
  await check.click();
  await expect(status).toContainText('PASSED · source SHA-256', { timeout: 120_000 });
  await expect(status).toContainText('checkpoint_shift');
});
