import { expect, test } from '@playwright/test';

test('mix colors, inspect the overflow, and follow the softmax production link', async ({ page }) => {
  await page.goto('lab/');
  const mixer = page.getByRole('region', { name: 'Attention mixer' });
  await expect(mixer).toBeVisible({ timeout: 60_000 });

  const guide = mixer.getByRole('link', { name: /softmax stability/ });
  await expect(guide).toBeVisible();
  const rgb = mixer.locator('.dojo-mixer-rgb');
  const original = await rgb.innerText();
  await mixer.getByRole('checkbox', { name: 'Add 1000 to every scaled score' }).check();
  await expect(rgb).toHaveText(original);
  await expect(mixer).toContainText('Naïve softmax overflows');
  await mixer.getByText('Inspect the tensors', { exact: true }).click();
  await expect(mixer.locator('dt', { hasText: 'Naïve softmax' }).locator('+ dd')).toHaveText('[NaN, NaN, NaN]');

  for (const name of ['Coral', 'Mint', 'Iris']) {
    await mixer.getByRole('checkbox', { name: 'Include ' + name }).uncheck();
    await expect(mixer.getByRole('slider', { name: name + ' score' })).toBeDisabled();
  }
  await expect(rgb).toHaveText('RGB [0, 0, 0]');
  await mixer.getByRole('button', { name: 'Reset mix' }).click();
  await expect(rgb).toHaveText(original);
  await expect(mixer.getByRole('checkbox', { name: 'Add 1000 to every scaled score' })).not.toBeChecked();

  await mixer.getByRole('button', { name: 'Try a mix challenge' }).click();
  await mixer.getByRole('slider', { name: 'Mint score' }).press('End');
  await expect(mixer.getByRole('status')).toHaveText('Matched! Give Mint at least 80% of the weight.');

  await page.setViewportSize({ width: 360, height: 780 });
  await expect(mixer.getByRole('button', { name: 'Next challenge' })).toBeVisible();
  expect(await mixer.evaluate(node => node.scrollWidth <= node.clientWidth)).toBe(true);
  await guide.click();
  await expect(page).toHaveURL(/exercise=0059&view=production/);
});
