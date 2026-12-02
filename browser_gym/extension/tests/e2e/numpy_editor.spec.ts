import { expect, test } from '@playwright/test';
import { answerEditor, replaceAnswer } from './bench';

test('NumPy APIs show signatures and highlight only genuine Python expressions', async ({ page }) => {
  await page.goto('lab/?exercise=0068');
  const editor = answerEditor(page);
  await expect(page.getByRole('button', { name: 'Check baseline', exact: true })).toBeEnabled({ timeout: 60_000 });
  await expect(editor).toHaveAttribute('data-language', 'python');
  await replaceAnswer(page, 'import numpy as np\n# np.linalg.norm\nliteral = "np.linalg.norm"\na = numpy.float64(np.pi)\nnp.linalg.');
  await page.keyboard.type('nor');
  const list = page.locator('.dojo-completion-menu');
  const norm = list.getByRole('option', { name: /^norm/ }).first();
  await expect(norm).toContainText('(x, ord=None, axis=None, keepdims=False)');
  await expect(list.locator('.cm-completionInfo')).toContainText('vector or matrix norms');
  await page.keyboard.press('Tab');
  await expect(editor).toContainText('np.linalg.norm');
  await expect(editor.locator('.dojo-numpy-function', { hasText: /^norm$/ })).toHaveCount(1);
  await expect(editor.locator('.dojo-numpy-namespace', { hasText: /^linalg$/ })).toHaveCount(1);
  await expect(editor.locator('.dojo-numpy-type', { hasText: /^float64$/ })).toHaveCount(1);
  await expect(editor.locator('.dojo-numpy-constant', { hasText: /^pi$/ })).toHaveCount(1);
});
