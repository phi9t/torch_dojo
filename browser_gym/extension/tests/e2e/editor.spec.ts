import { expect, test, type Page } from '@playwright/test';
import { answerEditor, replaceAnswer } from './bench';

async function openReady(page: Page) {
  await page.goto('lab/?exercise=0068');
  await expect(page.getByRole('button', { name: /^Check (?!log)/ })).toBeEnabled({ timeout: 60_000 });
  await expect(page.getByTestId('dojo-kernel-status')).toHaveText('Python · idle', { timeout: 60_000 });
}

async function newLineInAnswer(page: Page) {
  await answerEditor(page).click();
  await page.keyboard.press('ControlOrMeta+End');
  await page.keyboard.press('Enter');
}

const lastLine = async (page: Page) => (await answerEditor(page).innerText()).split('\n').pop();

test('NumPy names complete as you type, and Tab accepts one', async ({ page }) => {
  await openReady(page);
  await newLineInAnswer(page);
  // No cell has run yet: the kernel already has `np` for completion.
  await page.keyboard.type('np.argm', { delay: 50 });
  const suggestions = page.getByRole('listbox');
  await expect(suggestions.getByRole('option', { name: /^argmax/ })).toBeVisible({ timeout: 15_000 });
  await expect(suggestions.getByRole('option', { name: /^argmin/ })).toBeVisible();
  await page.keyboard.press('Tab');
  expect(await lastLine(page)).toBe('np.argmax');
});

test('Emacs mark, word motion, consecutive kills and yank-pop work in the live answer editor', async ({ page }) => {
  await page.addInitScript(() => Object.defineProperty(navigator, 'platform', { value: 'Linux x86_64' }));
  await openReady(page);
  const emacs = page.getByRole('button', { name: 'Emacs keys' });
  await expect(emacs).toHaveAttribute('aria-pressed', 'false');
  const original = 'alpha bravo\nmiddle\ntail';
  await replaceAnswer(page, original);
  await emacs.click();
  await expect(emacs).toHaveAttribute('aria-pressed', 'true');
  const editor = answerEditor(page);
  await editor.click();
  const key = (key: string) => page.keyboard.press(key);
  await key('Control+Home');
  await key('Control+Space');
  await key('Alt+f');
  await key('Alt+w');
  await key('Control+e');
  await key('Control+k'); // newline
  await key('Control+k'); // middle
  await key('Control+k'); // newline
  await expect(page.getByRole('dialog', { name: 'Switch workout' })).toBeHidden();
  await expect.poll(() => editor.innerText()).toBe('alpha bravotail');
  await key('Control+y');
  await expect.poll(() => editor.innerText()).toBe(original);
  await key('Alt+y');
  await expect.poll(() => editor.innerText()).toBe('alpha bravoalphatail');
  await key('Control+Home');
  await key('Control+Space');
  await key('Alt+f');
  await key('Control+w');
  await expect.poll(() => editor.innerText()).toBe(' bravoalphatail');
  await key('Control+y');
  await key('Alt+b');
  await key('Control+Space');
  await key('Alt+f');
  await key('Control+g');
  await page.keyboard.insertText('X'); // the region was canceled at its end
  await expect.poll(() => editor.innerText()).toBe('alphaX bravoalphatail');
  await page.reload();
  await expect(emacs).toHaveAttribute('aria-pressed', 'true', { timeout: 60_000 });
});

test('Mac default preserves Command shortcuts, accepts native Option keys, and remembers an opt-out', async ({ page }) => {
  await page.addInitScript(() => Object.defineProperty(navigator, 'platform', { value: 'MacIntel' }));
  await openReady(page);
  const emacs = page.getByRole('button', { name: 'Emacs keys' });
  await expect(emacs).toHaveAttribute('aria-pressed', 'true');
  const editor = answerEditor(page);
  await editor.click();
  await editor.dispatchEvent('keydown', { key: '>', code: 'Period', altKey: true, shiftKey: true, bubbles: true });
  await page.keyboard.press('Enter');
  await page.keyboard.insertText('np.argm');
  await page.keyboard.press('Control+g');
  await expect(page.getByRole('listbox')).toBeHidden();
  // macOS reports Option+/ as “÷” on a US keyboard.
  await editor.dispatchEvent('keydown', { key: '÷', code: 'Slash', altKey: true, bubbles: true, cancelable: true });
  await expect(page.getByRole('option', { name: /^argmax/ })).toBeVisible({ timeout: 15_000 });
  await page.keyboard.press('Control+g');
  await page.keyboard.press('Meta+k');
  await expect(page.getByRole('dialog', { name: 'Switch workout' })).toBeVisible();
  await page.keyboard.press('Escape');
  await emacs.click();
  await page.reload();
  await expect(emacs).toHaveAttribute('aria-pressed', 'false', { timeout: 60_000 });
});
