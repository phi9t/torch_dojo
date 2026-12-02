const { chromium, expect } = require('@playwright/test');
const assert = require('node:assert/strict');

(async () => {
  const target = process.argv[2] || 'http://localhost:8765/site/arcade/';
  const executablePath = process.env.DOJO_CHROME_PATH || process.env.DOJO_BROWSER_EXECUTABLE;
  const browser = await chromium.launch({ ...(executablePath ? { executablePath } : {}), args: ['--no-sandbox'] });
  try {
    const page = await browser.newPage({ viewport: { width: 1360, height: 920 } });
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('response', r => { if (r.status() >= 400) errors.push(`${r.status()} ${r.url()}`); });
    const button = name => page.getByRole('button', { name, exact: true });
    const choose = name => button(name).click();
    const visit = async (id, v = 0) => {
      const url = new URL(target);
      url.searchParams.set('challenge', id);
      url.searchParams.set('v', v);
      await page.goto(url.href);
      await expect(page.locator('#challenge-title')).not.toHaveText('');
    };
    await page.goto(target);
    await expect(page.getByRole('heading', { name: 'When a column meets a row' })).toBeVisible();
    await choose('Shape mismatch');
    await expect(page.locator('#feedback')).toContainText('Try again');
    await button('(3, 4)').focus();
    await page.keyboard.press('Enter');
    await expect(page.locator('#feedback')).toContainText('Each of the 3 entries');
    await expect(page.locator('.result .tile')).toHaveText(['11', '21', '31', '41', '12', '22', '32', '42', '13', '23', '33', '43']);
    await expect(page.locator('#score')).toHaveText('1 / 18 solved');
    await choose('New example');
    await expect(page.locator('#feedback')).toBeEmpty();
    await choose('(2, 3)');
    await expect(page.locator('#score')).toHaveText('1 / 18 solved');
    await page.reload();
    await expect(page.locator('#score')).toHaveText('1 / 18 solved');
    await page.locator('#next').click();
    await expect(page.locator('#challenge-title')).toHaveText('Shift the target');
    await choose('fox');
    await expect(page.locator('#feedback')).toContainText('Position 0');
    await page.goBack();
    await expect(page.locator('#challenge-title')).toHaveText('When a column meets a row');
    await expect(page.locator('#feedback')).toBeEmpty();

    await visit('token-mean', 1);
    await page.locator('#estimate').fill('1/0');
    await page.locator('#estimate').press('Enter');
    await expect(page.locator('#feedback')).toContainText('nonzero denominator');
    await page.locator('#estimate').fill('16/3');
    await page.locator('#estimate').press('Enter');
    await expect(page.locator('#feedback')).toContainText('Solved!');

    await visit('visible-keys');
    await choose('0');
    await choose('Check keys');
    await expect(page.locator('#feedback')).toContainText('Try again');
    await choose('2');
    await choose('3');
    await choose('Check keys');
    await expect(page.locator('#feedback')).toContainText('Visible key positions are 0, 2, 3');
    await visit('packed-mask');
    await choose('Check keys');
    await choose('Show solution');
    await expect(page.locator('#feedback')).toContainText('Answer · 2, 3');
    await expect(page.locator('#score')).toHaveText('4 / 18 solved');
    await expect(page.locator('#related')).toHaveAttribute('href', '../lab/?exercise=0134');

    const ids = await page.locator('.deck-list a').evaluateAll(links => links.map(link => new URL(link.href).searchParams.get('challenge')));
    assert.equal(new Set(ids).size, 18);
    for (const width of [320, 390, 768, 1440]) {
      await page.setViewportSize({ width, height: 900 });
      for (const id of ids) {
        await visit(id, 1);
        const sizes = await page.evaluate(() => [document.documentElement.scrollWidth, window.innerWidth]);
        assert.ok(sizes[0] <= sizes[1], `${id} overflows the ${width}px viewport (${sizes[0]}px)`);
      }
    }
    await page.locator('summary').filter({ hasText: 'Tensor shapes' }).click();
    await page.getByRole('link', { name: 'The disappearing dimension', exact: true }).click();
    await expect(page.locator('#challenge-title')).toBeFocused();
    const before = await page.locator('html').getAttribute('data-theme');
    await choose('Switch color theme');
    const after = await page.locator('html').getAttribute('data-theme');
    assert.notEqual(after, before);
    await page.reload();
    await expect(page.locator('html')).toHaveAttribute('data-theme', after);
    assert.deepEqual(errors, []);
    console.log('Arcade passed: three answer modes, replay, progress, reveal, navigation, 18 challenges at four widths, and theme.');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
