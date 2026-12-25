const { test, expect } = require('../browser-fixtures');

test.describe('Untimed example', () => {
  test.use({ hasTouch: true, viewport: { width: 320, height: 568 } });

  test('practice stays local and separate from a live screening', async ({ page }, testInfo) => {
    const calls = [];
    page.on('request', request => {
      if (new URL(request.url()).pathname.startsWith('/api/')) calls.push(request);
    });
    await page.goto('/test');
    const toggle = page.locator('#practice summary');
    const input = page.getByLabel('Practice answer');
    const explanation = page.locator('#practice-feedback');
    await toggle.focus();
    await page.keyboard.press('Enter');
    await page.keyboard.press('Tab');
    await expect(input).toBeFocused();
    await input.fill('wrong');
    await input.press('Enter');
    await expect(explanation).toContainText('Try again');
    await input.fill('met');
    await page.getByRole('button', { name: 'Check answer' }).tap();
    await expect(explanation).toContainText('capitals');
    await input.fill('MET');
    await input.press('Enter');
    await expect(explanation).toContainText('Correct.');
    await expect(page.locator('#timer')).toBeHidden();
    await expect(page.locator('#badge')).toBeHidden();
    await toggle.evaluate(e => e.scrollIntoView({ block: 'start', behavior: 'instant' }));
    await expect(explanation).toBeInViewport({ ratio: 1 });
    await page.screenshot({ path: testInfo.outputPath('untimed.png') });
    await toggle.tap();
    await toggle.tap();
    await expect(input).toHaveValue('');
    await expect(explanation).toBeEmpty();
    await toggle.tap();
    const full = page.locator('[data-difficulty="full"]');
    await full.tap();
    await expect(full).toHaveAttribute('aria-pressed', 'true');
    await full.focus();
    await page.keyboard.press('Tab');
    await expect(page.locator('#entity-id')).toBeFocused();
    expect(calls).toHaveLength(0);
    await page.locator('#start-btn').tap();
    await expect(page.locator('#progress-text')).toHaveText('Challenge 1 of 5');
    await expect(page.locator('#answer-input')).toHaveValue('');
    expect(calls).toHaveLength(1);
    expect(calls[0].postDataJSON()).toEqual({ difficulty: 'full', entity_id: null });
  });
});

test('narrow screening starts in view and rejects accidental submissions', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 568 });
  await page.goto('/test');
  await page.locator('#start-btn').click();
  const answer = page.locator('#answer-input');
  await expect(answer).toBeInViewport({ ratio: 1 });
  await expect(page.locator('#timer')).toBeInViewport();
  await expect(page.locator('#challenge-prompt')).toBeInViewport();
  let submissions = 0;
  page.on('request', request => {
    if (request.url().endsWith('/api/session/answer')) submissions++;
  });
  await answer.dispatchEvent('keydown', { key: 'Enter', repeat: true });
  await answer.dispatchEvent('keydown', { key: 'Enter', isComposing: true });
  await answer.fill('x'.repeat(1025));
  await answer.press('Enter');
  await expect(page.locator('#feedback')).toContainText('1,024');
  expect(submissions).toBe(0);
  await answer.fill('1');
  await answer.press('Enter');
  await expect(page.locator('#progress-text')).toHaveText('Challenge 2 of 3');
  expect(submissions).toBe(1);
});

for (const phase of ['answer', 'result']) {
  test(`cancel ignores a late ${phase} response during a new screening`, async ({ page }) => {
    let pending;
    const delayed = new Promise(resolve => { pending = resolve; });
    const path = phase === 'answer' ? '**/api/session/answer' : '**/api/session/*/result';
    await page.route(path, route => pending(route), { times: 1 });
    await page.goto('/test');
    await page.locator('#start-btn').click();
    for (let n = 0; n < (phase === 'answer' ? 1 : 3); n++) {
      await page.locator('#submit-btn').click();
    }
    const route = await delayed;
    await page.locator('#cancel-screening-btn').click();
    await page.locator('[data-difficulty="full"]').click();
    await page.locator('#start-btn').click();
    await expect(page.locator('#progress-text')).toHaveText('Challenge 1 of 5');
    const prompt = await page.locator('#challenge-prompt').textContent();
    const done = page.waitForEvent('requestfinished', req => req.url() === route.request().url());
    if (phase === 'answer') {
      await route.fulfill({ json: { result: { passed: false }, session_complete: false,
        next_challenge: { type: 'old', prompt: 'Cancelled challenge', time_limit_ms: 500 } } });
    } else {
      await route.fulfill({ status: 503, json: { detail: 'Old result unavailable' } });
    }
    await done;
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    await expect(page.locator('#challenge-screen')).toBeVisible();
    await expect(page.locator('#challenge-prompt')).toHaveText(prompt);
    await expect(page.locator('#progress-text')).toHaveText('Challenge 1 of 5');
    await expect(page.locator('#answer-input')).toBeFocused();
  });
}

test('a server that never replies ends in a clear error, not an endless spinner', async ({ page }) => {
  await page.clock.install();
  await page.route('**/api/session/start', () => {});
  await page.goto('/test');
  await page.locator('#start-btn').click();
  await expect(page.locator('#start-btn')).toBeDisabled();
  await page.clock.fastForward(15_000);
  await expect(page.getByRole('alert')).toContainText('did not reply within 15 seconds');
  await page.locator('#error-restart-btn').click();
  await expect(page.locator('#start-btn')).toBeEnabled();
});

test('starting over works while a result retry is still waiting', async ({ page }) => {
  let reads = 0;
  await page.route('**/api/session/*/result', async route => {
    reads++;
    if (reads === 1) await route.fulfill({ status: 503, json: { detail: 'Result temporarily unavailable' } });
  });
  await page.goto('/test');
  await page.locator('#start-btn').click();
  for (let i = 0; i < 3; i++) {
    await page.locator('#submit-btn').click();
    if (i < 2) await expect(page.locator('#progress-bar')).toHaveAttribute('aria-valuenow', String(i + 1));
  }
  await page.locator('#retry-result-btn').click();
  await expect(page.locator('#retry-result-btn')).toBeDisabled();
  await page.locator('#error-restart-btn').click();
  await expect(page.locator('#start-screen')).toHaveClass(/active/);
  expect(reads).toBe(2);
});
