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

test.describe('Check session', () => {
  test.use({ hasTouch: true, viewport: { width: 320, height: 568 } });

  test('a lost send preserves the draft and cannot reset the countdown', async ({ page }) => {
    const challenge = { id: 'first', type: 'speed_math', prompt: '1 + 1', time_limit_ms: 3000 };
    const session = { session_id: 'ses_first', session_token: 'local-test', total_challenges: 3,
      current_challenge: challenge, remaining_ms: 0 };
    await page.route('**/api/session/start', route => route.fulfill({ json: session }));
    let sends = 0;
    await page.route('**/api/session/answer', route => { sends++; return route.abort(); });
    await page.route('**/api/session/ses_first', route => {
      expect(route.request().headers()['x-session-token']).toBe(session.session_token);
      return route.fulfill({ json: { status: 'in_progress', completed_challenges: 0,
        current_challenge: challenge, remaining_ms: 3000 } });
    });
    await page.goto('/test');
    await page.locator('#start-btn').tap();
    await expect(page.locator('#timer')).toHaveText('Time’s up');
    await page.locator('#answer-input').fill('2');
    await page.locator('#submit-btn').tap();
    await expect(page.locator('#error-title')).toBeFocused();
    await expect(page.locator('#error-message')).toHaveRole('alert');
    await expect(page.locator('#retry-result-btn')).toBeHidden();
    await page.keyboard.press('Tab');
    await expect(page.locator('#check-session-btn')).toBeFocused();
    await page.keyboard.press('Enter');
    await expect(page.locator('#answer-input')).toBeFocused();
    await expect(page.locator('#answer-input')).toHaveValue('2');
    await expect(page.locator('#feedback')).toContainText('still waiting');
    await expect(page.locator('#timer')).toHaveText('Time’s up');
    expect(sends).toBe(1);
  });

  test('committed answers advance or complete without a second send', async ({ page }) => {
    let sends = 0;
    await page.route('**/api/session/answer', async route => {
      sends++;
      expect((await route.fetch()).ok()).toBe(true);
      await route.abort();
    });
    await page.goto('/test');
    await page.locator('#start-btn').tap();
    for (let i = 1; i <= 3; i++) {
      await expect(page.locator('#progress-text')).toHaveText(`Challenge ${i} of 3`);
      await page.locator('#answer-input').fill('unknown');
      await page.locator('#submit-btn').tap();
      await page.locator('#check-session-btn').tap();
      if (i < 3) {
        await expect(page.locator('#answer-input')).toBeFocused();
        await expect(page.locator('#answer-input')).toHaveValue('');
      }
    }
    await expect(page.locator('#result-title')).toBeFocused();
    await expect(page.locator('.miss-reason')).toHaveCount(3);
    expect(sends).toBe(3);
  });

  test('busy stays pending, expiry ends recovery, and a late read cannot replace a new run', async ({ page }) => {
    await page.route('**/api/session/answer', route => route.abort());
    await page.goto('/test');
    const check = page.locator('#check-session-btn');
    let held;
    const waiting = new Promise(resolve => { held = resolve; });
    let reads = 0;
    await page.route('**/api/session/ses_*', route => {
      if (++reads === 1) return route.fulfill({ status: 409, json: { detail: 'Busy' } });
      if (reads === 2) return held(route);
      return route.fulfill({ status: 404, json: { detail: 'Session expired' } });
    });
    await page.locator('#start-btn').tap();
    await page.locator('#submit-btn').tap();
    await check.tap();
    await expect(page.locator('#error-message')).toContainText('Busy');
    await check.tap();
    const route = await waiting;
    await page.locator('#error-restart-btn').tap();
    await page.locator('#start-btn').tap();
    await expect(page.locator('#answer-input')).toBeFocused();
    await route.fulfill({ status: 404, json: { detail: 'Old session expired' } });
    await page.locator('#submit-btn').tap();
    await check.tap();
    await expect(page.locator('#error-message')).toContainText('Session expired');
    await expect(check).toBeHidden();
    await expect(page.locator('#retry-result-btn')).toBeHidden();
  });
});

test('a millisecond and the reason for each miss survive the final summary', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 568 });
  await page.goto('/test');
  await page.evaluate(() => {
    document.documentElement.style.fontSize = '150%';
    displayResult({ verified: false, passed: 1, total: 4, pass_rate: 0.25, results: [
      { passed: true, response_time_ms: 400, details: { time_ok: true } },
      { passed: false, response_time_ms: 401, details: { time_ok: false, correct_answer: true } },
      { passed: false, response_time_ms: 399, details: { time_ok: true, correct_answer: false } },
      { passed: false, response_time_ms: 99999, details: { error: 'Challenge expired' } },
    ].map(row => ({ ...row, challenge_type: 'speed_math', time_limit_ms: 400 })) });
  });
  await expect(page.locator('.result-item .time').first()).toHaveText('400 ms / 400 ms');
  await expect(page.locator('.result-item .time').nth(1)).toHaveText('401 ms / 400 ms');
  await expect(page.locator('.miss-reason')).toHaveText(['Over the time limit', 'Incorrect answer', 'Challenge expired']);
  await expect(page.locator('#result-title')).toHaveAccessibleDescription(/401 ms.*Over the time limit.*Challenge expired/);
  expect(await page.locator('#results-detail').evaluate(e => e.scrollWidth <= e.clientWidth)).toBe(true);
});
