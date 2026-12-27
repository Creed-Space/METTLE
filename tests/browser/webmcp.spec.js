const { test, expect } = require('../browser-fixtures');

// No shipping browser exposes navigator.modelContext by default, so stand in for
// the host: keep each registered tool and call it the way a host would.
test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    window.hostTools = {};
    Object.defineProperty(navigator, 'modelContext', {
      value: {
        registerTool(tool) {
          window.hostTools[tool.name] = tool;
          return { unregister() { delete window.hostTools[tool.name]; } };
        },
      },
    });
  });
});

const call = (page, name, input) => page.evaluate(async ([name, input]) => {
  const reply = await window.hostTools[name].execute(input);
  return { isError: Boolean(reply.isError), text: reply.content[0].text };
}, [name, input]);

test('browser tools run a whole screening without revealing the session token', async ({ page }) => {
  const tokens = [];
  page.on('request', request => {
    const token = request.headers()['x-session-token'];
    if (token) tokens.push(token);
  });
  await page.goto('/test');
  expect(await page.evaluate(() => Object.keys(window.hostTools))).toEqual([
    'mettle_start_verification', 'mettle_answer_challenge', 'mettle_get_result', 'mettle_verify_badge',
  ]);
  // Reading a result can issue the badge, so a host must not treat it as a pure read.
  expect(await page.evaluate(() => Object.values(window.hostTools).map(tool => tool.title))).toEqual([
    'Start a quick screening', 'Submit a challenge answer', 'Review a quick screening', 'Check a signed badge',
  ]);
  expect(await page.evaluate(() => window.hostTools.mettle_get_result.annotations.readOnlyHint)).toBe(false);

  const replies = [await call(page, 'mettle_start_verification', { difficulty: 'basic' })];
  const started = JSON.parse(replies[0].text);
  let challenge = started.current_challenge;
  for (let left = started.total_challenges; left > 0; left--) {
    const reply = await call(page, 'mettle_answer_challenge', {
      session_id: started.session_id, challenge_id: challenge.id, answer: 'not the answer',
    });
    replies.push(reply);
    const step = JSON.parse(reply.text);
    expect(step.result.passed).toBe(false);
    expect(step.session_complete).toBe(left === 1);
    challenge = step.next_challenge;
  }
  replies.push(await call(page, 'mettle_get_result', { session_id: started.session_id }));
  expect(JSON.parse(replies.at(-1).text)).toMatchObject({ verified: false, tier: 'none', badge: null });

  expect(new Set(tokens).size).toBe(1);
  for (const reply of replies) {
    expect(reply.isError).toBe(false);
    expect(reply.text).not.toContain(tokens[0]);
    expect(reply.text).not.toContain('expected');
  }
});

test('a hung answer says it may already be recorded', async ({ page }) => {
  await page.clock.install();
  await page.goto('/test');
  const started = JSON.parse((await call(page, 'mettle_start_verification', { difficulty: 'basic' })).text);
  let reached;
  const waiting = new Promise(resolve => { reached = resolve; });
  await page.route('**/api/session/answer', () => reached());
  const reply = call(page, 'mettle_answer_challenge', {
    session_id: started.session_id, challenge_id: started.current_challenge.id, answer: '1',
  });
  await waiting;
  await page.clock.fastForward(15_000);
  const { isError, text } = await reply;
  expect(isError).toBe(true);
  expect(text).toContain('did not reply within 15 seconds');
  expect(text).toContain('do not send it again');
});

test('a server failure never advises repeating a call that may have been applied', async ({ page }) => {
  await page.goto('/test');
  const started = JSON.parse((await call(page, 'mettle_start_verification', { difficulty: 'basic' })).text);
  const answer = {
    session_id: started.session_id, challenge_id: started.current_challenge.id, answer: '1',
  };
  // One stub for the whole test: a stub that expires can miss the next request.
  let response;
  await page.route('**/api/session/*', route => route.fulfill(response));

  response = {
    status: 503, json: { detail: 'Session storage is temporarily unavailable; try again shortly' },
  };
  let reply = await call(page, 'mettle_answer_challenge', answer);
  expect(reply.isError).toBe(true);
  expect(reply.text).toContain('Session storage is temporarily unavailable. The answer may already be recorded');
  expect(reply.text).not.toContain('try again');

  response = { status: 504, contentType: 'text/html', body: '<h1>Timeout</h1>' };
  reply = await call(page, 'mettle_answer_challenge', answer);
  expect(reply.text).toContain('do not send it again');

  response = { json: { session_id: 'ses_1' } };
  reply = await call(page, 'mettle_start_verification', { difficulty: 'basic' });
  expect(reply.isError).toBe(true);
  expect(reply.text).toContain('A session may already have started');
  expect(reply.text).not.toMatch(/retry/i);

  // A refusal changed nothing, so its reason stands alone.
  response = { status: 404, json: { detail: 'Challenge not found' } };
  reply = await call(page, 'mettle_answer_challenge', answer);
  expect(JSON.parse(reply.text)).toEqual({ error: 'Failed to submit answer: Challenge not found' });
});

test('check_session recovers a lost reply with the page token and no repeated send', async ({ page }) => {
  await page.goto('/test');
  const start = JSON.parse((await call(page, 'mettle_start_verification', { difficulty: 'basic' })).text);
  const input = { session_id: start.session_id, check_session: true };
  let sends = 0;
  let token;
  await page.route('**/api/session/answer', async route => {
    token = route.request().headers()['x-session-token'];
    sends++;
    expect((await route.fetch()).ok()).toBe(true);
    await route.abort();
  });
  const lost = await call(page, 'mettle_answer_challenge', {
    session_id: start.session_id, challenge_id: start.current_challenge.id, answer: 'unknown',
  });
  expect(lost.text).toContain('check_session');
  const recovered = await call(page, 'mettle_get_result', input);
  expect(recovered.isError).toBe(false);
  expect(recovered.text).not.toContain(token);
  const data = JSON.parse(recovered.text);
  expect(data.completed_challenges).toBe(1);
  expect(data.current_challenge.id).not.toBe(start.current_challenge.id);
  expect(data.remaining_ms).toBeGreaterThanOrEqual(0);
  expect(data.remaining_ms).toBeLessThanOrEqual(data.current_challenge.time_limit_ms);
  expect(sends).toBe(1);
});
