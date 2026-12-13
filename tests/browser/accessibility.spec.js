const { test, expect } = require('../browser-fixtures');
const AxeBuilder = require('@axe-core/playwright').default;

const pages = ['/', '/test', '/guide', '/about'];
const viewports = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'tablet', width: 768, height: 1024 },
  { name: 'mobile', width: 480, height: 900 },
];

for (const viewport of viewports) {
  for (const route of pages) {
    test(`${route} has no serious accessibility violations at ${viewport.name}`, async ({ page }) => {
      await page.setViewportSize(viewport);
      const consoleErrors = [];
      page.on('console', message => {
        if (
          message.type() === 'error' &&
          !message.text().includes('net::ERR_CONNECTION_CLOSED')
        ) {
          consoleErrors.push(message.text());
        }
      });
      await page.goto(route, { waitUntil: 'domcontentloaded' });
      await page.locator('main').waitFor();
      await page.waitForTimeout(250);

      const results = await new AxeBuilder({ page })
        .withTags(['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa'])
        .analyze();
      const materialViolations = results.violations.filter(violation =>
        ['serious', 'critical'].includes(violation.impact),
      );

      expect(materialViolations, JSON.stringify(materialViolations, null, 2)).toEqual([]);
      expect(consoleErrors).toEqual([]);
    });
  }
}

test('suite disclosures keep their state across filters and printing', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 740 });
  await page.goto('/#suites');
  const rows = page.locator('#suites-grid details');
  await expect(rows).toHaveCount(12);
  await rows.first().locator('summary').focus();
  await page.keyboard.press('Enter');
  await expect(rows.first().locator('.suite-insight')).toBeVisible();
  await page.locator('[data-suite-filter="self-report"]').click();
  await expect(rows.first()).toBeHidden();
  await page.getByRole('button', { name: 'Expand all' }).click();
  await expect(page.locator('.suite-slot[open]:visible')).toHaveCount(5);
  await page.getByRole('button', { name: 'Collapse all' }).click();
  await page.emulateMedia({ media: 'print' });
  await page.evaluate(() => window.dispatchEvent(new Event('beforeprint')));
  await expect(page.locator('.suite-slot[open]')).toHaveCount(12);
  await expect(page.locator('.suite-insight:visible')).toHaveCount(12);
  await page.evaluate(() => window.dispatchEvent(new Event('afterprint')));
  await page.emulateMedia({ media: 'screen' });
  await page.locator('[data-suite-filter="all"]').click();
  await expect(page.locator('.suite-slot[open]')).toHaveCount(1);
  await expect(rows.first().locator('.suite-insight')).toBeVisible();
});

test.describe('Static reading', () => {
  test.use({ javaScriptEnabled: false, viewport: { width: 320, height: 740 } });
  test('the full suite index remains readable without scripts', async ({ page }) => {
    await page.goto('/#suites');
    await expect(page.locator('.suite-filter-bar')).toBeHidden();
    await expect(page.locator('.suite-expand')).toBeHidden();
    const last = page.locator('#suites-grid details').last();
    await last.locator('summary').click();
    await expect(last.locator('.suite-description')).toContainText('external model provider');
    await expect(last.locator('.suite-description')).toBeVisible();
  });
});

test('guide shortcuts reach the correct sections on a phone', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 320, height: 740 });
  await page.goto('/guide');
  const goals = page.locator('.guide-goals li > a:first-child');
  await expect(goals).toHaveCount(3);
  await page.locator('#getting-started').evaluate(e => e.scrollIntoView({ block: 'start', behavior: 'instant' }));
  await page.screenshot({ path: testInfo.outputPath('guide-goals.png') });
  for (const [i, id] of ['quickstart', 'sdk-examples', 'vcp'].entries()) {
    await goals.nth(i).click();
    await expect(page).toHaveURL(new RegExp('#' + id + '$'));
    await expect(page.locator('#' + id + ' h2')).toBeInViewport({ ratio: 1 });
    await expect(page.locator('.toc-item[aria-current="location"]')).toHaveAttribute('href', '#' + id);
  }
  await expect(page.locator('#vcp .callout')).toContainText('12:05');
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320);
});

test('guide tables keep their insets and endpoint descriptions fit', async ({ page }) => {
  await page.goto('/guide#endpoints');
  await page.evaluate(() => document.fonts.ready);
  for (const width of [320, 480, 768, 769, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    const issues = await page.locator('.table-wrap').evaluateAll(wraps => wraps.filter(w => {
      const table = w.querySelector('table');
      if (table.matches('.endpoint-table') && w.scrollWidth > w.clientWidth) return true;
      // The rows or cells own the inset, while separators span the wrapper.
      const box = table.getBoundingClientRect();
      return [...table.querySelectorAll('tbody td, thead:not(.sr-only) th')].some(cell => {
        const range = document.createRange();
        range.selectNodeContents(cell);
        return [...range.getClientRects()].some(r => r.width && r.height &&
          Math.min(r.left - box.left, box.right - r.right, r.top - box.top, box.bottom - r.bottom) < 8);
      });
    }).map(w => w.getAttribute('aria-label')));
    expect(issues, 'Tables at ' + width + 'px').toEqual([]);
    if (width === 320) {
      const first = page.getByRole('region', { name: 'Suite information endpoints' });
      await first.focus();
      await expect(first).toBeFocused();
      await expect(first.getByRole('columnheader')).toHaveCount(3);
      await expect(first.getByRole('row').nth(1).getByRole('cell')).toHaveCount(3);
    }
  }
});

test('narrow guide keeps reference rows readable and signals offscreen code', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 800 });
  await page.goto('/guide');
  await page.evaluate(() => document.fonts.ready);
  for (const id of ['configuration', 'error-codes', 'mcp-integration']) {
    const region = page.locator('#' + id + ' .table-wrap');
    expect(await region.evaluate(e => e.scrollWidth <= e.clientWidth)).toBe(true);
    await expect(region.getByRole('columnheader')).toHaveCount(id === 'mcp-integration' ? 2 : 3);
    const row = region.locator('tbody tr').first();
    expect(await row.evaluate(e => e.lastElementChild.getBoundingClientRect().top >=
      e.firstElementChild.getBoundingClientRect().bottom)).toBe(true);
  }
  const snippet = page.locator('#quickstart .code-block-wrapper');
  await expect(snippet).toHaveAttribute('data-scroll', 'Scroll →');
  await snippet.locator('pre').evaluate(e => { e.scrollLeft = e.scrollWidth; });
  await expect(snippet).toHaveAttribute('data-scroll', '← Scroll');
  await page.setViewportSize({ width: 1440, height: 900 });
  await expect(snippet).not.toHaveAttribute('data-scroll', /Scroll/);
});

test('keyboard users can skip navigation and operate the mobile menu', async ({ page }) => {
  await page.setViewportSize({ width: 480, height: 900 });
  await page.goto('/');

  await page.keyboard.press('Tab');
  await expect(page.getByRole('link', { name: 'Skip to main content' })).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(page.locator('#main-content')).toBeFocused();

  const menu = page.locator('#mobile-menu-btn');
  await menu.focus();
  await page.keyboard.press('Enter');
  await expect(menu).toHaveAttribute('aria-expanded', 'true');
  await expect(page.getByRole('navigation', { name: 'Mobile navigation' })).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(menu).toBeFocused();
  await expect(menu).toHaveAttribute('aria-expanded', 'false');
});

test('reduced motion exposes content without animation loops', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('/', { waitUntil: 'domcontentloaded' });
  await expect(page.locator('.scroll-reveal').first()).toHaveCSS('opacity', '1');
  const typewriter = page.locator('.typewriter-text');
  await expect(typewriter).toHaveText('an inverse Turing test');
  const initial = await typewriter.textContent();
  await page.waitForTimeout(1_300);
  await expect(typewriter).toHaveText(initial);
});

test('decorative combination dial keeps its casing inside the mobile hero', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 568 });
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('/', { waitUntil: 'domcontentloaded' });
  const dial = page.locator('.hero-mark');
  const scale = dial.locator('.dial-scale');
  await expect(dial).toHaveAttribute('aria-hidden', 'true');
  await expect(scale).toHaveCSS('pointer-events', 'none');
  await expect(scale).toHaveCSS('animation-name', 'none');
  // The outer box can be square even when its inset covers the headline and links.
  for (const width of [320, 768, 769, 1440]) {
    await page.setViewportSize({ width, height: 740 });
    const [insetWidth, insetHeight, diameter] = await dial.evaluate(el => {
      const face = getComputedStyle(el, '::before');
      return [parseFloat(face.width), parseFloat(face.height), el.getBoundingClientRect().width];
    });
    expect(insetHeight).toBeCloseTo(insetWidth, 0);
    expect(insetWidth).toBeLessThanOrEqual(diameter);
  }
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await expect(scale).toHaveCSS('animation-name', 'dialCombination');
  await expect(scale).toHaveCSS('animation-iteration-count', '1');
});

test('rotating text can be paused without clipping the mobile hero', async ({ page }, testInfo) => {
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await page.setViewportSize({ width: 320, height: 568 });
  await page.goto('/');
  const pause = page.getByRole('button', { name: 'Pause rotating text' });
  await pause.click();
  const resume = page.getByRole('button', { name: 'Resume rotating text' });
  await expect(resume).toBeVisible();
  await expect(page.locator('.typewriter-cursor')).toHaveCSS('animation-name', 'none');
  await page.evaluate(() => document.fonts.ready);
  for (const element of await page.locator('.hero-typewriter, .hero-cta a').all()) {
    const fits = await element.evaluate(e => {
      const r = e.getBoundingClientRect();
      return r.left >= 0 && r.right <= innerWidth && e.scrollWidth <= e.clientWidth;
    });
    expect(fits).toBe(true);
  }
  await page.screenshot({ path: testInfo.outputPath('paused-320.png') });
  for (const width of [320, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    const movement = await page.locator('.typewriter-text').evaluate(text => {
      const original = text.textContent;
      const actions = document.querySelector('.hero-cta');
      text.textContent = '';
      const top = actions.getBoundingClientRect().top;
      text.textContent = 'fast answers. consistent reasoning.';
      const shift = actions.getBoundingClientRect().top - top;
      text.textContent = original;
      return shift;
    });
    expect(movement).toBeCloseTo(0, 1);
  }
  await resume.click();
  await expect(pause).toBeVisible();
  await expect(page.locator('.typewriter-cursor')).toHaveCSS('animation-name', 'blink');
});

test('hero entrance fades without moving on load or refresh', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  for (const width of [1440, 320]) {
    await page.setViewportSize({ width, height: 900 });
    await page.goto('/');
    for (const refresh of [false, true]) {
      if (refresh) await page.reload();
      await page.evaluate(() => document.fonts.ready);
      const frames = await page.locator('.hero-content > *').evaluateAll(elements =>
        elements.map(element => {
          const animation = element.getAnimations().find(a => a.animationName === 'heroFadeIn');
          if (!animation) throw new Error('Hero entrance animation is missing');
          animation.pause();
          const { delay, duration } = animation.effect.getTiming();
          return [0, 0.5, 1].map(progress => {
            animation.currentTime = delay + duration * progress;
            const rect = element.getBoundingClientRect();
            return { top: rect.top, left: rect.left, opacity: Number(getComputedStyle(element).opacity) };
          });
        })
      );
      expect(frames).toHaveLength(6);
      for (const [start, middle, end] of frames) {
        expect(start.opacity).toBe(0);
        expect(middle.opacity).toBeGreaterThan(0);
        expect(middle.opacity).toBeLessThan(1);
        expect(end.opacity).toBe(1);
        expect(middle.top).toBeCloseTo(start.top, 2);
        expect(end.top).toBeCloseTo(start.top, 2);
        expect(end.left).toBeCloseTo(start.left, 2);
      }
    }
  }
});

test('challenge flow announces progress and focuses the final result', async ({ page }) => {
  await page.goto('/test', { waitUntil: 'domcontentloaded' });
  await page.getByLabel('Entity ID (optional)').fill('browser-acceptance-agent');
  await page.getByRole('button', { name: 'Start Screening' }).click();

  await expect(page.locator('#answer-input')).toBeFocused();
  const progress = page.getByRole('progressbar', { name: 'Challenge progress' });
  await expect(progress).toHaveAttribute('aria-valuenow', '0');
  for (let completed = 1; completed <= 3; completed += 1) {
    await page.getByRole('button', { name: 'Submit Answer' }).click();
    if (completed < 3) {
      await expect(progress).toHaveAttribute('aria-valuenow', String(completed));
      await expect(page.locator('#answer-input')).toBeFocused();
    }
  }

  await expect(page.locator('#result-screen')).toHaveClass(/active/);
  await expect(page.locator('#result-title')).toBeFocused();
  await expect(page.locator('#stat-total')).toHaveText('3');

  await page.getByRole('button', { name: 'Start Over' }).click();
  await expect(page.locator('#start-screen')).toHaveClass(/active/);
  await expect(page.getByLabel('Entity ID (optional)')).toBeFocused();
});

test('API errors are announced and recovery returns to the start', async ({ page }) => {
  await page.route('**/api/session/start', route =>
    route.fulfill({
      status: 503,
      contentType: 'application/json',
      body: JSON.stringify({ detail: 'Temporary test dependency failure' }),
    }),
  );
  await page.goto('/test', { waitUntil: 'domcontentloaded' });
  await page.getByRole('button', { name: 'Start Screening' }).click();

  await expect(page.locator('#error-screen')).toHaveClass(/active/);
  await expect(page.locator('#error-title')).toBeFocused();
  await expect(page.getByRole('alert')).toContainText('Temporary test dependency failure');
  await expect(page.getByRole('button', { name: 'Retry Result' })).toBeHidden();
  await page.getByRole('button', { name: 'Start Over' }).click();
  await expect(page.locator('#start-screen')).toHaveClass(/active/);
});

test('result recovery retries reads without repeating answers', async ({ page }, testInfo) => {
  let reads = 0;
  let answers = 0;
  page.on('request', request => {
    if (request.url().endsWith('/api/session/answer')) answers++;
  });
  await page.route('**/api/session/*/result', async route => {
    reads++;
    if (reads < 3) {
      await route.fulfill({ status: 503, contentType: 'application/json',
        body: JSON.stringify({ detail: 'Result temporarily unavailable' }) });
    } else {
      await route.continue();
    }
  });
  await page.goto('/test');
  await page.getByRole('button', { name: 'Start Screening' }).click();
  for (let i = 0; i < 3; i++) {
    await page.getByRole('button', { name: 'Submit Answer' }).click();
    if (i < 2) await expect(page.locator('#progress-bar')).toHaveAttribute('aria-valuenow', String(i + 1));
  }
  const retry = page.getByRole('button', { name: 'Retry Result' });
  await expect(retry).toBeVisible();
  await page.screenshot({ path: testInfo.outputPath('result-retry.png'), animations: 'disabled' });
  await retry.click();
  await expect(retry).toBeEnabled();
  await expect(page.locator('#error-screen')).toHaveClass(/active/);
  await retry.click();
  await expect(page.locator('#result-title')).toBeFocused();
  expect(reads).toBe(3);
  expect(answers).toBe(3);
  await page.getByRole('button', { name: 'Start Over' }).click();
  await expect(retry).toBeHidden();
});

test('answer failures never offer result recovery', async ({ page }) => {
  await page.route('**/api/session/answer', route => route.fulfill({
    status: 503, contentType: 'application/json', body: JSON.stringify({ detail: 'Answer not accepted' }),
  }));
  await page.goto('/test');
  await page.getByRole('button', { name: 'Start Screening' }).click();
  await page.getByRole('button', { name: 'Submit Answer' }).click();
  await expect(page.locator('#error-screen')).toHaveClass(/active/);
  await expect(page.getByRole('button', { name: 'Retry Result' })).toBeHidden();
});

for (const verified of [true, false]) {
  test(`result icon renders for verified=${verified}`, async ({ page }, testInfo) => {
    await page.goto('/test');
    // Synthetic result, used only to inspect both presentation states.
    await page.evaluate(verified => displayResult({ verified, tier: 'bronze',
      passed: verified ? 3 : 0, total: 3, pass_rate: verified ? 1 : 0, results: [] }), verified);
    await page.evaluate(() => document.fonts.ready);
    await expect(page.locator('#result-icon i')).toHaveClass(`fa-solid fa-circle-${verified ? 'check' : 'xmark'}`);
    await page.screenshot({ path: testInfo.outputPath(`result-${verified}.png`), animations: 'disabled' });
  });
}

for (const width of [320, 1440]) {
  test(`small polish fits at ${width}px`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width, height: 900 });
    for (const [route, selector, name] of [['/', '.hero-typewriter', 'home'],
      ['/test', '#start-screen', 'test'], ['/guide', '#quickstart', 'quickstart']]) {
      await page.goto(route);
      if (route === '/') {
        await expect(page.locator('.typewriter-text')).toHaveText('an inverse Turing test');
        const copyGap = await page.evaluate(() => {
          const subtitle = document.querySelector('.hero-subtitle').getBoundingClientRect();
          const question = document.querySelector('.hero-question').getBoundingClientRect();
          return question.top - subtitle.bottom;
        });
        expect(copyGap).toBeGreaterThanOrEqual(4);
        expect(copyGap).toBeLessThanOrEqual(16);
      }
      await page.locator(selector).scrollIntoViewIfNeeded();
      await page.evaluate(() => document.fonts.ready);
      const fits = await page.locator(selector).evaluate(e => {
        const r = e.getBoundingClientRect();
        return r.left >= 0 && r.right <= innerWidth && e.scrollWidth <= e.clientWidth;
      });
      expect(fits).toBe(true);
      await page.screenshot({ path: testInfo.outputPath(`${name}-${width}.png`), animations: 'disabled' });
    }
  });
}

test('media has a poster, captions, transcript, and preloaded intent-gated playback', async ({ page }) => {
  const videoRequests = [];
  page.on('request', request => {
    if (request.url().includes('mettle-explainer.mp4')) videoRequests.push(request);
  });
  await page.goto('/', { waitUntil: 'domcontentloaded' });

  const video = page.locator('#explainer-video');
  const source = video.locator('source');
  await expect(video).toHaveAttribute('poster', /mettle-explainer-poster\.webp\?v=/);
  await expect(video.locator('track[kind="captions"]')).toHaveAttribute('src', /\.vtt\?v=/);
  await expect(video).toHaveAttribute('preload', 'auto');
  await expect(source).toHaveAttribute('src', /mettle-explainer\.mp4\?v=/);
  await expect(page.getByText('Read the video transcript')).toBeVisible();
  await expect.poll(() => videoRequests.length).toBeGreaterThan(0);
  await page.waitForFunction(() => document.getElementById('explainer-video').readyState >= 2);
  expect(await video.evaluate(element => element.paused)).toBe(true);
  await page.getByRole('button', { name: 'Play the METTLE explainer video' }).click();
  await page.waitForFunction(() => !document.getElementById('explainer-video').paused);
  await video.evaluate(element => element.pause());
});
