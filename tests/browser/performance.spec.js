const { test, expect } = require('../browser-fixtures');
const fs = require('node:fs');
const path = require('node:path');

const budget = require('../../frontend-performance-budget.json');

test('landing page stays inside the committed lab performance budget', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.addInitScript(() => {
    window.__mettlePerformance = { cls: 0, lcp: 0, lcpDetail: null, inp: 0 };
    new PerformanceObserver(list => {
      for (const entry of list.getEntries()) {
        if (!entry.hadRecentInput) window.__mettlePerformance.cls += entry.value;
      }
    }).observe({ type: 'layout-shift', buffered: true });
    new PerformanceObserver(list => {
      const entries = list.getEntries();
      if (entries.length) {
        const entry = entries[entries.length - 1];
        window.__mettlePerformance.lcp = entry.startTime;
        window.__mettlePerformance.lcpDetail = {
          tagName: entry.element?.tagName || null,
          id: entry.element?.id || null,
          className: entry.element?.className || null,
          text: entry.element?.textContent?.trim().slice(0, 120) || null,
          url: entry.url || null,
          size: entry.size,
          renderTime: entry.renderTime,
          loadTime: entry.loadTime,
        };
      }
    }).observe({ type: 'largest-contentful-paint', buffered: true });
    new PerformanceObserver(list => {
      for (const entry of list.getEntries()) {
        window.__mettlePerformance.inp = Math.max(
          window.__mettlePerformance.inp,
          entry.duration,
        );
      }
    }).observe({ type: 'event', buffered: true, durationThreshold: 16 });
  });

  await page.goto('/', { waitUntil: 'domcontentloaded' });
  await page.locator('main').waitFor();
  await expect(page.locator('#explainer-video')).toHaveAttribute('preload', 'auto');
  await expect(page.locator('#explainer-video source')).toHaveAttribute('src', /mettle-explainer\.mp4/);
  await page.waitForFunction(() => document.getElementById('explainer-video').readyState >= 2);
  expect(await page.locator('#explainer-video').evaluate(video => video.paused)).toBe(true);
  await page.locator('[data-suite-filter="eligible"]').click();
  await page.locator('[data-suite-filter="all"]').click();
  await page.waitForTimeout(500);

  const metrics = await page.evaluate(() => {
    const resources = performance.getEntriesByType('resource');
    const video = resources
      .filter(entry => entry.name.includes('mettle-explainer.mp4'))
      .reduce((total, entry) => total + entry.transferSize, 0);
    const critical = resources
      .filter(entry => !entry.name.includes('mettle-explainer.mp4'))
      .reduce((total, entry) => total + entry.transferSize, 0);
    const navigation = performance.getEntriesByType('navigation')[0];
    const slowestResources = resources
      .map(entry => ({
        name: entry.name,
        duration: entry.duration,
        startTime: entry.startTime,
        responseEnd: entry.responseEnd,
        transferSize: entry.transferSize,
      }))
      .sort((left, right) => right.responseEnd - left.responseEnd)
      .slice(0, 10);
    return {
      ...window.__mettlePerformance,
      criticalTransferBytes: critical,
      initialVideoTransferBytes: video,
      navigation: navigation
        ? {
            responseStart: navigation.responseStart,
            domContentLoadedEventEnd: navigation.domContentLoadedEventEnd,
            loadEventEnd: navigation.loadEventEnd,
          }
        : null,
      slowestResources,
      recordedAt: new Date().toISOString(),
      url: location.href,
    };
  });

  const evidencePath = testInfo.outputPath('performance-budget.json');
  fs.mkdirSync(path.dirname(evidencePath), { recursive: true });
  fs.writeFileSync(evidencePath, JSON.stringify({ budget, metrics }, null, 2));
  await testInfo.attach('performance-budget', {
    path: evidencePath,
    contentType: 'application/json',
  });

  expect(metrics.lcp).toBeGreaterThan(0);
  expect(metrics.lcp).toBeLessThanOrEqual(budget.lcp_ms_max);
  expect(metrics.inp).toBeLessThanOrEqual(budget.inp_ms_max);
  expect(metrics.cls).toBeLessThanOrEqual(budget.cls_max);
  expect(metrics.criticalTransferBytes).toBeLessThanOrEqual(
    budget.critical_transfer_bytes_max,
  );
  expect(metrics.initialVideoTransferBytes).toBeLessThanOrEqual(
    budget.initial_video_transfer_bytes_max,
  );

  await page.locator('#explainer-overlay').click();
  await expect(page.locator('#explainer-overlay')).toHaveClass(/hidden/);
  await page.waitForFunction(() => !document.getElementById('explainer-video').paused);
  await page.locator('#explainer-video').evaluate(video => video.pause());
});

// Resource Timing omits unfinished transfers. Count encoded bytes as they arrive,
// including a partially loaded video, at a fixed point before the first interaction.
for (const profile of [
  { name: 'desktop', viewport: { width: 1440, height: 900 } },
  { name: 'mobile', viewport: { width: 390, height: 844 }, network: {
    offline: false, latency: 150, downloadThroughput: 500000, uploadThroughput: 125000,
  } },
]) {
  test.describe(profile.name, () => {
    test.use({ viewport: profile.viewport, hasTouch: Boolean(profile.network) });
    test('landing transfer and first screening interaction', async ({ page, browserName }, testInfo) => {
      test.skip(browserName !== 'chromium', 'Encoded transfer progress requires Chromium CDP.');
      const cdp = await page.context().newCDPSession(page);
      await cdp.send('Network.enable');
      if (profile.network) await cdp.send('Network.emulateNetworkConditions', profile.network);
      const requests = new Map();
      cdp.on('Network.responseReceived', ({ requestId, response }) => {
        requests.set(requestId, { bytes: response.encodedDataLength,
          video: response.url.includes('mettle-explainer.mp4') });
      });
      cdp.on('Network.dataReceived', ({ requestId, encodedDataLength }) => {
        const entry = requests.get(requestId);
        if (entry) entry.bytes += encodedDataLength;
      });
      cdp.on('Network.loadingFinished', ({ requestId, encodedDataLength }) => {
        const entry = requests.get(requestId);
        if (entry) entry.bytes = encodedDataLength;
      });
      await page.addInitScript(() => {
        new PerformanceObserver(list => {
          window.landingLcp = list.getEntries().at(-1).startTime;
        }).observe({ type: 'largest-contentful-paint', buffered: true });
      });
      await page.goto('/', { waitUntil: 'domcontentloaded' });
      await expect(page.locator('#explainer-video')).toHaveAttribute('preload', 'auto');
      await page.waitForFunction(() => performance.now() >= 3000 && window.landingLcp > 0);
      const metrics = await page.evaluate(() => ({
        sampleMs: performance.now(), lcpMs: window.landingLcp,
        paused: document.querySelector('#explainer-video').paused,
      }));
      const entries = [...requests.values()];
      metrics.transferBytes = entries.reduce((sum, entry) => sum + entry.bytes, 0);
      metrics.videoBytes = entries.reduce((sum, entry) => sum + (entry.video ? entry.bytes : 0), 0);

      // Measure a local decision to the frame after it paints. No session or grading request.
      await page.goto('/test', { waitUntil: 'domcontentloaded' });
      const full = page.locator('[data-difficulty="full"]');
      await full.evaluate(button => {
        button.addEventListener('pointerdown', event => {
          const start = event.timeStamp;
          button.addEventListener('click', () => {
            requestAnimationFrame(() => requestAnimationFrame(() => {
              window.selectionMs = performance.now() - start;
            }));
          }, { once: true });
        }, { once: true });
      });
      if (profile.network) await full.tap();
      else await full.click();
      await expect(full).toHaveAttribute('aria-pressed', 'true');
      await page.waitForFunction(() => window.selectionMs > 0);
      metrics.firstDifficultySelectionMs = await page.evaluate(() => window.selectionMs);
      const evidencePath = testInfo.outputPath('screening-performance.json');
      fs.mkdirSync(path.dirname(evidencePath), { recursive: true });
      fs.writeFileSync(evidencePath, JSON.stringify({ profile, metrics }, null, 2));
      await testInfo.attach('screening-performance', {
        path: evidencePath, contentType: 'application/json',
      });
      expect(metrics.paused).toBe(true);
      expect(metrics.transferBytes).toBeGreaterThan(0);
      expect(metrics.videoBytes).toBeLessThanOrEqual(metrics.transferBytes);
    });
  });
}
