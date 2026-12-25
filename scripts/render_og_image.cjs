// Render static/og-image.png (1200 x 630), the picture shown when a page is shared.
// It uses the site's own hero styles, fonts and artwork, so it always matches the home page.
//
//   node scripts/render_og_image.cjs && python3 scripts/update_asset_fingerprints.py
//
// Needs `npm ci` and Chromium (`npx playwright install chromium-headless-shell`), or the path
// to another Chromium in PLAYWRIGHT_CHROMIUM_PATH.
const path = require('node:path');
const { chromium } = require('@playwright/test');

const ROOT = path.join(__dirname, '..');
const ORIGIN = 'http://mettle.test';
const PAGE = `<!doctype html>
<html lang="en">
<title>METTLE</title>
<link rel="stylesheet" href="/static/fonts.css">
<link rel="stylesheet" href="/static/style.css">
<style>
  main { position: relative; display: grid; align-content: center; width: 1200px; height: 630px; padding-left: 80px; }
  .hero-mark { right: 64px; width: 444px; }
  .mettle-logo-text { margin-bottom: 40px; font-size: 32px; }
  .hero-heading { margin-bottom: 40px; font-size: 80px; }
  p { color: var(--ink-muted); font-size: 32px; }
</style>
<main>
  <div class="hero-mark">
    <img class="dial-scale" src="/static/brand/dial.svg" alt="">
    <img class="dial-hub" src="/static/mettle-mark.svg" alt="">
  </div>
  <span class="mettle-logo-text">METTLE</span>
  <h1 class="hero-heading">Measure Your <span class="highlight">Mettle.</span></h1>
  <p>An experimental reverse CAPTCHA</p>
</main>`;

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_PATH });
  try {
    const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, reducedMotion: 'reduce' });
    await page.route(`${ORIGIN}/**`, (route) => {
      const { pathname } = new URL(route.request().url());
      return pathname === '/'
        ? route.fulfill({ contentType: 'text/html', body: PAGE })
        : route.fulfill({ path: path.join(ROOT, pathname) });
    });
    page.on('requestfailed', (request) => { throw new Error(`Could not load ${request.url()}`); });
    await page.goto(ORIGIN, { waitUntil: 'load' });
    await page.evaluate(() => document.fonts.ready);
    await page.screenshot({ path: path.join(ROOT, 'static/og-image.png') });
  } finally {
    await browser.close();
  }
})();
