const { test, expect } = require('../browser-fixtures');
const fs = require('node:fs');

test('accepted explainer plays, seeks and loads measured captions', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto('/', { waitUntil: 'domcontentloaded' });
  await page.getByRole('button', { name: 'Play the METTLE explainer video' }).click();
  const video = page.locator('#explainer-video');
  await expect.poll(() => video.evaluate(v => v.readyState)).toBeGreaterThanOrEqual(2);
  const metadata = await video.evaluate(v => ({
    duration: v.duration, width: v.videoWidth, height: v.videoHeight,
  }));
  expect(metadata.duration).toBeCloseTo(120.0, 1);
  expect(metadata.width).toBe(1920);
  expect(metadata.height).toBe(1080);
  const before = await video.evaluate(v => v.currentTime);
  await expect.poll(() => video.evaluate(v => v.currentTime)).toBeGreaterThan(before + 0.25);
  await video.evaluate(v => {
    v.pause();
    v.textTracks[0].mode = 'showing';
  });
  await expect.poll(() => video.evaluate(v => v.textTracks[0].cues?.length || 0)).toBe(37);
  const flashes = await video.evaluate(v => Array.from(v.textTracks[0].cues)
    .filter(cue => cue.endTime - cue.startTime < 1)
    .map(cue => cue.text));
  expect(flashes).toEqual([]);
  const seeks = [];
  for (const time of [45.5, 114.0]) {
    await video.evaluate((v, seconds) => new Promise((resolve, reject) => {
      v.addEventListener('seeked', resolve, { once: true });
      v.addEventListener('error', () => reject(new Error('Media seek failed')), { once: true });
      v.currentTime = seconds;
    }), time);
    await expect.poll(() => video.evaluate(v => v.textTracks[0].activeCues?.length || 0))
      .toBeGreaterThan(0);
    seeks.push(await video.evaluate(v => ({
      time: v.currentTime, cues: Array.from(v.textTracks[0].activeCues, cue => cue.text),
      error: v.error?.code || null,
    })));
    await video.screenshot({ path: testInfo.outputPath(`video-${time}.png`) });
  }
  await page.setViewportSize({ width: 480, height: 900 });
  await video.scrollIntoViewIfNeeded();
  expect(await video.evaluate(v => v.getBoundingClientRect().right <= innerWidth)).toBe(true);
  await video.screenshot({ path: testInfo.outputPath('video-mobile.png') });
  await video.evaluate(v => v.play());
  await page.mouse.move(0, 0);
  await expect.poll(() => video.evaluate(v => v.currentTime), { timeout: 10_000 }).toBeGreaterThan(114.8);
  await video.screenshot({ path: testInfo.outputPath('video-mobile-playing.png') });
  await video.evaluate(v => v.pause());
  for (const [time, phrase] of [
    [3.9, 'prove we are human.'], [35.8, 'research suites while keeping'],
    [38.6, 'on the server.'], [75.6, 'measured response matters.'],
  ]) {
    await video.evaluate((v, t) => { v.currentTime = t; }, time);
    await expect.poll(() => video.evaluate(v => v.textTracks[0].activeCues?.[0]?.text)).toContain(phrase);
    await video.screenshot({ path: testInfo.outputPath(`caption-${time}.png`) });
  }
  const evidence = { metadata, playbackAdvanced: true, captions: 37, seeks, mediaError: null };
  fs.writeFileSync(testInfo.outputPath('video-playback.json'), JSON.stringify(evidence, null, 2));
  await testInfo.attach('video-playback', {
    path: testInfo.outputPath('video-playback.json'), contentType: 'application/json',
  });
});
