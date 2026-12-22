// EVA — скриншот VRM-позы через playwright (headless Chrome, swiftshader).
// Запуск: node tools/vcheck_render_vrm.cjs  (нужен server.py на :8765)
const { chromium } = require('C:/Users/User/AppData/Local/Programs/Strata/harness/node_modules/playwright');
(async () => {
  const browser = await chromium.launch({
    executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    args: ['--enable-unsafe-webgl', '--use-gl=angle', '--use-angle=swiftshader'],
  });
  const page = await browser.newPage({ viewport: { width: 1280, height: 960 } });
  page.on('console', (m) => console.log('PAGE:', m.text()));
  page.on('pageerror', (e) => console.log('PAGEERR:', e.message));
  await page.goto('http://127.0.0.1:8765/vcheck.html', { waitUntil: 'load' });
  await page.waitForFunction(() => window.__vcheck_ready === true, { timeout: 60000 });
  const applied = await page.evaluate(() => window.__vcheck_applied);
  console.log('applied bones:', JSON.stringify(applied));
  await page.screenshot({
    path: 'C:/Users/User/Documents/Strata/Workspace/eva/artifacts/stage2_vcheck_vrm.png',
  });
  console.log('saved stage2_vcheck_vrm.png');
  await browser.close();
})().catch((e) => { console.error('FATAL', e); process.exit(1); });