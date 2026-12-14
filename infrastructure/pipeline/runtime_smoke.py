"""Task-agnostic runtime smoke check (R2).

Loads the built application's entry page in a headless browser and fails only
on defects no requirement allows: an uncaught page error, a blank body, or an
HTTP 5xx. It is independent of the Q&A contract names, so it runs for every
task family (keep, bookstack, prestashop, stackoverflow, 12306, ctrip, github,
sheet) and costs no model calls.
"""
from __future__ import annotations

import json
from pathlib import Path

from infrastructure.pipeline.behavior_probe import run_script

MIN_TEXT = 25


def smoke_source(base: str, module: str) -> str:
    return """const { chromium } = require(%s);
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (error) => errors.push('pageerror: ' + String(error).split('\\n')[0]));
  try {
    const response = await page.goto(%s + '/', { waitUntil: 'domcontentloaded', timeout: 15000 });
    await page.waitForTimeout(1500);
    const text = (await page.locator('body').innerText().catch(() => ''))
      .replace(/\\s+/g, ' ').trim();
    const http = response ? response.status() : 0;
    const ok = http < 500 && text.length >= %d && errors.length === 0;
    console.log(JSON.stringify({ status: ok ? 'PASS' : 'FAIL', http,
      text: text.slice(0, 160), errors: errors.slice(0, 5) }));
  } catch (error) {
    console.log(JSON.stringify({ status: 'FAIL',
      error: String(error).split('\\n')[0], errors: errors.slice(0, 5) }));
  } finally {
    await browser.close();
  }
})().catch((error) => { console.error(String(error)); process.exit(1); });
""" % (json.dumps(module), json.dumps(base), MIN_TEXT)


def run_smoke(output: Path, timeout: int = 90) -> dict:
    """Serve the built application and check that its home page renders."""
    return run_script(output, lambda base, module: smoke_source(base, module),
        timeout=timeout)
