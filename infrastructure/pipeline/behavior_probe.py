"""Pack-derived behaviour probe (M4 behaviour, v1).

The contract probe checks that names exist somewhere. This probe exercises the
one flow whose failure the audit cannot see: publish a question, answer it,
and confirm the answer is rendered inside the Answers region. It is rendered
from the pack's own control names, so it runs against any served product.

The flow is deliberately narrow. It is a diagnostic for generated products
before the platform run, not a replacement for the task's real suite.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from infrastructure.pipeline.contract import Contract, compile_contract, contract_names

REQUIRED = ("Ask Question", "Title", "Body", "Tags", "Post Your Question",
    "Your Answer", "Post Your Answer", "Answers", "Question post")


def probe_config(contract: Contract, base_url: str, login: dict,
        display: str) -> dict:
    names = set(contract_names(contract))
    missing = [name for name in REQUIRED if name not in names]
    return {"base": base_url, "login": login, "display": display,
        "names": {name: name for name in REQUIRED}, "missing": missing,
        "tags": "node.js,http,retry",
        "title": "Probe question about safe retries",
        "body": ("Retrying an idempotent HTTP request safely means the server "
            "can receive the same request more than once without duplicating side "
            "effects. I am building a Node.js client that calls a payment endpoint, "
            "and the network often times out after the server has already processed "
            "the request. I need advice on idempotency keys, exponential backoff "
            "with jitter, deadline handling and observability, so retries stay "
            "correct and debuggable in production."),
        "answer": "Use an idempotency key together with bounded exponential backoff."}


def probe_source(config: dict) -> str:
    return """const { chromium } = require('playwright');
const CONFIG = %s;

(async () => {
  const steps = [];
  const browser = await chromium.launch();
  const page = await browser.newPage();
  const base = CONFIG.base.replace(/\\/$/, '');
  const record = (name, ok, detail, fatal = true) => {
    steps.push({ name, ok, detail: detail || '' });
    if (!ok && fatal) throw new Error(name + ': ' + (detail || 'failed'));
  };
  const action = async (name) => {
    for (const role of ['button', 'link']) {
      const loc = page.getByRole(role, { name, exact: true });
      if (await loc.count()) return loc.first();
    }
    const text = page.getByText(name, { exact: true });
    if (await text.count()) return text.first();
    throw new Error('control not found: ' + name);
  };
  const field = async (name) => {
    for (const loc of [page.getByLabel(name, { exact: true }),
        page.getByPlaceholder(name, { exact: true }),
        page.locator('[aria-label="' + name + '"]')]) {
      if (await loc.count()) return loc.first();
    }
    throw new Error('field not found: ' + name);
  };
  try {
    await page.goto(base + '/login', { waitUntil: 'domcontentloaded', timeout: 15000 });
    await page.waitForTimeout(500);
    const email = page.getByLabel('Email', { exact: true });
    if (await email.count()) {
      await email.first().fill(CONFIG.login.email);
    } else {
      await page.locator('input[type="email"], input[name="email"], '
        + 'input[placeholder*="mail" i]').first().fill(CONFIG.login.email);
    }
    await page.locator('input[type="password"]').first()
      .fill(CONFIG.login.password);
    await (await action('Log in')).click();
    await page.waitForTimeout(800);
    record('login', true);

    await page.goto(base + '/', { waitUntil: 'domcontentloaded', timeout: 15000 });
    await page.waitForTimeout(500);
    await (await action(CONFIG.names['Ask Question'])).click();
    await page.waitForTimeout(600);
    await (await field(CONFIG.names.Title)).fill(CONFIG.title);
    await (await field(CONFIG.names.Body)).fill(CONFIG.body);
    await (await field(CONFIG.names.Tags)).fill(CONFIG.tags);
    await (await action(CONFIG.names['Post Your Question'])).click();
    await page.waitForTimeout(1200);
    const heading = page.getByRole('heading', { name: CONFIG.title, exact: true });
    const published = (await heading.count()) > 0
      || (await page.locator('body').innerText()).includes(CONFIG.title);
    if (!published) {
      const alerts = await page.locator('[role="alert"], .error')
        .allInnerTexts().catch(() => []);
      const pageText = (await page.locator('body').innerText().catch(() => ''))
        .replace(/\\s+/g, ' ').slice(0, 240);
      throw new Error('question not created; '
        + (alerts.join('; ') || pageText));
    }
    record('publish question', true);

    const post = page.getByRole('region', { name: CONFIG.names['Question post'], exact: true });
    const bodyText = await page.locator('body').innerText().catch(() => '');
    const onDetail = (await post.count()) > 0 && bodyText.includes(CONFIG.title);
    if (!onDetail) {
      await page.goto(base + '/', { waitUntil: 'domcontentloaded', timeout: 15000 });
      await page.waitForTimeout(600);
      const link = page.locator('a', { hasText: CONFIG.title });
      if (!(await link.count())) throw new Error('published question not linked on home');
      await link.first().click();
      await page.waitForTimeout(700);
    }
    record('open question', (await post.count()) > 0,
      'Question post regions: ' + (await post.count()));

    await (await field(CONFIG.names['Your Answer'])).fill(CONFIG.answer);
    await (await action(CONFIG.names['Post Your Answer'])).click();
    await page.waitForTimeout(900);
    const answers = page.getByRole('region', { name: CONFIG.names.Answers, exact: true });
    const mine = answers.getByRole('region',
      { name: 'Answer by ' + CONFIG.display, exact: true });
    const count = await mine.count();
    record('answer visible in Answers', count > 0,
      'Answer by ' + CONFIG.display + ' regions: ' + count);

    const postRegion = page.getByRole('region',
      { name: CONFIG.names['Question post'], exact: true }).first();
    const missingTags = [];
    for (const raw of CONFIG.tags.split(',')) {
      const tag = raw.trim();
      if (!tag) continue;
      const button = postRegion.getByRole('button', { name: tag, exact: true });
      const link = postRegion.getByRole('link', { name: tag, exact: true });
      if (!(await button.count()) && !(await link.count())) missingTags.push(tag);
    }
    record('tags clickable in question post', missingTags.length === 0,
      'missing: ' + missingTags.join(','), false);

    await page.goto(base + '/signup', { waitUntil: 'domcontentloaded', timeout: 15000 });
    await page.waitForTimeout(600);
    const form = page.getByRole('region', { name: 'Sign up', exact: true });
    const weakEmail = 'probe_weak+' + Date.now() + '@example.com';
    await form.getByLabel('Email', { exact: true }).first().fill(weakEmail);
    await form.getByLabel('Password', { exact: true }).first().fill('short');
    await form.getByRole('button', { name: 'Sign up', exact: true }).first().click();
    await page.waitForTimeout(600);
    const formText = (await form.innerText()).replace(/\\s+/g, ' ');
    const bannerText = await page.getByRole('banner').innerText().catch(() => '');
    const rejected = /(?:minimum|at least)\\s+(?:8|eight)\\s+characters|too short/i
      .test(formText) && !bannerText.includes(weakEmail);
    record('weak password rejected', rejected, formText.slice(0, 140));

    console.log(JSON.stringify({ status: steps.every((step) => step.ok)
      ? 'PASS' : 'FAIL', steps }, null, 1));
  } catch (error) {
    console.log(JSON.stringify({ status: 'FAIL', steps,
      error: String(error).split('\\n')[0] }, null, 1));
  } finally {
    await browser.close();
  }
})().catch((error) => { console.error(String(error)); process.exit(1); });
""" % json.dumps(config, ensure_ascii=False, indent=1)


def write_probe(contract: Contract, output: Path, base_url: str, login: dict,
        display: str) -> Path:
    target = output / "behavior_probe.cjs"
    target.write_text(probe_source(probe_config(contract, base_url, login, display)),
        encoding="utf-8")
    return target


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pack")
    parser.add_argument("--mode", choices=("annotated", "prose"), default="prose")
    parser.add_argument("--base", default="http://localhost:3000")
    parser.add_argument("--login", required=True, help="email:password")
    parser.add_argument("--display", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    email, _, password = args.login.partition(":")
    contract = compile_contract(open(args.pack, encoding="utf-8").read(), args.mode)
    config = probe_config(contract, args.base,
        {"email": email, "password": password}, args.display)
    if args.out:
        target = args.out / "behavior_probe.cjs"
        target.write_text(probe_source(config), encoding="utf-8")
        print(target)
    else:
        print(probe_source(config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
