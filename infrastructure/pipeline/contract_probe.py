"""Pack-derived runtime probe (M4/C4).

The contract states which accessible names the application must expose. This
module renders a small Playwright script from that contract, so the same probe
runs against any served product (main or Beta) without a per-task suite. It
crawls the internal links reachable from "/", collects visible text and
aria-labels, and reports:

- contract names that no reachable page exposes (coverage gaps),
- stated example literals that never appear,
- container/item containment counts for feeds and answer/comment/tag lists,
- status metrics that are not exposed with role=status.

The probe is diagnostic: it prints JSON and exits 0 even when names are
missing, so a caller can compare products without treating a gap as a crash.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from infrastructure.pipeline.contract import Contract, compile_contract, contract_names

METRIC_NAME = re.compile(
    r"^(?:Score|Answer count|View count|Asked|Modified|Reputation|"
    r".* character count)$", re.I)
ITEM_PREFIXES = {
    "Question feed": "Question ",
    "Questions": "Question ",
    "Answers": "Answer by ",
    "Comments": "Comment ",
    "Tags": "Tag ",
}


def probe_config(contract: Contract) -> dict:
    """Data embedded in the rendered probe."""
    names = contract_names(contract)
    present = set(names)
    return {
        "names": names,
        "examples": [row.name for row in contract.literals][:5],
        "statusNames": [name for name in names if METRIC_NAME.match(name)],
        "itemPrefixes": {container: prefix for container, prefix in ITEM_PREFIXES.items()
            if container in present},
    }


def probe_source(contract: Contract, base_url: str = "http://localhost:3000",
        login: dict | None = None, display: str = "") -> str:
    """A CommonJS Playwright script; run it with NODE_PATH pointing at playwright."""
    config = {"base": base_url, **probe_config(contract)}
    if login:
        config["login"] = login
        config["display"] = display
    return """const { chromium } = require('playwright');
const CONFIG = %s;

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage();
  const base = CONFIG.base.replace(/\\/$/, '');
  const texts = [];
  const labels = [];
  const statusLabels = [];
  const capture = async () => {
    texts.push(await page.locator('body').innerText().catch(() => ''));
    labels.push(...await page.locator('[aria-label]').evaluateAll(
      (els) => els.map((e) => e.getAttribute('aria-label')).filter(Boolean)
    ).catch(() => []));
    statusLabels.push(...await page.locator('[role="status"]').evaluateAll(
      (els) => els.map((e) => e.getAttribute('aria-label')).filter(Boolean)
    ).catch(() => []));
  };
  if (CONFIG.login) {
    await page.goto(base + '/login', { waitUntil: 'domcontentloaded', timeout: 15000 }).catch(() => {});
    await page.waitForTimeout(500);
    await capture();
    await page.locator('input[type="email"], input[name="email"], input[name="username"], input[placeholder*="mail" i], input[placeholder*="user" i]')
      .first().fill(CONFIG.login.email).catch(() => {});
    await page.locator('input[type="password"]').first()
      .fill(CONFIG.login.password).catch(() => {});
    await page.locator('button:has-text("Log in"), a:has-text("Log in"), '
      + 'button:has-text("Sign in"), a:has-text("Sign in")').first()
      .click().catch(() => {});
    await page.waitForTimeout(800);
  }
  const seenPaths = new Set(['/']);
  const queue = ['/'];
  const paths = [];
  let signedIn = false;
  while (queue.length && paths.length < 40) {
    const path = queue.shift();
    await page.goto(base + path, { waitUntil: 'domcontentloaded', timeout: 15000 }).catch(() => {});
    await page.waitForTimeout(400);
    await capture();
    paths.push(path);
    if (path === '/' && CONFIG.login) {
      const text = await page.locator('body').innerText().catch(() => '');
      signedIn = /sign out|log out/i.test(text)
        || [CONFIG.login.email, CONFIG.display].filter(Boolean)
          .some((value) => text.includes(value));
    }
    const hrefs = await page.locator('a[href]').evaluateAll(
      (els) => els.map((e) => e.getAttribute('href'))
        .filter((h) => h && h.startsWith('/') && !h.startsWith('//'))
    ).catch(() => []);
    for (const href of hrefs) {
      if (!seenPaths.has(href) && paths.length + queue.length < 40) {
        seenPaths.add(href);
        queue.push(href);
      }
    }
  }
  const allText = texts.join('\\n');
  const allLabels = labels.join('\\n');
  const found = CONFIG.names.filter((n) => allText.includes(n) || allLabels.includes(n));
  const missing = CONFIG.names.filter((n) => !found.includes(n));
  const examples = CONFIG.examples.map((text) => ({ text, found: allText.includes(text) }));
  const items = Object.entries(CONFIG.itemPrefixes).map(([container, prefix]) => ({
    container,
    prefix,
    containers: allLabels.split('\\n').filter((l) => l === container).length,
    items: allLabels.split('\\n').filter((l) => l.startsWith(prefix)).length,
  }));
  const status = CONFIG.statusNames.map((name) => ({
    name, found: statusLabels.includes(name) }));
  console.log(JSON.stringify({
    base,
    signed_in: signedIn,
    pages: paths.length,
    names: CONFIG.names.length,
    found: found.length,
    missing,
    examples,
    items,
    status,
  }, null, 1));
  await browser.close();
})().catch((error) => { console.error(String(error)); process.exit(1); });
""" % json.dumps(config, ensure_ascii=False, indent=1)


def session_probe_source(base_url: str, login: dict, display: str = "") -> str:
    """M5: a fresh context must not inherit the signed-in identity.

    The written rule keeps the session in per-context storage and out of the
    shared server state. This script signs in in context A, opens context B,
    and reports any identity the anonymous context can see.
    """
    config = {"base": base_url, "login": login, "display": display}
    return """const { chromium } = require('playwright');
const CONFIG = %s;

(async () => {
  const browser = await chromium.launch();
  const base = CONFIG.base.replace(/\\/$/, '');
  const signed = await browser.newContext();
  const a = await signed.newPage();
  await a.goto(base + '/login', { waitUntil: 'domcontentloaded', timeout: 15000 }).catch(() => {});
  await a.waitForTimeout(500);
  await a.locator('input[type="email"], input[name="email"], input[name="username"], input[placeholder*="mail" i], input[placeholder*="user" i]')
    .first().fill(CONFIG.login.email).catch(() => {});
  await a.locator('input[type="password"]').first()
    .fill(CONFIG.login.password).catch(() => {});
  await a.locator('button:has-text("Log in"), a:has-text("Log in"), '
    + 'button:has-text("Sign in"), a:has-text("Sign in")').first()
    .click().catch(() => {});
  await a.waitForTimeout(800);
  const signedText = await a.locator('body').innerText().catch(() => '');
  const identity = [CONFIG.login.email, CONFIG.display].filter(Boolean);
  const anonymous = await browser.newContext();
  const b = await anonymous.newPage();
  await b.goto(base + '/', { waitUntil: 'domcontentloaded', timeout: 15000 }).catch(() => {});
  await b.waitForTimeout(800);
  const anonymousText = await b.locator('body').innerText().catch(() => '');
  // A display name is legitimate content (it authors the seeded post); only
  // session controls or the account email prove the visitor is signed in.
  const sessionNeedles = ['Sign out', 'Log out', 'Sign Out', 'Log Out',
    CONFIG.login.email];
  const leaked = sessionNeedles.filter((needle) => anonymousText.includes(needle));
  console.log(JSON.stringify({
    base,
    signed_in_visible: identity.some((value) => signedText.includes(value))
      || /sign out|log out/i.test(signedText),
    anonymous_leaks: leaked,
    anonymous_ok: leaked.length === 0,
  }, null, 1));
  await browser.close();
})().catch((error) => { console.error(String(error)); process.exit(1); });
""" % json.dumps(config, ensure_ascii=False, indent=1)


def write_probe(contract: Contract, output: Path, base_url: str = "http://localhost:3000",
        login: dict | None = None, session: bool = False,
        display: str = "") -> Path:
    target = output / ("session_probe.cjs" if session else "contract_probe.cjs")
    source = (session_probe_source(base_url, login or {}, display)
        if session else probe_source(contract, base_url, login, display))
    target.write_text(source, encoding="utf-8")
    return target


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pack")
    parser.add_argument("--mode", choices=("annotated", "prose"), default="prose")
    parser.add_argument("--base", default="http://localhost:3000")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--login", help="email:password used before crawling")
    parser.add_argument("--session", action="store_true",
        help="render the two-context session-leak probe instead of the crawler")
    parser.add_argument("--display", default="",
        help="display name the signed-in context should show")
    args = parser.parse_args()
    login = None
    if args.login:
        email, _, password = args.login.partition(":")
        login = {"email": email, "password": password}
    text = open(args.pack, encoding="utf-8").read()
    contract = compile_contract(text, args.mode)
    if args.out:
        target = write_probe(contract, args.out, args.base, login,
            session=args.session, display=args.display)
        print(target)
    elif args.session:
        print(session_probe_source(args.base, login or {}, args.display))
    else:
        print(probe_source(contract, args.base, login, args.display))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
