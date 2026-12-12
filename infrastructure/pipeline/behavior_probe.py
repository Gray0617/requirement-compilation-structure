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
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
import urllib.request

from infrastructure.pipeline.contract import Contract, compile_contract
from infrastructure.pipeline.contract_audit import scan_elements

REQUIRED = ("Ask Question", "Title", "Body", "Tags", "Post Your Question",
    "Your Answer", "Post Your Answer", "Answers", "Question post")
# The flow itself, independent of a pack's container naming: the main pack
# names the detail container "Question post", the Beta pack names only the
# homepage "Question feed".
FLOW_CORE = ("Ask Question", "Title", "Body", "Tags", "Answers")
FLOW_CONTAINER = ("Question feed", "Question post")


def probe_names(contract: Contract) -> set[str]:
    """Every name the contract records for the flow.

    Prose extraction can file a real control as a soft name or an example
    literal (the latest SO pack loses "Post Your Answer" from `controls` this
    way), so the probe gate counts all rows instead of hard names only.
    """
    return {row.name for group in ("pages", "regions", "navs", "controls",
        "literals", "seeds", "items") for row in getattr(contract, group)}


STEP_TARGETS = {
    "login": ("Log in", "Email", "Password"),
    "publish question": ("Ask Question", "Title", "Body", "Tags",
        "Post Your Question"),
    "open question": ("Question feed",),
    "answer visible in Answers": ("Question post", "Your Answer",
        "Post Your Answer", "Answers"),
    "tags clickable in question post": ("Question post", "Tags"),
    "weak password rejected": ("Sign up", "Password"),
}

STEP_RULES = {
    "login": "The Log in region must contain a control named \"Log in\" "
        "(button or link) that submits the form; signing in with the seed email "
        "and password must succeed and leave a signed-in session.",
    "publish question": "Ask Question must open an editor containing Title, "
        "Body and Tags; submitting Post Your Question must create the question.",
    "open question": "The published question must be linked from the home "
        "question feed and open its detail page.",
    "answer visible in Answers": "The submitted answer must render inside the "
        "Answers region as a region named \"Answer by <display name>\".",
    "tags clickable in question post": "Every tag shown in the question detail "
        "must be a button or link whose accessible name is the tag text, not "
        "plain span text.",
    "weak password rejected": "A password shorter than the minimum must be "
        "rejected with a visible message containing \"minimum 8 characters\" "
        "or \"at least 8 characters\" (the digit form the acceptance suite "
        "checks) and must not create the account.",
}


def target_files(files: dict[str, str], steps, limit: int = 3) -> list[str]:
    """Source files that own the containers or controls a failed step uses.

    The audit's element scanner already resolves JSX structure, so a failing
    "Question post" step points at the page that renders that region instead of
    every file that mentions a tag.
    """
    wanted = set()
    for step in steps:
        wanted.update(STEP_TARGETS.get(step, ()))
    if not wanted:
        return []
    hits: dict[str, set[str]] = {}
    for element in scan_elements(files):
        if element.exact and element.label in wanted:
            hits.setdefault(element.path, set()).add(element.label)
    for path, text in sorted(files.items()):
        if not path.endswith((".tsx", ".jsx")):
            continue
        found = hits.setdefault(path, set())
        for name in wanted - found:
            if f">{name}<" in text or f'"{name}"' in text \
                    or f"'{name}'" in text:
                found.add(name)
    # A generic label like "Title" also matches profile pages; the file that
    # owns the most controls of the flow is the one worth repairing.
    ranked = sorted((path for path, names in hits.items() if names),
        key=lambda path: (-len(hits[path]), path))
    return ranked[:limit]


def probe_missing(contract: Contract) -> list[str]:
    """Core flow names the pack does not describe (empty for main and Beta SO)."""
    names = probe_names(contract)
    missing = [name for name in FLOW_CORE if name not in names]
    if not any(name in names for name in FLOW_CONTAINER):
        missing.append("Question feed")
    return missing


def probe_config(contract: Contract, base_url: str, login: dict,
        display: str) -> dict:
    names = probe_names(contract)
    missing = probe_missing(contract)
    # The main pack names a detail container; the Beta pack names only the feed,
    # so the detail is verified by its title instead of a required region.
    detail = "Question post" if "Question post" in names else None
    return {"base": base_url, "login": login, "display": display,
        "names": {name: name for name in REQUIRED}, "missing": missing,
        "detail": detail,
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
    return """const CONFIG = %s;
const { chromium } = require(CONFIG.playwright || 'playwright');

(async () => {
  const steps = [];
  let stage = 'login';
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
    stage = 'login';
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
    const loginRegion = page.getByRole('region', { name: 'Log in', exact: true });
    const main = page.getByRole('main');
    const loginForm = (await loginRegion.count()) ? loginRegion.first()
      : ((await main.count()) ? main.first() : page);
    let submit = loginForm.getByRole('button', { name: 'Log in', exact: true });
    if (!(await submit.count())) {
      submit = loginForm.getByRole('link', { name: 'Log in', exact: true });
    }
    if (!(await submit.count())) {
      throw new Error('Log in control not found in the login form');
    }
    await submit.first().click();
    await page.waitForTimeout(1000);
    const profile = page.getByRole('button', { name: CONFIG.display, exact: true })
      .or(page.getByRole('link', { name: CONFIG.display, exact: true }));
    const signedIn = (await profile.count()) > 0
      || (await page.getByRole('button', { name: 'Log out', exact: true }).count()) > 0
      || (await page.getByRole('button', { name: 'Sign out', exact: true }).count()) > 0;
    if (!signedIn) {
      const alerts = await page.locator('[role="alert"]')
        .allInnerTexts().catch(() => []);
      throw new Error('signed-in state not visible; '
        + (alerts.join('; ') || 'no alert'));
    }
    record('login', true);

    stage = 'publish question';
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

    stage = 'open question';
    const post = CONFIG.detail
      ? page.getByRole('region', { name: CONFIG.detail, exact: true }) : null;
    const bodyText = await page.locator('body').innerText().catch(() => '');
    const onDetail = bodyText.includes(CONFIG.title)
      && (!post || (await post.count()) > 0);
    if (!onDetail) {
      await page.goto(base + '/', { waitUntil: 'domcontentloaded', timeout: 15000 });
      await page.waitForTimeout(600);
      const link = page.locator('a', { hasText: CONFIG.title });
      if (!(await link.count())) throw new Error('published question not linked on home');
      await link.first().click();
      await page.waitForTimeout(700);
    }
    const detailText = await page.locator('body').innerText().catch(() => '');
    const opened = detailText.includes(CONFIG.title)
      && (!post || (await post.count()) > 0);
    record('open question', opened, CONFIG.detail
      ? 'Question post regions: ' + (await post.count())
      : 'question title visible');

    stage = 'answer visible in Answers';
    await (await field(CONFIG.names['Your Answer'])).fill(CONFIG.answer);
    await (await action(CONFIG.names['Post Your Answer'])).click();
    await page.waitForTimeout(900);
    const answers = page.getByRole('region', { name: CONFIG.names.Answers, exact: true });
    const mine = answers.getByRole('region',
      { name: 'Answer by ' + CONFIG.display, exact: true });
    const count = await mine.count();
    record('answer visible in Answers', count > 0,
      'Answer by ' + CONFIG.display + ' regions: ' + count);

    stage = 'tags clickable in question post';
    const postRegion = CONFIG.detail
      ? page.getByRole('region', { name: CONFIG.detail, exact: true }).first()
      : page;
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

    stage = 'weak password rejected';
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
    const rejected = /(?:minimum|at least) 8 characters/i
      .test(formText) && !bannerText.includes(weakEmail);
    record('weak password rejected', rejected, formText.slice(0, 140));

    console.log(JSON.stringify({ status: steps.every((step) => step.ok)
      ? 'PASS' : 'FAIL', steps }));
  } catch (error) {
    // A thrown control/field lookup fails before record(), so attribute the
    // error to the phase that was running; otherwise the repair pass sees no
    // failed step to target.
    const message = String(error).split('\\n')[0];
    if (!steps.some((step) => step.name === stage && !step.ok)) {
      steps.push({ name: stage, ok: false, detail: message });
    }
    console.log(JSON.stringify({ status: 'FAIL', steps, error: message }));
  } finally {
    await browser.close();
  }
})().catch((error) => { console.error(String(error)); process.exit(1); });
""" % json.dumps(config, ensure_ascii=False, indent=1)


def driver_module() -> str | None:
    """The Playwright Node module shipped with the Python package, when present.

    The generated workspace does not depend on Playwright, but the compiler's
    own Python dependency bundles the same Node driver. Requiring that directory
    lets the probe run on any built product without an npm install (M18b).
    """
    try:
        import playwright
    except ImportError:
        return None
    package = Path(playwright.__file__).resolve().parent / "driver" / "package"
    return str(package) if (package / "index.js").is_file() else None


def probe_result(text: str) -> dict | None:
    """The last JSON line the probe printed, or None when it printed none."""
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and "status" in value:
            return value
    return None


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _healthy(port: int, process, wait: float = 20.0) -> bool:
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        for path in ("/api/health", "/"):
            try:
                with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}{path}", timeout=1) as response:
                    if response.status < 500:
                        return True
            except OSError:
                pass
        time.sleep(0.2)
    return False


def _stop(process) -> None:
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def run_probe(output: Path, config: dict, module: str | None = None,
        timeout: int = 180) -> dict:
    """Serve the built application on a free port and run the probe against it.

    The probe writes to a throwaway SQLite database, so it never touches the
    application's own state, and the built files are used as-is. Every
    precondition failure is a SKIPPED result: this is a diagnostic, never a
    gate on the generated application.
    """
    output = output.resolve()
    if not (output / "backend/dist/server.js").is_file() \
            or not (output / "frontend/dist/index.html").is_file():
        return {"status": "SKIPPED", "reason": "built application missing"}
    module = module or driver_module()
    if not module:
        return {"status": "SKIPPED", "reason": "playwright is not installed"}
    node = shutil.which("node")
    if not node:
        return {"status": "SKIPPED", "reason": "node is not installed"}
    port = _free_port()
    with tempfile.TemporaryDirectory(prefix="behavior-probe-") as directory:
        root = Path(directory)
        log = root / "server.log"
        script = root / "behavior_probe.cjs"
        script.write_text(probe_source({**config, "playwright": module,
            "base": f"http://127.0.0.1:{port}"}), encoding="utf-8")
        environment = {**os.environ, "PORT": str(port),
            "DATABASE_URL": str(root / "probe.db")}
        stream = log.open("w", encoding="utf-8")
        server = subprocess.Popen([node, str(output / "backend/dist/server.js")],
            cwd=output, env=environment, stdout=stream, stderr=subprocess.STDOUT,
            text=True)
        try:
            if not _healthy(port, server):
                stream.flush()
                return {"status": "FAIL", "reason": "server did not start",
                    "output": log.read_text(encoding="utf-8",
                        errors="replace")[-1200:]}
            try:
                completed = subprocess.run([node, str(script)], cwd=output,
                    env=environment, capture_output=True, text=True,
                    timeout=timeout)
            except subprocess.TimeoutExpired:
                return {"status": "FAIL", "reason": "probe timed out"}
            result = probe_result(completed.stdout)
            if result is None:
                return {"status": "FAIL", "reason": "probe produced no result",
                    "output": (completed.stdout + completed.stderr)[-1200:]}
            return result
        finally:
            _stop(server)
            stream.close()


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
    parser.add_argument("--run", type=Path, metavar="OUTPUT",
        help="serve this built application and run the probe")
    args = parser.parse_args()
    email, _, password = args.login.partition(":")
    contract = compile_contract(open(args.pack, encoding="utf-8").read(), args.mode)
    config = probe_config(contract, args.base,
        {"email": email, "password": password}, args.display)
    if args.run:
        print(json.dumps(run_probe(args.run, config), ensure_ascii=False, indent=1))
    elif args.out:
        target = args.out / "behavior_probe.cjs"
        target.write_text(probe_source(config), encoding="utf-8")
        print(target)
    else:
        print(probe_source(config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
