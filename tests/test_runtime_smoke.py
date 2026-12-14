import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from infrastructure.pipeline.runtime_smoke import run_smoke, smoke_source


class SmokeSource(unittest.TestCase):
    def test_the_script_checks_the_home_page_and_page_errors(self):
        source = smoke_source("http://127.0.0.1:4321", "/opt/playwright")
        self.assertIn("/opt/playwright", source)
        self.assertIn("http://127.0.0.1:4321", source)
        self.assertIn("pageerror", source)
        self.assertIn("page.goto", source)

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_the_rendered_script_parses(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        target = Path(directory.name) / "smoke.cjs"
        target.write_text(smoke_source("http://127.0.0.1:4321", "/opt/playwright"),
            encoding="utf-8")
        result = subprocess.run(["node", "--check", str(target)],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_a_missing_build_is_skipped(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        result = run_smoke(Path(directory.name))
        self.assertEqual(result["status"], "SKIPPED")
