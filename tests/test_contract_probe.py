import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

from infrastructure.pipeline.contract import compile_contract
from infrastructure.pipeline.contract_probe import (probe_config, probe_source,
    session_probe_source)

PACK = {
    "id": "ROOT", "name": "Q&A", "scenarios": [],
    "description": {"text": (
        '"Question feed"(role=region) and "Answers"(role=region) and '
        '"Comments"(role=region) and "Question post"(role=region). '
        '"Score"(role=status) is the post score. '
        'An example question is "How can I safely retry an idempotent HTTP request?".')},
    "children": [],
}


def contract():
    return compile_contract(yaml.safe_dump(PACK), "prose")


class ProbeConfig(unittest.TestCase):
    def test_names_and_item_containers_are_embedded(self):
        config = probe_config(contract())
        self.assertIn("Question feed", config["names"])
        self.assertEqual(config["itemPrefixes"]["Question feed"], "Question ")
        self.assertIn("Score", config["statusNames"])

    def test_example_literals_travel_with_the_probe(self):
        self.assertIn("How can I safely retry an idempotent HTTP request?",
            probe_config(contract())["examples"])

    def test_the_source_is_a_playwright_script(self):
        source = probe_source(contract(), "http://localhost:4321")
        self.assertIn("require('playwright')", source)
        self.assertIn("http://localhost:4321", source)
        self.assertIn('"Question feed"', source)
        self.assertNotIn('"login"', source)

    def test_optional_login_is_embedded(self):
        source = probe_source(contract(), login={
            "email": "member@example.com", "password": "Secret123!"})
        self.assertIn("member@example.com", source)
        self.assertIn('input[type="password"]', source)


class SessionProbe(unittest.TestCase):
    def test_two_contexts_and_the_login_are_embedded(self):
        source = session_probe_source("http://localhost:4321", {
            "email": "member@example.com", "password": "Secret123!"})
        self.assertIn("newContext()", source)
        self.assertIn("member@example.com", source)
        self.assertIn("anonymous_leaks", source)


class ProbeSyntax(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_the_rendered_probe_parses(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        target = Path(directory.name) / "probe.cjs"
        target.write_text(probe_source(contract()), encoding="utf-8")
        result = subprocess.run(["node", "--check", str(target)],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
