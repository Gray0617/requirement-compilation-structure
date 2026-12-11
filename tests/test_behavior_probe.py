import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

from infrastructure.pipeline.behavior_probe import (REQUIRED, probe_config,
    probe_source)
from infrastructure.pipeline.contract import compile_contract

PACK = {"id": "ROOT", "name": "Q&A", "scenarios": [],
    "description": {"text": (
        '"Ask Question"(role=button) opens the editor with "Title"(role=textbox), '
        '"Body"(role=textbox), "Tags"(role=textbox) and '
        '"Post Your Question"(role=button). '
        '"Question post"(role=region) contains "Your Answer"(role=textbox) and '
        '"Post Your Answer"(role=button); "Answers"(role=region) lists answers.')},
    "children": []}


def contract():
    return compile_contract(yaml.safe_dump(PACK), "prose")


class BehaviorProbe(unittest.TestCase):
    def test_the_flow_uses_the_pack_names(self):
        config = probe_config(contract(), "http://localhost:4321",
            {"email": "member@example.com", "password": "Secret123!"}, "Stack User")
        self.assertEqual(config["missing"], [])
        for name in REQUIRED:
            self.assertIn(name, config["names"])

    def test_the_source_has_login_publish_and_answer_steps(self):
        source = probe_source(probe_config(contract(), "http://localhost:4321",
            {"email": "member@example.com", "password": "Secret123!"}, "Stack User"))
        self.assertIn("require('playwright')", source)
        self.assertIn("member@example.com", source)
        self.assertIn("publish question", source)
        self.assertIn("answer visible in Answers", source)
        self.assertIn("Answer by ", source)


class ProbeSyntax(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_the_rendered_probe_parses(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        target = Path(directory.name) / "probe.cjs"
        target.write_text(probe_source(probe_config(contract(),
            "http://localhost:4321",
            {"email": "member@example.com", "password": "Secret123!"}, "Stack User")),
            encoding="utf-8")
        result = subprocess.run(["node", "--check", str(target)],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
