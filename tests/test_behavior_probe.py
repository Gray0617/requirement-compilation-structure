import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from infrastructure.pipeline.behavior_probe import (REQUIRED, driver_module,
    probe_config, probe_result, probe_source, run_probe, target_files)
from infrastructure.pipeline.contract import compile_contract

BETA = """id: ROOT
name: Q&A
scenarios: []
children: []
description:
  text: |
    "Question feed"(role=region) displays Ask Question and question summaries.
    "Ask Question"(role=button) opens the editor with "Title"(role=textbox), "Body"(role=textbox) and "Tags"(role=textbox), and "Post Your Question"(role=button).
    "Answers"(role=region) lists answers in the question detail.
"""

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
        self.assertEqual(config["detail"], "Question post")
        for name in REQUIRED:
            self.assertIn(name, config["names"])

    def test_the_source_has_login_publish_and_answer_steps(self):
        source = probe_source(probe_config(contract(), "http://localhost:4321",
            {"email": "member@example.com", "password": "Secret123!"}, "Stack User"))
        self.assertIn("require(CONFIG.playwright || 'playwright')", source)
        self.assertIn("member@example.com", source)
        self.assertIn("publish question", source)
        self.assertIn("answer visible in Answers", source)
        self.assertIn("Answer by ", source)
        self.assertIn("stage = 'publish question'", source)
        self.assertIn("step.name === stage", source)
        self.assertIn("Log in control not found in the login form", source)
        self.assertIn("signed-in state not visible", source)
        self.assertIn("CONFIG.detail", source)
        self.assertIn("(?:minimum|at least) 8 characters", source)
        self.assertNotIn("}, null, 1)", source)

    def test_a_feed_only_pack_is_accepted(self):
        config = probe_config(compile_contract(BETA, "prose"),
            "http://localhost:4321",
            {"email": "member@example.com", "password": "Secret123!"}, "Stack User")
        self.assertEqual(config["missing"], [])
        self.assertIsNone(config["detail"])

    def test_a_supplied_module_path_is_embedded(self):
        source = probe_source({**probe_config(contract(), "http://localhost:4321",
            {"email": "member@example.com", "password": "Secret123!"}, "Stack User"),
            "playwright": "/opt/playwright/package"})
        self.assertIn("/opt/playwright/package", source)


class ProbeResult(unittest.TestCase):
    def test_the_last_json_line_wins(self):
        output = 'noise\n{"status": "FAIL", "steps": []}\n' \
            '{"status": "PASS", "steps": [{"name": "login", "ok": true}]}\n'
        self.assertEqual(probe_result(output)["status"], "PASS")

    def test_no_json_line_is_none(self):
        self.assertIsNone(probe_result(""))

    def test_the_driver_module_has_an_index(self):
        module = driver_module()
        if module:
            self.assertTrue((Path(module) / "index.js").is_file())


class RunProbe(unittest.TestCase):
    def test_a_missing_build_is_skipped(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        result = run_probe(Path(directory.name), {})
        self.assertEqual(result["status"], "SKIPPED")

    def test_missing_playwright_is_skipped(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / "frontend/dist").mkdir(parents=True)
        (root / "frontend/dist/index.html").write_text("", encoding="utf-8")
        (root / "backend/dist").mkdir(parents=True)
        (root / "backend/dist/server.js").write_text("", encoding="utf-8")
        with patch("infrastructure.pipeline.behavior_probe.driver_module",
                return_value=None):
            result = run_probe(root, {})
        self.assertEqual(result["status"], "SKIPPED")
        self.assertIn("playwright", result["reason"])


class Targets(unittest.TestCase):
    def test_the_question_post_step_targets_its_page(self):
        files = {"frontend/src/pages/Question.tsx":
            'export default function Q() { return (<section role="region" '
            'aria-label="Question post"><span>x</span></section>); }'}
        self.assertEqual(target_files(files,
            ["tags clickable in question post"]),
            ["frontend/src/pages/Question.tsx"])

    def test_an_unknown_step_has_no_target(self):
        self.assertEqual(target_files({}, ["mystery step"]), [])

    def test_the_file_with_the_most_controls_ranks_first(self):
        files = {
            "frontend/src/pages/Archives.tsx":
                "<h1>Title</h1><p>Archive</p>",
            "frontend/src/pages/Editor.tsx":
                "const a = 'Title'; const b = 'Body'; "
                "const c = 'Post Your Question';"}
        self.assertEqual(target_files(files, ["publish question"])[0],
            "frontend/src/pages/Editor.tsx")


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
