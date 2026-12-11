import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from infrastructure.pipeline import ultra_fast
from infrastructure.pipeline.contract_audit import audit
from infrastructure.pipeline.contract_repair import (improved, plan_repair,
    verify_repair)
from tests.test_contract_audit import GOOD_FILES, PACK, contract

TITLE = "How can I safely retry an idempotent HTTP request?"
PATH = "frontend/src/pages/Question.tsx"


class TargetSelection(unittest.TestCase):
    def test_a_paraphrased_literal_targets_the_store(self):
        files = dict(GOOD_FILES)
        files["frontend/src/store.ts"] = "title: 'How do I safely retry?'"
        findings = audit(files, contract())
        plan = plan_repair(findings, files, contract())
        self.assertIn("frontend/src/store.ts", plan.files)
        self.assertIn("[literal]", plan.prompt)
        self.assertNotIn("frontend/src/App.tsx", plan.files)

    def test_a_missing_item_targets_its_page(self):
        files = dict(GOOD_FILES)
        files["frontend/src/pages/Question.tsx"] = GOOD_FILES[
            "frontend/src/pages/Question.tsx"].replace(
            "<section role='region' aria-label={'Question ' + q.title}></section>", "")
        findings = audit(files, contract())
        plan = plan_repair(findings, files, contract())
        self.assertIn("frontend/src/pages/Question.tsx", plan.files)

    def test_soft_findings_are_not_sent_to_repair(self):
        findings = [{"code": "item_scope_soft", "path": "x.tsx", "name": "Feed",
            "message": "verify at runtime", "severity": "soft"}]
        plan = plan_repair(findings, {"x.tsx": ""}, contract())
        self.assertEqual(plan.findings, [])
        self.assertEqual(plan.files, {})


class Verification(unittest.TestCase):
    def test_fixing_the_gap_is_improved(self):
        bad = dict(GOOD_FILES)
        bad["frontend/src/store.ts"] = "title: 'How do I safely retry?'"
        before = audit(bad, contract())
        after = audit(GOOD_FILES, contract())
        self.assertTrue(improved(before, after))
        self.assertEqual(verify_repair(before, GOOD_FILES, contract())["after"], 0)

    def test_introducing_a_new_gap_is_not_improved(self):
        before = audit(GOOD_FILES, contract())
        worse = dict(GOOD_FILES)
        worse["frontend/src/store.ts"] = "title: 'paraphrase'"
        self.assertFalse(improved(before, audit(worse, contract())))


class FakeModel:
    def __init__(self, response):
        self.response = response
        self.prompts = []

    def generate_json(self, prompt, payload, temperature=0.0, reasoning=None):
        self.prompts.append(prompt)
        return {"files": self.response(payload)}


class RepairPass(unittest.TestCase):
    def workspace(self, store):
        directory = tempfile.TemporaryDirectory()
        root = Path(directory.name)
        for path, text in GOOD_FILES.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        (root / "frontend/src/store.ts").write_text(store, encoding="utf-8")
        self.addCleanup(directory.cleanup)
        return root

    def test_the_pass_is_on_by_default(self):
        model = FakeModel(lambda payload: {
            "frontend/src/store.ts": GOOD_FILES["frontend/src/store.ts"]})
        files = dict(GOOD_FILES)
        files["frontend/src/store.ts"] = "title: 'How do I safely retry?'"
        output = self.workspace(files["frontend/src/store.ts"])
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(ultra_fast, "_build", return_value={
                    "returncode": 0, "output": ""}):
            result = ultra_fast._contract_repair_pass(model, yaml.safe_dump(PACK),
                output, files, _console())
        self.assertEqual(result["status"], "IMPROVED")

    def test_the_flag_off_skips_the_pass(self):
        model = FakeModel(lambda payload: {})
        with patch.dict(os.environ, {"ULTRA_FAST_CONTRACT_REPAIR": "0"}):
            result = ultra_fast._contract_repair_pass(model,
                yaml.safe_dump(PACK), self.workspace("title: 'paraphrase'"),
                dict(GOOD_FILES), _console())
        self.assertIsNone(result)
        self.assertEqual(model.prompts, [])

    def test_repairing_the_literal_keeps_the_pass(self):
        model = FakeModel(lambda payload: {
            "frontend/src/store.ts": GOOD_FILES["frontend/src/store.ts"]})
        files = dict(GOOD_FILES)
        files["frontend/src/store.ts"] = "title: 'How do I safely retry?'"
        output = self.workspace(files["frontend/src/store.ts"])
        with patch.dict(os.environ, {"ULTRA_FAST_CONTRACT_REPAIR": "1"}), \
                patch.object(ultra_fast, "_build", return_value={
                    "returncode": 0, "output": ""}):
            result = ultra_fast._contract_repair_pass(model, yaml.safe_dump(PACK),
                output, files, _console())
        self.assertEqual(result["status"], "IMPROVED")
        self.assertEqual((result["before"], result["after"]), (1, 0))
        self.assertIn(TITLE, files["frontend/src/store.ts"])
        self.assertIn(TITLE, (output / "frontend/src/store.ts").read_text(
            encoding="utf-8"))

    def test_a_wholesale_rewrite_is_reverted(self):
        stub = "export default function Question(){return <p>stub</p>}"
        model = FakeModel(lambda payload: {PATH: stub})
        files = {PATH: GOOD_FILES["frontend/src/pages/Question.tsx"] * 20}
        output = self.workspace(GOOD_FILES["frontend/src/store.ts"])
        with patch.dict(os.environ, {"ULTRA_FAST_CONTRACT_REPAIR": "1"}), \
                patch.object(ultra_fast, "_build", return_value={
                    "returncode": 0, "output": ""}):
            result = ultra_fast._contract_repair_pass(model, yaml.safe_dump(PACK),
                output, files, _console())
        self.assertEqual(result["status"], "REVERTED")
        self.assertEqual(result["reason"], "model rewrote the file")

    def test_a_repair_that_keeps_the_paraphrase_is_reverted(self):
        model = FakeModel(lambda payload: {
            "frontend/src/store.ts": "title: 'How do I safely retry?'"})
        files = dict(GOOD_FILES)
        files["frontend/src/store.ts"] = "title: 'How do I safely retry?'"
        output = self.workspace(files["frontend/src/store.ts"])
        with patch.dict(os.environ, {"ULTRA_FAST_CONTRACT_REPAIR": "1"}), \
                patch.object(ultra_fast, "_build", return_value={
                    "returncode": 0, "output": ""}):
            result = ultra_fast._contract_repair_pass(model, yaml.safe_dump(PACK),
                output, files, _console())
        self.assertEqual(result["status"], "REVERTED")
        self.assertNotIn(TITLE, (output / "frontend/src/store.ts").read_text(
            encoding="utf-8"))

    def test_a_clean_application_costs_no_model_call(self):
        model = FakeModel(lambda payload: {})
        with patch.dict(os.environ, {"ULTRA_FAST_CONTRACT_REPAIR": "1"}):
            result = ultra_fast._contract_repair_pass(model, yaml.safe_dump(PACK),
                self.workspace(GOOD_FILES["frontend/src/store.ts"]),
                dict(GOOD_FILES), _console())
        self.assertEqual(result, {"status": "CLEAN", "before": 0, "after": 0})
        self.assertEqual(model.prompts, [])


class _Console:
    def show(self, *args):
        pass


def _console():
    return _Console()


if __name__ == "__main__":
    unittest.main()
