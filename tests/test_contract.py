import re
import unittest

import yaml

from infrastructure.pipeline.contract import (compile_contract, contract_module,
    gold_rows, score_contract, validate_contract)

PACK = {
    "id": "ROOT",
    "name": "Developer Q&A",
    "description": {"text": "A developer question-and-answer community."},
    "scenarios": [],
    "children": [{
        "id": "REQ-1",
        "name": "Discover",
        "description": {"text": (
            '"Question feed"(role=region) shows "Ask Question"(role=button) and '
            '"Question How can I retry?"(role=region). "Main navigation" '
            '(role=navigation) provides Home, Questions and Tags. '
            '"Python tag"(role=region) opens the tag page. '
            'An example question is "How can I safely retry an idempotent HTTP '
            'request in Node.js?" with tags. The existing member '
            'badge_user@example.com has Password123! and a Teacher badge.')},
        "children": [],
    }],
}


def pack_text() -> str:
    return yaml.safe_dump(PACK)


class AnnotatedCompile(unittest.TestCase):
    def setUp(self):
        self.contract = compile_contract(pack_text(), "annotated")

    def test_regions_carry_owner_and_role(self):
        rows = {row.name: row for row in self.contract.regions}
        self.assertIn("Question feed", rows)
        self.assertEqual(rows["Question feed"].owner, "REQ-1")
        self.assertEqual(rows["Question feed"].role, "region")
        self.assertEqual(rows["Question feed"].source, "annotation")

    def test_controls_navs_and_pages(self):
        self.assertTrue(any(row.name == "Ask Question" for row in self.contract.controls))
        navs = {row.name: row for row in self.contract.navs}
        self.assertIn("Main navigation", navs)
        self.assertIn("Questions", navs["Main navigation"].items)

    def test_literals_and_accounts(self):
        literals = {row.name for row in self.contract.literals}
        self.assertIn("How can I safely retry an idempotent HTTP request in Node.js?",
            literals)
        accounts = {row.name for row in self.contract.seeds}
        self.assertIn("badge_user@example.com", accounts)

    def test_schema_is_valid(self):
        self.assertEqual(validate_contract(self.contract.as_dict()), [])


class ProseCompile(unittest.TestCase):
    def setUp(self):
        self.contract = compile_contract(pack_text(), "prose")
        self.annotated = compile_contract(pack_text(), "annotated")

    def test_annotations_are_not_used_in_prose_mode(self):
        # The same pack in prose mode must infer names without reading (role=...).
        names = {row.name for group in ("regions", "navs", "controls")
            for row in getattr(self.contract, group)}
        self.assertIn("Question feed", names)

    def test_prose_mode_still_finds_examples_and_accounts(self):
        literals = {row.name for row in self.contract.literals}
        self.assertIn("How can I safely retry an idempotent HTTP request in Node.js?",
            literals)
        self.assertIn("badge_user@example.com", {row.name for row in self.contract.seeds})

    def test_score_is_computed_against_annotated_gold(self):
        score = score_contract(self.contract, self.annotated)
        self.assertGreater(score["gold"], 0)
        self.assertGreaterEqual(score["precision"], 0.0)
        self.assertLessEqual(score["precision"], 1.0)

    def test_owner_is_the_requirement_id(self):
        rows = [row for row in self.contract.literals]
        self.assertTrue(rows)
        self.assertEqual(rows[0].owner, "REQ-1")


class ContractModule(unittest.TestCase):
    def setUp(self):
        self.text = contract_module(compile_contract(pack_text(), "annotated"))

    def test_every_contract_name_appears_verbatim(self):
        self.assertIn('"Question feed"', self.text)
        self.assertIn('"Ask Question"', self.text)
        self.assertIn('"Main navigation"', self.text)

    def test_stated_examples_are_exported(self):
        self.assertIn("EXAMPLES", self.text)
        self.assertIn('"How can I safely retry an idempotent HTTP request in Node.js?"',
            self.text)

    def test_keys_are_unique_identifiers(self):
        keys = re.findall(r"^  (\w+): ", self.text, re.M)
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(all(re.fullmatch(r"[A-Za-z_]\w*", key) for key in keys))

    def test_item_instances_are_not_ui_names(self):
        text = contract_module(compile_contract(
            'id: R\nname: Q\ndescription: {text: \'"Answer by Stack User" and '
            '"Answer by Helpful User" and "Question feed".\'}\n', "prose"))
        self.assertNotIn("Answer by Stack User", text)
        self.assertIn("Question feed", text)

    def test_the_names_array_lists_each_name_once(self):
        array = self.text.split("export const NAMES = [", 1)[1].split("] as const;", 1)[0]
        names = re.findall(r'^  "(.*)",$', array, re.M)
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("Question feed", names)


class EmptyPack(unittest.TestCase):
    def test_warns_when_nothing_is_found(self):
        contract = compile_contract("id: ROOT\nname: empty\n", "prose")
        self.assertIn("no page names extracted", contract.warnings)


if __name__ == "__main__":
    unittest.main()
