import unittest

import yaml

from infrastructure.pipeline.contract import compile_contract
from infrastructure.pipeline.contract_audit import audit

PACK = {
    "id": "ROOT", "name": "Q&A", "scenarios": [],
    "description": {"text": "A question-and-answer community."},
    "children": [{
        "id": "REQ-1",
        "description": {"text": (
            '"Question feed"(role=region) and "Answers"(role=region) and '
            '"Comments"(role=region) and "Question post"(role=region). '
            '"Score"(role=status) is the post score. '
            'An example question is "How can I safely retry an idempotent HTTP '
            'request?".')},
        "children": [],
    }],
}


def contract():
    return compile_contract(yaml.safe_dump(PACK), "annotated")


GOOD_TEMPLATE = """\
<section role='region' aria-label='Question post'>
  <h1>{title}</h1><p>body</p>
  <section role='region' aria-label='Comments'>
    <section role='region' aria-label={'Comment ' + c.body}></section>
  </section>
</section>
<section role='region' aria-label='Answers'>
  <section role='region' aria-label={'Answer by ' + a.name}></section>
</section>
<section role='region' aria-label='Question feed'>
  <section role='region' aria-label={'Question ' + q.title}></section>
</section>
<div role='status' aria-label='Score'>1</div>
"""

GOOD_FILES = {
    "frontend/src/App.tsx": "import Question from './pages/Question'; <Question />",
    "frontend/src/pages/Question.tsx": GOOD_TEMPLATE.replace("{title}", "T"),
    "frontend/src/store.ts": "title: 'How can I safely retry an idempotent HTTP request?'",
}


def codes(findings):
    return [finding["code"] for finding in findings]


class CleanProduct(unittest.TestCase):
    def test_a_complete_scope_is_clean(self):
        self.assertEqual(audit(GOOD_FILES, contract()), [])


class ItemScopePlacement(unittest.TestCase):
    def test_items_rendered_outside_their_container_are_hard(self):
        files = {
            "frontend/src/pages/Question.tsx": (
                "<div><section role='region' aria-label={'Comment ' + c.body}></section>"
                "<section role='region' aria-label='Comments'></section></div>")}
        findings = audit(files, contract())
        codes = [f["code"] for f in findings]
        self.assertIn("item_scope", codes)
        self.assertNotIn("item_scope_soft", codes)

    def test_items_in_another_file_stay_soft(self):
        files = {
            "frontend/src/components/List.tsx":
                "<section role='region' aria-label={'Comment ' + c.body}></section>",
            "frontend/src/pages/Question.tsx":
                "<section role='region' aria-label='Comments'></section>"}
        findings = audit(files, contract())
        self.assertIn("item_scope_soft", [f["code"] for f in findings])


class UIContractFile(unittest.TestCase):
    def test_ui_key_labels_resolve_through_contract_ts(self):
        files = dict(GOOD_FILES)
        files["frontend/src/contract.ts"] = (
            "export const UI = {\n  answers: \"Answers\",\n} as const;")
        files["frontend/src/pages/Question.tsx"] = (
            "<section role='region' aria-label={UI.answers}></section>")
        findings = audit(files, contract())
        self.assertIn("item_scope", codes(findings))


class ControlNamedLikeARegion(unittest.TestCase):
    PACK = yaml.safe_dump({"id": "ROOT", "name": "Q", "children": [],
        "description": {"text": '"Comments"(role=region) and "Comment"(role=region).'},
        "scenarios": []})

    def test_a_control_sharing_a_region_name_is_not_nested(self):
        files = {"frontend/src/pages/Question.tsx":
            "<section role='region' aria-label='Comments'>"
            "<textarea aria-label='Comment'></textarea></section>"}
        findings = audit(files, compile_contract(self.PACK, "annotated"))
        self.assertNotIn("nested_region", codes(findings))


class Nesting(unittest.TestCase):
    def test_answers_nested_in_the_post_is_reported(self):
        files = dict(GOOD_FILES)
        files["frontend/src/pages/Question.tsx"] = GOOD_TEMPLATE.replace(
            "<section role='region' aria-label='Answers'>",
            "<section role='region' aria-label='Answers'>").replace(
            "</section>\n<section role='region' aria-label='Answers'>", "")
        files["frontend/src/pages/Question.tsx"] = """\
<section role='region' aria-label='Question post'>
  <section role='region' aria-label='Answers'>
    <section role='region' aria-label={'Answer by ' + a.name}></section>
  </section>
</section>
"""
        findings = audit(files, contract())
        self.assertIn("nested_region", codes(findings))

    def test_comments_inside_the_post_are_allowed(self):
        findings = audit(GOOD_FILES, contract())
        self.assertNotIn("nested_region", codes(findings))


class ItemScope(unittest.TestCase):
    def test_an_empty_feed_container_is_reported(self):
        files = dict(GOOD_FILES)
        files["frontend/src/pages/Question.tsx"] = GOOD_TEMPLATE.replace(
            "<section role='region' aria-label={'Question ' + q.title}></section>",
            "")
        findings = audit(files, contract())
        self.assertIn("item_scope", codes(findings))


class StatusRole(unittest.TestCase):
    def test_a_plain_text_metric_is_reported(self):
        files = dict(GOOD_FILES)
        files["frontend/src/pages/Question.tsx"] = GOOD_TEMPLATE.replace(
            "<div role='status' aria-label='Score'>1</div>",
            "<p>Score: 1</p>")
        findings = audit(files, contract())
        self.assertIn("status_role", codes(findings))


class Literals(unittest.TestCase):
    def test_a_paraphrased_example_is_reported(self):
        files = dict(GOOD_FILES)
        files["frontend/src/store.ts"] = "title: 'How do I safely retry?'"
        findings = audit(files, contract())
        self.assertIn("literal", codes(findings))


class Routes(unittest.TestCase):
    def test_an_unimported_page_is_reported(self):
        files = dict(GOOD_FILES)
        files["frontend/src/pages/Orphan.tsx"] = "export default function Orphan() {}"
        findings = audit(files, contract())
        self.assertIn("route", codes(findings))


if __name__ == "__main__":
    unittest.main()
