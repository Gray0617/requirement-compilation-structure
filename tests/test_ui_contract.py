import os
import unittest
from unittest.mock import patch

import yaml

from infrastructure.pipeline.ui_contract import (compact_contract, contract_findings,
    extract_contract, hard_names, score_against_gold)
from infrastructure.pipeline.ultra_fast import _static_findings

PROSE = """\
id: ROOT
description:
  text: |-
    The question feed is a container with the exact accessible name "Question feed".
    "Activity content" contains the created question title.
    Selecting python opens Python tag with its description and a feed.
    "Main navigation" provides Home, Questions, Tags and Users.
children: []
scenarios:
- id: SCN-1
  steps:
  - Given: |-
      Beijing is selected and Password123! is entered.
"""

GOLD = """\
id: ROOT
description:
  text: |-
    The "Question feed"(role=region) shows "Ask Question"(role=button).
children: []
scenarios: []
"""


class Extraction(unittest.TestCase):
    def test_prose_contract_recovers_named_containers(self):
        contract = extract_contract(PROSE)
        names = hard_names(contract)
        self.assertIn("Question feed", names)
        self.assertIn("Activity content", names)
        self.assertIn("Python tag", names)
        self.assertIn("Main navigation", names)

    def test_scenario_values_do_not_become_contract_names(self):
        self.assertNotIn("Beijing", hard_names(extract_contract(PROSE)))

    def test_navigation_items_are_parsed(self):
        navs = extract_contract(PROSE)["navs"]
        self.assertEqual(navs[0]["name"], "Main navigation")
        self.assertEqual(navs[0]["items"], ["Home", "Questions", "Tags", "Users"])

    def test_compact_table_has_names_only(self):
        table = compact_contract(extract_contract(PROSE))
        self.assertNotIn("soft_names", table)
        self.assertTrue(all("name" in row for rows in table.values() for row in rows))

    def test_gold_annotations_score_exactly(self):
        score = score_against_gold(GOLD)
        self.assertEqual(score["precision"], 1.0)
        self.assertEqual(score["recall"], 1.0)


class Findings(unittest.TestCase):
    contract = extract_contract(PROSE)

    def test_missing_named_region_is_reported(self):
        findings = contract_findings(
            {"frontend/src/App.tsx": "<main><h1>Home</h1></main>"}, self.contract)
        self.assertTrue(any("Question feed" in finding for finding in findings), findings)

    def test_rendered_region_is_clean(self):
        source = ("<section role='region' aria-label='Question feed'>"
                  "<article role='region' aria-label='Activity content'>"
                  "<h1>Python tag</h1></article></section>")
        findings = contract_findings({"frontend/src/App.tsx": source}, self.contract)
        self.assertFalse(any("Question feed" in finding or "Activity content" in finding
            for finding in findings), findings)

    def test_label_and_string_literal_count_as_evidence(self):
        source = ("<label htmlFor='x'>Edit Summary</label>"
                  "{show ? 'Hide password' : 'Show password'}")
        contract = {"pages": [], "navs": [], "regions": [],
                    "controls": [{"name": "Edit Summary"}, {"name": "Show password"}],
                    "soft_names": []}
        self.assertEqual(contract_findings({"frontend/src/App.tsx": source}, contract), [])


class FlagGating(unittest.TestCase):
    requirements = yaml.safe_dump({
        "id": "ROOT", "name": "prose",
        "description": {"text": "Selecting python opens Python tag with its feed."},
        "children": [], "scenarios": []})
    files = {"frontend/src/App.tsx": "<main><h1>Home</h1></main>"}

    def test_contract_findings_are_on_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            findings = _static_findings(self.files, self.requirements)
        self.assertTrue(any("Python tag" in finding for finding in findings), findings)

    def test_contract_findings_can_be_disabled(self):
        with patch.dict(os.environ, {"ULTRA_FAST_UI_CONTRACT": "0"}, clear=True):
            findings = _static_findings(self.files, self.requirements)
        self.assertFalse(any("Python tag" in finding for finding in findings), findings)


class SessionStateLeak(unittest.TestCase):
    requirements = yaml.safe_dump({"id": "ROOT", "name": "x", "children": [],
        "description": {"text": "The application persists its state."},
        "scenarios": []})
    leaky = {"frontend/src/store.ts":
        "type State = { currentUserId: string | null };\n"
        "fetch('/api/state/app', { method: 'PUT', body: JSON.stringify({ value: state }) });"}

    def test_persisting_the_session_is_reported(self):
        with patch.dict(os.environ, {"ULTRA_FAST_SHARED_SESSION": "1"}, clear=True):
            findings = _static_findings(self.leaky, self.requirements)
        self.assertTrue(any("currentUserId" in finding for finding in findings), findings)

    def test_a_state_write_without_a_session_field_is_clean(self):
        files = {"frontend/src/store.ts":
            "fetch('/api/state/app', { method: 'PUT', body: JSON.stringify({ value: state }) });"}
        with patch.dict(os.environ, {"ULTRA_FAST_SHARED_SESSION": "1"}, clear=True):
            findings = _static_findings(files, self.requirements)
        self.assertFalse(any("session field" in finding for finding in findings), findings)

    def test_a_sanitised_payload_is_not_a_leak(self):
        files = {"frontend/src/lib/store.ts":
            "const payload = { ...state, sessionUserId: null };\n"
            "fetch('/api/state/app', { method: 'PUT', body: JSON.stringify("
            "{ value: payload }) });"}
        with patch.dict(os.environ, {"ULTRA_FAST_SHARED_SESSION": "1"}, clear=True):
            findings = _static_findings(files, self.requirements)
        self.assertFalse(any("session field" in finding for finding in findings), findings)

    def test_an_inline_null_field_is_not_a_leak(self):
        files = {"frontend/src/store.ts":
            "fetch('/api/state/app', { method: 'PUT', body: JSON.stringify("
            "{ value: { ...state, sessionUserId: null } }) });"}
        with patch.dict(os.environ, {"ULTRA_FAST_SHARED_SESSION": "1"}, clear=True):
            findings = _static_findings(files, self.requirements)
        self.assertFalse(any("session field" in finding for finding in findings), findings)

    def test_an_inline_identity_field_is_a_leak(self):
        files = {"frontend/src/store.ts":
            "fetch('/api/state/app', { method: 'PUT', body: JSON.stringify("
            "{ value: { ...state, sessionUserId: state.userId } }) });"}
        with patch.dict(os.environ, {"ULTRA_FAST_SHARED_SESSION": "1"}, clear=True):
            findings = _static_findings(files, self.requirements)
        self.assertTrue(any("session field" in finding for finding in findings), findings)

    def test_an_undefined_assignment_is_not_a_leak(self):
        files = {"frontend/src/store.ts":
            "const payload = { ...state };\n"
            "payload.sessionUserId = undefined;\n"
            "fetch('/api/state/app', { method: 'PUT', body: JSON.stringify("
            "{ value: payload }) });"}
        with patch.dict(os.environ, {"ULTRA_FAST_SHARED_SESSION": "1"}, clear=True):
            findings = _static_findings(files, self.requirements)
        self.assertFalse(any("session field" in finding for finding in findings), findings)

    def test_a_destructured_field_is_not_a_leak(self):
        files = {"frontend/src/store.ts":
            "const { sessionUserId, ...shared } = state;\n"
            "fetch('/api/state/app', { method: 'PUT', body: JSON.stringify("
            "{ value: shared }) });"}
        with patch.dict(os.environ, {"ULTRA_FAST_SHARED_SESSION": "1"}, clear=True):
            findings = _static_findings(files, self.requirements)
        self.assertFalse(any("session field" in finding for finding in findings), findings)

    def test_a_deleted_or_nulled_field_is_not_a_leak(self):
        files = {"frontend/src/store.ts":
            "const payload = { ...state };\n"
            "delete payload.currentUser;\n"
            "payload.sessionUserId = null;\n"
            "fetch('/api/state/app', { method: 'PUT', body: JSON.stringify("
            "{ value: payload }) });"}
        with patch.dict(os.environ, {"ULTRA_FAST_SHARED_SESSION": "1"}, clear=True):
            findings = _static_findings(files, self.requirements)
        self.assertFalse(any("session field" in finding for finding in findings), findings)

    def test_an_enumerated_put_body_is_not_a_leak(self):
        # v61 keeps currentUser as a derived variable and enumerates the fields
        # it persists; only the PUT body may carry the session.
        files = {"frontend/src/App.tsx":
            "const currentUser = state.session ? state.accounts[0] : null;\n"
            "fetch('/api/state/app', { method: 'PUT', body: JSON.stringify("
            "{ value: { accounts: state.accounts, questions: state.questions } }) });"}
        with patch.dict(os.environ, {"ULTRA_FAST_SHARED_SESSION": "1"}, clear=True):
            findings = _static_findings(files, self.requirements)
        self.assertFalse(any("session field" in finding for finding in findings), findings)


class ContractFile(unittest.TestCase):
    requirements = yaml.safe_dump({
        "id": "ROOT", "name": "annotated",
        "description": {"text": '"Question feed"(role=region) shows "Ask Question"(role=button).'},
        "children": [], "scenarios": []})

    def test_a_missing_contract_file_is_reported(self):
        files = {"frontend/src/App.tsx": "<main />"}
        with patch.dict(os.environ, {"ULTRA_FAST_UI_CONTRACT": "1",
                "ULTRA_FAST_CONTRACT_FILE": "1"}, clear=True):
            findings = _static_findings(files, self.requirements)
        self.assertTrue(any("contract.ts" in finding for finding in findings), findings)

    def test_a_complete_contract_file_is_clean(self):
        files = {"frontend/src/App.tsx": "<main />",
                 "frontend/src/contract.ts":
                     "export const UI = { feed: 'Question feed', ask: 'Ask Question' };"}
        with patch.dict(os.environ, {"ULTRA_FAST_UI_CONTRACT": "1",
                "ULTRA_FAST_CONTRACT_FILE": "1"}, clear=True):
            findings = _static_findings(files, self.requirements)
        self.assertFalse(any("contract.ts" in finding for finding in findings), findings)


if __name__ == "__main__":
    unittest.main()
