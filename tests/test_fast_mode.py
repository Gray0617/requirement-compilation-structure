"""Speed-first switches and deterministic DDL lowering."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import yaml

from infrastructure.shared.agent.budgets import (clamp_attempts, clamp_tests,
    clamp_turns, fast_mode, model_timeout_seconds, skip_generated_tests,
    skip_independent_acceptance, ultra_fast_mode)
from infrastructure.shared.agent.loop import AgentExhausted, run_file_agent
from infrastructure.stages.requirements.tree import RequirementTree
from infrastructure.shared.agent.tools import FileTools
from infrastructure.shared.models.text import ModelUnavailable, TextModel
from infrastructure.pipeline import ultra_fast
from infrastructure.pipeline.ultra_fast import (_audit_says_complete, _chunk_budget,
    _chunk_report, _chunks, _domain_chunks, _clause_weights, _median_latency, _merge_allowed, _extended_deadline, _failure_budget, _gap_audit, _maybe_seed_repair,
    _control_labels, _duplicate_controls, _duplicate_pages, _full_context_files,
    _new_duplicates, _page_guard, _page_headings,
    _part_reasoning, _payload, _request_part, _requirement_depth, _resume_state,
    _role_contracts, _instructions, _region_findings, _repair_files,
    _role_findings, _new_findings, _requirement_tokens, _coverage_retreat,
    _critical_entries,
    COMPILER_OWNED,
    _plan_skeleton, _compile_single,
    _branch_map,
    _scoped_files,
    _shared_state, _formula_pack, _rules_v2, _duplicate_cell_roles, _feature_checklist,
    _feature_gaps_from_sources,
    _missing_role_literals,
    _status_label_only, _case_mismatch, _unrendered_pages, _route_regression,
    _mount_write_loops, _quoted_regions,
    _seed_accounts, _seed_gaps, _shell_rewrite, _split_group,
    _prose_pack, _strip_prose_rules, INSTRUCTIONS,
    _static_findings, _timeout_action, _valid_files, _form_guard,
    role_contracts_enabled, should_ultra_fast, CONTRACT_FILE,
    _contract_module_text, _contract_usage, _behavior_check, _maybe_behavior_check,
    _probe_account)
from infrastructure.stages.database.prebuilt import render_table_sql


class StreamingModel(unittest.TestCase):
    class Delta:
        def __init__(self, content):
            self.content = content
            self.refusal = None

    class Message:
        pass

    class Choice:
        def __init__(self, content, finish=None):
            self.delta = StreamingModel.Delta(content)
            self.finish_reason = finish

    class Chunk:
        def __init__(self, choices):
            self.choices = choices

    def model(self, chunks):
        class Completions:
            def create(self, **options):
                self.options = options
                return iter(chunks)

        class Chat:
            completions = Completions()

        class Client:
            chat = Chat()

        model = TextModel.__new__(TextModel)
        model.name = "test-model"
        model.max_output_tokens = 1000
        model.json_mode = True
        model._token_parameter = "max_completion_tokens"
        model._reasoning_supported = True
        model.client = Client()
        return model

    def test_a_streamed_completion_joins_content_chunks(self):
        chunks = [self.Chunk([]), self.Chunk([self.Choice('{"files": ')]),
            self.Chunk([self.Choice('{}}', finish="stop")])]
        model = self.model(chunks)
        content, finish, refusal = model._stream(
            [{"role": "user", "content": "hi"}], "low", None)
        self.assertEqual(content, '{"files": {}}')
        self.assertEqual(finish, "stop")
        self.assertIsNone(refusal)

    def test_the_stream_uses_a_stall_read_timeout(self):
        model = self.model([self.Chunk([self.Choice('{}', finish="stop")])])
        model._stream([{"role": "user", "content": "hi"}], "low", None)
        timeout = model.client.chat.completions.options["timeout"]
        self.assertLess(timeout.read, 420)

    def test_generate_json_uses_the_stream_when_enabled(self):
        model = self.model([self.Chunk([self.Choice('{"ok": true}', finish="stop")])])
        with patch.dict(os.environ, {"ULTRA_FAST_STREAM": "1"}, clear=True):
            self.assertEqual(model.generate_json("system", {"x": 1}), {"ok": True})


class SinglePassRetry(unittest.TestCase):
    requirements = "id: ROOT\nname: Notes\nchildren: []"
    monolith = {"frontend/src/App.tsx": "export function App() { return null; }"}
    modular = {"frontend/src/App.tsx": "export function App() { return <Home/>; }",
        "frontend/src/pages/Home.tsx": "<h1>Home</h1>"}

    def run_single(self, env, retried):
        with patch.dict(os.environ, env, clear=True),                 patch("infrastructure.pipeline.ultra_fast._request_part",
                    side_effect=[self.monolith, retried]) as request,                 patch("infrastructure.pipeline.ultra_fast._write"),                 patch("infrastructure.pipeline.ultra_fast.save_json"),                 patch("infrastructure.pipeline.ultra_fast._repair",
                    side_effect=[{"returncode": 1, "output": "boom"},
                        {"returncode": 0, "output": ""}]):
            report, files = _compile_single(Mock(), self.requirements, Path("."),
                Path("."), Mock(), [], {})
        return report, files, request

    def test_retry_is_off_by_default(self):
        report, files, request = self.run_single({}, self.modular)
        self.assertIsNone(report)
        self.assertEqual(request.call_count, 1)

    def test_one_modular_retry_replaces_the_chunked_fallback(self):
        report, files, request = self.run_single({"ULTRA_FAST_SINGLE_RETRY": "1"},
            self.modular)
        self.assertEqual(request.call_count, 2)
        self.assertEqual(report["status"], "GREEN")
        self.assertIn("frontend/src/pages/Home.tsx", files)

    def run_timeout(self, env, first):
        with patch.dict(os.environ, env, clear=True), \
                patch("infrastructure.pipeline.ultra_fast._request_part",
                    side_effect=[first, self.monolith]) as request, \
                patch("infrastructure.pipeline.ultra_fast._write"), \
                patch("infrastructure.pipeline.ultra_fast.save_json"), \
                patch("infrastructure.pipeline.ultra_fast._repair",
                    return_value={"returncode": 0, "output": ""}):
            report, files = _compile_single(Mock(), self.requirements, Path("."),
                Path("."), Mock(), [], {})
        return report, files, request

    def test_a_timeout_is_retried_once_before_the_chunked_fallback(self):
        report, files, request = self.run_timeout({},
            RuntimeError("Request timed out."))
        self.assertEqual(request.call_count, 2)
        self.assertIsNotNone(report)

    def test_the_timeout_retry_can_be_disabled(self):
        report, files, request = self.run_timeout(
            {"ULTRA_FAST_SINGLE_TIMEOUT_RETRY": "0"}, RuntimeError("Request timed out."))
        self.assertEqual(request.call_count, 1)
        self.assertIsNone(report)


class PlanSkeleton(unittest.TestCase):
    requirements = """
id: ROOT
name: Shop
children:
- id: REQ-1
  name: Cart
  description:
    text: '"Cart"(role=link) opens the basket.'
  image:
  - reference: reference/homepage.png
    page: home
  children:
  - id: REQ-1.1
    name: Checkout
    description:
      text: '"Checkout"(role=button) pays.'
    image:
    - reference: reference/checkout.png
      page: checkout_confirmation
"""

    def test_one_page_per_pack_label_with_stable_routes(self):
        plan = _plan_skeleton(self.requirements)
        paths = [entry["path"] for entry in plan["files"]]
        self.assertEqual(paths[0], "frontend/src/App.tsx")
        self.assertIn("frontend/src/pages/Home.tsx", paths)
        self.assertIn("frontend/src/pages/CheckoutConfirmation.tsx", paths)
        routes = {route["path"]: route["page"] for route in plan["routes"]}
        self.assertEqual(routes["/"], "frontend/src/pages/Home.tsx")
        self.assertEqual(routes["/checkout-confirmation"],
            "frontend/src/pages/CheckoutConfirmation.tsx")

    def test_repeated_labels_appear_once(self):
        text = ("id: ROOT\nname: Shop\nchildren:\n- id: REQ-1\n  name: A\n"
            "  image:\n  - page: home\n  children:\n"
            "  - id: REQ-1.1\n    name: B\n    image:\n    - page: home\n")
        plan = _plan_skeleton(text)
        paths = [entry["path"] for entry in plan["files"]]
        self.assertEqual(paths.count("frontend/src/pages/Home.tsx"), 1)

    def test_shared_entries_come_from_critical_labels(self):
        leaves = "".join(f"""
  - id: REQ-{index}.1
    name: Step {index}
    description:
      text: '"Cart"(role=link) shows the basket.'
""" for index in range(1, 4))
        text = ("id: ROOT\nname: Shop\nchildren:\n- id: REQ-0\n  name: Entry\n"
            "  image:\n  - page: home\n  children:" + leaves)
        plan = _plan_skeleton(text)
        self.assertIn("Cart", plan["shared_entries"])

    def test_no_page_labels_means_no_plan(self):
        self.assertIsNone(_plan_skeleton("id: ROOT\nchildren: []"))


class CriticalEntries(unittest.TestCase):
    pack = {
        "id": "ROOT", "name": "Shop", "description": {"text": "A storefront."},
        "scenarios": [],
        "children": [
            {"id": f"REQ-{index}", "name": f"Flow {index}", "description": {"text": text},
             "scenarios": [], "children": []}
            for index, text in enumerate([
                'Open "Cart"(role=link) and press "Save"(role=button).',
                'The "Cart"(role=link) count updates after "Save"(role=button).',
                'Use "Cart"(role=link) or "Wishlist"(role=link), then "Save"(role=button).',
                '"Wishlist"(role=link) opens the list.',
                'Press "Save"(role=button) again.'], start=1)],
    }

    def test_a_shared_entry_link_is_reported_with_its_degree(self):
        entries = _critical_entries(self.pack, minimum=3)
        self.assertEqual([entry["name"] for entry in entries], ["Cart"])
        self.assertEqual(entries[0]["leaves"], 3)
        self.assertEqual(entries[0]["role"], "link")

    def test_per_record_actions_are_not_entry_points(self):
        names = [entry["name"] for entry in _critical_entries(self.pack, minimum=2)]
        self.assertNotIn("Save", names)

    def test_a_name_below_the_threshold_is_skipped(self):
        names = [entry["name"] for entry in _critical_entries(self.pack, minimum=4)]
        self.assertEqual(names, [])


class LatencyBudget(unittest.TestCase):
    def test_median_uses_only_the_last_five_parts(self):
        self.assertEqual(_median_latency([]), 0.0)
        self.assertEqual(_median_latency([10, 20, 30]), 20)
        self.assertEqual(_median_latency([1, 2, 3, 4, 5, 100]), 4)

    def test_merging_is_disabled_when_calls_are_near_the_timeout(self):
        with patch.dict(os.environ, {"FAST_MODEL_TIMEOUT_SECONDS": "420"}, clear=True):
            self.assertTrue(_merge_allowed([150, 200]))
            self.assertFalse(_merge_allowed([380, 400]))
            self.assertFalse(_merge_allowed([]))

    def test_deadline_extends_only_while_parts_still_finish(self):
        # 16 groups x 268 s cannot fit the 4200 s budget; extend to cover them.
        started, now, budget = 0.0, 3000.0, 4200.0
        deadline = _extended_deadline(budget, started, now, 6, [200, 260, 270], cap=6600)
        self.assertGreater(deadline, budget)
        self.assertLessEqual(deadline, 6600)
        # A healthy provider already fits, so the original deadline stays.
        self.assertEqual(_extended_deadline(budget, started, now, 6, [100, 110], cap=6600), budget)
        # Stalled calls near the timeout must not extend the run at all.
        self.assertEqual(_extended_deadline(budget, started, now, 6, [380, 400], cap=6600), budget)
        # The cap bounds the extension, and never shrinks an explicit budget.
        self.assertEqual(_extended_deadline(budget, started, now, 40, [270], cap=6600), 6600)
        self.assertEqual(_extended_deadline(9000, 0.0, 3000.0, 40, [270], cap=6600), 9000)


class ExprRuntime(unittest.TestCase):
    def test_the_template_ships_a_compiler_owned_evaluator(self):
        template = (Path(__file__).resolve().parents[1]
            / "infrastructure/shared/project/templates/frontend/src/expr-runtime.ts")
        self.assertTrue(template.is_file())
        self.assertIn("evaluateExpression", template.read_text(encoding="utf-8"))
        self.assertIn("frontend/src/expr-runtime.ts", COMPILER_OWNED)


class SharedStateTrigger(unittest.TestCase):
    def test_sheet_and_github_session_wording_enables_server_state(self):
        self.assertTrue(_shared_state(
            "The workbook remains visible in the same or a later browser session."))
        self.assertTrue(_shared_state(
            "The visitor starts in a fresh unauthenticated browser session."))
        self.assertTrue(_shared_state("two independent browser contexts"))

    def test_the_override_reaches_competition_packs_only(self):
        gated = _instructions({}, shared=True, override=True)
        self.assertIn("OVERRIDE of the earlier persistence and backend bullets", gated)
        self.assertIn("do NOT apply to this application", gated)
        self.assertNotIn("OVERRIDE of the earlier",
            _instructions({}, shared=True, override=False))
        self.assertNotIn("OVERRIDE of the earlier", _instructions({}, shared=False))

    def test_a_bare_fresh_browser_mention_does_not_trigger(self):
        # 12306/bookstack/keep only say "fresh browser"; v52 without the rule
        # scored 128/142 and 86/142 while v54/v55 with it scored 47-97.
        self.assertFalse(_shared_state("A fresh browser opens the workspace."))
        self.assertFalse(_shared_state("Open the page in a web browser."))
        self.assertFalse(_shared_state(""))


class FormulaRuleTrigger(unittest.TestCase):
    def test_spreadsheet_pack_receives_the_formula_rule(self):
        self.assertTrue(_formula_pack("The spreadsheet workbook keeps formulas."))
        self.assertIn("evaluateExpression", _instructions({}, formula=True))
        self.assertNotIn("expr-runtime", _instructions({}, formula=False))

    def test_other_packs_do_not_receive_the_formula_rule(self):
        self.assertFalse(_formula_pack(
            "Users ask questions and add answers; a user's reputation is computed."))
        self.assertFalse(_formula_pack("Create a repository and open an issue."))
        self.assertFalse(_formula_pack(""))


class ProseRuleGating(unittest.TestCase):
    def test_annotated_packs_drop_the_prose_bullets(self):
        prompt = _instructions({}, shared=False, prose=False)
        self.assertNotIn("- Seed example records:", prompt)
        self.assertNotIn("- Named content areas:", prompt)
        self.assertNotIn("- Content feeds and catalogs:", prompt)

    def test_prose_packs_keep_the_prose_bullets(self):
        prompt = _instructions({}, shared=False, prose=True)
        self.assertIn("- Seed example records:", prompt)
        self.assertIn("- Content feeds and catalogs:", prompt)

    def test_the_gate_uses_annotations_and_formulas(self):
        self.assertFalse(_prose_pack("A feed region with (role=region) names."))
        self.assertTrue(_prose_pack("A prose pack that names things in sentences."))
        self.assertFalse(_prose_pack("A workbook where =SUM(A1:B2) is evaluated."))

    def test_stripping_keeps_the_rest_of_the_instructions(self):
        stripped = _strip_prose_rules(INSTRUCTIONS)
        self.assertNotIn("- Named content areas:", stripped)
        self.assertNotIn("- Render each user-generated content detail", stripped)
        self.assertIn("- Accessible names are contracts.", stripped)

    def test_prose_packs_get_the_thread_rule(self):
        self.assertIn("Q&A thread boundaries", _instructions({}, prose=True))
        self.assertNotIn("Q&A thread boundaries", _instructions({}, prose=False))


class FeatureChecklist(unittest.TestCase):
    SHEET = """name: Root
children:
  - name: Module
    children:
      - name: Group
        children:
          - name: Feature A
          - name: Feature B
          - name: Feature C
          - name: Feature D
          - name: Feature E
          - name: Feature F
          - name: Feature G
          - name: Feature H
"""

    def test_the_deepest_feature_level_is_chosen(self):
        self.assertEqual(_feature_checklist(self.SHEET), [f"Feature {c}" for c in "ABCDEFGH"])

    def test_a_tree_without_a_feature_level_returns_nothing(self):
        self.assertEqual(_feature_checklist("name: Root\nchildren:\n  - name: Only\n"), [])


class FeatureLiteralGaps(unittest.TestCase):
    TREE = """name: Root
children:
  - name: Module
    children:
      - name: Group
        children:
          - name: Feature A
            description: {text: 'The page provides "Widget panel" per requirement.'}
          - name: Feature B
            description: {text: 'The page provides "Filter Region".'}
          - name: Feature C
          - name: Feature D
          - name: Feature E
          - name: Feature F
          - name: Feature G
          - name: Feature H
"""

    def test_missing_quoted_controls_name_the_feature(self):
        gaps = _feature_gaps_from_sources(self.TREE, {"a.tsx": "Filter Region exists"})
        self.assertEqual([gap["feature"] for gap in gaps], ["Feature A"])
        self.assertEqual(gaps[0]["missing"], ["Widget panel"])

    def test_every_control_present_means_no_gaps(self):
        gaps = _feature_gaps_from_sources(self.TREE,
            {"a.tsx": "Widget panel and Filter Region are both rendered"})
        self.assertEqual(gaps, [])


class TextAudits(unittest.TestCase):
    def test_a_status_repeating_its_label_is_reported(self):
        text = "<p role=\"status\" aria-label='Profile update'>Profile update</p>"
        self.assertEqual(_status_label_only({"a.tsx": text}), [("a.tsx", "Profile update")])
        self.assertEqual(_status_label_only({"a.tsx":
            "<p role=\"status\" aria-label='Profile update'>Your information has been updated</p>"}), [])

    def test_a_wrong_case_literal_is_reported(self):
        requirements = """name: Root
children:
  - name: Group
    children:
      - name: Item
        description: {text: 'A product with "cotton" composition and "Hummingbird" brand.'}
"""
        self.assertIn("cotton", _case_mismatch({"a.tsx": "Cotton"}, requirements))
        self.assertEqual(_case_mismatch({"a.tsx": "cotton"}, requirements), [])

    def test_duplicate_names_are_not_carried_into_findings(self):
        # A Reply button next to a Reply field is the normal comments layout;
        # P3's premise (the lookup becomes ambiguous) failed on the real suite.
        findings = _static_findings({"frontend/src/Comments.tsx":
            "<button aria-label='Reply'>x</button><input placeholder='Reply' />"})
        self.assertFalse(any("Reply" in finding for finding in findings))


class DuplicateCellRoles(unittest.TestCase):
    BAD = ("<table role='grid'><tbody><tr><td>"
        "<input role='gridcell' aria-label={address} /></td></tr></tbody></table>")
    GOOD = ("<div role='grid'><div role='gridcell' aria-label='A1' /></div>")

    def test_native_table_cells_with_an_extra_role_are_reported(self):
        self.assertEqual(_duplicate_cell_roles({"frontend/src/pages/Worksheet.tsx": self.BAD}),
            ["frontend/src/pages/Worksheet.tsx"])
        self.assertEqual(_duplicate_cell_roles({"frontend/src/pages/Worksheet.tsx": self.GOOD}), [])

    def test_the_finding_names_the_fix(self):
        findings = _static_findings({"frontend/src/pages/Worksheet.tsx": self.BAD})
        self.assertTrue(any("exposed twice" in f and "aria-label on its td" in f for f in findings))


class RoleLiteralAudit(unittest.TestCase):
    REQ = ('The form contains "Email"(role=textbox) and '
        '"Forgot password?"(role=button). The feed uses "Tag <name>"(role=region).')

    def test_missing_role_annotated_literal_is_reported(self):
        hits = _missing_role_literals(self.REQ, {"a.tsx": "<input aria-label='Email' />"})
        self.assertEqual(hits, [("Forgot password?", "button")])

    def test_present_literal_is_not_reported(self):
        self.assertEqual(_missing_role_literals(self.REQ, {"a.tsx":
            "Email Forgot password? Tag text"}), [])

    def test_placeholders_are_ignored(self):
        hits = _missing_role_literals(self.REQ, {"a.tsx": "Email"})
        self.assertNotIn("Tag <name>", [literal for literal, _ in hits])


class RulesV2Gate(unittest.TestCase):
    def test_only_github_loses_rules_v2(self):
        os.environ["ULTRA_FAST_RULES_V2"] = "1"
        self.assertFalse(_rules_v2("Open a pull request in the repository."))
        self.assertTrue(_rules_v2("The workbook keeps formulas in each worksheet."))
        self.assertTrue(_rules_v2("Users ask questions and post answers."))
        self.assertNotIn("A named region contains exactly",
            _instructions({}, v2=_rules_v2("a pull request in a repository")))

    def test_master_flag_still_disables_rules_v2_everywhere(self):
        os.environ["ULTRA_FAST_RULES_V2"] = "0"
        try:
            self.assertFalse(_rules_v2("Users ask questions and post answers."))
            self.assertNotIn("A named region contains exactly", _instructions({}))
        finally:
            os.environ["ULTRA_FAST_RULES_V2"] = "1"

    def test_a_password_length_message_uses_the_digit_form(self):
        os.environ["ULTRA_FAST_RULES_V2"] = "1"
        self.assertTrue(_rules_v2("Users ask questions and post answers."))
        self.assertIn("at least 8 characters", ultra_fast.INSTRUCTIONS)


class DomainChunks(unittest.TestCase):
    def tree(self, spec):
        return RequirementTree(yaml.safe_load(spec))

    def leaf(self, rid):
        return f"""{{id: {rid}, name: {rid}, scenarios: [{{steps: [{{Given: g, When: w, Then: t}}]}}]}}"""

    def test_a_small_subtree_never_splits_across_groups(self):
        children = ", ".join(self.leaf(f"A{index}") for index in range(3))
        tree = self.tree(f"""id: ROOT
name: Shop
children:
  - id: A
    name: A
    children: [{children}]
  - id: B
    name: B
    children: [{", ".join(self.leaf(f"B{index}") for index in range(3))}]
  - id: C
    name: C
    children: [{", ".join(self.leaf(f"C{index}") for index in range(3))}]
""")
        groups = _domain_chunks(tree)
        for name in ("A", "B", "C"):
            home = [group for group in groups if any(leaf.startswith(name) for leaf in group)]
            self.assertEqual(len(home), 1, name)
        self.assertTrue(all(len(group) <= 8 for group in groups))

    def test_a_large_subtree_splits_at_its_children(self):
        def child(prefix, count):
            return f"""{{id: {prefix}, name: {prefix}, children: [{", ".join(self.leaf(f"{prefix}{index}") for index in range(count))}]}}"""
        tree = self.tree(f"""id: ROOT
name: Shop
children:
  - id: A
    name: A
    children: [{child("A1", 5)}, {child("A2", 5)}]
  - id: Z
    name: Z
    children: [{", ".join(self.leaf(f"Z{index}") for index in range(6))}]
""")
        groups = _domain_chunks(tree)
        a1 = [group for group in groups if any(leaf.startswith("A1") for leaf in group)]
        a2 = [group for group in groups if any(leaf.startswith("A2") for leaf in group)]
        self.assertEqual(len(a1), 1)
        self.assertEqual(len(a2), 1)
        self.assertEqual(sum(len(group) for group in groups), 16)


class DensePacks(unittest.TestCase):
    class Tree:
        def __init__(self, leaves, own_steps, steps):
            self.leaves = leaves
            self.own_steps = own_steps
            self.steps = steps

    def tree(self, leaves, clauses, combined):
        own, steps = {}, {}
        for index in range(leaves):
            leaf = f"L{index}"
            own[leaf] = []
            if combined:
                for part in range(max(1, clauses // 3)):
                    sid = f"{leaf}-S{part}"
                    steps[sid] = {"Given": "g", "When": "w", "Then": "t"}
                    own[leaf].append(sid)
            else:
                for part in range(clauses):
                    keyword = ("Given", "When", "Then")[part % 3]
                    sid = f"{leaf}-{part}"
                    steps[sid] = {keyword: "x"}
                    own[leaf].append(sid)
        return self.Tree([f"L{index}" for index in range(leaves)], own, steps)

    def test_clause_weights_are_the_same_for_both_serializations(self):
        combined = _clause_weights(self.tree(4, 3, combined=True))
        keyword = _clause_weights(self.tree(4, 3, combined=False))
        self.assertEqual(set(combined.values()), {3})
        self.assertEqual(set(keyword.values()), {3})

    def test_a_dense_pack_keeps_two_leaves_per_group(self):
        tree = self.tree(10, 9, combined=True)
        with patch.dict(os.environ, {}, clear=True):
            groups = _chunks(tree, depth=3)
        self.assertTrue(all(len(group) <= 2 for group in groups))
        self.assertEqual(sum(len(group) for group in groups), 10)

    def test_a_light_pack_keeps_eight_leaf_groups(self):
        tree = self.tree(16, 3, combined=True)
        with patch.dict(os.environ, {}, clear=True):
            groups = _chunks(tree, depth=3)
        self.assertEqual(len(groups[0]), 4)
        self.assertEqual(len(groups[1]), 8)

    def test_the_budget_can_be_lowered_by_environment(self):
        tree = self.tree(10, 9, combined=True)
        with patch.dict(os.environ, {"ULTRA_FAST_CHUNK_CLAUSES": "10"}, clear=True):
            groups = _chunks(tree, depth=3)
        self.assertTrue(all(len(group) <= 2 for group in groups))

    def test_a_sparse_pack_ignores_the_clause_cap(self):
        # SO/PS/12306 are sparse; a five-leaf cut split pages and flows across
        # requests and SO fell from 55/66 to 11/66 (2026-12-04).
        tree = self.tree(18, 4, combined=True)
        with patch.dict(os.environ, {"ULTRA_FAST_CHUNK_CLAUSES": "10"}, clear=True):
            groups = _chunks(tree, depth=3)
        self.assertEqual(len(groups[0]), 4)
        self.assertEqual(len(groups[1]), 8)


class StepDenseChunking(unittest.TestCase):
    class Tree:
        def __init__(self, leaves, steps):
            self.leaves = leaves
            self.own_steps = {leaf: list(range(count)) for leaf, count in zip(leaves, steps)}

    def test_sparse_packs_keep_four_leaves(self):
        tree = self.Tree(["A", "B", "C", "D", "E"], [1, 2, 1, 2, 1])
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_chunks(tree), [["A", "B", "C", "D"], ["E"]])

    def test_dense_packs_split_on_the_step_budget(self):
        tree = self.Tree(["A", "B", "C", "D"], [12, 12, 12, 12])
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_chunks(tree), [["A", "B"], ["C", "D"]])

    def test_one_dense_leaf_still_gets_its_own_group(self):
        tree = self.Tree(["A", "B"], [40, 3])
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_chunks(tree), [["A"], ["B"]])

    def test_a_scaffold_group_stays_small_before_larger_chunks(self):
        tree = self.Tree(list("ABCDEFGHIJ"), [1] * 10)
        environment = {"ULTRA_FAST_CHUNK_LEAVES": "8",
            "ULTRA_FAST_SCAFFOLD_LEAVES": "4"}
        with patch.dict(os.environ, environment, clear=True):
            self.assertEqual(_chunks(tree), [["A", "B", "C", "D"],
                ["E", "F", "G", "H", "I", "J"]])

    def test_larger_chunks_apply_when_the_scaffold_is_switched_off(self):
        tree = self.Tree(list("ABCDEFGHIJ"), [1] * 10)
        environment = {"ULTRA_FAST_CHUNK_LEAVES": "8",
            "ULTRA_FAST_SCAFFOLD_LEAVES": "0"}
        with patch.dict(os.environ, environment, clear=True):
            self.assertEqual(_chunks(tree), [["A", "B", "C", "D", "E", "F", "G", "H"],
                ["I", "J"]])

    def test_a_deeply_nested_pack_keeps_four_leaf_groups(self):
        tree = self.Tree(list("ABCDEFGHIJ"), [1] * 10)
        environment = {"ULTRA_FAST_SCAFFOLD_LEAVES": "0"}
        with patch.dict(os.environ, environment, clear=True):
            self.assertEqual(_chunks(tree, depth=5), [["A", "B", "C", "D"],
                ["E", "F", "G", "H"], ["I", "J"]])

    def test_a_flat_pack_uses_eight_leaf_groups(self):
        tree = self.Tree(list("ABCDEFGHIJ"), [1] * 10)
        environment = {"ULTRA_FAST_SCAFFOLD_LEAVES": "0"}
        with patch.dict(os.environ, environment, clear=True):
            self.assertEqual(_chunks(tree, depth=3), [["A", "B", "C", "D", "E", "F",
                "G", "H"], ["I", "J"]])

    def test_requirement_depth_counts_levels(self):
        flat = {"id": "R", "children": [{"id": "A"}, {"id": "B"}]}
        nested = {"id": "R", "children": [{"id": "A", "children": [
            {"id": "A1", "children": [{"id": "A11"}]}]}]}
        self.assertEqual(_requirement_depth({"id": "R"}), 1)
        self.assertEqual(_requirement_depth(flat), 2)
        self.assertEqual(_requirement_depth(nested), 4)


class NewRequirementPackSchema(unittest.TestCase):
    """2026-11 packs omit scenario/step ids and use keyword/content steps."""

    pack = {"id": "ROOT", "name": "Root", "children": [{"id": "REQ-1-1-1", "name": "Register",
        "scenarios": [{"name": "REQ-1-1-1: Register a new account",
            "steps": [{"keyword": "GIVEN", "content": "the visitor opens the page"},
                {"keyword": "THEN", "content": "the account is created"}]}]}]}

    def test_derives_ids_and_maps_keyword_steps(self):
        tree = RequirementTree(self.pack)
        self.assertEqual(tree.leaves, ["REQ-1-1-1"])
        steps = list(tree.steps)
        self.assertEqual(steps, ["REQ-1-1-1-STEP1", "REQ-1-1-1-STEP2"])
        text = tree.concatenated_steps("REQ-1-1-1")
        self.assertIn("Scenario REQ-1-1-1: Register a new account", text)
        self.assertIn("Given: the visitor opens the page", text)
        self.assertIn("Then: the account is created", text)

    def test_declared_ids_still_win(self):
        pack = {"id": "ROOT", "children": [{"id": "REQ-1", "scenarios": [{"id": "SC-1",
            "steps": [{"id": "S-1", "Given": "legacy step"}]}]}]}
        tree = RequirementTree(pack)
        self.assertEqual(list(tree.steps), ["S-1"])
        self.assertIn("legacy step", tree.concatenated_steps("REQ-1"))


class RunnerDetection(unittest.TestCase):
    def test_runner_mount_detection(self):
        from infrastructure.shared.agent import budgets
        with TemporaryDirectory() as root:
            with patch.dict(os.environ, {}, clear=True):
                with patch.object(budgets, "RUNNER_PATHS", (root,)):
                    self.assertTrue(fast_mode())

    def test_absent_runner_mount_stays_quality(self):
        from infrastructure.shared.agent import budgets
        with patch.dict(os.environ, {}, clear=True):
            with patch.object(budgets, "RUNNER_PATHS", ("Z:/no/such/path",)):
                self.assertFalse(fast_mode())


class FastModeFlags(unittest.TestCase):
    def test_local_runs_default_to_quality(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(fast_mode())

    def test_runner_environment_defaults_to_fast(self):
        with patch.dict(os.environ, {"ARCBENCH_OUTPUT_DIR": "/workspace/template"}, clear=True):
            self.assertTrue(fast_mode())

    def test_explicit_quality_overrides_runner_environment(self):
        with patch.dict(os.environ, {"ARCBENCH_OUTPUT_DIR": "/workspace/template",
                "FAST_MODE": "0"}, clear=True):
            self.assertFalse(fast_mode())

    def test_clamps_are_configurable(self):
        with patch.dict(os.environ, {"FAST_MODE": "1", "FAST_MAX_TURNS": "2",
                "FAST_MAX_ATTEMPTS": "2", "FAST_MAX_TESTS": "1"}, clear=True):
            self.assertEqual(clamp_turns(10), 2)
            self.assertEqual(clamp_attempts(10), 2)
            self.assertEqual(clamp_tests(5), 1)
            self.assertTrue(skip_generated_tests())
            self.assertTrue(skip_independent_acceptance())

    def test_quality_mode_does_not_change_budgets(self):
        with patch.dict(os.environ, {"FAST_MODE": "0"}, clear=True):
            self.assertEqual(clamp_turns(10), 10)
            self.assertEqual(clamp_attempts(10), 10)
            self.assertEqual(clamp_tests(5), 5)
            self.assertFalse(skip_generated_tests())

    def test_fast_mode_always_uses_the_one_shot_compiler(self):
        with patch.dict(os.environ, {"FAST_MODE": "1"}, clear=True):
            self.assertTrue(ultra_fast_mode(6))
            self.assertTrue(ultra_fast_mode(100))
            self.assertTrue(ultra_fast_mode(500))
        with patch.dict(os.environ, {"FAST_MODE": "0"}, clear=True):
            self.assertFalse(ultra_fast_mode(6))
        with patch.dict(os.environ, {"FAST_MODE": "1", "ULTRA_FAST": "0"}, clear=True):
            self.assertFalse(ultra_fast_mode(6))

    def test_the_runner_environment_always_selects_the_one_shot_path(self):
        with patch.dict(os.environ, {"ARCBENCH_TASK_DIR": "/tmp/task"}, clear=True):
            self.assertTrue(should_ultra_fast(Path("/tmp/task")))

    def test_one_shot_file_map_requires_app_and_filters_owned_files(self):
        files = _valid_files({"files": {
            "frontend/src/App.tsx": "export function App() { return null; }",
            "frontend/src/pages/Home.tsx": "export function Home() { return null; }",
            "frontend/src/main.tsx": "ignored",
            "backend/src/server.ts": "ignored",
        }})
        self.assertEqual(set(files), {"frontend/src/App.tsx", "frontend/src/pages/Home.tsx"})
        with self.assertRaises(ValueError):
            _valid_files({"files": {"frontend/src/pages/Home.tsx": "x"}})


class FormGuard(unittest.TestCase):
    def test_forms_get_novalidate_when_enabled(self):
        files = {"frontend/src/pages/Login.tsx":
            "<form onSubmit={submit}><input type=\"email\" /></form>",
            "frontend/src/pages/Profile.tsx":
            "<form noValidate onSubmit={save}></form>",
            "frontend/src/App.tsx": "export const App = () => null;"}
        with patch.dict(os.environ, {"ULTRA_FAST_FORM_GUARD": "1"}, clear=True):
            guarded = _form_guard(files)
        self.assertEqual(guarded["frontend/src/pages/Login.tsx"],
            "<form noValidate onSubmit={submit}><input type=\"email\" /></form>")
        self.assertEqual(guarded["frontend/src/pages/Profile.tsx"],
            files["frontend/src/pages/Profile.tsx"])
        self.assertEqual(guarded["frontend/src/App.tsx"], files["frontend/src/App.tsx"])
        self.assertEqual(files["frontend/src/pages/Login.tsx"],
            "<form onSubmit={submit}><input type=\"email\" /></form>")

    def test_forms_are_unchanged_when_disabled(self):
        files = {"frontend/src/pages/Login.tsx": "<form onSubmit={submit}></form>"}
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_form_guard(files), files)

    def test_valid_files_applies_the_guard(self):
        payload = {"files": {"frontend/src/App.tsx": "<form></form>"}}
        with patch.dict(os.environ, {"ULTRA_FAST_FORM_GUARD": "1"}, clear=True):
            files = _valid_files(payload)
        self.assertEqual(files["frontend/src/App.tsx"], "<form noValidate></form>")


class TemplateJsonLimit(unittest.TestCase):
    def test_shared_state_bodies_are_not_capped_at_the_express_default(self):
        # Default express.json() limit is 100kb; suites that accumulate many
        # records into one shared state PUT get HTTP 413 and lose later saves.
        template = (Path(__file__).resolve().parents[1] /
            "infrastructure/shared/project/templates/backend/src/app.ts").read_text(encoding="utf-8")
        self.assertIn('express.json({ limit: "10mb" })', template)


class FastAgentTurnLimit(unittest.TestCase):
    def test_edit_rounds_are_clamped(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "page.tsx").write_text("export const Page = () => null;\n", encoding="utf-8")
        files = FileTools(root, ["page.tsx"])

        def generate(instructions, payload):
            return {"tool_calls": [{"tool": "edit_file", "path": "page.tsx",
                "operation": "replace", "old_content": "() => null;",
                "new_content": "() => null; // attempt"}]}

        messages = iter(["first failure", "second failure", "third failure", "fourth failure"])
        with patch.dict(os.environ, {"FAST_MODE": "1", "FAST_MAX_TURNS": "3"}, clear=True), \
                self.assertRaises(AgentExhausted) as raised:
            run_file_agent(Mock(generate_json=Mock(side_effect=generate)), "", {},
                files, lambda: (_ for _ in ()).throw(ValueError(next(messages))),
                10, Mock(), "Fast example")
        self.assertEqual(raised.exception.turns, 3)


class UltraFastReasoning(unittest.TestCase):
    def test_requests_use_the_model_reasoning_by_default(self):
        model = Mock()
        model.generate_json.return_value = {"files": {"frontend/src/App.tsx": "x"}}
        files = _request_part(model, "prompt", {}, require_app=True)
        self.assertEqual(files, {"frontend/src/App.tsx": "x"})
        arguments = model.generate_json.call_args.kwargs
        self.assertEqual(arguments["reasoning"], "low")
        self.assertEqual(arguments["temperature"], 0.0)

    def test_environment_and_model_setting_can_override_reasoning(self):
        with patch.dict(os.environ, {"ULTRA_FAST_REASONING": "none"}, clear=True):
            model = Mock()
            model.generate_json.return_value = {"files": {"frontend/src/App.tsx": "x"}}
            _request_part(model, "prompt", {}, require_app=True)
            self.assertEqual(model.generate_json.call_args.kwargs["reasoning"], "none")
        with patch.dict(os.environ, {}, clear=True):
            model = Mock(reasoning="high")
            model.generate_json.return_value = {"files": {"frontend/src/App.tsx": "x"}}
            _request_part(model, "prompt", {}, require_app=True)
            self.assertEqual(model.generate_json.call_args.kwargs["reasoning"], "high")


class ModelStatusRetry(unittest.TestCase):
    def bare_model(self, attempts=1):
        model = TextModel.__new__(TextModel)
        model.attempts = attempts
        return model

    def test_a_503_is_retried_even_in_fast_mode(self):
        from openai import OpenAIError

        class ServerError(OpenAIError):
            status_code = 503

        model = self.bare_model(attempts=1)
        model._request_once = Mock(side_effect=[ServerError("503"), ServerError("503"), "ok"])
        with patch("infrastructure.shared.models.text.sleep"), \
                patch("infrastructure.shared.models.text.STATUS_ATTEMPTS", 3):
            self.assertEqual(model._request(model="m"), "ok")
        self.assertEqual(model._request_once.call_count, 3)

    def test_a_proxy_wrapped_400_is_retried_like_a_gateway_error(self):
        from openai import OpenAIError

        class BadRequestError(OpenAIError):
            status_code = 400

        message = ("Error code: 400 - Upstream HTTP 400: Post "
            "https://api.example/v1/chat/completions: read tcp 10.0.0.1: read: "
            "connection reset by peer")
        model = self.bare_model(attempts=1)
        model._request_once = Mock(side_effect=[BadRequestError(message),
            BadRequestError(message), "ok"])
        with patch("infrastructure.shared.models.text.sleep"), \
                patch("infrastructure.shared.models.text.STATUS_ATTEMPTS", 3):
            self.assertEqual(model._request(model="m"), "ok")
        self.assertEqual(model._request_once.call_count, 3)

    def test_a_real_400_is_not_retried(self):
        from openai import OpenAIError

        class BadRequestError(OpenAIError):
            status_code = 400

        model = self.bare_model(attempts=1)
        model._request_once = Mock(side_effect=BadRequestError(
            "Invalid value for 'temperature'; must be between 0 and 2"))
        with patch("infrastructure.shared.models.text.sleep"), \
                self.assertRaises(OpenAIError):
            model._request(model="m")
        self.assertEqual(model._request_once.call_count, 1)

    def test_a_timeout_is_not_retried_in_fast_mode(self):
        from openai import OpenAIError

        timeout = type("APITimeoutError", (OpenAIError,), {})
        model = self.bare_model(attempts=1)
        model._request_once = Mock(side_effect=timeout("timed out"))
        with patch("infrastructure.shared.models.text.sleep"), \
                self.assertRaises(ModelUnavailable):
            model._request(model="m")
        self.assertEqual(model._request_once.call_count, 1)


class SeedAccounts(unittest.TestCase):
    requirements = '''        Given: |-
          verified accounts contains stack_user@example.com with Password123!.
          Seed prerequisites (prepared before this scenario):
          - verified accounts: {"stack_user": {"email": "stack_user@example.com", "password": "Password123!", "display_name": "Stack User", "reputation": 100, "verified": true}, "helpful_user": {"email": "helpful_user@example.com", "password": "Password123!", "display_name": "Helpful User", "reputation": 500, "verified": true}}
          - tag catalog: {"tags": [{"name": "node.js"}]}
'''

    def test_extracts_every_declared_account(self):
        accounts = _seed_accounts(self.requirements)
        self.assertEqual([account["email"] for account in accounts],
            ["helpful_user@example.com", "stack_user@example.com"])
        stack = next(a for a in accounts if a["email"] == "stack_user@example.com")
        self.assertEqual(stack["display_name"], "Stack User")
        self.assertEqual(stack["password"], "Password123!")
        self.assertEqual(stack["reputation"], 100)
        self.assertTrue(stack["verified"])

    def test_extracts_list_accounts_with_identity_fields(self):
        text = ('          - verified account directory: {"accounts": [{"username": '
            '"booking_paid_user", "email": "booking_paid_user@example.com", '
            '"password": "Password123!", "gender": "Male", "passenger_type": "Adult"}], '
            '"specific_identity": {"booking_paid_user": {"passport": "P20269995", '
            '"mobile": "13800000095"}}}')
        accounts = _seed_accounts(text)
        self.assertEqual(len(accounts), 1)
        account = accounts[0]
        self.assertEqual(account["email"], "booking_paid_user@example.com")
        self.assertEqual(account["passport"], "P20269995")
        self.assertEqual(account["mobile"], "13800000095")
        self.assertEqual(account["passenger_type"], "Adult")
        self.assertNotIn("display_name", account)

    def test_a_flat_json_account_line_is_read(self):
        text = ('          - verified account: {"nickname": "BookStack User", '
            '"email": "bookstack_user@example.com", "password": "Password123!"}')
        accounts = _seed_accounts(text)
        self.assertEqual(len(accounts), 1)
        self.assertEqual(accounts[0]["display_name"], "BookStack User")
        self.assertEqual(accounts[0]["password"], "Password123!")

    def test_a_generalized_sentence_supplies_the_account(self):
        text = ('The application provides an Admin account with email '
            '"admin@example.com" and password "password". Account creation is '
            'outside scope.')
        accounts = _seed_accounts(text)
        self.assertEqual(accounts, [{"email": "admin@example.com",
            "password": "password", "display_name": "Admin", "verified": True}])

    def test_an_existing_member_sentence_supplies_name_and_password(self):
        text = ('An existing member, badge_user@example.com with Password123! '
            'and display name Stack User, has an earned badge.')
        account = _seed_accounts(text)[0]
        self.assertEqual(account["password"], "Password123!")
        self.assertEqual(account["display_name"], "Stack User")

    def test_a_header_and_bullet_list_supply_many_accounts(self):
        text = ('The following existing verified accounts are named Store User, '
            'use password ShopPass123! and have birthdate 1995-08-21:\n'
            '    - checkout_user: checkout@example.com\n'
            '    - address_create_user: address_create@example.com\n')
        accounts = _seed_accounts(text)
        self.assertEqual([account["email"] for account in accounts],
            ["address_create@example.com", "checkout@example.com"])
        self.assertTrue(all(account["display_name"] == "Store User"
            for account in accounts))
        self.assertTrue(all(account["password"] == "ShopPass123!"
            for account in accounts))

    def test_registration_fixtures_are_not_seeded(self):
        text = ('When: Through Register create existing_passport with passport '
            'P20260002 and email existing_passport@example.com and password '
            'Password123!. The traveler traveler_new@example.com is unused.')
        self.assertEqual(_seed_accounts(text), [])

    def test_detects_missing_and_misnamed_accounts(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        source = root / "frontend/src"
        source.mkdir(parents=True)
        (source / "store.ts").write_text(
            "const accounts = [{ email: 'stack_user@example.com', password: 'Password123!', "
            "display_name: 'Stack User' }];\n", encoding="utf-8")
        gaps = _seed_gaps(root, _seed_accounts(self.requirements))
        self.assertEqual([gap["email"] for gap in gaps], ["helpful_user@example.com"])
        self.assertEqual(gaps[0]["reason"], "missing")
        (source / "store.ts").write_text(
            "const accounts = [{ email: 'stack_user@example.com', password: 'Password123!', "
            "display_name: 'Stack User' }, "
            "{ email: 'helpful_user@example.com', password: 'Password123!', "
            "display_name: 'Helpful' }];\n", encoding="utf-8")
        gaps = _seed_gaps(root, _seed_accounts(self.requirements))
        self.assertEqual([(gap["email"], gap["reason"]) for gap in gaps],
            [("helpful_user@example.com", "display_name")])

    def test_accepts_locals_expanded_with_an_address_template(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        source = root / "frontend/src"
        source.mkdir(parents=True)
        (source / "store.ts").write_text(
            "const locals = ['stack_user', 'helpful_user'];\n"
            "const email = `${local}@example.com`;\n"
            "const password = 'Password123!';\n"
            "const display = local === 'helpful_user' ? 'Helpful User' : 'Stack User';\n",
            encoding="utf-8")
        self.assertEqual(_seed_gaps(root, _seed_accounts(self.requirements)), [])


class SeedRepair(unittest.TestCase):
    requirements = '''          - verified accounts: {"stack_user": {"email": "stack_user@example.com", "password": "Password123!", "display_name": "Stack User", "reputation": 100, "verified": true}, "helpful_user": {"email": "helpful_user@example.com", "password": "Password123!", "display_name": "Helpful User", "reputation": 500, "verified": true}}
'''

    def test_one_repair_call_restores_missing_accounts(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        source = root / "frontend/src"
        source.mkdir(parents=True)
        (source / "store.ts").write_text("const accounts = [];\n", encoding="utf-8")
        arc = root / ".arc"
        arc.mkdir()
        accounts = _seed_accounts(self.requirements)
        repaired = (
            "const accounts = ["
            "{ email: 'stack_user@example.com', password: 'Password123!', "
            "display_name: 'Stack User', reputation: 100, verified: true },"
            "{ email: 'helpful_user@example.com', password: 'Password123!', "
            "display_name: 'Helpful User', reputation: 500, verified: true }];\n")
        model = Mock()
        model.generate_json.return_value = {"files": {"frontend/src/store.ts": repaired}}
        with patch("infrastructure.pipeline.ultra_fast._build",
                return_value={"returncode": 0, "output": ""}):
            report = _maybe_seed_repair(model, self.requirements, root, arc, Mock(),
                {"status": "GREEN"}, accounts)
        self.assertEqual(report["seed_accounts"]["status"], "GREEN")
        self.assertEqual(report["seed_accounts"]["gaps"], [])
        self.assertEqual(model.generate_json.call_args.kwargs["reasoning"], "low")


class RoleContracts(unittest.TestCase):
    def test_injection_is_opt_in(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(role_contracts_enabled())
        with patch.dict(os.environ, {"ULTRA_FAST_ROLE_CONTRACTS": "1"}, clear=True):
            self.assertTrue(role_contracts_enabled())

    text = '''
      "Question feed"(role=region), "Answer count"(role=status),
      "Main navigation"(role=navigation), "Comments"(role=region),
      "Email"(role=textbox), "Question {title}"(role=region),
      "Additional
       information"(role=region)
    '''

    def test_extracts_normalized_structural_contracts(self):
        contracts = _role_contracts(self.text)
        self.assertEqual(contracts["region"],
            ["Additional information", "Comments", "Question feed", "Question {title}"])
        self.assertEqual(contracts["status"], ["Answer count"])
        self.assertEqual(contracts["navigation"], ["Main navigation"])
        self.assertEqual(contracts["textbox"], ["Email"])


class ModelTimeout(unittest.TestCase):
    def test_local_quality_mode_keeps_the_long_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(model_timeout_seconds(), 600)

    def test_explicit_timeout_wins_in_every_mode(self):
        with patch.dict(os.environ, {"FAST_MODEL_TIMEOUT_SECONDS": "300"}, clear=True):
            self.assertEqual(model_timeout_seconds(), 300)
        with patch.dict(os.environ, {"ARCBENCH_OUTPUT_DIR": "/workspace/template",
                "FAST_MODEL_TIMEOUT_SECONDS": "300"}, clear=True):
            self.assertEqual(model_timeout_seconds(), 300)

    def test_fast_mode_without_override_uses_the_short_default(self):
        with patch.dict(os.environ, {"ARCBENCH_OUTPUT_DIR": "/workspace/template"}, clear=True):
            self.assertEqual(model_timeout_seconds(), 120)

    def test_explicit_timeout_removes_sdk_retries_outside_fast_mode(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key",
                "FAST_MODEL_TIMEOUT_SECONDS": "300"}, clear=True):
            model = TextModel()
            self.assertEqual(model.attempts, 1)
            self.assertEqual(model.client.max_retries, 0)

    def test_quality_mode_without_override_keeps_sdk_retries(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True):
            model = TextModel()
            self.assertGreater(model.attempts, 1)
            self.assertEqual(model.client.max_retries, 2)


class BranchFiles(unittest.TestCase):
    root = {"id": "ROOT", "children": [
        {"id": "REQ-1", "name": "Public", "children": [
            {"id": "REQ-1.1", "name": "Home"},
            {"id": "REQ-1.2", "name": "Search"}]},
        {"id": "REQ-2", "name": "Account", "children": [
            {"id": "REQ-2.1", "name": "Orders"}]}]}

    def test_every_leaf_maps_to_its_top_level_branch(self):
        self.assertEqual(_branch_map(self.root),
            {"REQ-1.1": "REQ-1", "REQ-1.2": "REQ-1", "REQ-2.1": "REQ-2"})

    def test_strict_scoping_keeps_this_branch_and_indexes_the_others(self):
        files = {"frontend/src/App.tsx": "a" * 40,
            "frontend/src/store.ts": "b" * 40,
            "frontend/src/pages/Home.tsx": "x" * 40,
            "frontend/src/pages/Orders.tsx": "y" * 40}
        owners = {"frontend/src/pages/Home.tsx": {"REQ-1"},
            "frontend/src/pages/Orders.tsx": {"REQ-2"}}
        selected, index = _scoped_files(files, "Browse the home banner.",
            budget=10000, owners=owners, branch=["REQ-1"], strict=True)
        self.assertIn("frontend/src/pages/Home.tsx", selected)
        self.assertNotIn("frontend/src/pages/Orders.tsx", selected)
        self.assertEqual(list(index), ["frontend/src/pages/Orders.tsx"])

    def test_small_applications_are_still_sent_whole_without_strict(self):
        files = {"frontend/src/App.tsx": "a", "frontend/src/pages/Orders.tsx": "b"}
        self.assertEqual(_scoped_files(files, "Home", budget=10000,
            owners={"frontend/src/pages/Orders.tsx": {"REQ-2"}},
            branch=["REQ-1"]), (files, {}))


class ScopedExistingFiles(unittest.TestCase):
    part = "Sections: answers, comments, votes. Publish an answer and comment on a question."

    def test_small_applications_are_sent_whole(self):
        files = {"frontend/src/App.tsx": "a", "frontend/src/store.ts": "b"}
        self.assertEqual(_scoped_files(files, self.part, budget=1000), (files, {}))

    def test_large_applications_keep_core_and_matching_files(self):
        files = {"frontend/src/App.tsx": "a" * 40, "frontend/src/store.ts": "b" * 40,
            "frontend/src/pages/Answers.tsx": "export function AnswerList() { return null; }",
            "frontend/src/pages/Billing.tsx": "x" * 40}
        selected, index = _scoped_files(files, self.part, budget=140)
        self.assertIn("frontend/src/App.tsx", selected)
        self.assertIn("frontend/src/store.ts", selected)
        self.assertIn("frontend/src/pages/Answers.tsx", selected)
        self.assertNotIn("frontend/src/pages/Billing.tsx", selected)
        self.assertEqual(list(index), ["frontend/src/pages/Billing.tsx"])

    def test_the_index_reports_symbols_so_omitted_files_stay_usable(self):
        files = {"frontend/src/store.ts": "s" * 5000,
            "frontend/src/pages/Profile.tsx": "export function Profile() { return null; }"}
        selected, index = _scoped_files(files, self.part, budget=100)
        self.assertEqual(selected, {"frontend/src/store.ts": "s" * 5000})
        self.assertEqual(index, {"frontend/src/pages/Profile.tsx": "Profile"})

    def test_the_best_match_travels_even_when_it_alone_exceeds_the_budget(self):
        page = "export function QuestionPage() { /* answers */ }" * 20
        files = {"frontend/src/App.tsx": "a" * 40, "frontend/src/store.ts": "b" * 40,
            "frontend/src/pages/QuestionPage.tsx": page,
            "frontend/src/pages/Billing.tsx": "export function Billing() {}" * 30}
        selected, index = _scoped_files(files, self.part, budget=140)
        self.assertIn("frontend/src/pages/QuestionPage.tsx", selected)
        self.assertNotIn("frontend/src/pages/Billing.tsx", selected)
        self.assertEqual(list(index), ["frontend/src/pages/Billing.tsx"])

    def test_landmark_files_travel_even_when_they_do_not_match(self):
        banner = "export function Banner() { return <header><span>Brand</span></header>; }"
        files = {"frontend/src/App.tsx": "a" * 40, "frontend/src/store.ts": "b" * 40,
            "frontend/src/components/Banner.tsx": banner,
            "frontend/src/pages/Billing.tsx": "x" * 40}
        selected, index = _scoped_files(files, self.part, budget=130)
        self.assertIn("frontend/src/components/Banner.tsx", selected)

    def test_native_nav_files_travel_even_when_they_do_not_match(self):
        # Measured 2026-11-29 (12306): later parts added personal-center pages but
        # never extended <nav aria-label='Personal center menu'>, so every test that
        # reaches a section through that menu timed out. A native <nav> is a
        # landmark even without role="navigation".
        menu = "export function Menu() { return <nav aria-label='Personal center menu'/>; }"
        files = {"frontend/src/App.tsx": "a" * 40, "frontend/src/store.ts": "b" * 40,
            "frontend/src/components/Menu.tsx": menu,
            "frontend/src/pages/Billing.tsx": "x" * 40}
        selected, index = _scoped_files(files, self.part, budget=130)
        self.assertIn("frontend/src/components/Menu.tsx", selected)
        self.assertNotIn("frontend/src/components/Banner.tsx", index)

    def test_compiler_owned_files_are_never_sent_or_indexed(self):
        files = {"frontend/src/App.tsx": "a" * 40, "frontend/src/main.tsx": "m" * 40,
            "frontend/src/pages/Billing.tsx": "b" * 40}
        selected, index = _scoped_files(files, self.part, budget=100)
        self.assertNotIn("frontend/src/main.tsx", selected)
        self.assertNotIn("frontend/src/main.tsx", index)

    def test_shared_description_words_do_not_select_anything(self):
        files = {"frontend/src/App.tsx": "a" * 40, "frontend/src/store.tsx": "b" * 40,
            "frontend/src/pages/QuestionPage.tsx": "export function QuestionPage() {}"}
        selected, index = _scoped_files(files, self.part, budget=90,
            generic={"question", "answer", "answerlist"})
        self.assertEqual(selected, {"frontend/src/App.tsx": "a" * 40,
            "frontend/src/store.tsx": "b" * 40})
        self.assertIn("frontend/src/pages/QuestionPage.tsx", index)


class ChunkReasoning(unittest.TestCase):
    def test_scaffold_and_default_keep_the_configured_reasoning(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(_part_reasoning(1))
            self.assertIsNone(_part_reasoning(2))

    def test_later_chunks_can_override_reasoning(self):
        with patch.dict(os.environ, {"ULTRA_FAST_CHUNK_REASONING": "none"}, clear=True):
            self.assertIsNone(_part_reasoning(1))
            self.assertEqual(_part_reasoning(2), "none")


class RefineAudit(unittest.TestCase):
    def test_a_clean_pass_with_no_gaps_skips_refine(self):
        self.assertTrue(_audit_says_complete({"failed_parts": [], "skipped_parts": []}, []))
        self.assertTrue(_audit_says_complete({"failed_parts": []}, []))

    def test_gaps_failed_parts_or_an_unknown_audit_keep_refine(self):
        self.assertFalse(_audit_says_complete({}, ["REQ-4.1"]))
        self.assertFalse(_audit_says_complete({"failed_parts": [["REQ-4.1"]]}, []))
        self.assertFalse(_audit_says_complete({"skipped_parts": [["REQ-4.1"]]}, []))
        self.assertFalse(_audit_says_complete({}, None))

    def test_audit_reads_the_gap_list_and_ignores_blank_entries(self):
        model = Mock()
        model.generate_json.return_value = {"gaps": ["REQ-4.1", " ", "REQ-7.2"]}
        console = Mock()
        with TemporaryDirectory() as root:
            output = Path(root)
            (output / "frontend/src").mkdir(parents=True)
            (output / "frontend/src/App.tsx").write_text("export function App() {}")
            self.assertEqual(_gap_audit(model, "requirements", output, console), ["REQ-4.1", "REQ-7.2"])

    def test_audit_failure_returns_unknown(self):
        model = Mock()
        model.generate_json.side_effect = ValueError("no json")
        console = Mock()
        with TemporaryDirectory() as root:
            output = Path(root)
            (output / "frontend/src").mkdir(parents=True)
            (output / "frontend/src/App.tsx").write_text("export function App() {}")
            self.assertIsNone(_gap_audit(model, "requirements", output, console))


class ChunkReport(unittest.TestCase):
    def test_a_complete_building_application_is_green(self):
        report = _chunk_report([["a"], ["b"]], [], [], 2, False, {"frontend/src/App.tsx": "x"})
        self.assertEqual(report["status"], "GREEN")
        self.assertEqual(report["skipped_parts"], [])

    def test_an_early_stop_is_partial_and_lists_the_unfinished_groups(self):
        report = _chunk_report([["a"]], [], [["b"], ["c"]], 3, False, {"frontend/src/App.tsx": "x"})
        self.assertEqual(report["status"], "PARTIAL")
        self.assertEqual(report["skipped_parts"], [["b"], ["c"]])

    def test_failed_groups_are_partial_even_without_skips(self):
        report = _chunk_report([["a"]], [["b"]], [], 2, False, {})
        self.assertEqual(report["status"], "PARTIAL")


class ResumingInterruptedPass(unittest.TestCase):
    def setUp(self):
        self.root = TemporaryDirectory()
        self.arc = Path(self.root.name) / ".arc"
        self.output = Path(self.root.name)
        self.arc.mkdir()
        (self.output / "frontend/src").mkdir(parents=True)
        (self.output / "frontend/src/App.tsx").write_text("export default () => null;")
        (self.arc / "ultra_fast.json").write_text(json.dumps({
            "status": "RUNNING", "mode": "chunked", "parts": [["REQ-1.1"], ["REQ-1.2"]]}))

    def tearDown(self):
        self.root.cleanup()

    def test_interrupted_chunked_pass_resumes_completed_leaves(self):
        files, done = _resume_state(self.arc, self.output, True)
        self.assertEqual(done, {"REQ-1.1", "REQ-1.2"})
        self.assertIn("frontend/src/App.tsx", files)

    def test_a_finished_pass_is_not_resumed(self):
        (self.arc / "ultra_fast.json").write_text(json.dumps({
            "status": "GREEN", "mode": "chunked", "parts": [["REQ-1.1"]]}))
        self.assertEqual(_resume_state(self.arc, self.output, True), ({}, set()))

    def test_single_pass_and_opt_out_never_resume(self):
        self.assertEqual(_resume_state(self.arc, self.output, False), ({}, set()))
        with patch.dict(os.environ, {"ULTRA_FAST_RESUME": "0"}):
            self.assertEqual(_resume_state(self.arc, self.output, True), ({}, set()))

    def test_missing_or_broken_report_starts_fresh(self):
        (self.arc / "ultra_fast.json").write_text("not json")
        self.assertEqual(_resume_state(self.arc, self.output, True), ({}, set()))


class ShellRewriteGuard(unittest.TestCase):
    def test_shell_rewrite_is_rejected_when_modules_exist(self):
        self.assertTrue(_shell_rewrite(
            {"frontend/src/App.tsx": "x", "frontend/src/store.ts": "y"}, True))

    def test_adding_a_page_is_allowed(self):
        self.assertFalse(_shell_rewrite(
            {"frontend/src/App.tsx": "x", "frontend/src/pages/Orders.tsx": "y"}, True))

    def test_shared_module_change_is_allowed(self):
        self.assertFalse(_shell_rewrite({"frontend/src/store.ts": "y"}, True))

    def test_the_first_part_may_start_monolithic(self):
        self.assertFalse(_shell_rewrite({"frontend/src/App.tsx": "x"}, False))


class PageIndex(unittest.TestCase):
    def test_page_headings_name_each_page(self):
        files = {
            "frontend/src/pages/ProfilePage.tsx": "<main><h1>Personal center</h1></main>",
            "frontend/src/pages/Orders.tsx": "<main><h1 className='t'>Orders</h1></main>",
            "frontend/src/App.tsx": "<h1>Not a page</h1>",
        }
        self.assertEqual(_page_headings(files),
            {"frontend/src/pages/ProfilePage.tsx": "Personal center",
             "frontend/src/pages/Orders.tsx": "Orders"})

    def test_heading_falls_back_to_the_file_name(self):
        self.assertEqual(_page_headings({"frontend/src/pages/Vouchers.tsx": "<main/>"}),
            {"frontend/src/pages/Vouchers.tsx": "Vouchers"})

    def test_duplicate_headings_are_reported(self):
        files = {
            "frontend/src/pages/ProfilePage.tsx": "<h1>Personal center</h1>",
            "frontend/src/pages/PersonalCenterPage.tsx": "<h1>Personal center</h1>",
            "frontend/src/pages/Orders.tsx": "<h1>Orders</h1>",
        }
        self.assertEqual(_duplicate_pages(files),
            {"personal center": ["frontend/src/pages/PersonalCenterPage.tsx",
                "frontend/src/pages/ProfilePage.tsx"]})

    def test_unique_headings_report_nothing(self):
        self.assertEqual(_duplicate_pages(
            {"frontend/src/pages/Orders.tsx": "<h1>Orders</h1>"}), {})

    def test_control_labels_name_what_a_component_renders(self):
        files = {
            "frontend/src/components/BookingForm.tsx":
                "<label htmlFor='a'>Contact mobile</label><input aria-label='Contact mobile'/>",
            "frontend/src/App.tsx": "<label>Ignored</label>",
        }
        self.assertEqual(_control_labels(files),
            {"frontend/src/components/BookingForm.tsx": ["Contact mobile"]})

    def test_duplicate_controls_across_components_are_reported(self):
        files = {
            "frontend/src/components/BookingExtras.tsx": "<label>Contact mobile</label>",
            "frontend/src/components/BookingOrderForm.tsx": "<label>Contact mobile</label>",
            "frontend/src/components/BookingPanels.tsx": "<label>Departure date</label>",
        }
        self.assertEqual(_duplicate_controls(files), {"Contact mobile": [
            "frontend/src/components/BookingExtras.tsx",
            "frontend/src/components/BookingOrderForm.tsx"]})


class PayloadOrder(unittest.TestCase):
    def test_invariant_fields_come_before_the_varying_ones(self):
        ordered = _payload({"requirements_yaml": "r", "existing_files": {},
            "correction": {}, "seed_accounts": [], "file_contract": {}})
        self.assertEqual(list(ordered),
            ["file_contract", "seed_accounts", "requirements_yaml", "existing_files",
             "correction"])

    def test_unknown_fields_keep_their_own_order_after_known_ones(self):
        ordered = _payload({"requirements_yaml": "r", "zzz": 1, "aaa": 2})
        self.assertEqual(list(ordered), ["requirements_yaml", "zzz", "aaa"])

    def test_full_context_moves_the_file_map_ahead_of_the_part_text(self):
        ordered = _payload({"requirements_yaml": "r", "existing_files": {},
            "seed_accounts": [], "file_contract": {}}, full_context=True)
        self.assertEqual(list(ordered),
            ["file_contract", "seed_accounts", "existing_files", "requirements_yaml"])

    def test_full_context_keeps_mutable_core_files_last(self):
        files = {
            "frontend/src/App.tsx": "app",
            "frontend/src/pages/Questions.tsx": "q",
            "frontend/src/store.ts": "s",
            "frontend/src/pages/Tags.tsx": "t",
        }
        ordered, index = _full_context_files(files)
        self.assertEqual(index, {})
        self.assertEqual(list(ordered), ["frontend/src/pages/Questions.tsx",
            "frontend/src/pages/Tags.tsx", "frontend/src/App.tsx",
            "frontend/src/store.ts"])

    def test_full_context_sends_every_file_until_the_character_cap(self):
        files = {"frontend/src/pages/A.tsx": "a" * 600,
            "frontend/src/pages/B.tsx": "b" * 600}
        ordered, index = _full_context_files(files, limit=600)
        self.assertEqual(list(ordered), ["frontend/src/pages/A.tsx"])
        self.assertEqual(index, {"frontend/src/pages/B.tsx": ""})


class StabilityReport(unittest.TestCase):
    def test_the_report_carries_the_stability_counters(self):
        report = _chunk_report([["A"]], [], [], 3, False, {}, {
            "planned_groups": 3, "parts": 1, "timeouts": 0, "splits": 1,
            "retries": 0, "shell_rewrites": 0, "first_part_files": 4})
        self.assertEqual(report["stability"]["planned_groups"], 3)
        self.assertEqual(report["stability"]["splits"], 1)
        self.assertEqual(report["stability"]["first_part_files"], 4)

    def test_the_report_keeps_working_without_counters(self):
        report = _chunk_report([["A"]], [], [], 1, False, {})
        self.assertEqual(report["stability"], {})


class RefineGuard(unittest.TestCase):
    def test_only_defects_the_refine_introduced_are_reported(self):
        before = ["A.tsx is never imported", "pages share the heading 'x'"]
        after = ["A.tsx is never imported", "control 'Y' is rendered by B.tsx, C.tsx"]
        self.assertEqual(_new_findings(before, after),
            ["control 'Y' is rendered by B.tsx, C.tsx"])

    def test_fixing_defects_or_keeping_the_same_ones_is_not_a_regression(self):
        before = ["A.tsx is never imported"]
        self.assertEqual(_new_findings(before, []), [])
        self.assertEqual(_new_findings(before, before), [])


class RequirementRefineGuard(unittest.TestCase):
    def test_refine_files_that_add_an_unrequested_menu_are_reverted(self):
        from infrastructure.pipeline import ultra_fast as module
        requirements = "A member clicks \"Edit profile\" to open Profile."
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            base = output / "frontend/src/App.tsx"
            base.parent.mkdir(parents=True)
            base.write_text('<a href="/profile">Edit profile</a>', encoding="utf-8")
            refined = {'frontend/src/App.tsx':
                '<button>Edit profile</button><div role="menu">Log out</div>'}
            console = Mock()
            console.show = Mock()
            env = {"ULTRA_FAST_REQUIREMENT_REFINE_GUARD": "1",
                "ULTRA_FAST_REFINE_COVERAGE": "0"}
            with patch.dict(os.environ, env, clear=True), \
                    patch.object(module, "_request_part", return_value=refined), \
                    patch.object(module, "_repair", return_value={"returncode": 0,
                        "output": ""}), \
                    patch.object(module, "_build", return_value={"returncode": 0,
                        "output": ""}), \
                    patch.object(module, "role_contracts_enabled", return_value=False), \
                    patch.object(module, "_contract_enabled", return_value=False), \
                    patch.object(module, "_contract_repair_pass", return_value=None), \
                    patch.object(module, "_session_repair_pass", return_value=None), \
                    patch.object(module, "_route_repair_pass", return_value=None):
                result = module.refine_application(Mock(), requirements, output,
                    output / ".arc", console)
            self.assertEqual(result["status"], "GREEN")
            self.assertEqual(result["requirement_guard"], {"reverted": ["frontend/src/App.tsx"]})
            self.assertEqual(base.read_text(encoding="utf-8"),
                '<a href="/profile">Edit profile</a>')


class RefineTimeoutRetry(unittest.TestCase):
    def _run(self, env, request):
        from infrastructure.pipeline import ultra_fast as module
        requirements = "A member clicks \"Edit profile\" to open Profile."
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            base = output / "frontend/src/App.tsx"
            base.parent.mkdir(parents=True)
            base.write_text('<a href="/profile">Edit profile</a>', encoding="utf-8")
            console = Mock()
            console.show = Mock()
            request = Mock(side_effect=request)
            with patch.dict(os.environ, env, clear=True), \
                    patch.object(module, "_request_part", request), \
                    patch.object(module, "_repair", return_value={"returncode": 0,
                        "output": ""}), \
                    patch.object(module, "_build", return_value={"returncode": 0,
                        "output": ""}), \
                    patch.object(module, "role_contracts_enabled", return_value=False), \
                    patch.object(module, "_contract_enabled", return_value=False), \
                    patch.object(module, "_contract_repair_pass", return_value=None), \
                    patch.object(module, "_session_repair_pass", return_value=None), \
                    patch.object(module, "_route_repair_pass", return_value=None):
                result = module.refine_application(Mock(), requirements, output,
                    output / ".arc", console)
            return result, request.call_count

    def test_timeout_is_retried_once_when_enabled(self):
        timeout = RuntimeError("provider unavailable after 1 attempts: Request timed out.")
        refined = {'frontend/src/App.tsx': '<a href="/profile">Edit profile</a>'}
        result, calls = self._run({"ULTRA_FAST_REFINE_TIMEOUT_RETRY": "1",
            "ULTRA_FAST_REFINE_COVERAGE": "0"}, [timeout, refined])
        self.assertEqual(result["status"], "GREEN")
        self.assertEqual(calls, 2)

    def test_timeout_skips_without_the_flag(self):
        timeout = RuntimeError("provider unavailable after 1 attempts: Request timed out.")
        result, calls = self._run({"ULTRA_FAST_REFINE_COVERAGE": "0"}, [timeout])
        self.assertEqual(result["status"], "SKIPPED")
        self.assertEqual(calls, 1)


class RefineCoverage(unittest.TestCase):
    pack = {
        "id": "ROOT", "name": "Shop", "description": {"text": "A storefront."},
        "scenarios": [],
        "children": [
            {"id": "REQ-1", "name": "Browse", "description": {"text":
                'Shows "Global navigation"(role=navigation) and "Sign in"(role=button).'},
             "scenarios": [{"id": "SCN-1", "name": "Open", "steps": [
                {"id": "S-1", "Given": "A visitor", "When": "Open the store",
                 "Then": 'The page displays "Popular Products"(role=region).'}]}],
             "children": []},
        ],
    }
    base = {"frontend/src/App.tsx":
        '<nav>Global navigation</nav><button>Sign in</button><p>Popular Products</p>'}

    def test_tokens_are_the_quoted_ui_literals_only(self):
        tokens = _requirement_tokens(RequirementTree(self.pack))
        self.assertEqual(tokens, {"global navigation", "sign in", "popular products"})

    def test_a_pass_that_keeps_every_literal_is_kept(self):
        after = {**self.base, "frontend/src/pages/Home.tsx": "<h1>Shop</h1>"}
        lost, gained, retreat = _coverage_retreat(
            _requirement_tokens(RequirementTree(self.pack)), self.base, after)
        self.assertEqual((lost, gained, retreat), ([], [], False))

    def test_rewording_one_label_is_not_a_retreat(self):
        after = {"frontend/src/App.tsx":
            '<nav>Global navigation</nav><button>Log in</button><p>Popular Products</p>'}
        lost, gained, retreat = _coverage_retreat(
            {"global navigation", "sign in", "popular products"}, self.base, after)
        self.assertEqual(lost, ["sign in"])
        self.assertFalse(retreat)

    def test_dropping_whole_screens_is_a_retreat(self):
        pack = {"id": "ROOT", "name": "Shop", "description": {"text": ""},
            "scenarios": [], "children": [{"id": f"REQ-{index}", "name": "",
                "description": {"text": f'"{label}"(role=button).'}, "scenarios": [],
                "children": []} for index, label in enumerate(
                    ["Add to cart", "Checkout", "Order history", "Sign in", "Sign out",
                     "Track order"], start=1)]}
        base = {"frontend/src/App.tsx":
            "<p>Add to cart Checkout Order history Sign in Sign out Track order</p>"}
        after = {"frontend/src/App.tsx": "<p>Sign in</p>"}
        lost, gained, retreat = _coverage_retreat(
            _requirement_tokens(RequirementTree(pack)), base, after)
        self.assertTrue(retreat)
        self.assertGreaterEqual(len(lost), 5)
        self.assertEqual(gained, [])


class PageGuard(unittest.TestCase):
    existing = {"frontend/src/pages/Detail.tsx": "<h1>Question detail</h1>"}

    def test_a_second_page_for_one_heading_is_new(self):
        added = _new_duplicates({}, self.existing,
            {"frontend/src/pages/Thread.tsx": "<h1>Question detail</h1>"})
        self.assertEqual(list(added), ["question detail"])

    def test_two_error_states_are_not_a_duplicate_destination(self):
        # Measured 2026-11-30 (SO): QuestionPage and QuestionDetailPage both
        # render "Question not found" as their error state.
        pages = {"frontend/src/pages/QuestionPage.tsx": "<h1>Question not found</h1>",
            "frontend/src/pages/QuestionDetailPage.tsx": "<h1>Question not found</h1>"}
        self.assertEqual(_duplicate_pages(pages), {})
        added = _new_duplicates({}, {**self.existing, **pages},
            {"frontend/src/pages/Thread.tsx": "<h1>Loading question</h1>"})
        self.assertEqual(added, {})

    def test_extending_the_existing_page_is_not_new(self):
        added = _new_duplicates({}, self.existing,
            {"frontend/src/pages/Detail.tsx": "<h1>Question detail</h1><p>x</p>"})
        self.assertEqual(added, {})

    def test_guard_is_off_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            files, split = _page_guard(Mock(), "p", {}, {"frontend/src/pages/T.tsx":
                "<h1>Question detail</h1>"}, self.existing, 1, 2, None, Mock())
        self.assertFalse(split)
        self.assertIn("frontend/src/pages/T.tsx", files)

    def test_retry_that_extends_the_page_is_accepted(self):
        payload = {}
        with patch.dict(os.environ, {"ULTRA_FAST_PAGE_GUARD": "1"}, clear=True), \
                patch("infrastructure.pipeline.ultra_fast._request_part",
                    return_value={"frontend/src/pages/Detail.tsx":
                        "<h1>Question detail</h1><p>answers</p>"}) as request:
            files, split = _page_guard(Mock(), "p", payload,
                {"frontend/src/pages/T.tsx": "<h1>Question detail</h1>"},
                self.existing, 1, 2, None, Mock())
        self.assertFalse(split)
        self.assertIn("frontend/src/pages/Detail.tsx", files)
        self.assertIn("one destination", payload["correction"]["error"])
        request.assert_called_once()

    def test_retry_that_splits_again_asks_for_a_smaller_group(self):
        with patch.dict(os.environ, {"ULTRA_FAST_PAGE_GUARD": "1"}, clear=True), \
                patch("infrastructure.pipeline.ultra_fast._request_part",
                    return_value={"frontend/src/pages/T2.tsx":
                        "<h1>Question detail</h1>"}):
            files, split = _page_guard(Mock(), "p", {},
                {"frontend/src/pages/T.tsx": "<h1>Question detail</h1>"},
                self.existing, 1, 2, None, Mock())
        self.assertTrue(split)


class ContractModule(unittest.TestCase):
    PACK = yaml.safe_dump({"id": "ROOT", "name": "Q&A", "scenarios": [],
        "description": {"text": (
            '"Question feed"(role=region) shows "Ask Question"(role=button). '
            'An example question is "How can I safely retry?"')},
        "children": []})

    def test_the_flag_off_writes_nothing(self):
        with patch.dict(os.environ, {"ULTRA_FAST_CONTRACT_FILE": "0"}):
            self.assertIsNone(_contract_module_text(self.PACK))

    def test_usage_counts_importers_and_renamed_names(self):
        files = {
            CONTRACT_FILE: "export const UI = {} as const;",
            "frontend/src/pages/Feed.tsx":
                "import { UI } from '../contract'; <h1>Question feed</h1> "
                "<button>Ask Question</button>",
            "frontend/src/pages/Home.tsx": "export default function Home(){return <p>Home</p>}"}
        with patch.dict(os.environ, {"ULTRA_FAST_CONTRACT_FILE": "1"}):
            usage = _contract_usage(files, self.PACK)
        self.assertEqual(usage["pages"], 2)
        self.assertEqual(usage["importers"], 1)
        self.assertEqual(usage["import_rate"], 0.5)
        self.assertEqual(usage["referenced"], 2)
        self.assertEqual(usage["renamed"], 0)

    def test_ui_key_usage_counts_as_a_reference(self):
        files = {"frontend/src/pages/Feed.tsx":
            "import { UI } from '../contract'; <h1>{UI.questionFeed}</h1>"
            "<button>{UI.askQuestion}</button>"}
        with patch.dict(os.environ, {"ULTRA_FAST_CONTRACT_FILE": "1"}):
            usage = _contract_usage(files, self.PACK)
        self.assertEqual(usage["referenced"], 2)
        self.assertEqual(usage["renamed"], 0)
        self.assertEqual(usage["reference_rate"], 1.0)

    def test_a_paraphrase_leaves_the_name_renamed(self):
        files = {
            "frontend/src/pages/Feed.tsx":
                "import { UI } from '../contract'; <h1>Question list</h1>"}
        with patch.dict(os.environ, {"ULTRA_FAST_CONTRACT_FILE": "1"}):
            usage = _contract_usage(files, self.PACK)
        self.assertGreater(usage["renamed"], 0)
        self.assertIn("Question feed", usage["renamed_samples"])
        self.assertEqual(usage["reference_rate"], 0.0)

    def test_the_contract_file_cannot_be_overwritten(self):
        files = _valid_files({"files": {
            CONTRACT_FILE: "malicious", "frontend/src/App.tsx": "app"}})
        self.assertNotIn(CONTRACT_FILE, files)


class StaticFindings(unittest.TestCase):
    def test_unimported_page_is_reported(self):
        files = {"frontend/src/App.tsx": "import Orders from './pages/Orders';",
            "frontend/src/pages/Orders.tsx": "<h1>Orders</h1>",
            "frontend/src/pages/ProfilePage.tsx": "<h1>Profile</h1>"}
        self.assertTrue(any("ProfilePage.tsx is never imported" in finding
            for finding in _static_findings(files)))

    def test_headings_in_separate_components_are_not_reported(self):
        # Measured 2026-12-11: t2/v61/v74/v76 all render the page title in two
        # route components of one file (or repeat a dynamic placeholder), so
        # the duplicate-heading hint was false on every product it fired on.
        files = {"frontend/src/pages/Profile.tsx":
            "function Edit(){return <h1>Edit your profile</h1>}"
            "function View(){return <h1>Edit your profile</h1>}"}
        self.assertFalse(any("renders the heading" in finding
            for finding in _static_findings(files)))

    def test_a_container_without_its_items_is_reported(self):
        requirements = yaml.safe_dump({"id": "ROOT", "name": "Q&A", "children": [],
            "description": {"text": '"Question feed" and "Answers" are regions.'}})
        files = {"frontend/src/pages/Question.tsx":
            "<section role='region' aria-label='Answers'></section>"}
        findings = " ".join(_static_findings(files, requirements))
        self.assertIn("Answer by", findings)

    def test_the_contract_audit_can_be_disabled(self):
        requirements = yaml.safe_dump({"id": "ROOT", "name": "Q&A", "children": [],
            "description": {"text": '"Question feed" and "Answers" are regions.'}})
        files = {"frontend/src/pages/Question.tsx":
            "<section role='region' aria-label='Answers'></section>"}
        with patch.dict(os.environ, {"ULTRA_FAST_CONTRACT_AUDIT": "0"}):
            findings = " ".join(_static_findings(files, requirements))
        self.assertNotIn("Answer by", findings)

    def test_duplicate_page_destinations_stay_in_the_report(self):
        # The helper still feeds .arc reports and the page guard, but the same
        # heading is not a prompt finding: /questions and /questions?q= are
        # different destinations that both render "Questions" (m4).
        files = {
            "frontend/src/pages/A.tsx": "<h1>Personal center</h1>",
            "frontend/src/pages/B.tsx": "<h1>Personal center</h1>"}
        self.assertEqual(_duplicate_pages(files),
            {"personal center": ["frontend/src/pages/A.tsx",
                "frontend/src/pages/B.tsx"]})
        self.assertNotIn("share the heading", " ".join(_static_findings(files)))

    def test_dynamic_headings_are_not_duplicates(self):
        files = {
            "frontend/src/pages/TagDetail.tsx": "<h1>{label}</h1>",
            "frontend/src/pages/Tags.tsx": "<h1>{label}</h1>"}
        self.assertFalse(any("share the heading" in finding
            for finding in _static_findings(files)))

    def test_component_control_duplicates_are_not_reported(self):
        # Score / Answer count / View count legitimately appear in the feed,
        # the post and the profile activity at once; the contract requires
        # their exact names, so renaming them is a regression.
        files = {
            "frontend/src/components/One.tsx": "<label>Score</label>",
            "frontend/src/components/Two.tsx": "<label>Score</label>"}
        self.assertFalse(any("Score" in finding
            for finding in _static_findings(files)))

    def test_a_clean_application_reports_nothing(self):
        files = {"frontend/src/components/Feed.tsx": "<h1>Feed</h1><label>Search</label>"}
        self.assertEqual(_static_findings(files), [])


class RouteAudit(unittest.TestCase):
    # Shape of the measured Beta BookStack run (2026-12-09): the hand-rolled
    # router matched only detail paths, so /shelves and /books fell through.
    beta = {"frontend/src/App.tsx": """\
function HomePage() { return <main>Home</main>; }
function ShelvesPage() { return <main><h1>Shelves</h1></main>; }
function BooksPage() { return <main><h1>Books</h1></main>; }
export default function App() {
  const parts = path.split('?')[0].split('/').filter(Boolean);
  let page = <main><h1>Not found</h1></main>;
  if (parts.length === 0) { page = <HomePage />; }
  else if (parts[0] === 'shelves') { if (parts[1] === 'new') { page = <p />; } }
  return <div>{page}</div>;
}
"""}

    def test_pages_a_router_forgets_to_mount_are_reported(self):
        hits = _unrendered_pages(self.beta)
        self.assertEqual([name for _, name in hits], ["BooksPage", "ShelvesPage"])

    def test_the_same_router_with_index_branches_is_clean(self):
        files = {"frontend/src/App.tsx": """\
function ShelvesPage() { return <main />; }
function renderRoute(pathname) {
  const segs = pathname.split('/');
  if (segs[0] === 'shelves') { if (segs.length === 1) return <ShelvesPage />; }
  return <p />;
}
"""}
        self.assertEqual(_unrendered_pages(files), [])

    def test_arrow_page_components_participate(self):
        files = {"frontend/src/App.tsx": """\
const ShelvesPage = () => <main />;
function render(pathname) {
  const segs = pathname.split('/');
  return segs.length === 1 ? <p /> : <p />;
}
"""}
        self.assertEqual([name for _, name in _unrendered_pages(files)],
            ["ShelvesPage"])

    def test_components_outside_a_router_file_are_not_audited(self):
        files = {"frontend/src/pages/Orphan.tsx":
            "export default function OrphanPage() { return <main />; }"}
        self.assertEqual(_unrendered_pages(files), [])

    def test_a_refine_that_drops_a_route_is_a_regression(self):
        before = {"frontend/src/App.tsx": """\
function ShelvesPage() { return <main />; }
function render(pathname) {
  const segs = pathname.split('/');
  if (segs[0] === 'shelves') {
    if (segs.length === 1) return <ShelvesPage />;
  }
}
"""}
        after = {"frontend/src/App.tsx": """\
function ShelvesPage() { return <main />; }
function render(pathname) {
  const segs = pathname.split('/');
  if (segs[0] === 'shelves') { if (segs.length === 2) return <p />; }
}
"""}
        self.assertEqual([name for _, name in _route_regression(before, after)],
            ["ShelvesPage"])
        self.assertEqual(_route_regression(after, before), [])

    def test_the_finding_reaches_static_findings_only_when_enabled(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(any("is unreachable" in finding
                for finding in _static_findings(self.beta)))
        with patch.dict(os.environ, {"ULTRA_FAST_ROUTE_AUDIT": "1"}, clear=True):
            findings = _static_findings(self.beta)
        self.assertTrue(any("ShelvesPage" in finding and "unreachable" in finding
            for finding in findings))


class MountWriteLoop(unittest.TestCase):
    # Shape of the measured v72 Beta SO sample (2026-12-10): a question detail
    # page recorded the view inside useEffect and guarded it with useState; the
    # store write re-rendered before the guard committed, so React threw
    # "Maximum update depth exceeded" and every detail test failed.
    looped = {"frontend/src/pages/Question.tsx": """\
const [countedId, setCountedId] = useState<string | null>(null);
useEffect(() => {
  if (!question || countedId === question.id) return;
  setCountedId(question.id);
  void update((draft) => { target.views += 1; });
}, [question, countedId]);
"""}

    def test_a_state_guarded_mount_write_is_reported(self):
        self.assertEqual(_mount_write_loops(self.looped),
            [("frontend/src/pages/Question.tsx", "countedId")])

    def test_a_ref_guarded_mount_write_is_clean(self):
        files = {"frontend/src/pages/Question.tsx": """\
const countedRef = useRef<string | null>(null);
useEffect(() => {
  if (!question || countedRef.current === question.id) return;
  countedRef.current = question.id;
  void update((draft) => { target.views += 1; });
}, [question]);
"""}
        self.assertEqual(_mount_write_loops(files), [])

    def test_a_state_guard_without_a_store_write_is_clean(self):
        files = {"frontend/src/pages/Form.tsx": """\
const [dirty, setDirty] = useState(false);
useEffect(() => {
  if (dirty) return;
  setDirty(true);
}, [dirty]);
"""}
        self.assertEqual(_mount_write_loops(files), [])

    def test_the_finding_names_the_guarding_state(self):
        findings = _static_findings(self.looped, limit=12)
        self.assertTrue(any("countedId" in finding and "useRef" in finding
            for finding in findings), findings)


class QuotedRegions(unittest.TestCase):
    # Beta SO 2026-12-10: the prose names the activity area only as a quoted
    # container phrase, so the generated profile never gave it that label.
    prose = ('After publishing, the author opens "Questions" in activity. '
             '"Activity content" contains "<created question title>"; selecting it opens it.')

    def test_a_quoted_content_area_is_extracted(self):
        self.assertEqual(_quoted_regions(self.prose), ["Activity content"])

    def test_a_quoted_control_is_not_a_content_area(self):
        self.assertEqual(_quoted_regions('Clicking "Log in" opens the form.'), [])

    def test_a_missing_quoted_region_is_reported(self):
        files = {"frontend/src/pages/Profile.tsx":
            "<section aria-label='Questions activity'>Questions</section>"}
        findings = _static_findings(files, self.prose, limit=12)
        self.assertTrue(any("Activity content" in finding and "role=region" in finding
            for finding in findings), findings)

    def test_a_rendered_quoted_region_is_clean(self):
        files = {"frontend/src/pages/Profile.tsx":
            "<section role='region' aria-label='Activity content'>Questions</section>"}
        findings = _static_findings(files, self.prose, limit=12)
        self.assertFalse(any("Activity content" in finding for finding in findings), findings)


class ExampleLiterals(unittest.TestCase):
    # Beta SO 2026-12-11: the pack states "How can I safely retry ..." but the
    # app seeded "How do I safely retry ...", so every example-based test timed out.
    requirements = ('REQ-1.1 An example question is '
        '"How can I safely retry an idempotent HTTP request?" with tags.')

    def test_a_paraphrased_example_is_reported(self):
        files = {"frontend/src/store.ts":
            "title: 'How do I safely retry an idempotent HTTP request?'"}
        findings = _static_findings(files, self.requirements, limit=12)
        self.assertTrue(any("example text" in finding for finding in findings), findings)

    def test_an_exact_example_is_clean(self):
        files = {"frontend/src/store.ts":
            "title: 'How can I safely retry an idempotent HTTP request?'"}
        findings = _static_findings(files, self.requirements, limit=12)
        self.assertFalse(any("example text" in finding for finding in findings), findings)


class SharedStateOverride(unittest.TestCase):
    beta_text = "A separate anonymous browser opens Sign up using the email."

    def test_override_stays_off_by_default_for_shared_packs(self):
        with patch.dict(os.environ, {}, clear=True):
            prompt = _instructions({}, shared=True)
        self.assertIn("share localStorage", prompt)
        self.assertNotIn("OVERRIDE of the earlier persistence", prompt)

    def test_override_applies_to_shared_packs_when_enabled(self):
        with patch.dict(os.environ, {"ULTRA_FAST_SHARED_OVERRIDE": "1"}, clear=True):
            prompt = _instructions({}, shared=True)
        self.assertIn("OVERRIDE of the earlier persistence", prompt)

    def test_competition_override_is_unchanged(self):
        with patch.dict(os.environ, {}, clear=True):
            prompt = _instructions({}, shared=True, override=True)
        self.assertIn("OVERRIDE of the earlier persistence", prompt)

    def test_session_rule_is_on_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            prompt = _instructions({}, shared=True)
        self.assertIn("signed-in identity", prompt)
        with patch.dict(os.environ, {"ULTRA_FAST_SHARED_SESSION": "0"}, clear=True):
            prompt = _instructions({}, shared=True)
        self.assertNotIn("signed-in identity", prompt)

    def test_separate_browser_wording_needs_the_flag(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(_shared_state(self.beta_text))
        with patch.dict(os.environ, {"ULTRA_FAST_SHARED_PHRASES": "1"}, clear=True):
            self.assertTrue(_shared_state(self.beta_text))


class RoleProbe(unittest.TestCase):
    def test_a_link_where_the_requirement_wants_a_button_is_reported(self):
        files = {"frontend/src/pages/Orders.tsx":
            "<a href='/orders/1'>View details</a>"}
        findings = _role_findings(files, '"View details"(role=button)')
        self.assertEqual(len(findings), 1)
        self.assertIn("link", findings[0])

    def test_a_button_is_accepted_even_when_the_label_is_wrapped(self):
        files = {"frontend/src/pages/Orders.tsx":
            "<button type='button'><span>View details</span></button>"}
        self.assertEqual(_role_findings(files, '"View details"(role=button)'), [])

    def test_a_name_with_two_declared_roles_is_left_alone(self):
        requirements = '"Search"(role=button) and the header "Search"(role=searchbox)'
        files = {"frontend/src/App.tsx": "<input aria-label='Search'/>"}
        self.assertEqual(_role_findings(files, requirements), [])

    def test_a_role_rendered_somewhere_is_accepted(self):
        files = {"frontend/src/App.tsx": "<a href='/x'>Log in</a>",
            "frontend/src/pages/Login.tsx": "<button type='button'>Log in</button>"}
        self.assertEqual(_role_findings(files, '"Log in"(role=button)'), [])

    def test_a_label_resolves_to_its_select(self):
        files = {"frontend/src/pages/Filters.tsx":
            "<label htmlFor='cabin'>Cabin class</label>"
            "<select id='cabin'><option>Economy</option></select>"}
        self.assertEqual(_role_findings(files, '"Cabin class"(role=combobox)'), [])


class RegionProbe(unittest.TestCase):
    REQUIREMENTS = ('"Add traveler"(role=region) with "Full name"(role=textbox), '
        '"ID number"(role=textbox) and "Save traveler"(role=button).')

    def test_a_control_outside_its_region_is_reported(self):
        files = {"frontend/src/pages/Travelers.tsx":
            "<section role='region' aria-label='Add traveler'>"
            "<label>Name</label><input/><label>ID number</label><input/></section>"
            "<button type='button'>Save traveler</button>"}
        findings = _region_findings(files, self.REQUIREMENTS)
        self.assertTrue(any("Full name" in finding for finding in findings))
        self.assertTrue(any("Save traveler" in finding for finding in findings))
        self.assertFalse(any("ID number" in finding for finding in findings))

    def test_a_complete_region_reports_nothing(self):
        files = {"frontend/src/pages/Travelers.tsx":
            "<section role='region' aria-label='Add traveler'>"
            "<label>Full name</label><input/><label>ID number</label><input/>"
            "<button type='button'>Save traveler</button></section>"}
        self.assertEqual(_region_findings(files, self.REQUIREMENTS), [])

    def test_a_dynamic_region_label_is_skipped(self):
        files = {"frontend/src/pages/Feed.tsx":
            "<section role='region' aria-label={'Question ' + title}><p/></section>"}
        self.assertEqual(_region_findings(files, self.REQUIREMENTS), [])


class RepairScope(unittest.TestCase):
    def test_error_files_travel_even_when_large(self):
        files = {"frontend/src/App.tsx": "a" * 10,
            "frontend/src/pages/Other.tsx": "d" * 5000,
            "frontend/src/pages/Small.tsx": "s" * 10}
        selected = _repair_files(files,
            "ERROR in frontend/src/pages/Other.tsx: Boom", budget=100)
        self.assertIn("frontend/src/pages/Other.tsx", selected)
        self.assertIn("frontend/src/App.tsx", selected)

    def test_budget_is_respected(self):
        files = {f"frontend/src/pages/P{i}.tsx": "x" * 100 for i in range(10)}
        selected = _repair_files(files, "", budget=250)
        self.assertLessEqual(sum(len(value) for value in selected.values()), 250)

    def test_unknown_paths_are_ignored(self):
        from infrastructure.pipeline.ultra_fast import _repair_files as repair_files
        files = {"frontend/src/App.tsx": "a"}
        self.assertEqual(repair_files(files, "error in src/nowhere.ts"), files)


BEHAVIOR_REQUIREMENTS = '''id: ROOT
name: Q&A
scenarios: []
children: []
description:
  text: |
    "Ask Question"(role=button) opens the editor with "Title"(role=textbox), "Body"(role=textbox), "Tags"(role=textbox) and "Post Your Question"(role=button). "Question post"(role=region) contains "Your Answer"(role=textbox) and "Post Your Answer"(role=button); "Answers"(role=region) lists answers.
    - verified accounts: {"stack_user": {"email": "stack_user@example.com", "password": "Password123!", "display_name": "Stack User"}}
'''


class BehaviorCheck(unittest.TestCase):
    def requirements(self):
        return BEHAVIOR_REQUIREMENTS

    def test_a_seed_account_with_a_display_name_is_used(self):
        login, display = _probe_account(self.requirements())
        self.assertEqual(login["email"], "stack_user@example.com")
        self.assertEqual(login["password"], "Password123!")
        self.assertEqual(display, "Stack User")

    def test_a_pack_without_the_qa_names_is_skipped(self):
        text = yaml.safe_dump({"id": "ROOT", "name": "Blog", "scenarios": [],
            "description": {"text": '"Posts"(role=region) lists posts.'},
            "children": []})
        with patch.object(ultra_fast, "run_probe") as probe:
            result = _behavior_check(text, Path("x"))
        self.assertEqual(result["status"], "SKIPPED")
        self.assertIn("missing", result)
        probe.assert_not_called()

    def test_the_probe_gets_the_seed_login(self):
        with patch.object(ultra_fast, "run_probe", return_value={"status": "PASS",
                "steps": []}) as probe:
            result = _behavior_check(self.requirements(), Path("x"))
        self.assertEqual(result["status"], "PASS")
        config = probe.call_args[0][1]
        self.assertEqual(config["login"]["email"], "stack_user@example.com")
        self.assertEqual(config["display"], "Stack User")


class BehaviorReport(unittest.TestCase):
    def test_the_check_is_on_by_default(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(ultra_fast, "_behavior_check",
                    return_value={"status": "PASS", "steps": []}):
            report = _maybe_behavior_check(Mock(), "", Path("x"),
                Path(directory.name), Mock(), {"status": "GREEN"})
        self.assertEqual(report["behavior_check"]["status"], "PASS")

    def test_a_pass_is_recorded(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        with patch.dict(os.environ, {"ULTRA_FAST_BEHAVIOR_CHECK": "1"}), \
                patch.object(ultra_fast, "_behavior_check",
                    return_value={"status": "PASS", "steps": []}):
            report = _maybe_behavior_check(Mock(), "", Path("x"), root, Mock(),
                {"status": "GREEN"})
        self.assertEqual(report["behavior_check"]["status"], "PASS")
        saved = json.loads((root / "ultra_fast.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["behavior_check"]["status"], "PASS")

    def test_an_incomplete_generation_is_skipped(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        with patch.dict(os.environ, {"ULTRA_FAST_BEHAVIOR_CHECK": "1"}), \
                patch.object(ultra_fast, "_behavior_check") as probe:
            report = _maybe_behavior_check(Mock(), "", Path("x"),
                Path(directory.name), Mock(), {"status": "FAILED"})
        self.assertEqual(report["behavior_check"]["status"], "SKIPPED")
        probe.assert_not_called()


QUESTION_SOURCE = """export default function Question() {
  return (
    <section role="region" aria-label="Question post">
      <h1>Question</h1>
      <div>{tags.map((tag) => (<span key={tag}>{tag}</span>))}</div>
    </section>
  );
}
"""
QUESTION_FIXED = QUESTION_SOURCE.replace("<span key={tag}>{tag}</span>",
    "<button key={tag} type='button'>{tag}</button>")
QUESTION_PATH = "frontend/src/pages/Question.tsx"
TAG_STEP = "tags clickable in question post"


class RepairModel:
    def __init__(self, response):
        self.response = response
        self.calls = 0

    def generate_json(self, prompt, payload, temperature=0.0, reasoning=None):
        self.calls += 1
        return {"files": dict(self.response)}


def question_workspace():
    directory = TemporaryDirectory()
    root = Path(directory.name)
    target = root / QUESTION_PATH
    target.parent.mkdir(parents=True)
    target.write_text(QUESTION_SOURCE, encoding="utf-8")
    return directory, root


def failed(tag_step=TAG_STEP, extra=()):
    steps = [{"name": tag_step, "ok": False, "detail": "missing"}]
    steps.extend({"name": name, "ok": False, "detail": ""} for name in extra)
    return {"status": "FAIL", "steps": steps}


class BehaviorRepair(unittest.TestCase):
    def test_a_failing_step_is_repaired_and_verified(self):
        directory, root = question_workspace()
        self.addCleanup(directory.cleanup)
        after = {"status": "PASS", "steps": [{"name": TAG_STEP, "ok": True}]}
        model = RepairModel({QUESTION_PATH: QUESTION_FIXED})
        with patch.object(ultra_fast, "_build", return_value={
                "returncode": 0, "output": ""}), \
                patch.object(ultra_fast, "run_probe", return_value=after):
            result = ultra_fast._behavior_repair_pass(model,
                BEHAVIOR_REQUIREMENTS, root, Mock(), failed())
        self.assertEqual(result["status"], "IMPROVED")
        self.assertEqual(result["before"], [TAG_STEP])
        self.assertEqual(result["after"], [])
        self.assertEqual(result["probe"], after)
        self.assertIn("<button", (root / QUESTION_PATH).read_text(
            encoding="utf-8"))

    def test_a_new_failure_reverts_the_repair(self):
        directory, root = question_workspace()
        self.addCleanup(directory.cleanup)
        after = failed(extra=("answer visible in Answers",))
        model = RepairModel({QUESTION_PATH: QUESTION_FIXED})
        with patch.object(ultra_fast, "_build", return_value={
                "returncode": 0, "output": ""}), \
                patch.object(ultra_fast, "run_probe", return_value=after):
            result = ultra_fast._behavior_repair_pass(model,
                BEHAVIOR_REQUIREMENTS, root, Mock(), failed())
        self.assertEqual(result["status"], "REVERTED")
        self.assertEqual((root / QUESTION_PATH).read_text(encoding="utf-8"),
            QUESTION_SOURCE)

    def test_reaching_further_steps_is_an_improvement(self):
        directory, root = question_workspace()
        self.addCleanup(directory.cleanup)
        before = {"status": "FAIL", "steps": [
            {"name": "login", "ok": True},
            {"name": "publish question", "ok": True},
            {"name": "open question", "ok": True},
            {"name": "answer visible in Answers", "ok": False,
             "detail": "not rendered"}]}
        after = {"status": "FAIL", "steps": [
            {"name": "login", "ok": True},
            {"name": "publish question", "ok": True},
            {"name": "open question", "ok": True},
            {"name": "answer visible in Answers", "ok": True},
            {"name": TAG_STEP, "ok": False, "detail": "missing"}]}
        model = RepairModel({QUESTION_PATH: QUESTION_FIXED})
        with patch.object(ultra_fast, "_build", return_value={
                "returncode": 0, "output": ""}), \
                patch.object(ultra_fast, "run_probe", return_value=after):
            result = ultra_fast._behavior_repair_pass(model,
                BEHAVIOR_REQUIREMENTS, root, Mock(), before)
        self.assertEqual(result["status"], "IMPROVED")
        self.assertEqual(result["after"], [TAG_STEP])

    def test_a_step_that_previously_passed_must_not_regress(self):
        directory, root = question_workspace()
        self.addCleanup(directory.cleanup)
        before = {"status": "FAIL", "steps": [
            {"name": "login", "ok": True},
            {"name": TAG_STEP, "ok": False, "detail": "missing"}]}
        after = {"status": "FAIL", "steps": [
            {"name": "login", "ok": False, "detail": "broken"},
            {"name": "publish question", "ok": True},
            {"name": "answer visible in Answers", "ok": True}]}
        model = RepairModel({QUESTION_PATH: QUESTION_FIXED})
        with patch.object(ultra_fast, "_build", return_value={
                "returncode": 0, "output": ""}), \
                patch.object(ultra_fast, "run_probe", return_value=after):
            result = ultra_fast._behavior_repair_pass(model,
                BEHAVIOR_REQUIREMENTS, root, Mock(), before)
        self.assertEqual(result["status"], "REVERTED")

    def test_an_unverifiable_probe_reverts_the_repair(self):
        directory, root = question_workspace()
        self.addCleanup(directory.cleanup)
        model = RepairModel({QUESTION_PATH: QUESTION_FIXED})
        with patch.object(ultra_fast, "_build", return_value={
                "returncode": 0, "output": ""}), \
                patch.object(ultra_fast, "run_probe", return_value={
                    "status": "SKIPPED", "reason": "playwright is not installed"}):
            result = ultra_fast._behavior_repair_pass(model,
                BEHAVIOR_REQUIREMENTS, root, Mock(), failed())
        self.assertEqual(result["status"], "REVERTED")
        self.assertEqual((root / QUESTION_PATH).read_text(encoding="utf-8"),
            QUESTION_SOURCE)

    def test_a_failed_build_reverts_the_repair(self):
        directory, root = question_workspace()
        self.addCleanup(directory.cleanup)
        model = RepairModel({QUESTION_PATH: QUESTION_FIXED})
        with patch.object(ultra_fast, "_build", return_value={
                "returncode": 1, "output": "error"}), \
                patch.object(ultra_fast, "run_probe") as probe:
            result = ultra_fast._behavior_repair_pass(model,
                BEHAVIOR_REQUIREMENTS, root, Mock(), failed())
        self.assertEqual(result["status"], "REVERTED")
        probe.assert_not_called()
        self.assertEqual((root / QUESTION_PATH).read_text(encoding="utf-8"),
            QUESTION_SOURCE)

    def test_no_target_file_costs_no_call(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        target = root / "frontend/src/App.tsx"
        target.parent.mkdir(parents=True)
        target.write_text("export default function App() { return null; }",
            encoding="utf-8")
        model = RepairModel({})
        result = ultra_fast._behavior_repair_pass(model, BEHAVIOR_REQUIREMENTS,
            root, Mock(), failed())
        self.assertEqual(result["status"], "SKIPPED")
        self.assertEqual(model.calls, 0)

    def test_the_repair_can_be_switched_off(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        with patch.dict(os.environ, {"ULTRA_FAST_BEHAVIOR_CHECK": "1",
                "ULTRA_FAST_BEHAVIOR_REPAIR": "0"}), \
                patch.object(ultra_fast, "_behavior_check",
                    return_value=failed()), \
                patch.object(ultra_fast, "_behavior_repair_pass") as repair:
            report = _maybe_behavior_check(Mock(), BEHAVIOR_REQUIREMENTS,
                Path("x"), root, Mock(), {"status": "GREEN"})
        self.assertEqual(report["behavior_check"]["status"], "FAIL")
        self.assertNotIn("behavior_repair", report)
        repair.assert_not_called()

    def test_an_improved_repair_replaces_the_final_result(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        passed = {"status": "PASS", "steps": [{"name": TAG_STEP, "ok": True}]}
        with patch.dict(os.environ, {"ULTRA_FAST_BEHAVIOR_CHECK": "1",
                "ULTRA_FAST_BEHAVIOR_REPAIR": "1"}), \
                patch.object(ultra_fast, "_behavior_check",
                    return_value=failed()), \
                patch.object(ultra_fast, "_behavior_repair_pass",
                    return_value={"status": "IMPROVED", "probe": passed}):
            report = _maybe_behavior_check(Mock(), BEHAVIOR_REQUIREMENTS,
                Path("x"), root, Mock(), {"status": "GREEN"})
        self.assertEqual(report["behavior_check"]["status"], "PASS")
        self.assertEqual(report["behavior_repair"]["status"], "IMPROVED")


class PartBuildRetry(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.before = {"frontend/src/App.tsx": "old"}
        (self.root / "frontend/src").mkdir(parents=True)
        (self.root / "frontend/src/App.tsx").write_text("old", encoding="utf-8")
        self.owners = {"frontend/src/App.tsx": {"root"}}

    def deliver(self, all_files, files, can_retry=True):
        return ultra_fast._deliver_part(Mock(), "prompt", {}, files, all_files,
            self.owners, self.root, self.root, "req", "part", 1, 1, Mock(), True,
            ["root"], self.before, {"frontend/src/App.tsx": {"root"}},
            can_retry=can_retry)

    def test_a_failed_build_reissues_the_part_once(self):
        files = {"frontend/src/App.tsx": "broken", "frontend/src/New.tsx": "new"}
        fixed = {"frontend/src/App.tsx": "fixed",
            "frontend/src/pages/Question.tsx": "page"}
        all_files = dict(self.before)
        builds = [{"returncode": 1, "output": "error TS2322: type"},
            {"returncode": 0, "output": ""}]
        with patch.object(ultra_fast, "_request_part", return_value=fixed) as request, \
                patch.object(ultra_fast, "_repair", side_effect=builds), \
                patch.object(ultra_fast, "_static_findings", return_value=[]):
            result, build, retried, refused, findings = self.deliver(all_files, files)
        self.assertTrue(retried)
        self.assertEqual(build["returncode"], 0)
        self.assertEqual(result, fixed)
        self.assertEqual(all_files, fixed)
        self.assertFalse((self.root / "frontend/src/New.tsx").exists())
        self.assertIn("error TS2322", request.call_args[0][2]["correction"]["error"])

    def test_the_retry_sees_the_pre_part_state(self):
        seen = {}
        def request(*args, **kwargs):
            seen.update(all_files)
            return {"frontend/src/App.tsx": "still broken"}
        all_files = dict(self.before)
        builds = [{"returncode": 1, "output": "err"}, {"returncode": 1, "output": "err"}]
        with patch.object(ultra_fast, "_request_part", side_effect=request), \
                patch.object(ultra_fast, "_repair", side_effect=builds), \
                patch.object(ultra_fast, "_static_findings", return_value=[]):
            result, build, retried, refused, findings = self.deliver(all_files,
                {"frontend/src/App.tsx": "broken", "frontend/src/New.tsx": "new"})
        self.assertTrue(retried)
        self.assertEqual(build["returncode"], 1)
        self.assertEqual(seen, self.before)
        # The caller restores the snapshot after a failed retry.
        ultra_fast._restore_part(self.root, all_files, self.owners, self.before,
            {"frontend/src/App.tsx": {"root"}})
        self.assertEqual(all_files, self.before)
        self.assertEqual((self.root / "frontend/src/App.tsx").read_text(
            encoding="utf-8"), "old")
        self.assertFalse((self.root / "frontend/src/New.tsx").exists())

    def test_no_retry_when_the_attempt_budget_is_gone(self):
        all_files = dict(self.before)
        with patch.object(ultra_fast, "_request_part") as request, \
                patch.object(ultra_fast, "_repair", return_value={
                    "returncode": 1, "output": "err"}), \
                patch.object(ultra_fast, "_static_findings", return_value=[]):
            result, build, retried, refused, findings = self.deliver(all_files,
                {"frontend/src/App.tsx": "broken"}, can_retry=False)
        self.assertFalse(retried)
        self.assertEqual(build["returncode"], 1)
        request.assert_not_called()


class RuntimeSmokeReport(unittest.TestCase):
    def test_the_smoke_is_on_by_default(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(ultra_fast, "run_smoke", return_value={
                    "status": "PASS", "http": 200, "errors": []}):
            report = ultra_fast._maybe_runtime_smoke("", Path("x"),
                Path(directory.name), Mock(), {"status": "GREEN"})
        self.assertEqual(report["runtime_smoke"]["status"], "PASS")

    def test_the_smoke_can_be_switched_off(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        with patch.dict(os.environ, {"ULTRA_FAST_RUNTIME_SMOKE": "0"}), \
                patch.object(ultra_fast, "run_smoke") as smoke:
            report = ultra_fast._maybe_runtime_smoke("", Path("x"),
                Path(directory.name), Mock(), {"status": "GREEN"})
        self.assertNotIn("runtime_smoke", report)
        smoke.assert_not_called()

    def test_an_incomplete_generation_is_skipped(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(ultra_fast, "run_smoke") as smoke:
            report = ultra_fast._maybe_runtime_smoke("", Path("x"),
                Path(directory.name), Mock(), {"status": "FAILED"})
        self.assertEqual(report["runtime_smoke"]["status"], "SKIPPED")
        smoke.assert_not_called()

    def test_a_smoke_exception_is_skipped_not_raised(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(ultra_fast, "run_smoke",
                    side_effect=RuntimeError("boom")):
            report = ultra_fast._maybe_runtime_smoke("", Path("x"),
                Path(directory.name), Mock(), {"status": "GREEN"})
        self.assertEqual(report["runtime_smoke"]["status"], "SKIPPED")


class ExperimentToggles(unittest.TestCase):
    def test_rules_v2_can_be_switched_off(self):
        with patch.dict(os.environ, {"ULTRA_FAST_RULES_V2": "0"}):
            self.assertNotIn("One destination has exactly one page", _instructions({}))
        with patch.dict(os.environ, {"ULTRA_FAST_RULES_V2": "1"}):
            self.assertIn("One destination has exactly one page", _instructions({}))

    def test_timeout_retry_can_be_switched_off(self):
        with patch.dict(os.environ, {"ULTRA_FAST_TIMEOUT_RETRY": "0"}):
            self.assertEqual(_timeout_action(["a", "b", "c", "d"],
                RuntimeError("Request timed out"), set()), "split")
        with patch.dict(os.environ, {"ULTRA_FAST_TIMEOUT_RETRY": "1"}):
            self.assertEqual(_timeout_action(["a", "b", "c", "d"],
                RuntimeError("Request timed out"), set()), "retry")


class TimeoutRecovery(unittest.TestCase):
    def test_first_timeout_retries_the_same_group(self):
        seen = set()
        self.assertEqual(_timeout_action(["a", "b", "c", "d"],
            RuntimeError("APITimeoutError: Request timed out."), seen), "retry")
        self.assertEqual(seen, {("a", "b", "c", "d")})

    def test_second_timeout_splits_the_group(self):
        seen = set()
        group = ["a", "b", "c", "d"]
        _timeout_action(group, RuntimeError("Request timed out"), seen)
        self.assertEqual(_timeout_action(group, RuntimeError("Request timed out"), seen),
            "split")

    def test_non_timeout_errors_are_not_handled_here(self):
        self.assertIsNone(_timeout_action(["a", "b", "c", "d"],
            ValueError("bad json"), set()))

    def test_single_leaf_group_cannot_split(self):
        self.assertIsNone(_timeout_action(["a"], RuntimeError("timed out"), set()))


class AdaptiveGroups(unittest.TestCase):
    def test_failed_groups_split_in_document_order(self):
        self.assertEqual(_split_group(["a", "b", "c", "d"]), [["a", "b"], ["c", "d"]])
        self.assertEqual(_split_group(["a", "b"]), [["a"], ["b"]])
        self.assertEqual(_split_group(["a"]), [])

    def test_default_budget_is_generous(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_chunk_budget(), (30, 4200))
        with patch.dict(os.environ, {"ULTRA_FAST_MAX_ATTEMPTS": "10",
                "ULTRA_FAST_TIME_BUDGET_SECONDS": "600"}, clear=True):
            self.assertEqual(_chunk_budget(), (10, 600))


class FailureBudget(unittest.TestCase):
    def test_consecutive_failure_budget(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_failure_budget(), 3)
        with patch.dict(os.environ, {"ULTRA_FAST_MAX_FAILURES": "2"}, clear=True):
            self.assertEqual(_failure_budget(), 2)
        with patch.dict(os.environ, {"ULTRA_FAST_MAX_FAILURES": "bad"}, clear=True):
            self.assertEqual(_failure_budget(), 3)


class DeterministicDDL(unittest.TestCase):
    def test_renders_keys_nullability_uniqueness_reference_and_boolean(self):
        entity = {"description": "Example", "fields": {
            "id": {"type": "integer", "nullable": False, "primary_key": True,
                "unique": True, "references": None, "constraints": [], "description": "Key"},
            "owner_id": {"type": "integer", "nullable": False, "primary_key": False,
                "unique": False, "references": "Account.id", "constraints": [], "description": "Owner"},
            "title": {"type": "string", "nullable": False, "primary_key": False,
                "unique": True, "references": None, "constraints": [], "description": "Title"},
            "archived": {"type": "boolean", "nullable": True, "primary_key": False,
                "unique": False, "references": None, "constraints": [], "description": "Flag"},
        }}
        sql = render_table_sql("Note", entity)
        self.assertIn('CREATE TABLE IF NOT EXISTS "Note"', sql)
        self.assertIn('"id" INTEGER PRIMARY KEY NOT NULL', sql)
        self.assertIn('"owner_id" INTEGER NOT NULL REFERENCES "Account" ("id")', sql)
        self.assertIn('"title" TEXT NOT NULL UNIQUE', sql)
        self.assertIn('"archived" INTEGER CHECK ("archived" IN (0, 1))', sql)
        self.assertNotIn("SELECT", sql)


if __name__ == "__main__":
    unittest.main()
