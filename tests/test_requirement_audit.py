import os
import unittest
from unittest.mock import patch

from infrastructure.pipeline.requirement_audit import (
    audit, extract_actions, extract_navigations, regressions)
from infrastructure.pipeline.ultra_fast import _static_findings


class RequirementAudit(unittest.TestCase):
    def test_actions_are_extracted_from_clicks_and_not_common_nouns(self):
        requirements = ('A member clicks "Edit profile" and chooses Add a comment. '
            'Selecting a book by name opens the book details.')
        actions = extract_actions(requirements)
        self.assertIn("Edit profile", actions)
        self.assertIn("Add a comment", actions)
        self.assertNotIn("book", actions)
        self.assertNotIn("Shelf", actions)

    def test_navigation_lists_union_repeated_sentences(self):
        requirements = ('"Main navigation" provides Home, Questions, Tags, and Users. '
            'Profile navigation offers Activity and Reputation views. '
            'Later: Profile navigation offers Activity.')
        navs = extract_navigations(requirements)
        self.assertEqual(navs["main navigation"]["entries"],
            ["Home", "Questions", "Tags", "Users"])
        self.assertEqual(navs["profile navigation"]["entries"],
            ["Activity", "Reputation"])

    def test_plain_text_action_is_reported_as_hard(self):
        files = {"frontend/src/components/Comments.tsx":
            "export const Comments = () => <div><p>Add a comment</p></div>;"}
        findings = audit(files, 'A member clicks Add a comment within the post.')
        self.assertTrue(any(f["code"] == "action_plain_text"
            and f["name"] == "Add a comment" for f in findings))

    def test_interactive_action_is_not_reported(self):
        files = {"frontend/src/components/Comments.tsx":
            "export const Comments = () => <div><button>Add a comment</button></div>;"}
        findings = audit(files, 'A member clicks Add a comment within the post.')
        self.assertFalse(any(f["name"] == "Add a comment" for f in findings))

    def test_navigation_entries_static_and_mapped_arrays(self):
        requirements = ('Profile navigation offers Activity and Reputation. '
            'Activity navigation offers Summary, Answers, Questions, and Votes.')
        missing = {"frontend/src/Profile.tsx":
            "<nav aria-label='Profile navigation'><button>Activity</button></nav>"}
        findings = audit(missing, requirements)
        names = {f["name"] for f in findings if f["code"] == "navigation_entry_missing"}
        self.assertIn("Profile navigation: Reputation", names)
        self.assertNotIn("Profile navigation: Activity", names)

        resolved = {"frontend/src/Profile.tsx":
            "const tabs = [{ label: 'Summary' }, { label: 'Answers' }, "
            "{ label: 'Questions' }, { label: 'Votes' }];\n"
            "export const P = () => <nav aria-label='Activity navigation'>"
            "{tabs.map((item) => <button key={item.id}>{item.label}</button>)}"
            "</nav>;"}
        findings = audit(resolved, requirements)
        self.assertFalse(any(f["code"] == "navigation_entry_missing"
            and f["name"].startswith("Activity navigation") for f in findings))

    def test_mapped_arrays_through_filter_chains_and_named_fields(self):
        requirements = ('Main navigation provides Home and Questions. '
            'Activity navigation offers Summary and Answers.')
        files = {"frontend/src/Banner.tsx":
            "const nav = [{ name: 'Home', href: '/' }, { name: 'Questions', href: '/q' }];\n"
            "export const B = () => <nav aria-label='Main navigation'>"
            "{nav.map(item => <a href={item.href}>{item.name}</a>)}</nav>;",
            "frontend/src/Profile.tsx":
            "const sections = [{ key: 'summary', label: 'Summary' }, "
            "{ key: 'answers', label: 'Answers' }];\n"
            "export const P = () => <nav aria-label='Activity navigation'>"
            "{sections.filter(item => item.key !== 'votes').map(item => "
            "<a href={'/p?tab=' + item.key}>{item.label}</a>)}</nav>;"}
        findings = audit(files, requirements)
        self.assertFalse(any(f["code"] in {"navigation_entry_missing",
            "navigation_missing", "action_plain_text"} for f in findings))

    def test_unrequested_menu_is_flagged_only_when_requirement_has_no_menu(self):
        files = {"frontend/src/App.tsx":
            "export const App = () => <div role='menu'><button>Profile</button></div>;"}
        flagged = audit(files, 'Clicking the account name opens Profile.')
        self.assertTrue(any(f["code"] == "unrequested_menu" for f in flagged))
        allowed = audit(files, 'Clicking the account name opens a menu with Profile.')
        self.assertFalse(any(f["code"] == "unrequested_menu" for f in allowed))

    def test_missing_quoted_action_is_hard_but_role_example_is_soft(self):
        findings = audit({}, 'A member clicks "Edit profile". '
            'Example "SO Python Unanswered Recent"(role=button).')
        by_name = {f["name"]: f for f in findings}
        self.assertEqual(by_name["Edit profile"]["code"], "action_missing")
        self.assertEqual(by_name["Edit profile"]["severity"], "hard")
        self.assertEqual(by_name["SO Python Unanswered Recent"]["severity"], "soft")

    def test_missing_named_navigation_is_hard(self):
        findings = audit({}, 'Profile navigation offers Activity and Reputation.')
        self.assertTrue(any(f["code"] == "navigation_missing"
            and f["severity"] == "hard" for f in findings))

    def test_regressions_reports_only_new_hard_findings(self):
        requirements = 'A member clicks "Edit profile" to open Profile.'
        before = {"frontend/src/pages/Profile.tsx":
            '<a href="/profile">Edit profile</a>'}
        after = {"frontend/src/pages/Profile.tsx":
            '<button>Edit profile</button><div role="menu"><button>Log out</button></div>'}
        self.assertEqual([f["code"] for f in regressions(before, after, requirements)],
            ["unrequested_menu"])
        fixed = {"frontend/src/pages/Profile.tsx":
            '<button>Edit profile</button>'}
        self.assertEqual(regressions(before, fixed, requirements), [])
        self.assertEqual(regressions(before, before, requirements), [])

    def test_unconventional_save_status_wording_is_hard(self):
        requirements = 'The form shows a success status after saving.'
        files = {"frontend/src/pages/EditProfile.tsx":
            "<form onSubmit={save}></form><p role='status' aria-label='Profile update'>"
            "Your information has been updated</p>"}
        findings = audit(files, requirements)
        self.assertTrue(any(f["code"] == "status_wording"
            and f["severity"] == "hard" for f in findings))
        conventional = {"frontend/src/pages/EditProfile.tsx":
            "<p role='status'>Profile updated</p>"}
        self.assertFalse(any(f["code"] == "status_wording"
            for f in audit(conventional, requirements)))
        saved = {"frontend/src/pages/EditProfile.tsx":
            "<p role='status'>Saved successfully</p>"}
        self.assertFalse(any(f["code"] == "status_wording"
            for f in audit(saved, requirements)))

    def test_static_findings_gate_the_audit_behind_the_flag(self):
        files = {"frontend/src/App.tsx":
            "export const App = () => <p>Add a comment</p>;",
            "frontend/src/main.tsx": "import { App } from './App';"}
        requirements = "Click Add a comment within the question."
        with patch.dict(os.environ, {}, clear=True):
            off = _static_findings(files, requirements)
        self.assertFalse(any("Add a comment" in finding for finding in off))
        with patch.dict(os.environ, {"ULTRA_FAST_REQUIREMENT_AUDIT": "1"}, clear=True):
            on = _static_findings(files, requirements)
        self.assertTrue(any("Add a comment" in finding for finding in on))
