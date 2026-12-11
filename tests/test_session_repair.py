import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from infrastructure.pipeline import ultra_fast

LEAKY = (
    "type State = { sessionUserId: string | null };\n"
    "const payload = { ...state };\n"
    "fetch('/api/state/app', { method: 'PUT', body: JSON.stringify("
    "{ value: payload }) });")
FIXED = (
    "type State = { sessionUserId: string | null };\n"
    "const payload = { ...state, sessionUserId: null };\n"
    "fetch('/api/state/app', { method: 'PUT', body: JSON.stringify("
    "{ value: payload }) });")
CLEAN = (
    "fetch('/api/state/app', { method: 'PUT', body: JSON.stringify("
    "{ value: { accounts: state.accounts } }) });")
PATH = "frontend/src/store.ts"


class FakeModel:
    def __init__(self, response):
        self.response = response
        self.calls = 0

    def generate_json(self, prompt, payload, temperature=0.0, reasoning=None):
        self.calls += 1
        return {"files": self.response}


class _Console:
    def show(self, *args):
        pass


def workspace(text):
    directory = tempfile.TemporaryDirectory()
    root = Path(directory.name)
    target = root / PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return directory, root


class SessionRepair(unittest.TestCase):
    def test_the_flag_off_skips_the_pass(self):
        model = FakeModel({PATH: FIXED})
        with patch.dict(os.environ, {"ULTRA_FAST_SESSION_REPAIR": "0"}):
            self.assertIsNone(ultra_fast._session_repair_pass(
                model, Path("x"), {PATH: LEAKY}, _Console()))
        self.assertEqual(model.calls, 0)

    def test_the_pass_is_on_by_default(self):
        model = FakeModel({PATH: FIXED})
        directory, root = workspace(LEAKY)
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(ultra_fast, "_build", return_value={
                    "returncode": 0, "output": ""}):
            result = ultra_fast._session_repair_pass(
                model, root, {PATH: LEAKY}, _Console())
        try:
            self.assertEqual(result["status"], "IMPROVED")
            self.assertEqual(model.calls, 1)
        finally:
            directory.cleanup()

    def test_a_clean_application_costs_no_call(self):
        model = FakeModel({PATH: FIXED})
        with patch.dict(os.environ, {"ULTRA_FAST_SESSION_REPAIR": "1"}):
            result = ultra_fast._session_repair_pass(
                model, Path("x"), {PATH: CLEAN}, _Console())
        self.assertEqual(result, {"status": "CLEAN"})
        self.assertEqual(model.calls, 0)

    def test_stripping_the_field_keeps_the_pass(self):
        model = FakeModel({PATH: FIXED})
        directory, root = workspace(LEAKY)
        files = {PATH: LEAKY}
        with patch.dict(os.environ, {"ULTRA_FAST_SESSION_REPAIR": "1"}), \
                patch.object(ultra_fast, "_build", return_value={
                    "returncode": 0, "output": ""}):
            result = ultra_fast._session_repair_pass(
                model, root, files, _Console())
        try:
            self.assertEqual(result["status"], "IMPROVED")
            self.assertIn("sessionUserId: null", files[PATH])
            self.assertIn("sessionUserId: null",
                (root / PATH).read_text(encoding="utf-8"))
        finally:
            directory.cleanup()

    def test_a_repair_that_still_leaks_is_reverted(self):
        model = FakeModel({PATH: LEAKY})
        directory, root = workspace(LEAKY)
        files = {PATH: LEAKY}
        with patch.dict(os.environ, {"ULTRA_FAST_SESSION_REPAIR": "1"}), \
                patch.object(ultra_fast, "_build", return_value={
                    "returncode": 0, "output": ""}):
            result = ultra_fast._session_repair_pass(
                model, root, files, _Console())
        try:
            self.assertEqual(result["status"], "REVERTED")
            self.assertEqual((root / PATH).read_text(encoding="utf-8"), LEAKY)
        finally:
            directory.cleanup()

    def test_a_failed_build_is_reverted(self):
        model = FakeModel({PATH: FIXED})
        directory, root = workspace(LEAKY)
        with patch.dict(os.environ, {"ULTRA_FAST_SESSION_REPAIR": "1"}), \
                patch.object(ultra_fast, "_build", return_value={
                    "returncode": 1, "output": "error"}):
            result = ultra_fast._session_repair_pass(
                model, root, {PATH: LEAKY}, _Console())
        try:
            self.assertEqual(result["status"], "REVERTED")
            self.assertEqual((root / PATH).read_text(encoding="utf-8"), LEAKY)
        finally:
            directory.cleanup()


if __name__ == "__main__":
    unittest.main()
