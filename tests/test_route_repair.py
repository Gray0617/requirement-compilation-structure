import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from infrastructure.pipeline import ultra_fast

PACK = yaml.safe_dump({"id": "ROOT", "name": "Q&A", "children": [],
    "description": {"text": "The Questions page lists questions."},
    "scenarios": []})
APP = "export default function App(){return <main><h1>Home</h1></main>}"
MOUNTED = ("import Questions from './pages/Questions';\n"
    "export default function App(){return <main><Questions /></main>}")
PAGE = "frontend/src/pages/Questions.tsx"
APP_PATH = "frontend/src/App.tsx"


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


class RouteRepair(unittest.TestCase):
    def workspace(self, app=APP):
        directory = tempfile.TemporaryDirectory()
        root = Path(directory.name)
        for path, text in ((APP_PATH, app), (PAGE, "<h1>Questions</h1>")):
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        self.addCleanup(directory.cleanup)
        return root

    def test_the_flag_off_skips_the_pass(self):
        model = FakeModel({APP_PATH: MOUNTED})
        with patch.dict(os.environ, {"ULTRA_FAST_ROUTE_REPAIR": "0"}):
            self.assertIsNone(ultra_fast._route_repair_pass(
                model, PACK, self.workspace(), {APP_PATH: APP, PAGE: "<h1>Questions</h1>"},
                _Console()))
        self.assertEqual(model.calls, 0)

    def test_a_mounted_page_costs_no_call(self):
        model = FakeModel({APP_PATH: MOUNTED})
        with patch.dict(os.environ, {"ULTRA_FAST_ROUTE_REPAIR": "1"}):
            result = ultra_fast._route_repair_pass(model, PACK,
                self.workspace(MOUNTED), {APP_PATH: MOUNTED, PAGE: "<h1>Questions</h1>"},
                _Console())
        self.assertEqual(result, {"status": "CLEAN"})
        self.assertEqual(model.calls, 0)

    def test_mounting_the_page_keeps_the_pass(self):
        model = FakeModel({APP_PATH: MOUNTED})
        files = {APP_PATH: APP, PAGE: "<h1>Questions</h1>"}
        root = self.workspace()
        with patch.dict(os.environ, {"ULTRA_FAST_ROUTE_REPAIR": "1"}), \
                patch.object(ultra_fast, "_build", return_value={
                    "returncode": 0, "output": ""}):
            result = ultra_fast._route_repair_pass(
                model, PACK, root, files, _Console())
        self.assertEqual(result["status"], "IMPROVED")
        self.assertIn("Questions", files[APP_PATH])
        self.assertIn("Questions", (root / APP_PATH).read_text(encoding="utf-8"))

    def test_a_failed_mount_is_reverted(self):
        model = FakeModel({APP_PATH: APP})
        files = {APP_PATH: APP, PAGE: "<h1>Questions</h1>"}
        root = self.workspace()
        with patch.dict(os.environ, {"ULTRA_FAST_ROUTE_REPAIR": "1"}), \
                patch.object(ultra_fast, "_build", return_value={
                    "returncode": 0, "output": ""}):
            result = ultra_fast._route_repair_pass(
                model, PACK, root, files, _Console())
        self.assertEqual(result["status"], "REVERTED")
        self.assertEqual((root / APP_PATH).read_text(encoding="utf-8"), APP)


if __name__ == "__main__":
    unittest.main()
