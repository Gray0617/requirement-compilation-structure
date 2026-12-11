"""Implementation source paths and portable imports."""

import posixpath
from pathlib import Path, PurePosixPath
import json

from infrastructure.utils.files import save_json


FILE_ROOTS = {"api": "backend/src", "page": "frontend/src", "trigger": "frontend/src",
    "backend_test": "backend/tests", "e2e_test": "frontend/tests/e2e"}


def selected_path(output: Path, kind: str, identity: str) -> str | None:
    """Read the implementation path selected for a model ID."""
    index = output / ".arc/implementation_paths.json"
    paths = json.loads(index.read_text(encoding="utf-8-sig")) if index.is_file() else {}
    return paths.get(kind, {}).get(identity)


def remember_path(output: Path, kind: str, identity: str, relative: str) -> None:
    """Persist the implementation path for a target without model response metadata."""
    index = output / ".arc/implementation_paths.json"
    paths = json.loads(index.read_text(encoding="utf-8-sig")) if index.is_file() else {}
    paths.setdefault(kind, {})[identity] = relative
    save_json(index, paths)


def import_path(source: str, target: str, extension: str = ".js") -> str:
    """Construct a portable import directly to the selected implementation file."""
    imported = posixpath.relpath(PurePosixPath(target).with_suffix(extension).as_posix(), PurePosixPath(source).parent.as_posix())
    return imported if imported.startswith(".") else "./" + imported
