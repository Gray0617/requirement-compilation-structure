"""Scope-aware contract audit (M2/C3).

M1 compiles a typed contract. Presence checks alone are not enough: E2b had
every contract name somewhere in the source while the pages were unreachable,
and E2c nested the Answers region inside Question post (strict-mode duplicates).
This module scans the JSX structure and checks:

- container/item scope: "Question <title>" inside "Question feed",
  "Answer by <author>" inside "Answers", "Comment <text>" inside "Comments";
- named regions do not nest in each other (comments belong to the post);
- status metrics expose role=status with the exact name;
- example literals appear verbatim;
- page components are imported and mounted by a route.

Findings are structured so a repair pass can target one file and one gap.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass

from infrastructure.pipeline.contract import Contract, compile_contract

TAG_NAME = re.compile(r"^<\s*/?\s*([A-Za-z][\w.]*)")
ROLE_ATTR = re.compile(r"role\s*=\s*(?:\"([^\"]*)\"|'([^']*)')")
LABEL_ATTR = re.compile(r"aria-label\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|\{([^{}]*)\})")
STRING_IN_EXPR = re.compile(r"[\"']([^\"']*)[\"']")
TEMPLATE_PREFIX = re.compile(r"`([^`$]*)")
METRIC = re.compile(r"^(?:Score|Answer count|View count|Asked|Modified|Reputation|"
    r".* character count|.* (?:count|notification))$", re.I)
ITEM_PREFIXES = {
    "Question feed": "Question ",
    "Questions": "Question ",
    "Answers": "Answer by ",
    "Comments": "Comment ",
    "Tags": "Tag ",
    "Activity content": "",
}


@dataclass
class Element:
    path: str
    tag: str
    role: str
    label: str
    exact: bool
    start: int
    end: int
    parent: "Element | None" = None

    def contains(self, other: "Element") -> bool:
        return (self.path == other.path and self.start <= other.start
            and other.end <= self.end and self is not other)


def iter_tags(text):
    """Yield (start, end, tag_text) honouring quotes and JSX braces."""
    index = 0
    size = len(text)
    while index < size:
        start = text.find("<", index)
        if start < 0:
            return
        if start + 1 >= size or not (text[start + 1].isalpha()
                or text[start + 1] in "/>"):
            index = start + 1
            continue
        quote = None
        braces = 0
        cursor = start + 1
        while cursor < size:
            char = text[cursor]
            if quote:
                if char == quote and text[cursor - 1] != "\\":
                    quote = None
            elif char in "\"'`":
                quote = char
            elif char == "{":
                braces += 1
            elif char == "}":
                braces = max(0, braces - 1)
            elif char == ">" and braces == 0:
                break
            cursor += 1
        if cursor >= size:
            return
        yield start, cursor + 1, text[start:cursor + 1]
        index = cursor + 1


def _attr(match):
    if not match:
        return ""
    return next((value for value in match.groups() if value is not None), "")


VOID_TAGS = {"input", "img", "br", "hr", "meta", "link", "source", "area",
    "base", "col", "embed", "param", "track", "wbr", "!doctype"}


UI_ENTRY = re.compile(r"^\s*([A-Za-z_]\w*)\s*:\s*\"([^\"]+)\"", re.M)
UI_EXPRESSION = re.compile(
    r"^\s*UI\.([A-Za-z_]\w*)\s*$|^\s*UI\[\s*['\"]([^'\"]+)['\"]\s*\]\s*$")


def ui_name_map(files: dict[str, str]) -> dict[str, str]:
    """key -> contract name, read from the compiler-generated contract.ts."""
    mapping = {}
    for path, text in files.items():
        if path.endswith("contract.ts"):
            mapping.update(dict(UI_ENTRY.findall(text)))
    return mapping


def _describe(path, text, name, open_start, tag, end, ui_map=None):
    """Read role/label from the opening tag itself, never from nested content."""
    label_match = LABEL_ATTR.search(tag)
    if not label_match:
        return None
    role_match = ROLE_ATTR.search(tag)
    label = _attr(label_match)
    exact = label_match.group(3) is None
    if label_match.group(3) is not None:
        expression = label_match.group(3)
        literal = STRING_IN_EXPR.search(expression) or TEMPLATE_PREFIX.search(expression)
        label = literal.group(1) if literal else ""
        if not label and ui_map:
            key = UI_EXPRESSION.match(expression)
            if key:
                label = ui_map.get(key.group(1) or key.group(2), "")
                exact = bool(label)
    role = _attr(role_match)
    if not role and name == "section" and label:
        role = "region"
    if not role and name == "nav" and label:
        role = "navigation"
    if not label:
        return None
    return Element(path=path, tag=name, role=role, label=label, exact=exact,
        start=open_start, end=end)


def scan_elements(files: dict[str, str]) -> list[Element]:
    elements: list[Element] = []
    ui_map = ui_name_map(files)
    for path, text in files.items():
        if not path.endswith((".tsx", ".jsx")):
            continue
        stack: list[tuple[str, int, str]] = []
        for start, end, tag in iter_tags(text):
            name_match = TAG_NAME.match(tag)
            if not name_match:
                continue
            name = name_match.group(1).lower()
            closing = tag.lstrip().startswith("</")
            self_closing = tag.rstrip().endswith("/>")
            if closing:
                while stack:
                    open_name, open_start, open_tag = stack.pop()
                    if open_name == name:
                        described = _describe(path, text, name, open_start,
                            open_tag, end, ui_map)
                        if described:
                            elements.append(described)
                        break
                continue
            described = _describe(path, text, name, start, tag,
                start + len(tag) if self_closing else start, ui_map)
            if described and (self_closing or name in VOID_TAGS):
                elements.append(described)
            elif described:
                # Interval end is filled by the matching closing tag; store the
                # pending element on the stack with its opening tag text.
                stack.append((name, start, tag))
            elif not self_closing and name not in VOID_TAGS:
                stack.append((name, start, tag))
    for element in elements:
        parents = [other for other in elements if other.contains(element)]
        element.parent = min(parents, key=lambda other: other.end - other.start) \
            if parents else None
    return elements


def audit(files: dict[str, str], contract: Contract) -> list[dict]:
    findings = []
    elements = scan_elements(files)
    regions = {row.name for row in contract.regions if row.confidence == "hard"}
    # Prose contracts carry no role annotations, so every row is "soft"; the
    # structural checks still apply once the named container is rendered.
    # Measured 2026-12-11: Beta m3 rendered "Answers" with no "Answer by ..."
    # item region, and hard-only auditing reported nothing.
    known_regions = {row.name for row in contract.regions}

    def add(code, path, name, message, severity="hard"):
        findings.append({"code": code, "path": path, "name": name,
            "message": message, "severity": severity})

    # 1. Container/item scope. A page may wrap a shared feed component, so
    # check the label as a whole: at least one holder must contain an item.
    for container, prefix in ITEM_PREFIXES.items():
        if not prefix or container not in known_regions:
            continue
        holders = [element for element in elements
            if element.exact and element.label == container]
        if not holders:
            continue
        # A soft container (prose mode) is itself a region row, so without the
        # label check the holder counts as its own item and the audit reports a
        # hard scope violation for a correct page (measured 2026-12-12).
        inside = any(holder.contains(element)
            and element.label.startswith(prefix)
            and element.label != container and element.label not in regions
            for holder in holders for element in elements)
        if inside:
            continue
        elsewhere = [element for element in elements
            if element.label.startswith(prefix)
            and element.label != container and element.label not in regions]
        same_file = [element for element in elsewhere
            if element.path == holders[0].path]
        if same_file:
            add("item_scope", holders[0].path, container,
                f"region {container!r} renders its {prefix!r} items outside the "
                f"region; render each item inside the container")
        elif elsewhere:
            add("item_scope_soft", holders[0].path, container,
                f"region {container!r} has item regions with prefix {prefix!r}, "
                f"but containment crosses a component boundary; verify at runtime",
                severity="soft")
        else:
            add("item_scope", holders[0].path, container,
                f"region {container!r} has no nested item region whose name "
                f"starts with {prefix!r}; render each item as its own region")

    # 2. Named regions must not nest in each other; comments belong to the post.
    for element in elements:
        if element.parent is None:
            continue
        if not (element.exact and element.parent.exact):
            continue
        # Only containers can violate sibling containment: a control that
        # happens to share a name with a region (a "Comment" textarea inside
        # "Comments") is not a nested region (measured 2026-12-11, m14).
        if element.role not in {"region", "navigation"}:
            continue
        if element.parent.role not in {"region", "navigation"}:
            continue
        if element.label not in regions or element.parent.label not in regions:
            continue
        if element.label == "Comments" or element.label.startswith("Comment "):
            continue
        if element.label.startswith(("Answer by ", "Question ", "Tag ")):
            continue
        if element.role == "status" or element.parent.role == "status":
            continue
        if METRIC.match(element.label) or METRIC.match(element.parent.label):
            continue
        add("nested_region", element.path, element.label,
            f"region {element.label!r} is nested inside {element.parent.label!r}; "
            f"named regions are siblings (comments may live inside their post)")

    # 3. Status metrics expose role=status with the exact name.
    status_names = {row.name for row in contract.regions
        if (row.role or "") == "status" or METRIC.match(row.name)}
    for name in sorted(status_names):
        if not any(element.label == name and element.role == "status"
                for element in elements):
            add("status_role", "", name,
                f"metric {name!r} is not exposed as role=status with that exact "
                f"accessible name")

    # 4. Example literals verbatim.
    source = "\n".join(files.values())
    for row in contract.literals:
        if row.name not in source:
            add("literal", "", row.name,
                f"the requirement's example text {row.name!r} is missing from the "
                f"sources; seed the stated example verbatim")

    # 5. Page components imported and mounted.
    imported = set()
    for path, text in files.items():
        if path.startswith("frontend/src/pages/"):
            continue
        for match in re.finditer(r"from\s+[\"']([^\"']+)[\"']", text):
            imported.add(match.group(1).rsplit("/", 1)[-1].split(".")[0])
    for path in sorted(files):
        if not path.startswith("frontend/src/pages/"):
            continue
        stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        if stem not in imported:
            add("route", path, stem,
                f"{path} is never imported; no route can mount it")
    return findings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pack")
    parser.add_argument("workspace")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--mode", choices=("annotated", "prose"),
        default="annotated")
    args = parser.parse_args()
    text = open(args.pack, encoding="utf-8").read()
    contract = compile_contract(text, args.mode)
    import pathlib
    root = pathlib.Path(args.workspace)
    files = {}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix in {".ts", ".tsx", ".jsx"}:
            files[path.relative_to(root).as_posix()] = path.read_text(
                encoding="utf-8", errors="replace")
    findings = audit(files, contract)
    if args.json:
        print(json.dumps(findings, indent=1, ensure_ascii=False))
    else:
        for finding in findings:
            print(f"[{finding['code']}] {finding['path']} {finding['name']}: "
                f"{finding['message']}")
        print(f"{len(findings)} findings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
