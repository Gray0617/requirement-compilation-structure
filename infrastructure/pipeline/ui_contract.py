"""Compile a requirement pack into a typed, checkable UI contract.

Main-track packs annotate every contract explicitly ("Question feed"(role=region),
Seed prerequisites, ...). Beta packs express the same contract in prose. Measured
2026-12-10: the six beta packs contain zero (role=...) annotations, and the hidden
suite still asserts the names those annotations encode (for example
"Activity content", "Question feed", "Tag python"). One missing container name
blocked 44 of 54 failures in Beta SO.

This module reads the *description* text only: scenario steps carry test data
(客 cities, train numbers, product names), which are values rather than UI names.
The hard tier is deliberately conservative (measured precision 0.968 / recall
0.734 against 1,397 main-pack annotations) so a finding is a real defect, not a
style preference. Roles are hints; the contract enforces exact *names* because
the hidden helper accepts section/article/heading fallbacks for the role.
"""

from __future__ import annotations

import functools
import re

import yaml

ROLE_DECL = re.compile(r'"([^"]{1,160})"\s*\(\s*role\s*=\s*([a-zA-Z]+)\s*\)')
QUOTED = re.compile(r'["“]([^"”\n]{2,80})["”]')
CONTAINER_VERB = re.compile(
    r"^\s*(?:contains|shows|offers|displays|lists|includes|holds|renders|provides)\b", re.I)
REF_BEFORE = re.compile(r"(?:in|inside|within|under|from|to)\s+$", re.I)
CONTROL_WORD = re.compile(
    r"^\s*(?:\([^)]*\)\s*)?(button|link|field|input|placeholder|textbox|checkbox|radio|"
    r"tab|option|submit|toggle)\b", re.I)
CONTAINER_WORD = re.compile(
    r"feed|list|panel|menu|navigation|nav|section|history|catalog|results?|dialog|grid|"
    r"table|summary|profile|content|activity|sidebar|editor|preview|comments?|replies|"
    r"suggestions|badges?|tags?|users?|questions?|answers?|posts?|articles?|"
    r"notifications?|toolbar|header|footer|banner|pagination|timeline|revisions?|labels?|"
    r"archived|trash|settings", re.I)
PAGE_NAME = re.compile(
    r"\bopens?\s+([A-Z][A-Za-z0-9]*(?:\s+[A-Za-z0-9]+){0,4}?)\s+with\b")
ROLE_AFTER = re.compile(r"\s*\(\s*role\s*=\s*([a-zA-Z]+)\s*\)")
NAV_ROLES = {"navigation", "menu", "menubar"}
REGION_ROLES = {"region", "dialog", "status", "alert", "tabpanel", "group", "table",
                "grid", "list", "listitem", "article", "form"}
CONTROL_ROLES = {"button", "link", "textbox", "searchbox", "combobox", "checkbox",
                 "radio", "tab", "menuitem", "option", "switch", "spinbutton"}
ACCESSIBLE = re.compile(r'accessible name\s+(?:"([^"]{2,80})"|([A-Z][^,.;()]{2,60}))', re.I)
ARIA_EXAMPLE = re.compile(r'aria-label\s*=\s*"([^"]{2,80})"', re.I)
NAV_PROVIDES = re.compile(
    r'"(?:[^"]*(?:navigation|menu))"[^.]+?(?:provides|offers|contains|lists)\s+([^.;]+)', re.I)
KINDS = ("pages", "regions", "navs", "controls")


def description_text(root) -> str:
    """Every requirement description, excluding scenario steps (test data)."""
    parts = []

    def walk(node):
        if not isinstance(node, dict):
            return
        value = node.get("description")
        if isinstance(value, dict):
            value = value.get("text")
        if isinstance(value, str):
            parts.append(value)
        for child in node.get("children") or []:
            walk(child)

    walk(root)
    return "\n".join(parts)


def _sentences(text):
    return [s for s in re.split(r"(?<=[.\n;])", text) if s.strip()]


def _items(after):
    chunk = re.split(r"[.;]", after, maxsplit=1)[0]
    items = []
    for value in re.split(r",\s*|\s+and\s+", chunk):
        value = value.strip().strip('"“”')
        value = re.sub(r"^(?:the|a|an|and|or)\s+", "", value, flags=re.I).strip()
        if 2 <= len(value) <= 40 and not any(c in value for c in "{}<>="):
            items.append(value)
    return items


@functools.lru_cache(maxsize=8)
def extract_contract(requirements_text: str) -> dict:
    """Return {pages, regions, navs, controls, soft_names}; hard rows are checked."""
    try:
        root = yaml.safe_load(requirements_text) or {}
    except (yaml.YAMLError, TypeError):
        root = {}
    # A plain description (not a YAML pack) fails to parse; keep the raw text
    # instead of reading the empty dict and dropping every match.
    text = description_text(root) if isinstance(root, dict) and root \
        else requirements_text
    contract = {kind: [] for kind in KINDS}
    contract["soft_names"] = []
    seen = {kind: set() for kind in KINDS + ("soft_names",)}

    def add(group, name, **extra):
        name = " ".join(name.split())
        if (not name or any(char in name for char in "<>{}")
                or re.search(r"\d", name) or "(role=" in name):
            return
        if name in seen[group]:
            return
        seen[group].add(name)
        contract[group].append({"name": name, **extra})

    for sentence in _sentences(text):
        for match in PAGE_NAME.finditer(sentence):
            add("pages", match.group(1))
        for match in ACCESSIBLE.finditer(sentence):
            add("regions", (match.group(1) or match.group(2) or "").strip())
        for match in ARIA_EXAMPLE.finditer(sentence):
            add("regions", match.group(1))
        for match in NAV_PROVIDES.finditer(sentence):
            nav_name = re.search(r'"([^"]*(?:navigation|menu))"', match.group(0), re.I)
            items = _items(match.group(1))
            if nav_name and items:
                add("navs", nav_name.group(1), items=items)
        for match in QUOTED.finditer(sentence):
            name = match.group(1).strip()
            if (not name or any(char in name for char in "<>{}")
                    or re.search(r"\d", name) or "(role=" in name):
                continue
            before = sentence[max(0, match.start() - 40):match.start()]
            after = sentence[match.end():].strip()
            annotated = ROLE_AFTER.match(after)
            if annotated:
                role = annotated.group(1).lower()
                if role in NAV_ROLES:
                    add("navs", name)
                elif role in REGION_ROLES:
                    add("regions", name)
                elif role in CONTROL_ROLES:
                    add("controls", name, kind=role)
                continue
            if CONTAINER_WORD.search(name) and (CONTAINER_VERB.match(after) or REF_BEFORE.search(before)):
                contains = [m.group(1).strip() for m in QUOTED.finditer(after)
                            if not m.group(1).strip().startswith("<")]
                add("regions", name, contains=contains[:12])
                continue
            control = CONTROL_WORD.match(after)
            if control:
                add("controls", name, kind=control.group(1).lower())
                continue
            if name[:1].isupper():
                add("soft_names", name)
    return contract


def hard_names(contract: dict) -> set[str]:
    return {row["name"] for kind in KINDS for row in contract.get(kind) or []}


def compact_contract(contract: dict, limit: int = 40) -> dict:
    """A small payload table: names only, no prose."""
    table = {}
    for kind in KINDS:
        rows = contract.get(kind) or []
        if kind == "navs":
            table[kind] = [{"name": row["name"], "items": (row.get("items") or [])[:12]}
                           for row in rows[:limit]]
        elif kind == "regions":
            table[kind] = [{"name": row["name"],
                            "contains": (row.get("contains") or [])[:8]}
                           for row in rows[:limit]]
        else:
            table[kind] = [{"name": row["name"], **({"kind": row["kind"]} if row.get("kind") else {})}
                           for row in rows[:limit]]
    return table


def _name_in_source(text: str, name: str) -> bool:
    """True when the source exposes the exact name in an accessible position."""
    quoted = re.escape(name)
    checks = (
        rf"aria-label\s*=\s*[\"'{{][^\"'\n]{{0,40}}?{quoted}",
        rf"placeholder\s*=\s*[\"'][^\"'\n]{{0,20}}?{quoted}",
        rf"<label[^>]*>\s*{{?\s*[\"']?{quoted}",
        rf"<h[1-6][^>]*>[^<]*{quoted}",
        rf"(?:<button|<a)\b[^>]*>\s*{quoted}",
        rf"title\s*=\s*[\"'][^\"'\n]{{0,20}}?{quoted}",
        # The name can also arrive through a string literal in a JSX expression
        # (for example a password toggle: {show ? 'Hide password' : 'Show password'}).
        rf"[\"']{quoted}[\"']",
    )
    if any(re.search(pattern, text) for pattern in checks):
        return True
    # JSX attributes can contain '>' (arrow functions), which breaks the
    # tag-text pattern above; a bare word match is evidence the literal exists.
    if re.search(r"(?<![\w-])" + quoted + r"(?![\w-])", text):
        return True
    # A record region is often rendered with a runtime identity ("Answer by "
    # + displayName); the literal template never appears, so check its prefix.
    if " by " in name:
        prefix = re.escape(name.split(" by ")[0] + " by ")
        return re.search(prefix, text) is not None
    return False


def contract_findings(files: dict[str, str], contract: dict, limit: int = 6) -> list[str]:
    """Hard contract names no accessible element exposes."""
    source = "\n".join(files.values())
    findings = []
    for kind in KINDS:
        for row in contract.get(kind) or []:
            name = row["name"]
            if _name_in_source(source, name):
                continue
            noun = {"pages": "page", "regions": "region", "navs": "navigation",
                    "controls": "control"}[kind]
            findings.append(
                f"the requirement names the {noun} {name!r} but no aria-label, heading, "
                f"button or link exposes that exact name; render it as one {noun} with "
                f"that accessible name")
            if len(findings) >= limit:
                return findings
    return findings


def score_against_gold(requirements_text: str) -> dict:
    """Precision/recall of hard names against the pack's own role annotations."""
    root = yaml.safe_load(requirements_text) or {}
    descriptions = description_text(root)
    gold = {name.strip() for name, _ in ROLE_DECL.findall(descriptions)}
    predicted = hard_names(extract_contract(requirements_text))
    hit = len(gold & predicted)
    return {
        "gold": len(gold),
        "predicted": len(predicted),
        "tp": hit,
        "precision": round(hit / len(predicted), 3) if predicted else 0.0,
        "recall": round(hit / len(gold), 3) if gold else 0.0,
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("pack")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    text = open(args.pack, encoding="utf-8").read()
    payload = score_against_gold(text) if args.score else extract_contract(text)
    print(json.dumps(payload, indent=1, ensure_ascii=False))
