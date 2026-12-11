"""Typed requirement contract (M1/C1).

Compiles a requirement pack into a structured, checkable contract instead of
relying on prose rules the model may ignore. Two modes:

- ``annotated``: read the pack's own ``"Name"(role=...)`` annotations. This is
  the gold contract for the main packs.
- ``prose``: infer the same names, roles and literals from unannotated (Beta
  style) descriptions. Annotations are stripped first, so the same pack can be
  scored against its gold without leaking the answer.

Rows carry an ``owner`` (the requirement id whose description declared them),
``source`` (annotation/prose) and ``confidence`` (hard/soft). Generation and
verification consume this IR; the prose extractor is evaluated against the gold
on the annotated main packs.

This module is deliberately independent of generation so capabilities can be
measured without spending a task run.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field

import yaml

from infrastructure.pipeline.ui_contract import (CONTROL_ROLES, NAV_PROVIDES,
    NAV_ROLES, PAGE_NAME, QUOTED, REGION_ROLES, ROLE_DECL, extract_contract)

SCHEMA_VERSION = 1
GROUPS = ("pages", "regions", "navs", "controls")

EXAMPLE_QUOTED = re.compile(r'"([^"\n]{1,240})"')
ACCOUNT = re.compile(
    r"\b([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+)\b[^.\n]{0,60}?Password", re.I)
SEED_LINE = re.compile(r"^\s*-\s*([A-Za-z][\w /-]{0,60}):\s*(\{.*\})\s*$", re.M)
ITEM_PATTERN = re.compile(r'"([A-Za-z][\w ]{1,40}) <([a-z_]{2,30})>"')
STATE_SHARED = ("shared state", "server state", "independent browser contexts",
    "another signed-in account", "separate anonymous browser", "fresh anonymous browser",
    "fresh browser", "new browser session")
STATE_SESSION = ("log in", "sign in", "password", "session")
STATE_ANON = ("anonymous", "logged out", "without an account", "logged-out")


def _role_group(role: str) -> str | None:
    if role in NAV_ROLES:
        return "navs"
    if role in CONTROL_ROLES:
        return "controls"
    if role in REGION_ROLES:
        return "regions"
    return None


@dataclass
class Row:
    name: str
    kind: str
    owner: str = ""
    role: str | None = None
    parent: str | None = None
    contains: list[str] = field(default_factory=list)
    items: list[str] = field(default_factory=list)
    text: str | None = None
    source: str = "prose"
    confidence: str = "hard"
    extra: dict = field(default_factory=dict)

    def key(self) -> tuple:
        return (self.kind, self.name, self.owner)

    def as_dict(self) -> dict:
        payload = {"name": self.name, "kind": self.kind, "owner": self.owner,
            "source": self.source, "confidence": self.confidence}
        if self.role:
            payload["role"] = self.role
        if self.parent:
            payload["parent"] = self.parent
        if self.contains:
            payload["contains"] = self.contains
        if self.items:
            payload["items"] = self.items
        if self.text:
            payload["text"] = self.text
        if self.extra:
            payload["extra"] = self.extra
        return payload


@dataclass
class Contract:
    pack_id: str = ""
    pack_name: str = ""
    style: str = "prose"
    role_annotations: int = 0
    pages: list = field(default_factory=list)
    regions: list = field(default_factory=list)
    navs: list = field(default_factory=list)
    controls: list = field(default_factory=list)
    literals: list = field(default_factory=list)
    seeds: list = field(default_factory=list)
    items: list = field(default_factory=list)
    state: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def _rows(self, group):
        return getattr(self, group)

    def add(self, group, row):
        rows = self._rows(group)
        for existing in rows:
            if existing.key() == row.key():
                if row.items and not existing.items:
                    existing.items = row.items
                if row.contains and not existing.contains:
                    existing.contains = row.contains
                if row.text and not existing.text:
                    existing.text = row.text
                return
        rows.append(row)

    def as_dict(self) -> dict:
        payload = {"version": SCHEMA_VERSION, "pack": {"id": self.pack_id,
            "name": self.pack_name, "style": self.style,
            "role_annotations": self.role_annotations}}
        for group in GROUPS + ("literals", "seeds", "items"):
            payload[group] = [row.as_dict() for row in sorted(
                self._rows(group), key=lambda r: (r.name, r.owner))]
        payload["state"] = self.state
        payload["warnings"] = self.warnings
        return payload


def _walk(node, owner=""):
    """Yield (owner_id, description_text) for every requirement node."""
    if not isinstance(node, dict):
        return
    node_id = str(node.get("id") or owner or "")
    description = node.get("description")
    if isinstance(description, dict):
        description = description.get("text")
    text = description if isinstance(description, str) else ""
    yield node_id, text
    for child in node.get("children") or []:
        yield from _walk(child, node_id)


def _contains_after(text, end):
    tail = text[end:end + 240]
    chunk = re.split(r"[.;]", tail, maxsplit=1)[0]
    return [m.group(1).strip() for m in QUOTED.finditer(chunk)
        if not m.group(1).strip().startswith("<")][:12]


def _compile_annotated(root, pack_id, pack_name) -> Contract:
    contract = Contract(pack_id=pack_id, pack_name=pack_name, style="annotated")
    total = 0
    for owner, text in _walk(root):
        if not text:
            continue
        for match in ROLE_DECL.finditer(text):
            total += 1
            name = " ".join(match.group(1).split())
            role = match.group(2).lower()
            group = _role_group(role)
            if (not group or not name or any(char in name for char in "<>{}")
                    or "(role=" in name):
                continue
            extra = {"contains": _contains_after(text, match.end())} \
                if group == "regions" else {}
            contract.add(group, Row(name=name, kind=group.rstrip("s"), owner=owner,
                role=role, source="annotation", confidence="hard", **extra))
        for match in PAGE_NAME.finditer(text):
            contract.add("pages", Row(name=match.group(1).strip(), kind="page",
                owner=owner, source="annotation", confidence="hard"))
        for match in NAV_PROVIDES.finditer(text):
            nav = re.search(r'"([^"]*(?:navigation|menu))"', match.group(0), re.I)
            items = [value.strip() for value in re.split(r",\s*|\s+and\s+", match.group(1))
                if 2 <= len(value.strip()) <= 40][:12]
            if nav and items:
                contract.add("navs", Row(name=nav.group(1).strip(), kind="nav",
                    owner=owner, items=items, source="annotation", confidence="hard"))
    contract.role_annotations = total
    return contract


def _compile_prose(root, pack_id, pack_name) -> Contract:
    contract = Contract(pack_id=pack_id, pack_name=pack_name, style="prose")
    for owner, text in _walk(root):
        if not text:
            continue
        stripped = ROLE_DECL.sub(lambda m: '"' + m.group(1) + '"', text)
        extracted = extract_contract(stripped)
        for group in GROUPS:
            for row in extracted.get(group) or []:
                contract.add(group, Row(name=row["name"], kind=group.rstrip("s"),
                    owner=owner, role=row.get("role"), source="prose",
                    confidence="hard", contains=row.get("contains") or [],
                    items=row.get("items") or [], extra={"kind": row["kind"]}
                    if row.get("kind") else {}))
        for entry in extracted.get("soft_names") or []:
            name = entry.get("name") if isinstance(entry, dict) else entry
            if not name:
                continue
            contract.add("regions", Row(name=name, kind="region", owner=owner,
                source="prose", confidence="soft"))
    contract.role_annotations = len(ROLE_DECL.findall(_all_text(root)))
    return contract


def _all_text(root) -> str:
    return "\n".join(text for _, text in _walk(root))


def _literals(root, contract, annotated):
    for owner, text in _walk(root):
        for match in EXAMPLE_QUOTED.finditer(text):
            prefix = text[max(0, match.start() - 160):match.start()].lower()
            if "example" not in prefix:
                continue
            literal = " ".join(match.group(1).split())
            if len(literal) < 15:
                continue
            if re.match(r"^(?:Answer by|Comment|Reply|Question|Tag|Record) ",
                    literal):
                continue
            contract.add("literals", Row(name=literal, kind="literal", owner=owner,
                source="annotation" if annotated else "prose", confidence="hard",
                text=literal, extra={"literal_kind": "example"}))
        for match in ACCOUNT.finditer(text):
            contract.add("seeds", Row(name=match.group(1), kind="seed", owner=owner,
                source="annotation" if annotated else "prose", confidence="hard",
                extra={"seed_kind": "account"}))
        for match in SEED_LINE.finditer(text):
            label = match.group(1).strip()
            body = match.group(2)
            try:
                fields = json.loads(body)
            except (ValueError, TypeError):
                fields = {"raw": body[:400]}
            contract.add("seeds", Row(name=label, kind="seed", owner=owner,
                source="annotation" if annotated else "prose", confidence="hard",
                extra={"seed_kind": "record", "fields": fields}))
        for match in ITEM_PATTERN.finditer(text):
            pattern = f"{match.group(1)} <{match.group(2)}>"
            contract.add("items", Row(name=pattern, kind="item", owner=owner,
                source="annotation" if annotated else "prose", confidence="soft",
                extra={"entity": match.group(1), "field": match.group(2)}))
    return contract


def _state(root) -> dict:
    text = _all_text(root).lower()
    return {
        "shared": any(phrase in text for phrase in STATE_SHARED),
        "session": any(phrase in text for phrase in STATE_SESSION),
        "anonymous": any(phrase in text for phrase in STATE_ANON),
    }


def compile_contract(requirements_text: str, mode: str = "prose") -> Contract:
    """Compile a pack into the typed contract.

    mode="annotated" reads the pack's role annotations (gold);
    mode="prose" strips them and infers names from the descriptions.
    """
    try:
        root = yaml.safe_load(requirements_text) or {}
    except (yaml.YAMLError, TypeError):
        root = {}
    if not isinstance(root, dict):
        root = {}
    pack_id = str(root.get("id") or "")
    pack_name = str(root.get("name") or "")
    annotated = mode == "annotated"
    contract = _compile_annotated(root, pack_id, pack_name) if annotated \
        else _compile_prose(root, pack_id, pack_name)
    _literals(root, contract, annotated)
    contract.state = _state(root)
    if not contract.pages:
        contract.warnings.append("no page names extracted")
    if not contract.literals:
        contract.warnings.append("no example literals extracted")
    return contract


def gold_rows(contract: Contract) -> dict:
    """Gold = annotated rows, grouped by name (roles are hints)."""
    return {row.name for group in GROUPS for row in getattr(contract, group)
        if row.source == "annotation"}


def score_contract(predicted: Contract, gold: Contract) -> dict:
    """Precision/recall of hard predicted names against annotated gold."""
    gold_names = gold_rows(gold)
    predicted_names = {row.name for group in GROUPS for row in getattr(predicted, group)
        if row.confidence == "hard"}
    hit = len(gold_names & predicted_names)
    return {
        "gold": len(gold_names),
        "predicted": len(predicted_names),
        "tp": hit,
        "precision": round(hit / len(predicted_names), 3) if predicted_names else 0.0,
        "recall": round(hit / len(gold_names), 3) if gold_names else 0.0,
    }


def _ts_key(name: str, used: set) -> str:
    """A stable camelCase identifier for one contract name."""
    words = re.findall(r"[A-Za-z0-9]+", name or "")
    if not words:
        base = "name"
    else:
        base = words[0].lower() + "".join(
            word[:1].upper() + word[1:].lower() for word in words[1:])
    if base[0].isdigit():
        base = "n" + base
    candidate, index = base, 2
    while candidate in used:
        candidate, index = f"{base}{index}", index + 1
    used.add(candidate)
    return candidate


def is_item_instance(name: str) -> bool:
    """True for a rendered record ("Answer by Stack User"), not a UI name."""
    if name.startswith("Answer by "):
        return True
    if name.startswith("Comment ") and name != "Comments":
        return True
    if name.startswith("Question ") and name not in {"Question feed", "Question post"}:
        return True
    if name.startswith("Tag ") and name != "Tags":
        return True
    return False


def contract_names(contract: Contract) -> list[str]:
    """UI names in first-seen order, excluding literals and item instances.

    Prose extraction can tag an example sentence or a concrete record
    ("Answer by Stack User") as a region; the module must expose containers and
    controls, not one rendered instance.
    """
    literals = {row.name for row in contract.literals}
    names = []
    for group in GROUPS:
        for row in contract._rows(group):
            name = row.name.strip()
            if (name and name not in literals and not is_item_instance(name)
                    and name not in names):
                names.append(name)
    return names


def contract_keys(contract: Contract) -> list[tuple[str, str]]:
    """(key, name) pairs in the same order/keys as the generated UI object."""
    used: set = set()
    return [(_ts_key(name, used), name) for name in contract_names(contract)]


def contract_module(contract: Contract) -> str:
    """A TS module that is the single source of every contract name (M3).

    The generator writes this file before the first chunk, so later chunks and
    the refine pass read the same names instead of re-deriving them. It is
    compiler-owned: a model response that returns it is discarded.
    """
    names = contract_names(contract)
    examples = []
    for row in contract.literals:
        name = row.name.strip()
        if name and name not in examples and name not in names:
            examples.append(name)
    used: set = set()
    keys = contract_keys(contract)
    lines = ["// Generated by the compiler from requirements.yaml. Do not edit.",
        "export const UI = {"]
    for key, name in keys:
        used.add(key)
        lines.append(f"  {key}: {json.dumps(name, ensure_ascii=False)},")
    lines.append("} as const;")
    lines.append("")
    lines.append("export const NAMES = [")
    for name in names:
        lines.append(f"  {json.dumps(name, ensure_ascii=False)},")
    lines.append("] as const;")
    if examples:
        lines.append("")
        lines.append("export const EXAMPLES = {")
        for name in examples:
            lines.append(
                f"  {_ts_key(name, used)}: {json.dumps(name, ensure_ascii=False)},")
        lines.append("} as const;")
    lines.append("")
    lines.append("export type UIName = (typeof NAMES)[number];")
    return "\n".join(lines) + "\n"


def validate_contract(payload: dict) -> list[str]:
    """Schema checks for the serialized contract; returns human-readable errors."""
    errors = []
    if payload.get("version") != SCHEMA_VERSION:
        errors.append(f"version must be {SCHEMA_VERSION}")
    pack = payload.get("pack")
    if not isinstance(pack, dict) or "style" not in pack:
        errors.append("pack must be an object with style")
    for group in GROUPS + ("literals", "seeds", "items"):
        rows = payload.get(group)
        if not isinstance(rows, list):
            errors.append(f"{group} must be a list")
            continue
        for row in rows:
            if not isinstance(row, dict) or not row.get("name"):
                errors.append(f"{group} row missing name")
                break
            if row.get("kind") not in {"page", "region", "nav", "control",
                    "literal", "seed", "item"}:
                errors.append(f"{group} row has unknown kind {row.get('kind')!r}")
                break
            if row.get("confidence") not in {"hard", "soft"}:
                errors.append(f"{group} row has unknown confidence")
                break
    if not isinstance(payload.get("state"), dict):
        errors.append("state must be an object")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pack")
    parser.add_argument("--mode", choices=("annotated", "prose"), default="prose")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    text = open(args.pack, encoding="utf-8").read()
    contract = compile_contract(text, args.mode)
    payload = contract.as_dict()
    if args.validate:
        errors = validate_contract(payload)
        payload["schema_errors"] = errors
    if args.score:
        gold = compile_contract(text, "annotated")
        payload["score"] = score_contract(contract, gold)
    payload["summary"] = {group: len(getattr(contract, group))
        for group in GROUPS + ("literals", "seeds", "items")}
    print(json.dumps(payload, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
