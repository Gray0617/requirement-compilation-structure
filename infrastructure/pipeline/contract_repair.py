"""Targeted contract repair (M2b/C3).

The audit produces structured findings. A repair pass should receive only the
files that own the gaps and only the gaps, so it cannot rename or restructure
unrelated code. This module selects targets, builds the minimal instruction and
checks that a repair did not introduce new hard findings.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from infrastructure.pipeline.contract import Contract
from infrastructure.pipeline.contract_audit import audit

SEED_HINT = re.compile(r"(?:store|seed|data|fixture|state)", re.I)
STORE_HINT = re.compile(r"\b(?:title|body|questions?|accounts?|seed)\s*[:=]", re.I)
PAGE_HINT = re.compile(r"frontend/src/(?:pages|components)/")


@dataclass
class RepairPlan:
    findings: list = field(default_factory=list)
    files: dict = field(default_factory=dict)
    prompt: str = ""

    def as_dict(self) -> dict:
        return {"findings": self.findings, "files": sorted(self.files),
            "prompt": self.prompt}


def _candidate_files(finding, files):
    """Files that could own one finding, without touching anything else."""
    path = finding.get("path") or ""
    if path and path in files:
        return [path]
    name = str(finding.get("name") or "")
    hits = [candidate for candidate, text in files.items() if name and name in text]
    if hits:
        return hits[:3]
    if finding.get("code") == "literal":
        # Example records usually live in the store/seed module.
        ranked = [candidate for candidate in files
            if SEED_HINT.search(candidate) or STORE_HINT.search(files[candidate])]
        return ranked[:3]
    page = [candidate for candidate in files if PAGE_HINT.search(candidate)]
    return page[:3]


def plan_repair(findings, files, contract: Contract, limit: int = 4) -> RepairPlan:
    """Select the files that own the hard findings and build a minimal prompt."""
    hard = [finding for finding in findings if finding.get("severity") != "soft"][:limit]
    selected: dict[str, list] = {}
    for finding in hard:
        for path in _candidate_files(finding, files):
            selected.setdefault(path, []).append(finding)
    prompt_parts = [
        "Repair ONLY the contract violations listed below. Return the full content of "
        "each listed file. Do not rename, restructure or reformat anything else, and "
        "keep every existing behavior.",
        "",
        "Violations:",
    ]
    for path, path_findings in sorted(selected.items()):
        prompt_parts.append(f"- {path}")
        for finding in path_findings:
            prompt_parts.append(f"  - [{finding['code']}] {finding['message']}")
    prompt = "\n".join(prompt_parts)
    return RepairPlan(findings=hard, files=selected, prompt=prompt)


def hard_findings(findings) -> list:
    return [finding for finding in findings if finding.get("severity") != "soft"]


def improved(before, after) -> bool:
    """True when the repair removed hard findings and introduced none."""
    prior = {(f.get("code"), f.get("name"), f.get("path")) for f in hard_findings(before)}
    later = {(f.get("code"), f.get("name"), f.get("path")) for f in hard_findings(after)}
    return bool(later <= prior) and len(later) < len(prior)


def verify_repair(before_findings, files_after, contract: Contract) -> dict:
    after = audit(files_after, contract)
    return {"improved": improved(before_findings, after),
        "before": len(hard_findings(before_findings)),
        "after": len(hard_findings(after)),
        "introduced": [f for f in after
            if (f.get("code"), f.get("name"), f.get("path"))
            not in {(x.get("code"), x.get("name"), x.get("path"))
                for x in before_findings}]}
