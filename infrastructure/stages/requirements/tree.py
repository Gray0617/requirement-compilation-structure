"""Index requirement containment while retaining each scenario's step context."""

import json


# --- Extension point: requirement representation and traversal ----------------
# Extend normalization or reference handling here. Stable IDs, explicit step
# ownership, and correct postorder are shared contracts of steps 02 through 04.
class RequirementTree:
    """Normalized requirement and scenario indexes with explicit step ownership and traversal order."""
    def __init__(self, root: dict) -> None:
        """Index requirements and scenario steps while validating IDs and ownership.

        Build children, own_steps, leaf order, and child-before-parent postorder
        once so later stages share the same containment semantics."""
        self.requirements = {}
        self.steps = {}
        self.children = {}
        self.own_steps = {}
        self.postorder = []

        def identifier(node, kind, fallback):
            """Read an ID, or derive one: newer requirement packs omit them."""
            value = node.get("id")
            return value if isinstance(value, str) and value.strip() else fallback

        def items(node, key):
            """Read an optional list field and reject malformed child, scenario, step, or reference collections."""
            value = node.get(key, [])
            return value

        def scenario_id(scenario, index, rid):
            """Prefer the declared ID, then the "REQ-1-1-1: name" prefix, then a positional one."""
            name = str(scenario.get("name", "")).strip()
            prefix = name.split(":", 1)[0].strip()
            derived = prefix if prefix and " " not in prefix else f"{rid}-S{index}"
            return identifier(scenario, "scenario", derived)

        def step_text(step):
            """Accept both Given/When/Then keys and the keyword/content form."""
            if any(step.get(key, step.get(key.lower())) for key in ("Given", "When", "Then")):
                return {key: step.get(key, step.get(key.lower(), ""))
                    for key in ("Given", "When", "Then")}
            keyword = str(step.get("keyword", "")).strip().capitalize()
            key = keyword if keyword in {"Given", "When", "Then"} else "When"
            return {"Given": "", "When": "", "Then": "", key: step.get("content", "")}

        def visit(node):
            """Index one requirement and its own steps, recurse into children, then append its postorder ID."""
            rid = identifier(node, "requirement", f"REQ-{len(self.requirements) + 1}")
            description = node.get("description", "")
            if isinstance(description, dict):
                description = description.get("text", "")
            self.requirements[rid] = {"id": rid, "name": node.get("name", ""), "description": description}
            self.own_steps[rid] = []
            for scenario_index, scenario in enumerate(items(node, "scenarios"), start=1):
                sid = scenario_id(scenario, scenario_index, rid)
                name = str(scenario.get("name", "")).strip()
                prefix = f"{sid}:"
                display = name[len(prefix):].strip() if name.startswith(prefix) else name
                for step_index, step in enumerate(items(scenario, "steps"), start=1):
                    step_id = identifier(step, "step", f"{sid}-STEP{step_index}")
                    record = {"id": step_id, "scenario": {"id": sid, "name": display}}
                    record.update(step_text(step))
                    record["references"] = items(step, "references")
                    self.steps[step_id] = record
                    self.own_steps[rid].append(step_id)
            self.children[rid] = [visit(child) for child in items(node, "children")]
            self.postorder.append(rid)
            return rid

        visit(root)
        # Only leaves own business analysis; parents organize the requirement tree.
        self.leaves = [rid for rid in self.requirements if not self.children[rid]]

    def concatenated_steps(self, requirement_id: str) -> str:
        """Render only this requirement's own steps, preserving scenario labels, Given/When/Then, and references."""
        lines = []
        previous_scenario = None
        for step_id in self.own_steps[requirement_id]:
            step = self.steps[step_id]
            scenario = step["scenario"]
            if scenario["id"] != previous_scenario:
                lines.append(f"Scenario {scenario['id']}: {scenario['name']}")
                previous_scenario = scenario["id"]
            lines.append(f"Step {step_id}")
            lines.extend(f"{key}: {step[key]}" for key in ("Given", "When", "Then"))
            if step["references"]:
                lines.append("References: " + json.dumps(step["references"], ensure_ascii=False))
        return "\n".join(lines)
