"""Static audit for requirement-named UI constructs.

Beta packs describe the expected UI in prose: requirements name actions, the
labels of those controls and the entries of named navigations.  Generated
applications often add extra structure or render a named action as plain text,
which makes scripted flows wait forever.  This audit is local and free; it is
meant as a finding source for the compiler, not as a replacement for tests.
"""
import re

from infrastructure.pipeline.contract_audit import iter_tags

_QUOTED_ACTION = re.compile(
    r"""(?i)\b(?:click|clicks|clicking|choose|chooses|select|selects|activate|submit|submits|press|presses)\s+(?:the\s+|a\s+|an\s+)?["“]([^"”\n]{2,70})["”]""")
_UNQUOTED_ACTION = re.compile(
    r"""\b(?:[Cc]lick|[Cc]licks|[Cc]licking|[Cc]hoose|[Cc]hooses|[Cc]hoosing|[Ss]elect|[Ss]elects|[Ss]electing)\s+(?:the\s+|a\s+|an\s+)?([A-Z][A-Za-z0-9]*(?:\s+[A-Za-z][A-Za-z0-9-]*){0,5})""")
_ROLE_ACTION = re.compile(
    r"""(?i)["“]([^"”\n:{}[\]]{2,70})["”]\s*(?:button|link|action|control|entry|tab|option)\b""")
_ROLE_ANNOTATION = re.compile(
    r"""["“]([^"”\n]{2,70})["”]\s*\(\s*role\s*=\s*([a-z]+)\s*\)""", re.I)
_ACTION_ROLES = {"button", "link", "menuitem", "tab", "option"}
_STOP = re.compile(
    r"\s+(?:within|inside|on|to|from|and|or|of|for|with|as|that|after|before|"
    r"at|by|into|through|via|again|opens?|shows?|displays?|enters?|reveals?|marks?|"
    r"keeps?|is|are|was|were|their|its|it)\b.*$", re.I)
_NOT_ACTIONS = {"Enter", "Escape", "Tab", "Alice", "Bob", "Title"}
_NAV_LIST = re.compile(
    r"""(?i)["“]?([A-Z][A-Za-z ]{0,30}?(?:navigation|nav|menu))["”]?\s+(?:offers|contains|provides|shows|includes|lists|has)\s+([^\n.]{2,220})""")
_MENU_WORDS = re.compile(r"(?i)\b(?:menu|menus|dropdown|popover|submenu)\b")
_TAG = re.compile(r"^<\s*(/?)\s*([A-Za-z][\w.]*)")
_INTERACTIVE_TAGS = {"button", "a", "summary", "option"}
_INTERACTIVE_ROLES = {"button", "link", "menuitem", "tab", "option"}


def _clean_action(value):
    value = _STOP.sub("", value.strip()).strip()
    value = re.sub(r"\s+(?:views?|entries|links?|buttons?|options?|actions?)$",
        "", value, flags=re.I).strip()
    return value


def _action_candidates(requirements):
    """label -> confidence (2 quoted after a verb, 1 role annotation, 0 unquoted).

    Only level 2 labels are treated as missing controls: role annotations and
    unquoted prose also name record instances, template text and examples.
    """
    found = {}
    pairs = []
    for level, pattern in ((2, _QUOTED_ACTION), (0, _UNQUOTED_ACTION),
            (2, _ROLE_ACTION)):
        for match in pattern.finditer(requirements or ""):
            pairs.append((match.group(1), level))
    for match in _ROLE_ANNOTATION.finditer(requirements or ""):
        if match.group(2).lower() in _ACTION_ROLES:
            pairs.append((match.group(1), 1))
    for raw, level in pairs:
        value = _clean_action(raw)
        if not (2 <= len(value) <= 60) or "\n" in value:
            continue
        if value in _NOT_ACTIONS or any(ch in value for ch in "{}[]:<>"):
            continue
        if re.fullmatch(r"[a-z0-9._-]+", value):
            continue
        if re.search(r"\d", value) or "?" in value or "@" in value:
            continue
        found[value] = max(found.get(value, 0), level)
    return found


def extract_actions(requirements):
    """Named action labels from requirement prose, in stable order."""
    return sorted(_action_candidates(requirements))


def extract_navigations(requirements):
    """Named navigations -> required entries, unioned across sentences."""
    navs = {}
    for match in _NAV_LIST.finditer(requirements or ""):
        name = match.group(1).strip()
        raw = match.group(2)
        raw = re.split(r"\.\s|\.$|\n|\bvisibly\b|\bwhile\b|\bwith\b|\bthat\b|\bwhich\b",
            raw)[0]
        entries = []
        for part in re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", raw):
            entry = part.strip().strip("\"“”'")
            entry = re.sub(r"\s+(?:views?|entries|links?|tabs?|options?|sections?)$",
                "", entry, flags=re.I).strip()
            if entry and re.match(r"^[A-Z]", entry) and len(entry) <= 40:
                entries.append(entry)
        if not entries:
            continue
        key = name.lower()
        bucket = navs.setdefault(key, {"name": name, "entries": []})
        for entry in entries:
            if entry not in bucket["entries"]:
                bucket["entries"].append(entry)
    return navs


def _string_literals(text):
    values = []
    for match in re.finditer(r"[\"'`]([^\"'`]*)", text):
        value = re.sub(r"\s+", " ", match.group(1)).strip()
        if value:
            values.append(value)
    return values


def _jsx_text(inner):
    """Possible accessible names rendered by an element's JSX children."""
    without_tags = re.sub(r"<[^>]+>", " ", inner)
    base = re.sub(r"\{[^{}]*\}", " ", without_tags)
    base = re.sub(r"\s+", " ", base).strip()
    variants = [base] if base else []
    for match in re.finditer(r"\{([^{}]*)\}", inner):
        for value in _string_literals(match.group(1)):
            if value not in variants:
                variants.append(value)
    return variants


def _file_arrays(text):
    """var -> labels from literal arrays (object label fields or strings)."""
    arrays = {}
    for match in re.finditer(r"\b(?:const|let|var)\s+(\w+)\s*(?::[^=]+)?=\s*\[", text, re.S):
        name = match.group(1)
        start = match.end() - 1
        depth, index, quote = 0, start, None
        while index < len(text):
            char = text[index]
            if quote:
                if char == "\\":
                    index += 2
                    continue
                if char == quote:
                    quote = None
            elif char in "'\"`":
                quote = char
            elif char == "[":
                depth += 1
            elif char == "]":
                depth -= 1
                if depth == 0:
                    break
            index += 1
        body = text[start + 1:index]
        labels = [item.group(1) for item in
            re.finditer(r"label\s*:\s*['\"]([^'\"]+)['\"]", body)]
        if not labels:
            labels = [item.group(1) for item in
                re.finditer(r"['\"]([^'\"]{1,60})['\"]", body)]
        if labels:
            arrays.setdefault(name, []).extend(labels)
    for match in re.finditer(
            r"\b(\w+)\.push\(\s*\{[^}]*label\s*:\s*['\"]([^'\"]+)['\"]", text):
        arrays.setdefault(match.group(1), []).append(match.group(2))
    return arrays

def _is_interactive(tag, name):
    low = name.lower()
    if low in _INTERACTIVE_TAGS:
        return True
    if re.search(r"\bhref\s*=", tag):
        return True
    role = re.search(r"""\brole\s*=\s*['"]([^'"]+)['"]""", tag)
    if role and role.group(1).lower() in _INTERACTIVE_ROLES:
        return True
    return name in {"Link", "NavLink", "Button"}



def _uses_map(text, name):
    return re.search(r"\b" + re.escape(name) + r"\b[^;\n]{0,100}\.\s*map\s*\(",
        text) is not None


def _scan_file(path, text, arrays):
    interactive, plain = [], []
    mapped = set()
    for name in arrays:
        if _uses_map(text, name):
            mapped.update(arrays[name])
    stack = []
    for start, end, tag in iter_tags(text):
        match = _TAG.match(tag)
        if not match:
            continue
        closing, name = bool(match.group(1)), match.group(2)
        low = name.lower()
        if closing:
            while stack:
                (open_name, open_tag, active, children_start,
                    inherited) = stack.pop()
                if open_name != name:
                    continue
                inner = text[children_start:start]
                values = _jsx_text(inner)
                if (re.search(r"\{\s*\w+\.\w+\s*\}", inner)
                        or re.search(r"\{\s*\w+\s*\}", inner)):
                    values.extend(mapped)
                for arr in arrays:
                    if _uses_map(inner, arr):
                        values.extend(arrays[arr])
                is_active = active or inherited
                values.extend(re.findall(
                    r"""(?:aria-label|title)\s*=\s*["']([^"']+)["']""", open_tag))
                target = interactive if is_active else (
                    [] if low == "label" else plain)
                for value in values:
                    if value:
                        target.append((path, name, value))
                break
            continue
        if tag.rstrip().endswith("/>"):
            continue
        active = _is_interactive(tag, name)
        if low == "label" and (re.search(r"\bhtmlFor\s*=", tag)
                or re.search(r"<(?:input|select|textarea)\b", text[end:end + 400])):
            active = True
        inherited = stack[-1][2] or stack[-1][4] if stack else False
        stack.append((name, tag, active, end, inherited))
    return interactive, plain


def _block_entries(block, arrays):
    """Interactive labels rendered inside one navigation block."""
    entries = set()
    mapped = [name for name in arrays if _uses_map(block, name)]
    for name in mapped:
        entries.update(arrays[name])
    stack = []
    for start, end, tag in iter_tags(block):
        match = _TAG.match(tag)
        if not match:
            continue
        closing, name = bool(match.group(1)), match.group(2)
        if closing:
            while stack:
                open_name, open_tag, active, children_start, inherited = stack.pop()
                if open_name != name:
                    continue
                if active or inherited:
                    inner = block[children_start:start]
                    values = _jsx_text(inner)
                    if re.search(r"\{\s*\w+\.\w+\s*\}", inner):
                        for arr in mapped:
                            values.extend(arrays[arr])
                    entries.update(values)
                    entries.update(re.findall(
                        r"""(?:aria-label|title)\s*=\s*["']([^"']+)["']""", open_tag))
                break
            continue
        if tag.rstrip().endswith("/>"):
            continue
        active = _is_interactive(tag, name)
        inherited = stack[-1][2] or stack[-1][4] if stack else False
        stack.append((name, tag, active, end, inherited))
    return entries

_STATUS_ELEMENT = re.compile(
    r"<([A-Za-z][\w.]*)([^>]*\brole\s*=\s*[\'\"]status[\'\"][^>]*)>(.*?)</\1>",
    re.S)
_CONVENTIONAL_SUCCESS = re.compile(
    r"^(?:"
    r"(?:changes|your changes)(?: have been| were)? saved(?: successfully)?"
    r"|(?:saved|updated) successfully"
    r"|(?:saved|updated)"
    r"|(?:your )?profile (?:(?:has been|was) )?(?:successfully )?"
    r"(?:saved|updated)(?: successfully)?(?: and copied to all public communities)?"
    r"|[A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*)? (?:saved|updated)(?: successfully)?"
    r")[.!]?$", re.I)


def _status_wording_findings(files, requirements):
    """Save confirmations must use conventional success wording."""
    if not re.search(r"(?i)\b(?:success|saved|confirmation)\b", requirements or ""):
        return []
    findings = []
    for path, text in files.items():
        if not path.endswith((".tsx", ".jsx")):
            continue
        for match in _STATUS_ELEMENT.finditer(text):
            inner = match.group(3)
            inner = re.sub(r"\{[^{}]*\}", " ", inner)
            value = re.sub(r"<[^>]+>", " ", inner)
            value = re.sub(r"\s+", " ", value).strip()
            if not value or not re.search(r"\b(?:saved|updated)\b", value, re.I):
                continue
            if _CONVENTIONAL_SUCCESS.match(value):
                continue
            findings.append({"code": "status_wording", "path": path,
                "name": value[:60], "severity": "hard",
                "message": f"{path} shows status {value!r}; use a conventional "
                    f"success message such as \"Saved successfully\" or "
                    f"\"<Thing> updated\" so scripted confirmation checks match"})
    return findings


def audit(files, requirements):
    """Return static findings for requirement-named controls and navigations."""
    findings = []
    candidates = _action_candidates(requirements)
    actions = sorted(candidates)
    interactive, plain = [], []
    arrays_by_file = {}
    for path, text in files.items():
        if not path.endswith((".tsx", ".jsx")):
            continue
        arrays = _file_arrays(text)
        arrays_by_file[path] = arrays
        done_inter, done_plain = _scan_file(path, text, arrays)
        interactive.extend(done_inter)
        plain.extend(done_plain)
    interactive_names = {value for _, _, value in interactive}
    plain_by_name = {}
    for path, tag, value in plain:
        plain_by_name.setdefault(value, []).append((path, tag))
    for action in actions:
        if action in interactive_names:
            continue
        hits = plain_by_name.get(action)
        if hits:
            path, tag = hits[0]
            findings.append({"code": "action_plain_text", "path": path,
                "name": action, "severity": "hard",
                "message": f"required action {action!r} is rendered as plain "
                    f"<{tag}> text in {path}; render it as a real button/link "
                    f"with that accessible name"})
        elif candidates.get(action):
            severity = "hard" if candidates[action] >= 2 else "soft"
            findings.append({"code": "action_missing", "path": "",
                "name": action, "severity": severity,
                "message": f"required action {action!r} is not found as an "
                    f"interactive control; render a button/link with that exact "
                    f"accessible name"})

    navs = extract_navigations(requirements)
    for key, info in navs.items():
        blocks = []
        for path, text in files.items():
            if not path.endswith((".tsx", ".jsx")):
                continue
            for match in re.finditer(
                    r"""<nav\b[^>]*aria-label\s*=\s*["']([^"']+)["'][^>]*>""", text):
                if match.group(1).strip().lower() != key:
                    continue
                # find matching closing </nav> with the JSX tag walker
                depth = 1
                end = None
                for start, close, tag in iter_tags(text[match.end():]):
                    tm = _TAG.match(tag)
                    if not tm:
                        continue
                    if tm.group(1) and tm.group(2).lower() == "nav":
                        depth -= 1
                        if depth == 0:
                            end = match.end() + start
                            break
                    elif not tm.group(1) and tm.group(2).lower() == "nav":
                        depth += 1
                if end is None:
                    end = len(text)
                block = text[match.end():end]
                blocks.append((path, block))
        if not blocks:
            findings.append({"code": "navigation_missing", "path": "",
                "name": info["name"], "severity": "hard",
                "message": f"required navigation {info['name']!r} is not rendered "
                    f"as a nav with that aria-label"})
            continue
        path, block = blocks[0]
        entries = _block_entries(block, arrays_by_file.get(path, {}))
        for entry in info["entries"]:
            if entry in entries:
                continue
            findings.append({"code": "navigation_entry_missing", "path": path,
                "name": f"{info['name']}: {entry}", "severity": "hard",
                "message": f"navigation {info['name']!r} must include entry "
                    f"{entry!r} as an interactive item inside that nav"})

    findings.extend(_status_wording_findings(files, requirements))

    if not _MENU_WORDS.search(requirements or ""):
        for path, text in files.items():
            if not path.endswith((".tsx", ".jsx")):
                continue
            for match in re.finditer(
                    r"""(?:role\s*=\s*["'](?:menu|menuitem)["']|aria-haspopup\s*=)""",
                    text):
                line = text.count("\n", 0, match.start()) + 1
                findings.append({"code": "unrequested_menu", "path": path,
                    "name": f"line {line}", "severity": "hard",
                    "message": f"{path} renders a menu/dropdown at line {line} but "
                        f"the requirement never asks for a menu; use the direct "
                        f"named control instead"})
    return findings


def hard_finding_keys(files, requirements):
    """Hard findings keyed by code/name/path, for before/after comparison."""
    keys = {}
    for finding in audit(files, requirements):
        if finding.get("severity") != "hard":
            continue
        code = finding.get("code")
        key = (code, finding.get("path", "")) if code == "unrequested_menu" else \
            (code, finding.get("name", ""), finding.get("path", ""))
        keys[key] = finding
    return keys


def regressions(before_files, after_files, requirements):
    """Hard requirement-construct findings the change newly introduced."""
    before = hard_finding_keys(before_files, requirements)
    after = hard_finding_keys(after_files, requirements)
    return [finding for key, finding in after.items() if key not in before]
