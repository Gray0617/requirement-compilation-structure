"""One-shot compilation for small tasks, with chunked continuation for large ones.

The staged compiler is deliberately incremental, but Keep/BookStack-sized
applications can be produced in one file-map response. This path trades design
artifacts and local Playwright suites for wall-clock time. Full tasks are split
into leaf groups because the model proxy caps a single response; each group
extends the files produced by the previous group and is built independently.
"""

import json
import os
import re
import time
from pathlib import Path

import yaml

from infrastructure.shared.agent.budgets import ultra_fast_mode
from infrastructure.shared.models.text import TextModel
from infrastructure.shared.project.dependencies import install_dependencies
from infrastructure.stages.frontend.ui.testing import FrontendChecks
from infrastructure.stages.requirements.tree import RequirementTree
from infrastructure.utils.files import read_source, save_json, save_text
from infrastructure.utils.presentation.console import DemoConsole


RULES_V2 = """- A named region contains exactly the content the requirement assigns to it,
  and scope-limited lookups must find its content inside that element. (a) Every control the
  requirement says the region displays must be a descendant of it: a "Question
  feed"(role=region) that displays "Ask Question", Newest/Active ordering and
  the question summaries must render those inside the single section carrying
  role="region" aria-label="Question feed", not in a header row next to it; the
  same holds for pagination, filter rows, per-record actions, empty states and
  named counters. (b) Content the requirement assigns elsewhere must NOT be
  inside it. In particular a creation form for the records a region lists (for
  example "Your Answer"(role=textbox) with "Post Your Answer"(role=button) next
  to an "Answers"(role=region) list) is a SIBLING of that region, never a
  descendant: the textarea keeps the posted text, so a test scoping getByText to
  the list region would match both the new record and the leftover draft. When
  two pages show the same region, extract one component and reuse it.
- Names with their own destination are links or buttons, never plain text. A
  tag, a question or post title, a user name, a category, a named section entry
  or a pagination step ("Next page") that the application can open must be an
  <a href> (preferred) or a <button> whose accessible name is exactly that name;
  either a link or a button with that exact name is acceptable; plain text is not.
  Plain text is correct only for values that have no destination of their own.
  Repeated names inside separate records are expected and allowed; keep such
  controls scoped to their record.
- One destination has exactly one page. existing_pages lists every page file
  already written with its heading; before writing a page, look for an existing
  entry that serves the same URL and screen and EXTEND that file instead of
  adding a second component. Splitting one screen across two pages makes the
  router drop whichever half it does not import: a build with four personal
  centre pages lost 15 of 152 tests, and routing to the other page recovered
  those 15 while losing the 6 that needed the first. When two requirement
  groups describe the same screen, implement their union on the single page
  they already share. A list page and a detail page are different destinations
  even when the requirement gives them a similar heading, so keep those apart.
  The same holds one level down: existing_controls lists the labelled fields
  each page/component already renders. If a control such as "Contact mobile"
  already exists on a screen, extend that component; never add a second control
  with the same label, because the two render together and any lookup by that label becomes
  ambiguous before a check can run.
- A control that opens a detail view or a dialog from inside a list or record
  (for example "View details" on an order row) is a <button> unless the
  requirement states another role. It must expose the button role; rendering it
  as an <a> leaves the click waiting for an element that never appears, and the
  interaction ends in a timeout.
  Reserve <a> for navigation entries and menu links the requirement names."""


INSTRUCTIONS = """Build the complete application described by requirements_yaml in one response.
Return exactly one JSON object:
{"files": {"frontend/src/App.tsx": "...", "frontend/src/pages/...": "..."}}

This is a self-contained web application. Follow these rules:
- Use only React + TypeScript already installed in the project. Do not add packages,
  do not import react-router-dom, and do not require a backend.
- main.tsx already renders <App />. Implement App.tsx and any page/component files.
- Persist all mutable data in window.localStorage. Initialize every required
  seed/default prerequisite (for example a default Sidebar label) on first load.
- Implement every page and route, including direct URL entry. Read
  window.location.pathname and render the matching page; use native <a href> for
  navigation links and update history for in-app navigation.
- Implement all scenarios and interactions: forms, dialogs, buttons, lists,
  create/edit/delete/archive/pin/undo behavior, reload persistence and state.
- Preserve exact accessible names, visible labels, placeholders, roles, hrefs,
  default values, option lists and required feedback text from requirements_yaml.
  Use semantic native elements (button, a, input, select, dialog/role=dialog,
  region/role=region, status/role=status) and associate every form label.
- Accessible names are contracts. For role=navigation, role=region, role=dialog
  and role=status, set aria-label to the exact name stated by the requirement.
  Use <nav aria-label="..."> for a named navigation and
  <section role="region" aria-label="..."> for named regions.
- A role=status element must set aria-label to the exact status name the
  requirement states (for example "Profile update" or "Note archived"). When
  the requirement quotes the message itself as that name, the visible text is
  the same message. When the requirement gives a separate status name, render
  the required feedback sentence (for example "Your information has been
  updated") as the element's visible text; never render only the label as the
  text. The status must be findable by role and name, and its visible text is the
feedback users read.
- When a status message offers an action (for example "Note archived" with
  "Undo"), render the message and the action button as descendants of ONE element
  with role="status" and the exact aria-label. Do not put the status role on a
  text-only span and render the action as a sibling; the action must be a descendant of the status element
  so it is found in that scope.
- Use the exact role the requirement states. Do not substitute link for button,
  button for link, navigation for a labelled sidebar, or a generic div for a
  dialog/region/status.
- When the requirement lists the logo, cart, sign-in or search among the ways a
  visitor navigates (for example "Users navigate through 'Logo', 'CLOTHES',
  'Sign in' and 'Cart'"), render those controls as descendants of the named
  navigation region, not beside it in a separate header row. Those controls must be descendants of the named
  navigation; a logo outside the nav is not in that scope even though it is
  visible.
- When a requirement names an ARIA widget by role (a grid whose cells are
  gridcell, a tablist with tab panels, a menu with menuitem entries, a tree or a
  listbox), put those exact role attributes on the elements and give the
  container and each cell the accessible name the requirement states (for
  example "Worksheet grid" on the grid and the cell coordinate "B3" on each
  gridcell). A plain <table> or <div> without the declared roles and names fails a
  scope-limited lookup even when the visuals match.
- Header/account menus: every menu entry that navigates to a page (for example
  "Personal center", "Orders") must be a link rendered as <a href="...">
  (role=link) inside a container with role="menu". Navigation entries must be links with that exact
  name; a button or a menuitem does not match that role. Render only non-navigating commands (for example "Log out") as
  buttons.
- Account menus must also open on hover (mouseenter) and stay open while the
  pointer is inside, because the menu is opened by hovering the account control before an item is
  chosen. Non-navigating menu commands such as "Log out" must carry
  role="menuitem" so the command is exposed as a menuitem.
  The trigger's click handler must OPEN the menu (setOpen(true)), never toggle
  it: a click after mouseenter would otherwise close the menu the hover just
  opened and every menu item becomes invisible. Close only on outside click,
  Escape or a menu action.
- Never render two controls with the same accessible name anywhere in the
  header/navigation. A control is looked up as either a button or a link, so a text link
  "More services" next to an icon button aria-label="More services" makes every
  click ambiguous. Keep exactly
  one visible control per name; put the icon inside that single link/button or
  give it a distinct name such as "Open service menu".
- Every business record the requirement names "Record <identity>" (orders,
  travelers, contacts, invoices, addresses, passengers, flight-status results,
  airport services) must be exactly one element with role="listitem" inside a
  list, role="row" inside a table/grid, or role="group", with aria-label
  exactly "Record <identity>". Never give these records role="region"; reserve
  region for named page sections. Render the record's values as separate child
  elements as required above.
- Apply the Record rule to every region that lists named entities, even when the
  requirement does not repeat the word "Record": selected passengers inside
  "Selected passengers", saved records, flight-status results, and service
  entries such as a city-bus line. Each entry is one element named
  "Record <identity>" with role listitem, row or group; the identity is the
  entity's own name (for example "Record Fangzhuang line", not the region name).
- If a requirement names several regions on one page without saying that a tab,
  accordion or button reveals them, render all of them visible at once. Hide a
  region behind a tab only when the requirement explicitly assigns it to that
  tab; navigable links inside it must remain links (role=link).
- Dropdown and popover menus must close on every navigation and must never
  leave an absolutely positioned overlay above the page content. A quick-entry
  menu opened from the header that stays open intercepts pointer events and
  makes every later click on the page time out. If the requirement asks for
  quick entries on the personal center page, render them as a normal region in
  the page content, not as a floating header popover.
- On a results/search page, keep the criteria form (Origin, Destination,
  Departure date, "Update results") rendered at all times. When the edited
  criteria match nothing, render the empty state inside the results region
  (for example "No flights found" plus "Modify search") instead of unmounting
  or hiding the form; the criteria are edited before "Update results" is clicked.
- The requirement may contain several seed prerequisite blocks (for example
  more than one "published booking inventory" list). Merge all of them: keep
  every listed record, including a second entry for the same flight or entity
  on a different date or with different values. Do not treat a repeated number
  as a replacement for an earlier entry.
- When a requirement says choosing a letter or single-character choice (for
  example C) inside a region filters a list, render that selector as buttons
  inside the region, one per letter with the accessible name exactly the
  letter, and show the matching entries after the click.
- When the requirement calls a value or amount "named" (for example "Cart rows
  expose named Unit price and Subtotal amounts"), render each such value as its
  own element with role="region" and aria-label equal to the exact name,
  containing the amount as visible text. A <dt>, <span> or plain paragraph
  label does not expose that named region. Apply this everywhere
  the value appears: cart summary, cart rows, quick-view dialogs, order-history
  rows and product pages (Unit price, Subtotal, Sale price, Shipping, Discount,
  Total).
- Deleting an item must take effect on that Delete click: the item disappears
  and the list with its create action returns. If a confirmation is required,
  use the browser's native confirmation prompt -- unless the
  requirement explicitly names a confirmation dialog and its buttons, in which
  case render that dialog with those exact button names.
- Copy fixture strings exactly, including capitalization and punctuation:
  a seed value "cotton" must stay "cotton", not "Cotton"; "Men" stays "Men".
  Category pages must also include the category's exact name in their
  description text.
- Never let one field be both a scalar count and a record collection. Seed
  records often carry numeric counts (for example a question's "answers": 0 or
  "comments": 2). Store the records under a distinct key (answer_records,
  comment_records) and keep the numeric seed field as the derived count; do not
  treat the number as an array or replace it with an array later, or records
  render twice and counts break.
- Never give a region or other aria-label container the same accessible name as
  a form field label on the same page. a labelled region and a field share the accessible name,
  so a region "Your Answer" plus a field labelled "Your Answer" is ambiguous. Name the
  container differently (for example "Answer form").
- When a dialog or sub-view reuses a label that also names a region (for
  example a "Login password" region on Account security and a "Login password"
  field inside the Verify identity dialog), render the dialog view INSTEAD of
  the page content: unmount the region while the dialog is open. CSS hiding,
  display:none, aria-hidden or inert do not help, because both the region and the field
  carry that label.
- Navigation entries named as click targets in scenarios must be visible and
  clickable in the stated order. If a scenario says "Open More services and
  follow Reimbursement vouchers" right after signing in, a "More services"
  control must already be visible on that page (for example a top-level
  navigation entry); do not hide it inside another menu that must be opened
  first.
- When a scenario clicks a parent entry and then a child entry inside the SAME
  named navigation (for example "Information management" then "My Passengers"
  inside "Personal center menu"), keep the child links inside that navigation
  landmark after the parent navigation, for example on the Information
  management page itself. Do not move them to a separate navigation with a
  different aria-label, because the second entry must remain inside the original
  navigation scope.
- Visible text is compared exactly. Render every value, message and
  label the requirement quotes as the complete text of a single element, with
  no prefix, suffix or extra punctuation: write <p>JD5162</p>,
  <p>Pending payment</p> and <p>Changes allowed before departure</p>, not
  <p>Flight JD5162</p>, <p>Status Pending payment</p> or a sentence ending in a
  period. Put captions such as "Flight" or "Status" in a separate element (or a
  heading/aria-label); they must not be concatenated into the value's text node.
  The exception is strings the requirement itself quotes with a prefix, such as
  "Order total: ¥530" or "Refund fee: ¥100"; those stay exact as written, and
  their separators and spacing must match the quoted string. Never append a
  trailing period to a quoted sentence or message; the quoted string is the
  complete text. Do not append extra nouns either: a quoted "Baggage allowance"
  must not become "Baggage allowance notices", and a quoted "Power banks" stays
  "Power banks". When filling placeholders in a quoted template such as
  "Showing <start>-<end> of <total> item(s)", keep the literal surrounding text
  exactly, including suffixes and separators; do not simplify "item(s)" to
  "items".
- Keep each role+accessible-name pair unique on a page unless the requirement
  explicitly repeats it in a list, table or item row. In particular, do not repeat
  a navigation link/button in the page body or breadcrumb with the same name:
  a control is located by role and exact name, so two matches make it ambiguous. Give the
  extra element a distinguishing accessible name or render it as non-interactive
  text.
- Every page must contain a heading whose accessible name is the page's exact
  name from the requirement/navigation (for example "Books"). A section or list
  label such as "Book list" is an additional named region; it must not replace
  the page heading. After navigation, cancel and delete actions return to that
  page and its heading must be visible.
- A result, order or passenger table renders exactly one row per record, and
  that row's cells contain the record's identity (train number, order id, name,
  title). Never split one record across several rows, never repeat the same
  identity in two rows, and never move the identity into a row-spanning or
  header cell. The identity must be in the cells of the record's own row.
- seed_accounts may be supplied. Initialize every account on first load with every
  supplied field exactly (email, username, password, display_name, reputation,
  verified, passport, mobile, gender, passenger_type). Never rename, merge or omit
  an account, and sign in using those exact credentials.
- The signed-in account control in the banner/header must expose the account's
  display_name as its accessible name when the requirement does not state a name
  for that control. Never replace that name with the email. If the requirement
  states an explicit accessible name (for example "My account"(role=button)),
  use that exact name instead.
- The global searchbox belongs inside the same banner element that renders the
  logo, the account control and the main navigation. Render it as a descendant
  of that <header>/role="banner" element, never as a sibling of it, and never
  render a second search control outside it. The banner's descendants are queried by
  role and name. Never hide a control with display:none to
  remove a duplicate: remove the duplicate instead.
- Use data-testid only as a supplement; the application must work through
  accessible roles and names.
- Return complete file contents, never diffs or placeholders. Keep files under
  frontend/src. Do not return main.tsx, ui-runtime.ts, package.json or backend files.
"""

REFINE_RULES = """

This is a completeness pass over an existing, building application. Audit
requirements_yaml against existing_files and implement every missing requirement,
page, control, status, default and behavior. Preserve every existing route, state
and behavior; return complete contents for files you change or add, and omit
unchanged files. Do not replace the application with a new one.

Pay particular attention to these cross-cutting rules:
- required_placeholders lists every control the requirement explicitly annotates
  as a textbox or searchbox. Set the HTML placeholder attribute to that exact
  text for the corresponding control, even when it also has a visible label.
  These controls may be located by placeholder as well as by accessible name.
- A required region or section must remain visible when it is empty: render a
  visible empty-state message inside it. An empty container has no layout box and
  is treated as hidden by automated checks.
- Suggestion, autocomplete, menu and dialog overlays must not intercept clicks on
  navigation or unrelated controls. Hide suggestions when the query is empty and
  close overlays on blur, navigation or Escape.
- Recently viewed or recently updated collections must track every content type
  named by the requirement and update after each successful navigation, including
  items created in the current session.
- Persist recently viewed/updated state synchronously before the page is painted
  (for example in a layout effect or directly in the navigation handler), so an
  immediate full reload retains the visit.
- Template names in the requirement, such as "Open {title}", "Archive {title}" or
  "Highlight {keyword}", are contracts: render one instance per matching record
  and interpolate that record's runtime value into the accessible name. Never
  render literal braces and never replace the template with a static alias.
- Verify that every seed_accounts entry still exists with every supplied field
  exactly; restore any account that was renamed, merged or dropped.
- Preserve the exact role/name/heading rules from the task instructions for every
  control, region, dialog, status and page you add.
"""

ROLE_CONTRACT_RULE = """
- role_contracts lists exact accessible names the requirement assigns to
  regions, statuses, dialogs and navigations. Render every one with that role and
  aria-label on the page where the requirement places it. A heading or plain
  visible text is not a substitute for a named region/status. Template labels
  such as "Question {title}" or "Comment <body>" must interpolate each record.
"""

ROLE_CONTRACT_REFINE_RULE = """
- Audit role_contracts: every listed region, status, dialog and navigation must
  exist with that exact role and aria-label on the page where the requirement
  places it. Template labels must interpolate each record. Add every missing one.
"""

SHARED_STATE_RULE = """
- This application is exercised by independent browser contexts that do not
  share localStorage: another signed-in account may need to see data created in
  a different context. Persist mutable application data on the server. The
  backend already exposes:
  GET /api/state/<key> -> {"key": "<key>", "value": <json or null>}
  PUT /api/state/<key> with JSON body {"value": <json>}
  On boot, GET the whole state (for example key "app"); after every mutation,
  await PUT of the complete state before navigating or showing the result.
  Keep a synchronous in-memory copy for rendering. localStorage may be a cache,
  but it must not be the source of truth: separate contexts cannot see it.
"""

SHARED_STATE_OVERRIDE = """
- OVERRIDE of the earlier persistence and backend bullets: the "Persist all
  mutable data in window.localStorage" bullet and the "do not require a
  backend" bullet do NOT apply to this application; the template backend below
  is part of it and must be used.
"""

FEATURE_CHECKLIST_RULE = """
- feature_checklist lists the feature-level requirements (Sheet: 24 names).
  Treat every name as a deliverable: it needs its page or section, its stated
  controls, and its persistence. Implementing some features while skipping
  others is the largest source of lost tests; a feature with no page/controls
  must be added in this pass.
"""

FORMULA_RULE = """
- When the requirement defines formulas, expressions or computed cells, import the
  compiler-owned evaluator: `import { evaluateExpression, isFormula } from
  "./expr-runtime"` (or `../expr-runtime` from pages). Commit both direct cell
  editing and the formula bar through one handler: store the raw text, render
  evaluateExpression(raw, address => rawCell(address)), and never concatenate an
  error code with the raw formula. Do not ship a second formula parser. Do not
  return expr-runtime.ts; the compiler owns it.
"""

SEED_REPAIR_SUFFIX = """

SEED REPAIR: The application builds, but the accounts listed in
missing_seed_accounts do not exist exactly as required. Add or correct them in the
initial persisted state (for example SEED_ACCOUNTS). Use the literal email,
password, display_name, reputation and verified values from seed_accounts, keep
every existing account, and return complete contents of the files you change.
"""

PHASED_SUFFIX = """

PHASED MODE: This response is part {part} of {total} of a larger requirement set.
requirements_yaml contains only this part. If existing_files is supplied, it holds
the current application files most relevant to this part: preserve every existing
route, page, control, state and behavior, and extend it rather than replacing it.
Return complete contents of every file you change or add; you may omit files that
do not change. Do not remove an earlier feature to make room for this part.
If existing_file_index is supplied, it maps every other current file to the
symbols it already declares. Those files stay on disk but belong to other parts:
do not return them, do not recreate a file with an existing path, and import
their symbols if you need them.
Implement this part in new or extended files under frontend/src/pages or
frontend/src/components and return at least one of them. Never answer with
App.tsx alone: the application shell belongs to an earlier part, and a shell
response is rejected and requested again, which costs a whole extra call.
"""

REPAIR_SUFFIX = """

REPAIR: The current application failed to build. Read correction.error and the
supplied existing_files. Return complete contents of the files you change; preserve
all existing behavior and fix the actual compile error. Do not return a partial
diff or only an explanation.
"""

FILE_PREFIX = "frontend/src/"
COMPILER_OWNED = {"frontend/src/main.tsx", "frontend/src/ui-runtime.ts",
    "frontend/src/expr-runtime.ts"}
SINGLE_PASS_CHARS = 20_000


def _valid_files(value, require_app=True):
    """Return a clean path->content map, or raise a repairable response error."""
    if not isinstance(value, dict) or not isinstance(value.get("files"), dict):
        raise ValueError('Response must contain a "files" object mapping paths to source text')
    files = {}
    for path, content in value["files"].items():
        if not isinstance(path, str) or not isinstance(content, str):
            raise ValueError("Every files entry must map a string path to string source")
        path = path.replace("\\", "/").lstrip("./")
        if not path.startswith(FILE_PREFIX) or path in COMPILER_OWNED:
            continue
        if path.endswith((".json", ".lock")):
            continue
        files[path] = content
    if require_app and "frontend/src/App.tsx" not in files:
        raise ValueError("files must include frontend/src/App.tsx")
    return files


def _write(files, output):
    for path, content in files.items():
        save_text(output / path, content)


def _current_files(output, paths):
    return {path: read_source(output / path) for path in sorted(paths)
        if (output / path).is_file()}


def _node_index(root):
    nodes = {}
    def walk(node):
        nodes[node["id"]] = node
        for child in node.get("children", []) or []:
            walk(child)
    walk(root)
    return nodes


def _part_yaml(root, nodes, leaf_ids):
    subset = {
        "id": root.get("id", "ROOT"),
        "name": root.get("name", ""),
        "description": root.get("description", {}),
        "scenarios": root.get("scenarios", []) or [],
        "children": [nodes[rid] for rid in leaf_ids],
    }
    return yaml.safe_dump(subset, sort_keys=False, allow_unicode=True)


_IMPORT_SPEC = re.compile(r"""(?:from\s+|import\()\s*['"]([^'"]+)['"]""")
_ROLE_DECL = re.compile(r'"([^"]{2,60})"\s*\(\s*role\s*=\s*([a-z]+)\s*\)', re.I)
_REGION_DECL = re.compile(r'"([^"]{2,60})"\s*\(\s*role\s*=\s*region\s*\)', re.I)
_TAG_ROLE = {"a": "link", "button": "button", "textarea": "textbox", "select": "combobox",
    "dialog": "dialog", "nav": "navigation", "header": "banner", "section": "region",
    "h1": "heading", "h2": "heading", "h3": "heading", "li": "listitem", "form": "form",
    "table": "table"}
_INPUT_ROLE = {"checkbox": "checkbox", "radio": "radio", "submit": "button",
    "button": "button", "search": "searchbox"}


def _implicit_role(tag):
    """The role a browser gives this opening tag, when it has one we map."""
    name = re.match(r"<\s*([a-zA-Z][\w.]*)", tag)
    if not name:
        return None
    kind = name.group(1).lower()
    if kind == "input":
        field = re.search(r"type\s*=\s*['\"](\w+)['\"]", tag)
        return _INPUT_ROLE.get(field.group(1).lower() if field else "text", "textbox")
    return _TAG_ROLE.get(kind)


def _enclosing_tag(text, position):
    """The opening tag whose content or attributes contain this position."""
    start = text.rfind("<", 0, position)
    while start != -1:
        head = text[start + 1:start + 2]
        if head.isalpha():
            break
        start = text.rfind("<", 0, start)
    if start == -1:
        return None
    end = text.find(">", position)
    return text[start:end + 1] if end != -1 else None


def _labelled_role(text, label_tag):
    """The role of the control a <label> points at, when we can resolve htmlFor."""
    target = re.search(r"htmlFor\s*=\s*['\"]([\w-]+)['\"]", label_tag)
    if not target:
        return None
    key = re.escape(target.group(1))
    for pattern, role in ((rf"<select[^>]*id\s*=\s*['\"]{key}['\"]", "combobox"),
            (rf"<input[^>]*type\s*=\s*['\"]checkbox['\"][^>]*id\s*=\s*['\"]{key}['\"]", "checkbox"),
            (rf"<input[^>]*id\s*=\s*['\"]{key}['\"]", "textbox")):
        if re.search(pattern, text):
            return role
    return None


def _render_roles(text, name, ancestors=3):
    """Roles the generated source gives to a control with this exact name.

    A label is often wrapped (<button><span>Log in</span></button>), so the
    immediate parent may have no role; walk up a few ancestors and stop at the
    first one that still encloses the label.
    """
    roles = set()
    patterns = (re.compile(r">\s*" + re.escape(name) + r"\s*<"),
        re.compile(r">\s*\{\s*['\"]" + re.escape(name) + r"['\"]\s*\}\s*<"),
        re.compile(r"aria-label\s*=\s*['\"]" + re.escape(name) + r"['\"]"))
    for pattern in patterns:
        for match in pattern.finditer(text):
            position = match.start()
            for _ in range(ancestors):
                tag = _enclosing_tag(text, position)
                if not tag:
                    break
                name_match = re.match(r"<\s*([a-zA-Z][\w.]*)", tag)
                role = _implicit_role(tag)
                if role:
                    roles.add(role)
                    break
                if not name_match:
                    break
                # Continue from just before this tag to find its parent.
                start = text.rfind("<", 0, position)
                if start <= 0:
                    break
                position = start
    return roles


_REGION_OPEN = re.compile(r"<([A-Za-z][\w.]*)\b[^>]*\brole\s*=\s*['\"]region['\"][^>]*>")
_STATIC_LABEL = re.compile(r"""aria-label\s*=\s*(?:"([^"]+)"|'([^']+)')""")


def _seed_values(requirements):
    """Strings that come from seed data, which the source renders from a variable."""
    values = set()
    for match in _SEED_LINE.finditer(requirements or ""):
        values.update(re.findall(r'"([^"]{2,80})"', match.group(2)))
    return values


_DISPLAY_VERB = re.compile(r"\b(?:with|displays?|shows?|lists?|contains?|exposes?|"
    r"provides?|renders?|includes?|has)\b", re.I)


def _declared_regions(requirements):
    """Region name -> controls the requirement says that region shows.

    A control only joins a region when the text between them says the region
    shows it ("with", "displays", "contains"...). Without that test, a sentence
    like '... "Users"(role=region); "Home"(role=button) returns to the feed'
    attached the header's Home button to the Users region.
    """
    data = _seed_values(requirements)
    out = {}
    for sentence in re.split(r"(?<=[.\n])", requirements or ""):
        matches = [(m.group(1).strip(), m.group(2).lower(), m.start(), m.end())
            for m in _ROLE_DECL.finditer(sentence)]
        regions = [(name, start, end) for name, role, start, end in matches
            if role == "region"]
        for name, _, _ in regions:
            out.setdefault(name, [])
        for name, role, start, end in matches:
            if role == "region" or not name:
                continue
            if name in data or any(char in name for char in "<>{}"):
                continue
            before = [region for region in regions if region[2] <= start]
            if before:
                target, _, region_end = before[-1]
                span = sentence[region_end:start]
            else:
                after = [region for region in regions if region[1] >= end]
                if not after:
                    continue
                target, region_start, _ = after[0]
                span = sentence[end:region_start]
            # A clause boundary ends the region's description: in
            # '... "Users"(role=region); "Home"(role=button) returns to the feed'
            # Home belongs to the header, not to Users. Requiring a display verb
            # ("with", "displays") cut too much coverage (PS fell to 2 regions),
            # so only the clause break is treated as a boundary.
            if ";" in span:
                continue
            bucket = out[target]
            if name not in bucket:
                bucket.append(name)
    return {name: controls for name, controls in out.items() if controls}


def _block_end(text, start, tag):
    """Index of the closing tag that ends the element opened at start."""
    pattern = re.compile(rf"</?{re.escape(tag)}\b", re.I)
    depth = 0
    for match in pattern.finditer(text, start):
        if text[match.start():match.start() + 2] == "</":
            depth -= 1
            if depth <= 0:
                return match.start()
        else:
            depth += 1
    return len(text)


def _region_blocks(text):
    """(label, body) for each element the source renders as role=region."""
    blocks = []
    for match in _REGION_OPEN.finditer(text):
        label = _STATIC_LABEL.search(match.group(0))
        if not label:
            continue  # aria-label built at runtime; cannot judge statically
        name = (label.group(1) or label.group(2)).strip()
        end = _block_end(text, match.start(), match.group(1))
        blocks.append((name, text[match.start():end]))
    return blocks


def _region_findings(files, requirements, limit=8):
    """Controls the requirement puts inside a named region that are not inside it.

    Measured 2026-11-27: the "Add traveler" form labelled its field "Name" while
    the requirement and the hidden suite ask for "Full name". The string exists
    elsewhere in the app, so a whole-file search passes; only a region-scoped
    check sees that the form is missing it, and the test that fills it dies at
    its 15 s timeout.
    """
    declared = _declared_regions(requirements)
    findings = []
    for path in sorted(files):
        for name, body in _region_blocks(files[path]):
            controls = declared.get(name)
            if not controls:
                continue
            for control in controls:
                if any(char.isdigit() for char in control) or control in body:
                    continue
                findings.append(f"{path}: region {name!r} is missing required "
                    f"control {control!r}")
                if len(findings) >= limit:
                    return findings
    return findings


def _role_findings(files, requirements, limit=8):
    """Controls the requirement declares as one role but the source renders as another.

    Measured 2026-11-27: a Ctrip build rendered "View details" as <a>, while the
    hidden suite looks it up with getByRole('button'); the click waits forever
    for a button that never appears, and four tests die at the 15 s test timeout
    with no locator in the error.
    """
    roles_by_name = {}
    for name, role in _ROLE_DECL.findall(requirements or ""):
        name = name.strip()
        if not name or any(char in name for char in "<>{}"):
            continue
        roles_by_name.setdefault(name, set()).add(role.lower())
    # One name declared with two roles (a "Search" searchbox in the header and a
    # "Search" button on a form) is context-dependent; judging it from one file
    # only produces noise.
    declared = {name: next(iter(roles)) for name, roles in roles_by_name.items()
        if len(roles) == 1}
    # A name may legitimately repeat on several screens ("Log in" is a header
    # link and a form submit button), so judge the role across the whole app;
    # only a role that appears nowhere can be called missing.
    findings = []
    for name, role in declared.items():
        rendered = set()
        for text in files.values():
            rendered |= _render_roles(text, name)
        if rendered and role not in rendered:
            findings.append(f"{name!r} is declared role={role} but is rendered as "
                + ", ".join(sorted(rendered)))
            if len(findings) >= limit:
                break
    return findings


_HEADING = re.compile(r"<h[1-6][^>]*>(.*?)</h[1-6]>", re.S)


def _page_heading_counts(files):
    """Headings one page renders more than once.

    Playwright locators are strict: two headings with the same accessible name
    make getByRole('heading', {name}) fail for every test that names it. The
    v37 PS build repeated the product name as h1 and h2 and lost the product,
    cart and checkout requirements to strict-mode violations.
    """
    counts = {}
    for path in sorted(files):
        if not path.startswith("frontend/src/pages/"):
            continue
        names = []
        for match in _HEADING.finditer(files[path]):
            text = _TAG.sub("", match.group(1))
            text = re.sub(r"\{[^}]*\}", "@", text).strip().lower()
            if text:
                names.append(text)
        duplicate = {name: names.count(name) for name in set(names) if names.count(name) > 1}
        if duplicate:
            counts[path] = duplicate
    return counts


_TABLE_GRID = re.compile("<table[^>]*role=" + "['" + chr(34) + "]grid", re.S)
_INPUT_CELL = re.compile("<input[^>]*role=" + "['" + chr(34) + "]gridcell", re.S)


def _duplicate_cell_roles(files):
    """Cells exposed twice by native table semantics plus an explicit role.

    Measured 2026-12-06: a Sheet build rendered `<table role="grid">` whose td
    was implicitly a gridcell, and also put role="gridcell" and aria-label on
    the inner input. Playwright resolves both for the same name and every
    strict-mode click fails (that run scored 1/100).
    """
    hits = []
    for path, text in files.items():
        if not path.endswith((".tsx", ".jsx")):
            continue
        if _TABLE_GRID.search(text) and _INPUT_CELL.search(text):
            hits.append(path)
    return hits


_QUOTES = "'" + chr(34)
_Q = "[" + _QUOTES + "]"
_TAG_NAME = re.compile("<([A-Za-z][A-Za-z0-9_-]*)[^>]*?aria-label=" + _Q + "([^" + _QUOTES + "]*?)" + _Q, re.S)
_STATUS_ONLY = re.compile("<([A-Za-z][A-Za-z0-9_-]*)[^>]*?role=" + _Q + "status" + _Q + "[^>]*?aria-label=" + _Q + "([^" + _QUOTES + "]*?)" + _Q + "[^>]*>([^<{]*?)<", re.S)
def _case_mismatch(files, requirements, limit=6):
    """Quoted literals whose only occurrence in the sources has the wrong case."""
    text = " ".join(files.values())
    lower = text.lower()
    literals = set()
    for raw in _QUOTED.findall(requirements or ""):
        literal = " ".join(raw.split()).strip()
        if len(literal) < 3 or not any(char.isalpha() for char in literal):
            continue
        if any(char in literal for char in "{}<>/`_") or "(role=" in literal:
            continue
        literals.add(literal)
    found = []
    for literal in sorted(literals):
        if literal in text:
            continue
        if literal.lower() in lower:
            found.append(literal)
        if len(found) >= limit:
            break
    return found


def _status_label_only(files, limit=4):
    """Status elements whose visible text repeats only their aria-label."""
    hits = []
    for path, text in files.items():
        for match in _STATUS_ONLY.finditer(text):
            label = match.group(2).strip()
            body = match.group(3).strip()
            if label and body and body.lower() == label.lower():
                hits.append((path, label))
                if len(hits) >= limit:
                    return hits
    return hits


_LABEL_TEXT = re.compile(
    "<label[^>]*>([^<{]{1,60})</label>", re.S)
_CONTROL_TAGS = {"button", "input", "textarea", "select", "a"}


def _button_texts(text):
    """Visible text of buttons whose body is a plain string.

    JSX attributes may hold braces and arrow heads (`onClick={() => {...}}`),
    so the closing `>` of the opening tag is found by counting brace depth
    instead of with a regex.
    """
    found = []
    for match in re.finditer(r"<button\b", text):
        index = match.end()
        depth = 0
        while index < len(text):
            char = text[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth = max(0, depth - 1)
            elif char == ">" and depth == 0:
                break
            index += 1
        else:
            continue
        end = text.find("</button>", index)
        if end < 0:
            continue
        body = text[index + 1:end].strip()
        if body and "<" not in body and "{" not in body and "}" not in body:
            found.append(body)
    return found
_PLACEHOLDER = re.compile("placeholder=" + _Q + "([^" + _QUOTES + "]{1,60})" + _Q, re.S)


def _duplicate_aria_names(files, limit=6):
    """One accessible name carried by two different elements in a single file.

    A button aria-label="Reply" next to a field labelled "Reply" resolves to
    two elements and every Reply lookup fails (measured on StackOverflow
    REQ-5.8). Field labels and placeholders participate in the collision.
    """
    hits = []
    for path, text in files.items():
        if not path.endswith((".tsx", ".jsx")):
            continue
        names = {}
        for match in _TAG_NAME.finditer(text):
            label = match.group(2).strip()
            tag = match.group(1).lower()
            # Landmark and dialog labels (section/div) name a region, not a
            # control; only interactive elements can collide with a field.
            if label and not label.startswith("{") and tag in _CONTROL_TAGS:
                names.setdefault(label, set()).add(tag)
        for match in _LABEL_TEXT.finditer(text):
            label = match.group(1).strip()
            if label:
                names.setdefault(label, set()).add("label")
        for match in _PLACEHOLDER.finditer(text):
            label = match.group(1).strip()
            if label:
                names.setdefault(label, set()).add("placeholder")
        for label in _button_texts(text):
            names.setdefault(label, set()).add("button")
        fields = {"input", "textarea", "select", "label", "placeholder"}
        for label, tags in sorted(names.items()):
            nonfields = tags - fields
            # A label and a placeholder on the same field carry one name; only a
            # second, non-field element makes a lookup ambiguous.
            if nonfields and len(tags) > 1:
                hits.append((path, label, "/".join(sorted(tags))))
                if len(hits) >= limit:
                    return hits
    return hits


def _dynamic_header_names(text, word):
    """True when an aria-label names `word ... menu` with a runtime value.

    Only the accessible-name line counts. Arithmetic such as `row + 1` and
    labels without the word "menu" (`'Row ' + row` on a read-only header) are
    not header-menu affordances.
    """
    for line in text.splitlines():
        lowered = line.lower()
        if "aria-label" not in lowered and "arialabel" not in lowered:
            continue
        if "menu" not in lowered or word not in line:
            continue
        if "+" in line or "${" in line:
            return True
    return False


def _missing_header_menus(files):
    """Spreadsheet grids need a menu button on every row and column header.

    The Sheet prototype exposes buttons named `Row 3 menu` / `Column B menu`.
    v62_6 offered only a shared `Row menu` context menu and scored 6/100, while
    the build with per-header buttons scored 54 (docs/RUN-ANALYSIS.md). Naming
    the affordance is free and gives refine a concrete target.
    """
    candidates = [(path, text) for path, text in files.items()
                  if path.endswith((".tsx", ".jsx"))]
    cells = [path for path, text in candidates if "gridcell" in text]
    grid = cells or [path for path, text in candidates
                     if 'role="grid"' in text or "role='grid'" in text]
    if not grid:
        return []
    rows = any(_dynamic_header_names(files[path], "Row") for path in grid)
    cols = any(_dynamic_header_names(files[path], "Column") for path in grid)
    if rows and cols:
        return []
    return [f"{grid[0]} renders a grid without per-row/per-column menu buttons; "
            "give each row header a button named 'Row <n> menu' and each column "
            "header a button named 'Column <letter> menu', each opening Insert/Delete"]


def _static_findings(files, requirements=None, limit=8):
    """Defects a reader can see without running anything.

    Measured 2026-11-25: a Ctrip build had four personal-centre pages and three
    "Contact mobile" fields; both classes cost tests and both are visible in the
    source. Finding them here costs nothing, while finding them from a failed
    suite costs a full generation or a paid run.
    """
    findings = []
    specs = set()
    for text in files.values():
        specs.update(_IMPORT_SPEC.findall(text))
    imported = {spec.rsplit("/", 1)[-1] for spec in specs}
    for path in sorted(files):
        if not path.startswith("frontend/src/pages/"):
            continue
        name = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        if name not in imported:
            findings.append(f"{path} is never imported, so no route can render it")
    for heading, paths in _duplicate_pages(files).items():
        findings.append(f"pages share the heading {heading!r}: " + ", ".join(sorted(paths)))
    for path, duplicates in _page_heading_counts(files).items():
        for heading, count in sorted(duplicates.items()):
            findings.append(f"{path} renders the heading {heading!r} {count} times")
    # Two pages usually render at different URLs; two components share a screen,
    # so only component-level duplicates are worth reporting here.
    for label, paths in _duplicate_controls(files, roots=("frontend/src/components/",)).items():
        findings.append(f"control {label!r} is rendered by " + ", ".join(sorted(paths)))
    for path in _duplicate_cell_roles(files):
        findings.append(f"{path} renders gridcell inputs inside a <table role='grid'>; "
            "each cell is exposed twice with the same name, so remove role from the "
            "input and put aria-label on its td")
    if requirements and _formula_pack(requirements):
        findings.extend(_missing_header_menus(files))
    for path, label, tags in _duplicate_aria_names(files):
        findings.append(f"{path} gives the name {label!r} to both {tags}; "
            "one lookup resolves to two elements, so give one of them a distinct name")
    for path, label in _status_label_only(files):
        findings.append(f"{path} renders status {label!r} with no feedback sentence; "
            "the requirement's message must be the visible text")
    if requirements:
        for token in _case_mismatch(files, requirements):
            findings.append(f"the requirement asks for {token!r} but the sources only "
                "contain a different capitalization; copy the quoted string exactly")
    return findings[:limit]


def _payload(parts, full_context=False):
    """Order a request payload with the invariant fields first.

    The provider caches the longest common prefix of a prompt, and json.dumps
    keeps insertion order, so a payload that starts with requirements_yaml
    breaks the cache at the first field: nothing after it can be reused. The
    file contract, seed accounts and placeholder list are identical for every
    call in one run, so they travel first and the per-part text follows.

    Full-context chunks put the application map before the per-part fields;
    otherwise the map sits behind requirements_yaml and can never hit the cache.
    """
    if full_context:
        order = ("file_contract", "seed_accounts", "required_placeholders",
            "existing_files", "existing_pages", "existing_controls",
            "implemented_files", "requirements_yaml", "role_contracts",
            "plan", "missing_seed_accounts", "known_issues",
            "correction")
    else:
        order = ("file_contract", "seed_accounts", "required_placeholders",
            "implemented_files", "requirements_yaml", "role_contracts",
            "plan", "existing_files", "existing_pages", "existing_controls",
            "missing_seed_accounts", "known_issues", "correction")
    ranked = {key: parts[key] for key in order if key in parts}
    ranked.update({key: value for key, value in parts.items() if key not in ranked})
    return ranked


# Files a later part is most likely to rewrite. They travel at the end of a
# full-context map so a rewrite costs the shortest cacheable prefix.
_MUTABLE_CORE = re.compile(r"(?:^|/)(?:App|store|router|session|styles|index)\.(?:tsx?|css)$")


def _full_context_files(all_files, limit=None):
    """Every source file, ordered so a growing map keeps the longest cached prefix.

    dict insertion order is the order parts first wrote these files, so a later
    part appends new files instead of inserting them mid-map; rewriting a page
    then invalidates the cache only from that page's position onwards. Files
    that parts rewrite most often travel last.

    Measured 2026-11-27 (E9): repeating a large block is nearly free once the
    provider caches it, while a payload that differs early costs full price.
    """
    if limit is None:
        try:
            limit = int(os.getenv("ULTRA_FAST_FULL_CONTEXT_CHARS", "240000"))
        except ValueError:
            limit = 240_000
    names = [path for path in all_files if path not in COMPILER_OWNED]
    mutable = [path for path in names if _MUTABLE_CORE.search(path)]
    stable = [path for path in names if path not in set(mutable)]
    ordered, used, index = {}, 0, {}
    for path in stable:
        size = len(all_files[path])
        if used + size > limit:
            index[path] = _declarations(all_files[path])
            continue
        ordered[path] = all_files[path]
        used += size
    for path in mutable:
        ordered[path] = all_files[path]
    return ordered, index


def _timeout_action(leaf_ids, error, timed_out_groups):
    """'retry' the same group on its first timeout, 'split' on the second, else None.

    A timeout says the provider was slow, not that the group is too large.
    Splitting on the first timeout doubled the queue (13 -> 17 parts) and the
    extra parts then exhausted the time budget, leaving six requirement groups
    unwritten (2026-11-25, SO build `so_rules2`).
    """
    if not _timeout_error(error) or not _split_group(leaf_ids):
        return None
    if not _flag("ULTRA_FAST_TIMEOUT_RETRY"):
        return "split"
    key = tuple(leaf_ids)
    if key not in timed_out_groups:
        timed_out_groups.add(key)
        return "retry"
    return "split"


def _requirement_depth(node):
    """Levels in a requirement tree; a flat pack is depth two."""
    children = node.get("children") or []
    return 1 + max((_requirement_depth(child) for child in children), default=0)


def _default_chunk_size(depth):
    """Four leaves for deeply nested packs, eight for flat ones.

    Measured 2026-11-28: 12306 is the only pack nested deeper than three levels
    (booking flow: search -> results -> book -> pay, with four levels of
    requirements). At eight leaves its feature coverage fell from 83.9% to
    53.8/40.9/18.3% across three runs; flat packs kept or improved theirs
    (Ctrip 83.5% -> 90.7%). Leaves under one parent depend on each other, so a
    large group mixes several flows and implements each more shallowly.
    """
    return 4 if depth >= 4 else 8


def _clause_weights(tree):
    """Given/When/Then clause count per leaf, stable across step serializations."""
    own = getattr(tree, "own_steps", {}) or {}
    steps = getattr(tree, "steps", {}) or {}
    weights = {}
    for leaf in getattr(tree, "leaves", []) or []:
        total = 0
        for step_id in own.get(leaf, []) or []:
            record = steps.get(step_id) or {}
            clauses = sum(1 for key in ("Given", "When", "Then")
                if str(record.get(key, "")).strip())
            total += max(1, clauses)
        weights[leaf] = total
    return weights


def _chunks(tree, depth=3):
    """Group leaves by count and, for dense packs only, by behaviour weight.

    The Sheet pack has 12.5 steps per leaf against 1.3-3.4 for every other pack,
    so a four-leaf group asked for ~50 behaviours at once and the model
    implemented two of them. A step budget keeps dense packs on smaller groups
    while leaving the older packs on four leaves.

    Measured 2026-12-04: applying that clause cap to every pack cut SO from 7
    groups to 10 and PS from 8 to 11, and SO fell from 55/66 to 11/66 (9/52
    features). Density measures how hard one request is, not which behaviours
    belong together; a five-leaf cut splits one page or flow across requests and
    the parts then overwrite each other. The cap therefore applies only when a
    pack is genuinely dense (default 8 clauses per leaf); sparse packs keep the
    four-leaf scaffold followed by eight-leaf groups that the practice tasks
    were tuned on.

    The first group stays small and later groups use the full chunk size.
    Measured 2026-11-28 on SO: an eight-leaf first group came back as a single
    App.tsx with every page inline (two samples), while four leaves produced an
    eighteen-file modular scaffold; later chunks then split or rewrote the
    monolith into duplicate pages (12/66 and 54/66 against 58/66). A four-leaf
    scaffold followed by eight-leaf groups cost less and scored the same or
    better on PS, SO and Ctrip (Ctrip 138/152 at ¥3.59 against 133/152 at ¥4.10).
    """
    size = max(1, int(os.getenv("ULTRA_FAST_CHUNK_LEAVES",
        str(_default_chunk_size(depth)))))
    try:
        scaffold = max(0, int(os.getenv("ULTRA_FAST_SCAFFOLD_LEAVES",
            "4") or 4))
    except ValueError:
        scaffold = 4
    try:
        clause_cap = max(1, int(os.getenv("ULTRA_FAST_CHUNK_CLAUSES", "25") or 25))
    except ValueError:
        clause_cap = 25
    # The budget is behavioural: how many Given/When/Then assertions a request
    # carries. Counting step records was format-sensitive - the platform's
    # merged serialization made Sheet look 3x sparser (1/24 features, 6/100) and
    # GitHub 1.5x sparser (5 timeouts, 4 splits). Clauses are stable across
    # both serializations.
    weights = _clause_weights(tree)
    leaves = max(1, len(tree.leaves))
    density = sum(weights.values()) / leaves
    try:
        dense_at = float(os.getenv("ULTRA_FAST_CLAUSE_MIN_DENSITY", "8") or 8)
    except ValueError:
        dense_at = 8.0
    # Only dense packs trade relationship context for smaller requests.
    cap = clause_cap if density >= dense_at else leaves * clause_cap
    groups, current, steps = [], [], 0
    for leaf in tree.leaves:
        limit = scaffold if (scaffold and not groups) else size
        leaf_steps = weights.get(leaf, 0)
        if current and (len(current) >= limit or steps + leaf_steps > cap):
            groups.append(current)
            current, steps = [], 0
        current.append(leaf)
        steps += leaf_steps
    if current:
        groups.append(current)
    return groups


def _domain_chunks(tree, depth=3):
    """Group whole requirement subtrees; split a subtree only when it is too large.

    Offline analysis (2026-12-04, docs/RUN-ANALYSIS.md): a leaf-count cut splits
    pages that carry several requirements across parts, and later parts then
    rewrite the same page/store. Units never cross a subtree boundary, so a
    small page always lands in one request. Packs whose subtrees exceed the
    leaf budget are split at the next level, not at arbitrary leaf counts.
    """
    size_limit = max(1, int(os.getenv("ULTRA_FAST_CHUNK_LEAVES",
        str(_default_chunk_size(depth)))))
    weights = _clause_weights(tree)
    try:
        clause_cap = max(1, int(os.getenv("ULTRA_FAST_CHUNK_CLAUSES", "25") or 25))
    except ValueError:
        clause_cap = 25
    try:
        dense_at = float(os.getenv("ULTRA_FAST_CLAUSE_MIN_DENSITY", "8") or 8)
    except ValueError:
        dense_at = 8.0
    leaves_under = {}

    def leaves(rid):
        if rid in leaves_under:
            return leaves_under[rid]
        kids = tree.children.get(rid) or []
        out = [rid] if not kids else [leaf for kid in kids for leaf in leaves(kid)]
        leaves_under[rid] = out
        return out

    def units(rid):
        kids = tree.children.get(rid) or []
        if not kids or len(leaves(rid)) <= size_limit:
            return [leaves(rid)]
        out = []
        for kid in kids:
            out.extend(units(kid))
        return out

    child_ids = {kid for kids in tree.children.values() for kid in kids}
    roots = [rid for rid in tree.requirements if rid not in child_ids]
    all_units = [unit for rid in roots for unit in units(rid)]
    density = sum(weights.values()) / max(1, len(tree.leaves))
    cap = clause_cap if density >= dense_at else sum(weights.values()) + 1
    groups, current, steps = [], [], 0
    for unit in all_units:
        weight = sum(weights.get(leaf, 0) for leaf in unit)
        if current and (len(current) + len(unit) > size_limit or steps + weight > cap):
            groups.append(current)
            current, steps = [], 0
        current.extend(unit)
        steps += weight
    if current:
        groups.append(current)
    return groups


CORE_FILES = ("frontend/src/App.tsx", "frontend/src/store.ts", "frontend/src/store.tsx")
# Split camelCase and paths so "QuestionFeed.tsx" offers "question" and "feed".
_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
_DECLARATION = re.compile(r"(?:function|const|interface|type|class|enum)\s+([A-Za-z_][A-Za-z0-9_]*)")
# Files that own a landmark: a chunk that cannot see them invents a second
# banner/navigation and renders it as a sibling, which breaks banner-scoped
# queries for every later test.
_LANDMARK = re.compile(
    r"<header\b|<nav\b|role\s*=\s*[\"'](?:banner|navigation)[\"']")


def _tokens(text, minimum=4):
    return {word.lower() for word in _WORD.findall(text) if len(word) >= minimum}


def _file_signature(path, content):
    """Words naming this file and the symbols it declares."""
    names = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return _tokens(names + " " + " ".join(_DECLARATION.findall(content)), minimum=3)


def _declarations(content, limit=8):
    """The symbols a file exports, as a compact index entry."""
    names = []
    for name in _DECLARATION.findall(content):
        if name not in names:
            names.append(name)
    return ", ".join(names[:limit])


_H1 = re.compile(r"<h1[^>]*>(.*?)</h1>", re.S)
_TAG = re.compile(r"<[^>]+>")


def _page_headings(files, limit=40):
    """Destination headings already implemented, so a part extends instead of duplicating.

    Measured 2026-11-25: one Ctrip build produced four personal-centre pages
    (ProfilePage, PersonalCenterPage, MyInformationPage, ProfileInfoPage) and
    the router used the one without the required "Common information" control;
    routing to the other page recovered 15 of 152 tests but lost the 6 that
    depended on the first. The union belongs on one page.
    """
    pages = {}
    for path in sorted(files):
        if not path.startswith("frontend/src/pages/"):
            continue
        match = _H1.search(files[path])
        heading = _TAG.sub("", match.group(1)).strip() if match else ""
        pages[path] = heading or path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        if len(pages) >= limit:
            break
    return pages


_LABEL = re.compile(r"<label[^>]*>(.*?)</label>", re.S)
_ARIA = re.compile(r"aria-label=[\"']([^\"']{2,40})[\"']")


def _control_labels(files, per_file=6, limit=60):
    """Labelled controls each page/component already renders, so a part extends them.

    Measured 2026-11-25: a Ctrip build had a "Contact mobile" field in three
    components (BookingExtras, BookingOrderForm, BookingPanels); two of them
    rendered together, so every getByLabel("Contact mobile") was a strict-mode
    violation and 7 tests failed before their assertion ran.
    """
    out = {}
    for path in sorted(files):
        if not path.startswith(("frontend/src/pages/", "frontend/src/components/")):
            continue
        text = files[path]
        labels = []
        for raw in _LABEL.findall(text) + _ARIA.findall(text):
            name = _TAG.sub("", raw).strip()
            if name and name not in labels:
                labels.append(name)
        if labels:
            out[path] = labels[:per_file]
        if len(out) >= limit:
            break
    return out


def _duplicate_controls(files, roots=("frontend/src/pages/", "frontend/src/components/")):
    """Labels rendered by more than one file: rendered together, lookups go ambiguous."""
    seen = {}
    for path, labels in _control_labels(files, per_file=200).items():
        if roots and not path.startswith(roots):
            continue
        for label in labels:
            seen.setdefault(label, []).append(path)
    return {label: paths for label, paths in seen.items() if len(paths) > 1}


_NON_DESTINATION_HEADING = re.compile(
    r"(not found|not available|loading|error|failed|unauthorized|forbidden|\b40[34]\b)", re.I)


def _duplicate_pages(files):
    """Headings implemented by more than one page file: the router can only use one.

    Error and loading states are not destinations: measured 2026-11-30, two SO
    pages both rendered "Question not found" and the page guard called it a
    duplicate destination. Filtering those keeps the guard for real collisions
    such as two "Wishlist" pages.
    """
    seen = {}
    for path, heading in _page_headings(files).items():
        if _NON_DESTINATION_HEADING.search(heading):
            continue
        seen.setdefault(heading.lower(), []).append(path)
    return {heading: paths for heading, paths in seen.items() if len(paths) > 1}


def _existing_budget():
    """Characters of existing source sent with one part."""
    try:
        return max(1000, int(os.getenv("ULTRA_FAST_EXISTING_CHARS", "36000")))
    except ValueError:
        return 36000


def _branch_map(root):
    """Map every leaf id to the top-level requirement (branch) that owns it."""
    mapping = {}
    def walk(node, branch):
        children = node.get("children") or []
        if not children:
            mapping[node.get("id")] = branch
        for child in children:
            walk(child, branch or child.get("id", node.get("id")))
    walk(root, None)
    return mapping


def _scoped_files(all_files, part_yaml, budget=None, generic=None, owners=None,
        branch=None, strict=False):
    """Return (files to send, file index) for one part.

    Replaying the whole application into every part made late parts tens of
    thousands of tokens long, which pushed single calls past the read timeout
    on a loaded proxy. Core modules always travel; other files travel when they
    share words with this part's requirements, and the remainder become a cheap
    symbol index so the model never recreates a file that already exists.

    ``strict`` narrows by requirement branch: files generated by this part's
    branch travel, files another branch generated do not (they stay in the
    index). Measured 2026-12-01, the whole application was already being cut by
    the character budget on 12306, so the branch owner is an extra filter on
    top of the word match rather than a replacement for it.
    """
    if budget is None:
        budget = _existing_budget()
    names = [path for path in sorted(all_files) if path not in COMPILER_OWNED]
    if sum(len(all_files[path]) for path in names) <= budget and not strict:
        return {path: all_files[path] for path in names}, {}
    # Words from the shared root description name the whole application, so
    # they cannot tell one part's pages from another's.
    wanted = _tokens(part_yaml) - (generic or set())
    selected = {path: all_files[path] for path in CORE_FILES if path in all_files}
    for path in names:
        if path not in selected and _LANDMARK.search(all_files[path]):
            selected[path] = all_files[path]
    if strict and branch:
        for path in names:
            if path not in selected and set(owners.get(path) or ()) & set(branch):
                selected[path] = all_files[path]
    used = sum(len(text) for text in selected.values())
    ranked = sorted(((-len(wanted & _file_signature(path, all_files[path])), path)
        for path in names if path not in selected))
    for negative, path in ranked:
        size = len(all_files[path])
        if negative == 0:
            continue
        if used + size > budget:
            # The best match may be a large page that owns this part's feature;
            # omitting it would leave the model unable to edit that page.
            if path == ranked[0][1]:
                selected[path] = all_files[path]
            break
        selected[path] = all_files[path]
        used += size
    index = {path: _declarations(all_files[path]) for path in names if path not in selected}
    return selected, index


def _build(output):
    install_dependencies(output)
    return FrontendChecks(output).build()


def _contract():
    return {"allowed_prefix": FILE_PREFIX,
        "persistence": "window.localStorage",
        "framework": "React 18 + TypeScript, no new dependencies"}


def _reasoning(model):
    """Use the model's configured reasoning; the environment can override it.

    Measured runs spent 31-51% of their output tokens on reasoning, but a
    forced comparison on Full Keep dropped from 32/33 hidden tests with
    reasoning enabled to 22/33 with it disabled. The saving is therefore
    opt-in only: ULTRA_FAST_REASONING=none is available for tasks where a
    generation-quality regression is acceptable.
    """
    supported = {"auto", "provider", "none", "low", "high", "max"}
    configured = os.getenv("ULTRA_FAST_REASONING", "").strip().lower()
    if configured in supported:
        return configured
    value = getattr(model, "reasoning", "low")
    return value.strip().lower() if isinstance(value, str) and value.strip().lower() in supported else "low"


def _part_reasoning(part):
    """Reasoning mode for one chunk (None keeps the configured default).

    Output tokens dominate cost and reasoning is about half of them. A chunk
    that only extends an existing, building application is mostly mechanical;
    the scaffold (part 1) and the refine pass keep thinking.
    """
    if part <= 1:
        return None
    return os.getenv("ULTRA_FAST_CHUNK_REASONING", "").strip().lower() or None


def _request_part(model, prompt, payload, require_app, reasoning=None):
    """Request one file map, retrying once on a malformed response."""
    response = None
    reasoning = reasoning or _reasoning(model)
    try:
        response = model.generate_json(prompt, payload, temperature=0.0,
            reasoning=reasoning)
        return _valid_files(response, require_app=require_app)
    except RuntimeError:
        raise
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        payload["correction"] = {"error": str(error), "previous_response": response}
        response = model.generate_json(prompt, payload, temperature=0.0,
            reasoning=reasoning)
        return _valid_files(response, require_app=require_app)



_ERROR_PATH = re.compile(r"(?:frontend|backend)/src/[\w./@-]+\.(?:tsx?|jsx?|css)")


def _repair_files(all_files, error_text, budget=None):
    """Files worth sending to a repair call: those the error names, then the rest.

    The final repair used to carry every source file: 106k input tokens on one
    PS build, about 15% of that run's cost, while the build error named a
    handful of files. Core modules always travel; the error's files next; the
    rest fill whatever budget remains so a repair can still fix a dependency.
    """
    budget = budget or _existing_budget()
    selected = {path: all_files[path] for path in CORE_FILES if path in all_files}
    for path in sorted(set(_ERROR_PATH.findall(error_text or ""))):
        if path in all_files and path not in selected:
            selected[path] = all_files[path]
    used = sum(len(value) for value in selected.values())
    for path in sorted((name for name in all_files if name not in selected),
            key=lambda name: len(all_files[name])):
        size = len(all_files[path])
        if used + size > budget:
            continue
        selected[path] = all_files[path]
        used += size
    return selected


def _repair(model, output, arc_dir, all_files, requirements_yaml, part, total, console):
    """One bounded repair call using the current application and build error."""
    build = _build(output)
    if build["returncode"] == 0:
        return build
    contracts = _role_contracts(requirements_yaml) if role_contracts_enabled() else {}
    error_text = build["output"][-16000:]
    # Measured 2026-11-27 on PS: sending every file lets the provider cache the
    # repeated block (48.7% of input cached, ¥2.59); sending only the files an
    # error names changes the prefix every call (13.3% cached, ¥3.50). Trimming
    # is available as ULTRA_FAST_SCOPED_REPAIR=1 but off by default.
    existing = _repair_files(all_files, error_text) \
        if _flag("ULTRA_FAST_SCOPED_REPAIR", "0") else all_files
    payload = _payload({"requirements_yaml": requirements_yaml, "file_contract": _contract(),
        "existing_files": existing, "seed_accounts": _seed_accounts(requirements_yaml),
        "role_contracts": contracts,
        "correction": {"error": error_text}})
    try:
        files = _request_part(model,
            _instructions(contracts, _shared_state(requirements_yaml),
                _formula_pack(requirements_yaml),
                _rules_v2(requirements_yaml),
                _competition_pack(requirements_yaml)) + REPAIR_SUFFIX,
            payload, require_app=False)
    except (ValueError, KeyError, TypeError, AttributeError, RuntimeError) as error:
        console.show(f"Ultra-fast | Repair failed for part {part}/{total}", str(error)[:1000])
        return build
    _write(files, output)
    all_files.update(files)
    console.show(f"Ultra-fast | Repaired {len(files)} files in part {part}/{total}",
        "\n".join(sorted(files)))
    return _build(output)


def _compile_single(model, requirements, output, arc_dir, console, accounts, contracts):
    """Try one file-map response; return (report, files) or (None, current_files)."""
    payload = {"requirements_yaml": requirements, "file_contract": _contract(),
        "seed_accounts": accounts, "role_contracts": contracts}
    payload = _payload(payload)
    attempt = 0
    while True:
        try:
            files = _request_part(model, _instructions(contracts, _shared_state(requirements),
                _formula_pack(requirements), _rules_v2(requirements),
                _competition_pack(requirements)), payload, require_app=True)
            break
        except (RuntimeError, ValueError, KeyError, TypeError, AttributeError) as error:
            attempt += 1
            # A timeout says the provider was slow, not that the pack needs
            # chunking. Measured 2026-12-04 (Keep): the single pass timed out at
            # 420 s and the fallback then cost five parts and 28 minutes. One
            # retry costs at most another timeout and can avoid that fallback.
            if (attempt == 1 and _timeout_error(error)
                    and _flag("ULTRA_FAST_SINGLE_TIMEOUT_RETRY", "1")):
                console.show("Ultra-fast | Single pass timed out; retrying once",
                    str(error)[:600])
                continue
            console.show("Ultra-fast | Single pass unavailable; switching to continuation groups",
                str(error)[:1000])
            return None, {}
    _write(files, output)
    all_files = dict(files)
    console.show(f"Ultra-fast | Generated {len(files)} files in single pass",
        "\n".join(sorted(files)))
    build = _repair(model, output, arc_dir, all_files, requirements, 1, 1, console)
    save_json(arc_dir / "ultra_fast.json", {"status": "GREEN" if build["returncode"] == 0 else "REPAIRING",
        "mode": "single", "files": sorted(all_files),
        "failure": None if build["returncode"] == 0 else build["output"][-8000:]})
    if build["returncode"] and _flag("ULTRA_FAST_SINGLE_RETRY", "0"):
        # A monolithic single response that does not build costs the chunked
        # fallback three or more calls; one modular retry is cheaper (measured
        # 2026-11-30: Keep fell back to 3 parts twice at ¥1.26-1.34).
        console.show("Ultra-fast | Single pass did not build; retrying modular",
            f"{len(files)} files in the first response")
        retry_payload = _payload({"requirements_yaml": requirements,
            "file_contract": _contract(), "seed_accounts": accounts,
            "role_contracts": contracts, "existing_files": all_files,
            "correction": {"error": "The single-response application did not build. "
                "Return a modular file map instead of one monolithic file."}})
        try:
            retried = _request_part(model,
                _instructions(contracts, _shared_state(requirements),
                _formula_pack(requirements), _rules_v2(requirements),
                _competition_pack(requirements)) + SINGLE_RETRY,
                retry_payload, require_app=True)
        except (RuntimeError, ValueError, KeyError, TypeError, AttributeError) as error:
            console.show("Ultra-fast | Modular retry unavailable", str(error)[:600])
            retried = None
        if retried and len(retried) >= 2:
            _write(retried, output)
            candidates = {**all_files, **retried}
            build = _repair(model, output, arc_dir, candidates, requirements, 1, 1, console)
            if build["returncode"] == 0:
                all_files = candidates
                files = retried
                console.show("Ultra-fast | Modular retry built",
                    f"{len(retried)} files")
    if build["returncode"]:
        return None, all_files
    return {"status": "GREEN", "mode": "single", "files": sorted(all_files)}, all_files


SHELL_PATHS = ("frontend/src/pages/", "frontend/src/components/")


def _shell_rewrite(files, has_existing):
    """True when a chunk rewrites the application shell without adding a module.

    The first chunk may legitimately start monolithic, but once any file
    exists, an App.tsx-only response overwrites features produced by earlier
    chunks; observed runs collapsed from 34/66 to 0/66 this way.
    """
    return (has_existing and "frontend/src/App.tsx" in files
        and not any(path.startswith(SHELL_PATHS) for path in files))


def _split_group(leaf_ids):
    """Split one failed group in document order; a single leaf cannot split."""
    if len(leaf_ids) <= 1:
        return []
    middle = len(leaf_ids) // 2
    return [leaf_ids[:middle], leaf_ids[middle:]]


def _new_duplicates(before, all_files, files):
    """Page headings this part would send two different files to."""
    after = _duplicate_pages({**all_files, **files})
    return {heading: paths for heading, paths in after.items() if heading not in before}


def _page_guard(model, prompt, payload, files, all_files, part, total, reasoning, console):
    """Reject a part that adds a second page for a destination that already exists.

    Measured 2026-11-28 (SO, 8 leaves): two chunks each built their own
    question-detail page and the router used the one missing half the controls;
    the build stayed GREEN and the hidden suite fell from 58/66 to 12/66. A
    split page is cheap to reject before it is written, unlike detecting it in
    the report afterwards.
    """
    if not _flag("ULTRA_FAST_PAGE_GUARD", "0"):
        return files, False
    before = _duplicate_pages(all_files)
    added = _new_duplicates(before, all_files, files)
    if not added:
        return files, False
    detail = "; ".join(f"{heading!r}: " + ", ".join(sorted(paths))
        for heading, paths in sorted(added.items()))
    console.show(f"Ultra-fast | Part {part}/{total} duplicated a destination", detail)
    payload["correction"] = {"error": (
        "These files send one destination to more than one page: " + detail +
        ". Extend the page that already exists instead of adding a second one "
        "for the same heading, keep one page per destination, and return only "
        "the files that change.")}
    try:
        retried = _request_part(model, prompt, payload, require_app=False,
            reasoning=reasoning)
    except (RuntimeError, ValueError, KeyError, TypeError, AttributeError):
        return files, True
    if retried and not _new_duplicates(before, all_files, retried):
        return retried, False
    return files, True


def _timeout_error(error):
    """True when the failure is a read/request timeout rather than a bad response."""
    text = str(error).lower()
    return "timed out" in text or "timeout" in text


def _chunk_budget():
    """Return (model attempts, wall seconds) for one chunked generation."""
    def number(name, default):
        try:
            return max(1, int(os.getenv(name, str(default)) or default))
        except ValueError:
            return default
    return (number("ULTRA_FAST_MAX_ATTEMPTS", 30),
        number("ULTRA_FAST_TIME_BUDGET_SECONDS", 4200))


def _time_cap():
    """Hard ceiling for the adaptive extension of the chunk deadline."""
    try:
        return max(1, int(os.getenv("ULTRA_FAST_TIME_CAP_SECONDS", "6600") or 6600))
    except ValueError:
        return 6600


def _extended_deadline(deadline, started, now, remaining, latencies, cap=None):
    """Extend the deadline to fit the parts still queued, within a safe cap.

    A fixed budget assumes every pack finishes its plan in the time healthy
    calls need. Measured 2026-12-03 (Sheet, 16 groups): the median call took
    268 s, so even zero timeouts needed 4288 s and six groups were skipped at
    the 4200 s deadline. Extending only while calls are still completing keeps
    a stalled provider from burning the whole cap, and leaves fast packs on the
    original budget because their projection already fits.
    """
    if not latencies or not _merge_allowed(latencies):
        return deadline
    needed = remaining * _median_latency(latencies) * 1.25 + 120
    if now + needed <= deadline:
        return deadline
    ceiling = max(deadline, started + (cap if cap is not None else _time_cap()))
    return min(max(deadline, now + needed), ceiling)


def _failure_budget():
    """Consecutive upstream failures before generation stops and keeps the app."""
    try:
        return max(1, int(os.getenv("ULTRA_FAST_MAX_FAILURES", "3") or 3))
    except ValueError:
        return 3


def _merge_allowed(latencies):
    """Merging only helps while a call still fits the timeout with headroom.

    Measured 2026-12-03: with a 391 s median (timeout 420 s) every merged
    six-leaf group timed out too, so merging at that latency only wasted calls.
    """
    try:
        timeout = float(os.getenv("FAST_MODEL_TIMEOUT_SECONDS") or 420)
    except ValueError:
        timeout = 420.0
    return bool(latencies) and _median_latency(latencies) < 0.7 * timeout


def _median_latency(latencies):
    """Median of the last few successful part latencies, in seconds."""
    recent = sorted(latencies[-5:])
    if not recent:
        return 0.0
    return recent[len(recent) // 2]


def _compile_chunked(model, root, tree, nodes, requirements, output, arc_dir, console, existing,
        accounts, done=None):
    """Extend a small file map in leaf groups, splitting groups that fail upstream."""
    shared_state = _shared_state(requirements)
    formula = _formula_pack(requirements)
    rules_v2 = _rules_v2(requirements)
    plan = None
    if _flag("ULTRA_FAST_PLAN_SKELETON", "1"):
        plan = _plan_skeleton(requirements)
        if plan:
            console.show("Ultra-fast | Plan skeleton",
                f"{len(plan['files'])} files, {len(plan['routes'])} routes, "
                f"{len(plan['shared_entries'])} shared entries")
    if plan:
        save_json(arc_dir / "plan.json", plan)
    done = done or set()
    chunks = (_domain_chunks(tree, depth=_requirement_depth(root))
        if _flag("ULTRA_FAST_DOMAIN_CHUNKS", "0")
        else _chunks(tree, depth=_requirement_depth(root)))
    queue = [group for group in chunks if not set(group) <= done]
    initial_total = len(queue)
    max_attempts, time_budget = _chunk_budget()
    max_failures = _failure_budget()
    started = time.monotonic()
    deadline = started + time_budget
    all_files = dict(existing)
    generic = _tokens(yaml.safe_dump({"name": root.get("name", ""),
        "description": root.get("description", {}),
        "scenarios": root.get("scenarios", []) or []}))
    completed, failed = [], []
    branches = _branch_map(root)
    owners = {}
    branch_files = _flag("ULTRA_FAST_BRANCH_FILES", "1")
    part, attempts, failures = 0, 0, 0
    aborted = False
    skipped = []
    timed_out_groups = set()
    group_attempts = {}
    latencies = []
    merges = 0
    known_issues = []
    # Stability telemetry: the same demands can produce very different builds
    # (upstream sampling is not reproducible), so record what the pipeline
    # itself changed on the way - splits, retries, rewrites - next to the score.
    stability = {"planned_groups": initial_total, "parts": 0, "timeouts": 0,
        "retries": 0, "splits": 0, "shell_rewrites": 0, "page_guard_splits": 0,
        "first_part_files": None}
    while queue:
        if attempts >= max_attempts:
            skipped = [list(group) for group in queue]
            console.show("Ultra-fast | Attempt budget reached",
                f"{attempts}/{max_attempts} requests; keeping the partial application "
                f"and reporting {len(skipped)} unfinished groups.")
            break
        if time.monotonic() >= deadline:
            skipped = [list(group) for group in queue]
            console.show("Ultra-fast | Time budget reached",
                "Stopping chunk generation and keeping the partial application "
                f"({len(skipped)} requirement groups were not generated).")
            break
        # A slow but working provider should finish the plan rather than drop
        # groups; a stalled one must still stop at the cap. Extend first, then
        # merge only if even the extended deadline cannot fit the queue.
        deadline = _extended_deadline(deadline, started, time.monotonic(),
            len(queue), latencies)
        # If the remaining groups cannot finish before the deadline at the
        # latency seen so far, merge the next two groups instead of skipping
        # them later: coverage over depth (measured 2026-12-02, Sheet reached
        # the 4200 s budget with six groups unwritten).
        if len(queue) >= 2:
            projected = len(queue) * _median_latency(latencies) * 1.15
            if _merge_allowed(latencies) and time.monotonic() + projected > deadline:
                queue[0] = queue[0] + queue[1]
                queue.pop(1)
                merges += 1
                stability["merges"] = merges
                console.show("Ultra-fast | Groups merged to fit the time budget",
                    f"{len(queue)} groups left, median latency "
                    f"{_median_latency(latencies):.0f}s")
        leaf_ids = queue.pop(0)
        part += 1
        attempts += 1
        stability["parts"] = part
        total = max(initial_total, part + len(queue))
        group_branch = sorted({branches.get(leaf, leaf) for leaf in leaf_ids})
        part_yaml = _part_yaml(root, nodes, leaf_ids)
        part_contracts = _role_contracts(part_yaml) if role_contracts_enabled() else {}
        payload = {"requirements_yaml": part_yaml, "file_contract": _contract(),
            "seed_accounts": accounts, "role_contracts": part_contracts}
        if plan:
            payload["plan"] = plan
        full_context = _flag("ULTRA_FAST_FULL_CONTEXT", "0")
        if all_files:
            if full_context:
                # Scoped fragments hide the store/router a chunk should extend,
                # so later chunks invent parallel modules (SO 8-leaf: each chunk
                # grew its own lib/stackStore). Send the whole application and
                # let the stable ordering above keep the repeated block cached.
                scoped, index = _full_context_files(all_files)
            else:
                scoped, index = _scoped_files(all_files, part_yaml, generic=generic,
                    owners=owners, branch=group_branch, strict=branch_files)
            payload["existing_files"] = scoped
            if index:
                payload["existing_file_index"] = index
            if _flag("ULTRA_FAST_PAGE_INDEX"):
                payload["existing_pages"] = _page_headings(all_files)
                payload["existing_controls"] = _control_labels(all_files)
            if known_issues and _flag("ULTRA_FAST_STATIC_ISSUES"):
                payload["known_issues"] = known_issues
            payload = _payload(payload, full_context=full_context)
        prompt = (_instructions(part_contracts, shared_state, formula, rules_v2,
            _competition_pack(requirements))
            + PHASED_SUFFIX.format(part=part, total=total)
            + (PLAN_RULE if plan else ""))
        part_reasoning = _part_reasoning(part)
        console.show(f"Ultra-fast | Part {part}/{total} ({len(leaf_ids)} leaves)",
            ", ".join(leaf_ids))
        group_key = tuple(sorted(leaf_ids))
        group_attempts[group_key] = group_attempts.get(group_key, 0) + 1
        if group_attempts[group_key] > 3 and len(leaf_ids) <= 1:
            console.show(f"Ultra-fast | Part {part}/{total} skipped",
                "A single-leaf group failed three times; keeping the application.")
            failed.append(leaf_ids)
            failures += 1
            if failures >= max_failures:
                aborted = True
                break
            continue
        started_call = time.monotonic()
        try:
            files = _request_part(model, prompt, payload, require_app=not all_files,
                reasoning=part_reasoning)
            latencies.append(max(1.0, time.monotonic() - started_call))
        except (RuntimeError, ValueError, KeyError, TypeError, AttributeError) as error:
            smaller = _split_group(leaf_ids)
            action = _timeout_action(leaf_ids, error, timed_out_groups)
            if _timeout_error(error):
                stability["timeouts"] += 1
            if action == "retry":
                stability["retries"] += 1
                queue.insert(0, leaf_ids)
                console.show(f"Ultra-fast | Part {part}/{total} timed out; "
                    "retrying the same group", str(error)[:400])
                continue
            if action == "split":
                stability["splits"] += 1
                queue = smaller + queue
                console.show(f"Ultra-fast | Part {part}/{total} timed out twice; split into "
                    f"{len(smaller)} smaller groups", str(error)[:400])
                continue
            # Other failures are often transient; retry the same group once.
            stability["retries"] += 1
            console.show(f"Ultra-fast | Part {part}/{total} failed; retrying once",
                str(error)[:1000])
            try:
                files = _request_part(model, prompt, payload, require_app=not all_files,
                    reasoning=part_reasoning)
            except (RuntimeError, ValueError, KeyError, TypeError, AttributeError) as retry:
                smaller = _split_group(leaf_ids)
                if smaller:
                    # Keep the remaining requirements: two halves are usually
                    # small enough to fit the proxy limit when four leaves are not.
                    stability["splits"] += 1
                    queue = smaller + queue
                    console.show(
                        f"Ultra-fast | Part {part}/{total} split into "
                        f"{len(smaller)} smaller groups", str(retry)[:1000])
                    failures += 1
                    if failures >= max_failures:
                        aborted = True
                        console.show("Ultra-fast | Upstream failure budget reached",
                            f"{failures} consecutive failures; keeping the partial application.")
                        break
                    continue
                failed.append(leaf_ids)
                console.show(f"Ultra-fast | Part {part}/{total} skipped after "
                    "upstream failure", str(retry)[:1000])
                failures += 1
                if failures >= max_failures:
                    aborted = True
                    console.show("Ultra-fast | Upstream failure budget reached",
                        f"{failures} consecutive failures; keeping the partial application.")
                    break
                continue
        if _shell_rewrite(files, bool(all_files)):
            stability["shell_rewrites"] += 1
            console.show(f"Ultra-fast | Part {part}/{total} rewrote the application shell",
                "Retrying with a request for new page/component files.")
            payload["correction"] = {"error": (
                "Do not replace the whole application or rewrite App.tsx. "
                "Implement this part in new files under frontend/src/pages or "
                "frontend/src/components and return only those files. Preserve "
                "every existing route and feature.")}
            try:
                retried = _request_part(model, prompt, payload, require_app=False,
                    reasoning=part_reasoning)
            except (RuntimeError, ValueError, KeyError, TypeError, AttributeError):
                retried = None
            if retried and not _shell_rewrite(retried, bool(all_files)):
                files = retried
            else:
                failed.append(leaf_ids)
                console.show(
                    f"Ultra-fast | Part {part}/{total} skipped to preserve the "
                    "application structure", "The shell rewrite was rejected twice.")
                continue
        files, split_page = _page_guard(model, prompt, payload, files, all_files,
            part, total, part_reasoning, console)
        if split_page:
            stability["page_guard_splits"] += 1
            smaller = _split_group(leaf_ids)
            if smaller:
                queue = smaller + queue
                console.show(f"Ultra-fast | Part {part}/{total} duplicated a "
                    f"destination; split into {len(smaller)} smaller groups",
                    ", ".join(", ".join(group) for group in smaller))
            else:
                failed.append(leaf_ids)
                console.show(f"Ultra-fast | Part {part}/{total} skipped after "
                    "duplicating a destination", "A single leaf cannot split.")
            continue
        _write(files, output)
        all_files.update(files)
        if branch_files:
            for path in files:
                owners.setdefault(path, set()).update(group_branch)
        if part == 1:
            stability["first_part_files"] = len(files)
        failures = 0
        completed.append(leaf_ids)
        # Carry source-visible defects into the next part instead of paying for a
        # repair call or discovering them only when the hidden suite runs.
        known_issues = _static_findings(all_files, requirements)
        if known_issues:
            console.show(f"Ultra-fast | Part {part}/{total} static findings",
                "\n".join(known_issues))
        console.show(f"Ultra-fast | Generated {len(files)} files in part {part}/{total}",
            "\n".join(sorted(files)))
        build = _repair(model, output, arc_dir, all_files, part_yaml, part, total, console)
        if build["returncode"]:
            failed.append(leaf_ids)
        save_json(arc_dir / "ultra_fast.json", {"status": "PARTIAL" if failed else "RUNNING",
            "mode": "chunked", "parts": completed, "failed_parts": failed,
            "skipped_parts": skipped, "part": part, "total": total,
            "attempts": attempts, "aborted": aborted, "files": sorted(all_files),
            "failure": None if not build["returncode"] else build["output"][-8000:]})
    final = _build(output)
    if final["returncode"]:
        # A chunk-local repair can miss an error introduced by a later chunk.
        # Give the complete application one final repair before failing the pass.
        console.show("Ultra-fast | Final build failed; attempting one repair",
            final["output"][-4000:])
        final = _repair(model, output, arc_dir, all_files, requirements,
            total, total, console)
    if final["returncode"]:
        raise ValueError("Ultra-fast generation did not produce a building application")
    stability["failed_groups"] = len(failed)
    stability["skipped_groups"] = len(skipped)
    console.show("Ultra-fast | Stability",
        f"planned {stability['planned_groups']} groups, {stability['parts']} parts, "
        f"timeouts {stability['timeouts']}, retries {stability['retries']}, "
        f"splits {stability['splits']}, rewrites {stability['shell_rewrites']}, "
        f"first part {stability['first_part_files']} files")
    report = _chunk_report(completed, failed, skipped, total, aborted, all_files,
        stability, requirements)
    # Advisory for now: the role probe still mixes in legitimate repeats of one
    # name on several screens, so it is reported and not yet sent to the model.
    if _flag("ULTRA_FAST_PROBES"):
        report["role_findings"] = _role_findings(all_files, requirements)
        report["region_findings"] = _region_findings(all_files, requirements, limit=12)
    save_json(arc_dir / "ultra_fast.json", report)
    return report


def _chunk_report(completed, failed, skipped, total, aborted, files, stability=None,
        requirements=None):
    """A building application is not a complete one.

    The time or attempt budget can stop the queue early; unfinished groups must
    be reported instead of a GREEN status that hides the missing requirements.
    Stability counters travel with the report so two runs of the same demands
    can be compared on what the pipeline did, not only on how they scored.
    """
    return {"status": "PARTIAL" if (failed or skipped) else "GREEN",
        "mode": "chunked", "parts": completed, "failed_parts": failed,
        "skipped_parts": skipped, "total_parts": total, "aborted": aborted,
        "files": sorted(files), "duplicate_pages": _duplicate_pages(files),
        "duplicate_controls": _duplicate_controls(files),
        "static_findings": _static_findings(files, requirements),
        "stability": stability or {}}


def _required_placeholders(text):
    """Names explicitly declared as textboxes/searchboxes; tests may query them by placeholder."""
    names = set()
    for match in re.finditer(r'"([^"]{1,120})"\s*\(\s*role\s*=\s*(?:textbox|searchbox)\s*\)',
            text, re.IGNORECASE):
        name = match.group(1).strip()
        if name and "{" not in name and "}" not in name:
            names.add(name)
    return sorted(names)


_SEED_LINE = re.compile(r"^\s*-\s*([A-Za-z][\w /-]{0,60}):\s*(\{.*\})\s*$", re.M)


def _account_entries(value):
    """Normalise the account shapes used by seed-prerequisite blocks.

    Supported shapes:
    - ``{"user": {"email": ...}}`` (a map of identity to account),
    - ``{"accounts": [{...}], "specific_identity": {"user": {...}}}``
      (12306; the second map carries passport and mobile values),
    - a bare list of account objects.
    """
    entries = []
    if isinstance(value, list):
        entries = [item for item in value if isinstance(item, dict)]
    elif isinstance(value, dict):
        listed = value.get("accounts")
        if isinstance(listed, list):
            identities = value.get("specific_identity")
            for item in listed:
                if not isinstance(item, dict):
                    continue
                merged = dict(item)
                if isinstance(identities, dict):
                    key = merged.get("username") or merged.get("email")
                    extra = identities.get(key)
                    if isinstance(extra, dict):
                        merged.update(extra)
                entries.append(merged)
        else:
            entries = [item for item in value.values()
                if isinstance(item, dict) and (item.get("email") or item.get("username"))]
    return entries


def _seed_accounts(text):
    """Collect every literal account declared in a seed-prerequisite block.

    Requirements list accounts as one-line JSON, either as a map of identity to
    account or as a list with a separate identity map. The model reliably
    invents or renames these unless the exact list travels with the generation
    payload; omitted accounts make every scenario that signs in as them time out.
    Additional fields (passport, mobile, gender, passenger_type) are preserved
    because booking flows address passengers by them.
    """
    accounts = {}
    for match in _SEED_LINE.finditer(text):
        label = match.group(1).lower()
        if not any(word in label for word in ("account", "customer", "user")):
            continue
        try:
            value = json.loads(match.group(2))
        except ValueError:
            continue
        for entry in _account_entries(value):
            email = entry.get("email")
            if not email:
                username = entry.get("username")
                if not username:
                    continue
                email = f"{username}@example.com"
            email = str(email)
            account = accounts.setdefault(email, {"email": email})
            for field in ("password", "display_name", "reputation", "verified",
                    "username", "passport", "mobile", "gender", "passenger_type"):
                if field in entry and field not in account:
                    account[field] = entry[field]
            account.setdefault("password", "Password123!")
            account.setdefault("reputation", 100)
            account.setdefault("verified", True)
    return [accounts[email] for email in sorted(accounts)]


def _seed_gaps(output, accounts):
    """Return accounts missing from the generated sources or using a wrong name.

    Applications often store a compact list of email locals and build addresses
    with a template such as ``${local}@example.com``. Literal-email matching would
    report every such account as missing, so accept a local part that appears as
    a string literal. Display names and passwords must still appear literally
    somewhere in the sources.
    """
    if not accounts:
        return []
    root = output / "frontend/src"
    if not root.is_dir():
        return list(accounts)
    source = "\n".join(read_source(path) for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix in {".ts", ".tsx"})
    literals = {first or second for first, second in
        re.findall(r"'([^'\n]*)'|\"([^\"\n]*)\"", source)}
    gaps = []
    for account in accounts:
        email = account["email"]
        local, _, domain = email.partition("@")
        present = email in source or (local in literals and f"@{domain}" in source)
        if not present:
            gaps.append({"email": email, "reason": "missing"})
            continue
        display_name = account.get("display_name")
        if display_name and display_name not in literals:
            gaps.append({"email": email, "reason": "display_name",
                "expected": display_name})
        elif account["password"] not in literals:
            gaps.append({"email": email, "reason": "password",
                "expected": account["password"]})
    return gaps


_ROLE_CONTRACT_RE = re.compile(r'"([^"]{1,160})"\s*\(\s*role\s*=\s*([a-zA-Z]+)\s*\)')
# Every explicitly annotated role participates. The list is scoped to the
# chunk's own four leaves, so a large task does not receive hundreds of
# unrelated labels in every request.
_CONTRACT_ROLES = {
    "button", "link", "textbox", "searchbox", "combobox", "checkbox", "radio",
    "radiogroup", "tab", "tablist", "tabpanel", "menu", "menubar", "menuitem",
    "region", "status", "dialog", "navigation", "table", "row", "listitem",
    "article", "group", "alert", "heading", "spinbutton", "timer",
    "progressbar", "img",
}


SINGLE_RETRY = """

MODULAR RETRY: The previous response came back as one monolithic file and did
not build. Return the application again as a small file map: App.tsx for the
router plus one file per page under frontend/src/pages and one per shared
component under frontend/src/components. Keep every feature, label and role
from requirements_yaml.
"""

PLAN_RULE = """

PLAN: plan lists the files, routes and shared entries this run follows. Use the
planned paths and route names; extend the plan only when a requirement needs a
file it does not list. Every route the requirements name must appear in the
plan and stay reachable.

"""


_PLAN_LABEL = re.compile(r"page:\s*([a-z][a-z0-9_]*)")


def _plan_skeleton(requirements, limit=40):
    """A plan with no model call: one page per ``page:`` label in the pack.

    Measured 2026-12-01: the plans the model wrote itself were exactly the
    pack's own page labels turned into files and routes (home -> "/",
    train_results -> "/train-results"). Deriving the same map by rule keeps
    every part on one stable prefix and saves the planning call, while the
    labels come from the benchmark's own page metadata rather than guessing.
    """
    text = requirements if isinstance(requirements, str) else yaml.safe_dump(
        requirements, sort_keys=False, allow_unicode=True)
    labels = []
    for label in _PLAN_LABEL.findall(text):
        if label not in labels:
            labels.append(label)
    if not labels:
        return None
    files = [{"path": "frontend/src/App.tsx", "purpose": "router and shared layout"}]
    routes = []
    for label in labels[:limit]:
        name = "".join(part.capitalize() for part in label.split("_"))
        path = f"frontend/src/pages/{name}.tsx"
        files.append({"path": path, "purpose": f"{label} page"})
        routes.append({"path": "/" if label == "home" else "/" + label.replace("_", "-"),
            "page": path})
    entries = [entry["name"] for entry in _critical_entries(requirements)]
    return {"files": files, "routes": routes, "shared_entries": entries}


_GATED_VERB = re.compile(
    r"\b(?:reveal|display|show|open|offer|contain|provide|expand|collapse|expose)\w*\b",
    re.I)
_TRIGGER_ROLES = {"link", "button", "menuitem", "tab", "combobox", "searchbox"}
_TARGET_ROLES = {"link", "button", "menuitem", "tab", "tablist", "region",
    "navigation"}


def _gated_groups(requirements, limit=12):
    """Trigger controls whose activation reveals other named controls.

    A dropdown, menu or collapsible section hides several destinations behind
    one trigger; when the trigger or its panel is wrong, every feature behind
    it is unreachable - measured 2026-11-29 on 12306, the personal-center menu
    was named in every scenario but its child links never rendered together.
    The requirement states the relationship explicitly ("Hovering
    \"CLOTHES\"(role=link) reveals \"Men\"(role=link) and \"Women\"(role=link)"),
    so the group is derivable by rule.
    """
    groups, seen = [], set()
    for sentence in re.split(r"(?<=[.;])\s*", requirements or ""):
        declared = [(" ".join(m.group(1).split()), m.group(2).lower(),
            m.start(), m.end()) for m in _ROLE_DECL.finditer(sentence)]
        if len(declared) < 2:
            continue
        for verb in _GATED_VERB.finditer(sentence):
            triggers = [item for item in declared
                if item[3] <= verb.start() and item[1] in _TRIGGER_ROLES]
            if not triggers:
                continue
            trigger = triggers[-1]
            targets = [item for item in declared
                if item[2] >= verb.end() and item[1] in _TARGET_ROLES
                and not any(char in item[0] for char in "<>{}")]
            if not targets:
                continue
            key = (trigger[0], tuple(item[0] for item in targets))
            if key in seen:
                continue
            seen.add(key)
            groups.append({"trigger": {"name": trigger[0], "role": trigger[1]},
                "targets": [{"name": item[0], "role": item[1]} for item in targets]})
    return groups[:limit]


def _gated_findings(files, groups):
    """(missing, advisory) for trigger/revealed controls of gated groups."""
    text = "\n".join(files.values())
    missing, advisory = [], []

    def check(item, kind, group):
        name = item["name"]
        base = {"name": name, "role": item["role"], "kind": kind,
            "trigger": group["trigger"]["name"]}
        if name not in text and not _dynamic_entry(files, name):
            missing.append(base)
            return
        rendered = set()
        for body in files.values():
            rendered |= _render_roles(body, name)
        if item["role"] not in rendered:
            advisory.append({**base, "rendered": sorted(rendered)})

    for group in groups:
        check(group["trigger"], "trigger", group)
        for target in group["targets"]:
            check(target, "target", group)
    return missing, advisory


def _critical_entries(requirements, limit=12, minimum=3, tree=None):
    """Names the most requirement leaves depend on: the shared entries.

    A requirement pack names a control in every scenario that crosses it ("Cart",
    "Global navigation", "Personal center menu"). Counting the leaves that name
    each role-declared control approximates the in-degree of that control in the
    requirement graph without parsing every sentence: a name used by three or
    more leaves is a shared entry point, and getting it wrong breaks all of them.
    """
    if tree is None:
        try:
            tree = RequirementTree(requirements if isinstance(requirements, dict)
                else yaml.safe_load(requirements))
        except (yaml.YAMLError, TypeError, ValueError, KeyError, AttributeError):
            return []
    mentions = {}
    roles = {}
    for rid in tree.leaves:
        record = tree.requirements.get(rid) or {}
        text = " ".join((str(record.get("name", "")),
            str(record.get("description", "")), tree.concatenated_steps(rid)))
        named = set()
        for name, role in _ROLE_DECL.findall(text):
            name = " ".join(name.split())
            if len(name) < 3 or any(char in name for char in "<>{}"):
                continue
            named.add(name)
            roles.setdefault(name, set()).add(role.lower())
        for name in named:
            mentions[name] = mentions.get(name, 0) + 1
    entry_roles = {"link", "navigation", "searchbox", "tab", "tablist",
        "combobox", "region"}
    entries = [{"name": name, "leaves": count, "role": role}
        for name, count in mentions.items()
        if count >= minimum and len(roles[name]) == 1
        for role in roles[name] if role in entry_roles]
    entries.sort(key=lambda entry: (-entry["leaves"], entry["name"]))
    return entries[:limit]


def _role_contracts(text):
    """Collect exact accessible names the requirement assigns to explicit roles."""
    contracts = {}
    for label, role in _ROLE_CONTRACT_RE.findall(text):
        role = role.lower()
        label = " ".join(label.split())
        if role not in _CONTRACT_ROLES or not label:
            continue
        contracts.setdefault(role, set()).add(label)
    return {role: sorted(labels) for role, labels in sorted(contracts.items())}


def role_contracts_enabled() -> bool:
    """Role-contract injection is opt-in: it helped StackOverflow but regressed
    large monolithic tasks (12306, Ctrip, PrestaShop) in the v26 comparison."""
    return os.getenv("ULTRA_FAST_ROLE_CONTRACTS", "0").strip().lower() not in {
        "", "0", "false", "no", "off"}


SHARED_STATE_PHRASES = ("browser context", "independent browser",
    "browser session")


def _shared_state(requirements):
    """True when scenarios start users in a fresh browser session.

    Sheet says "new/later browser session" and GitHub says "fresh
    unauthenticated browser session"; the old trigger only matched "browser
    context"/"independent browser", so neither competition pack ever received
    the server-state rule. A local Sheet build then lost A1 in a new context
    (docs/RUN-ANALYSIS.md).
    """
    text = (requirements or "").lower()
    return any(phrase in text for phrase in SHARED_STATE_PHRASES)


FORMULA_PHRASES = ("spreadsheet", "workbook", "worksheet", "formula bar")


def _feature_checklist(requirements, low=8, high=60):
    """Names of the feature-level nodes, for the refine audit.

    Sheet scores track implemented features almost exactly (2 features -> 6,
    4 -> 36, 5 -> 43, 6 -> 52 out of 100). Pack trees differ: Sheet and GitHub
    keep names at depth 3, SO/PS/Ctrip at depth 2, 12306 spans four levels. Take
    the deepest level whose size looks like a feature list, so the audit gets
    24 names for Sheet and 52 for SO instead of a module summary.
    """
    try:
        tree = yaml.safe_load(requirements) or {}
    except (yaml.YAMLError, TypeError):
        return []
    levels = {}

    def walk(node, level):
        if not isinstance(node, dict):
            return
        if node.get("name"):
            levels.setdefault(level, []).append(str(node["name"]).strip()[:120])
        for child in node.get("children") or []:
            walk(child, level + 1)

    walk(tree, 0)
    for level in sorted(levels, reverse=True):
        names = levels[level]
        if low <= len(names) <= high:
            return names
    return []


def _formula_pack(requirements):
    """True only for packs that actually ask for spreadsheet formulas.

    v54 sent the formula rule to every task; three StackOverflow samples fell to
    36/10/29 while v53 (same code without the rule) held 53 (docs/RUN-ANALYSIS.md).
    The rule is useful for Sheet and noise elsewhere, so it is triggered by pack
    vocabulary. Only the Sheet pack matches these phrases.
    """
    text = (requirements or "").lower()
    return any(phrase in text for phrase in FORMULA_PHRASES)

COMPETITION_PHRASES = ("pull request", "repository")


def _competition_pack(requirements):
    """True for the arc-bench-web competition packs (Sheet, GitHub)."""
    text = (requirements or "").lower()
    return _formula_pack(text) or any(p in text for p in COMPETITION_PHRASES)


def _github_pack(requirements):
    return any(p in (requirements or "").lower() for p in COMPETITION_PHRASES)


def _rules_v2(requirements):
    """RULES_V2 on by flag; withheld from GitHub only (M2 split).

    GitHub with the block off scored 44/100 (best-tied); Sheet without it drew
    6, 36 and 6 with 2, 4 and 2 features while the on-group reached 6 features
    and 52 points, so Sheet keeps the block.
    """
    return _flag("ULTRA_FAST_RULES_V2") and not _github_pack(requirements)


def _flag(name, default="1"):
    """Environment switch for one experiment, on unless explicitly disabled."""
    return os.getenv(name, default).strip().lower() not in {"0", "false", "no", "off"}


def _instructions(contracts, shared=False, formula=False, v2=None, override=False):
    if v2 is None:
        v2 = _flag("ULTRA_FAST_RULES_V2")
    return (INSTRUCTIONS + (RULES_V2 if v2 else "")
        + (ROLE_CONTRACT_RULE if contracts else "")
        + (SHARED_STATE_OVERRIDE if (shared and override) else "")
        + (SHARED_STATE_RULE if shared else "")
        + (FORMULA_RULE if formula else ""))


def _refine_prompt(contracts, shared=False, formula=False, v2=None, checklist=False,
        override=False):
    if v2 is None:
        v2 = _flag("ULTRA_FAST_RULES_V2")
    return (INSTRUCTIONS + (RULES_V2 if v2 else "")
        + (ROLE_CONTRACT_RULE if contracts else "")
        + (SHARED_STATE_OVERRIDE if (shared and override) else "")
        + (SHARED_STATE_RULE if shared else "")
        + (FORMULA_RULE if formula else "")
        + (FEATURE_CHECKLIST_RULE if checklist else "") + REFINE_RULES
        + (ROLE_CONTRACT_REFINE_RULE if contracts else ""))


def _source_files(output):
    root = output / "frontend/src"
    if not root.is_dir():
        return {}
    return {path.relative_to(output).as_posix(): read_source(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix in {".ts", ".tsx", ".css"}}


def _new_findings(before, after):
    """Static defects the refine pass introduced, ignoring the ones it fixed."""
    return sorted(set(after) - set(before))


_QUOTED_LITERAL = re.compile(r'"([^"\n]{2,60})"')


def _requirement_tokens(tree):
    """Concrete literals the requirement leaves name, normalized for lookup.

    Requirement packs quote every label, placeholder and product name the
    evaluator will look up ("Sign in", "Global navigation"). Whether those
    literals survive in the sources is deterministic and independent of how a
    file was refactored, so it can state objectively that a refine pass deleted
    implemented behaviour. JSON keys and identifiers ("regular_price") are not
    user-visible text and are skipped.
    """
    parts = []
    for rid in tree.leaves:
        record = tree.requirements.get(rid) or {}
        parts.append(str(record.get("name", "")))
        parts.append(str(record.get("description", "")))
        parts.append(tree.concatenated_steps(rid))
    tokens = set()
    for literal in _QUOTED_LITERAL.findall("\n".join(parts)):
        literal = " ".join(literal.split())
        if len(literal) < 3 or not any(char.isalpha() for char in literal):
            continue
        if re.fullmatch(r"[a-z_]+", literal):
            continue
        # Quoted text next to an unquoted JSON value ("key": false) is not a label.
        if any(char in literal for char in "{}<>\\/`") or "(role=" in literal:
            continue
        if literal[0] in ":,;" or literal[-1] in ":,;":
            continue
        tokens.add(literal.casefold())
    return tokens


def _flattened_source(files):
    """All source text on one line, so a literal split across JSX lines matches."""
    return " ".join(re.sub(r"\s+", " ", text) for text in files.values()).casefold()


def _coverage_retreat(tokens, before, after):
    """Tokens the refine dropped, tokens it added, and whether that is a retreat.

    A pass that renames one label loses and gains one token: no signal. Only a
    clear net loss (at least five literals and one percent of all literals)
    counts against keeping the pass, so a stray rewording cannot revert it.
    """
    before_text = _flattened_source(before)
    after_text = _flattened_source(after)
    lost = sorted(token for token in tokens
        if token in before_text and token not in after_text)
    gained = sorted(token for token in tokens
        if token not in before_text and token in after_text)
    threshold = max(5, len(tokens) // 100 + 1)
    return lost, gained, len(lost) >= threshold and len(lost) > len(gained)


def _restore_app(output, existing, files):
    """Put the pre-refine sources back and drop files the refine created."""
    for path, content in existing.items():
        save_text(output / path, content)
    for path in set(files) - set(existing):
        (output / path).unlink(missing_ok=True)
    _build(output)


def refine_application(model, requirements, output, arc_dir, console):
    """One completeness pass over a building application; keep the base on failure.

    Refine is a second full-application sample: on PS it rewrote 2-14 files and
    changed the score in both directions. A build that still compiles is not
    proof of improvement. Two gates judge the pass; both compare the refined
    sources with the base, never the pass with an ideal:

    * ULTRA_FAST_REFINE_COVERAGE (on): revert when the refined sources stop
      naming literals the requirements quote, a deterministic content-loss
      signal.
    * ULTRA_FAST_REFINE_GUARD (off): revert on new static findings. Off by
      default because a single duplicate heading reverted a 12-file refine on
      SO (32/66), so findings stay advisory (see docs/SELF-TESTS-FEASIBILITY.md).
    """
    existing = _source_files(output)
    before = _static_findings(existing, requirements)
    contracts = _role_contracts(requirements) if role_contracts_enabled() else {}
    payload = _payload({"requirements_yaml": requirements, "existing_files": existing,
        "existing_pages": _page_headings(existing),
        "existing_controls": _control_labels(existing),
        "known_issues": before,
        "file_contract": _contract(),
        "required_placeholders": _required_placeholders(requirements),
        "feature_checklist": (_feature_checklist(requirements)
            if _competition_pack(requirements) else []),
        "seed_accounts": _seed_accounts(requirements),
        "role_contracts": contracts})
    previous_timeout = os.environ.get("FAST_MODEL_TIMEOUT_SECONDS")
    os.environ["FAST_MODEL_TIMEOUT_SECONDS"] = str(
        max(int(previous_timeout or 0), 600))
    try:
        files = _request_part(model,
            _refine_prompt(contracts, _shared_state(requirements),
                _formula_pack(requirements), _rules_v2(requirements),
                _competition_pack(requirements), _competition_pack(requirements)),
            payload, require_app=False)
    except (RuntimeError, ValueError, KeyError, TypeError, AttributeError) as error:
        console.show("Ultra-fast | Refine unavailable; keeping base app", str(error)[:1000])
        return {"status": "SKIPPED", "error": str(error)[:1000]}
    finally:
        if previous_timeout is None:
            os.environ.pop("FAST_MODEL_TIMEOUT_SECONDS", None)
        else:
            os.environ["FAST_MODEL_TIMEOUT_SECONDS"] = previous_timeout
    if not files:
        return {"status": "SKIPPED", "reason": "no files returned"}
    _write(files, output)
    console.show(f"Ultra-fast | Refine changed {len(files)} files",
        "\n".join(sorted(files)))
    merged = {**existing, **files}
    build = _repair(model, output, arc_dir, merged, requirements, 1, 1, console)
    if build["returncode"]:
        # A refine pass must never leave a broken application behind.
        _restore_app(output, existing, files)
        console.show("Ultra-fast | Refine reverted", build["output"][-3000:])
        return {"status": "REVERTED", "error": build["output"][-8000:]}
    coverage = {"tokens": 0, "lost": 0, "gained": 0}
    retreat = False
    if _flag("ULTRA_FAST_REFINE_COVERAGE"):
        try:
            tokens = _requirement_tokens(RequirementTree(yaml.safe_load(requirements)))
        except (yaml.YAMLError, TypeError, ValueError, KeyError, AttributeError):
            tokens = set()
        if tokens:
            lost, gained, retreat = _coverage_retreat(tokens, existing, merged)
            coverage = {"tokens": len(tokens), "lost": len(lost),
                "gained": len(gained), "lost_samples": lost[:8]}
    if retreat:
        _restore_app(output, existing, files)
        console.show("Ultra-fast | Refine reverted",
            f"It dropped {coverage['lost']} required literals and added "
            f"{coverage['gained']}:\n" + "\n".join(coverage["lost_samples"]))
        return {"status": "REVERTED", "reason": "requirement coverage regressed",
            "coverage": coverage}
    introduced = _new_findings(before, _static_findings(merged, requirements))
    # Off by default: a single duplicate heading reverted a 12-file refine on SO
    # (32/66), and the same rule reverted another 14-file pass (16/66), while
    # kept refines scored 53-57. Static findings cannot tell whether a pass made
    # the application better, so they stay advisory until a real quality signal
    # exists (see docs/SELF-TESTS-FEASIBILITY.md).
    if introduced and _flag("ULTRA_FAST_REFINE_GUARD", "0"):
        _restore_app(output, existing, files)
        console.show("Ultra-fast | Refine reverted",
            "It introduced static defects the base did not have:\n" + "\n".join(introduced[:8]))
        return {"status": "REVERTED", "reason": "static findings worsened",
            "new_findings": introduced[:8]}
    feature_fill = None
    if _flag("ULTRA_FAST_FEATURE_FILL", "0") and _competition_pack(requirements):
        gaps = _feature_gaps_from_sources(requirements, merged)
        console.show("Ultra-fast | Feature audit",
            f"{len(gaps)} features missing quoted controls"
            + (": " + ", ".join(gap["feature"] for gap in gaps[:8]) if gaps else ""))
        if gaps:
            fill = _fill_features(model, requirements, output, merged, gaps, console)
            feature_fill = {"status": fill.get("status"), "gaps": gaps,
                "files": fill.get("files", [])}
            if fill.get("status") == "FILLED":
                merged = {**merged, **{path: (output / path).read_text(encoding="utf-8")
                    for path in fill.get("files", []) if (output / path).is_file()}}
        else:
            feature_fill = {"status": "COMPLETE"}
    result = {"status": "GREEN", "changed": sorted(files), "coverage": coverage}
    if feature_fill:
        result["feature_fill"] = feature_fill
    return result


FEATURE_AUDIT_PROMPT = """Audit the application against feature_checklist.
Return exactly one JSON object:
{"missing": [{"feature": "<name copied from feature_checklist>", "why": "<short>"}]}
Include a feature only when no page, section, control, dialog or handler
implements it at all. A partial implementation still counts as present; this
audit is about missing deliverables. Return {"missing": []} when every feature
is present."""

FEATURE_FILL_SUFFIX = """

FEATURE FILL: missing_features lists features whose quoted controls or messages
do not appear in existing_files. Each entry gives the feature name and the
missing literals. Implement every missing item in this response (the exact
control, dialog, menu command or message text), and return complete contents of
every file you change or add. Preserve all existing routes, controls and
behaviour; do not remove, rename or restructure anything that already works."""


_QUOTED = re.compile('"([^"]{3,60})"')
_TEXTY = re.compile("[A-Za-z][A-Za-z0-9 /&:,.() -]{2,}")


def _feature_evidence(requirements, depth=3, limit=40):
    """(feature name, its requirement text) pairs for the deepest feature level."""
    try:
        tree = yaml.safe_load(requirements) or {}
    except (yaml.YAMLError, TypeError):
        return []
    levels = {}

    def text_of(node):
        parts = []
        for key in ("description", "scenarios", "steps"):
            value = node.get(key)
            if isinstance(value, dict):
                value = value.get("text") or ""
            if isinstance(value, list):
                value = " ".join(str(v) for v in value)
            if isinstance(value, str):
                parts.append(value)
        return " ".join(parts)

    def walk(node, level, trail, pending):
        if not isinstance(node, dict):
            return
        name = node.get("name")
        if name:
            pending = {"name": str(name), "text": text_of(node)}
            levels.setdefault(level, []).append(pending)
        for child in node.get("children") or []:
            walk(child, level + 1, trail, pending)

    root = {"name": "root", "children": list(tree.get("children") or [])}
    walk(tree, 0, [], None)
    for level in sorted(levels, reverse=True):
        items = levels[level]
        if 8 <= len(items) <= 40:
            return [(item["name"], item["text"]) for item in items]
    return []


def _feature_literals(text, limit=12):
    seen, out = set(), []
    for literal in _QUOTED.findall(text or ""):
        literal = literal.strip()
        if len(literal) < 3 or literal.lower() in seen:
            continue
        if not _TEXTY.fullmatch(literal):
            continue
        seen.add(literal.lower())
        out.append(literal)
        if len(out) >= limit:
            break
    return out


def _feature_gaps_from_sources(requirements, files, limit=8):
    """Features whose quoted controls or messages are absent from the sources.

    The model audit overclaimed completeness on v63: every domain had some
    control, so it reported no gaps while 4/24 features passed. Quoted literals
    from each feature's own requirement text give an objective test.
    """
    sources = " ".join(files.values()).lower()
    gaps = []
    for name, text in _feature_evidence(requirements):
        missing = [literal for literal in _feature_literals(text)
            if literal.lower() not in sources]
        if missing:
            gaps.append({"feature": name, "missing": missing[:8]})
        if len(gaps) >= limit:
            break
    return gaps


def _feature_gaps(model, requirements, files, limit=8):
    """Feature names from the checklist that the audit says are missing."""
    checklist = _feature_checklist(requirements)
    if not checklist:
        return []
    payload = _payload({"requirements_yaml": requirements,
        "feature_checklist": checklist, "existing_files": files})
    try:
        response = model.generate_json(FEATURE_AUDIT_PROMPT, payload, temperature=0.0)
    except (RuntimeError, ValueError, KeyError, TypeError, AttributeError):
        return []
    items = response.get("missing") if isinstance(response, dict) else None
    known = {name.lower() for name in checklist}
    gaps = []
    for item in items or []:
        name = item.get("feature") if isinstance(item, dict) else item
        if isinstance(name, str) and name.strip() and name.strip().lower() in known:
            gaps.append(name.strip()[:140])
    return gaps[:limit]


def _fill_features(model, requirements, output, files, gaps, console):
    """One targeted call for the audited gaps; keep the base on failure."""
    contracts = _role_contracts(requirements) if role_contracts_enabled() else {}
    payload = _payload({"requirements_yaml": requirements, "existing_files": files,
        "missing_features": gaps, "file_contract": _contract(),
        "existing_pages": _page_headings(files),
        "existing_controls": _control_labels(files)})
    previous_timeout = os.environ.get("FAST_MODEL_TIMEOUT_SECONDS")
    os.environ["FAST_MODEL_TIMEOUT_SECONDS"] = str(max(int(previous_timeout or 0), 600))
    try:
        additions = _request_part(model,
            _instructions(contracts, _shared_state(requirements),
                _formula_pack(requirements), _rules_v2(requirements),
                _competition_pack(requirements)) + FEATURE_FILL_SUFFIX,
            payload, require_app=False)
    except (RuntimeError, ValueError, KeyError, TypeError, AttributeError) as error:
        return {"status": "SKIPPED", "error": str(error)[:600]}
    finally:
        if previous_timeout is None:
            os.environ.pop("FAST_MODEL_TIMEOUT_SECONDS", None)
        else:
            os.environ["FAST_MODEL_TIMEOUT_SECONDS"] = previous_timeout
    if not additions:
        return {"status": "SKIPPED", "reason": "no files returned"}
    _write(additions, output)
    merged = {**files, **additions}
    build = _build(output)
    if build["returncode"]:
        _restore_app(output, files, additions)
        console.show("Ultra-fast | Feature fill reverted", build["output"][-1200:])
        return {"status": "REVERTED", "error": build["output"][-1500:]}
    console.show(f"Ultra-fast | Feature fill added {len(additions)} files",
        chr(10).join(sorted(additions)))
    return {"status": "FILLED", "files": sorted(additions)}


AUDIT_SUFFIX = """

GAP AUDIT: The application already builds and every planned part was generated.
Compare requirements_yaml with implemented_files, whose values are the symbols
each current file declares. List only requirement ids whose behaviour is clearly
absent from those sources. Return exactly {"gaps": ["<requirement id>", ...]};
return an empty list when every requirement is represented. Do not list a
requirement merely because a symbol is named differently.
"""


def _gap_audit(model, requirements, output, console):
    """Return requirement ids that look unimplemented, or None when unknown."""
    sources = _source_files(output)
    index = {path: _declarations(text) for path, text in sources.items()}
    payload = _payload({"requirements_yaml": requirements, "implemented_files": index,
        "file_contract": _contract()})
    try:
        answer = model.generate_json(
            _instructions({}, _shared_state(requirements),
                _formula_pack(requirements), _rules_v2(requirements),
                _competition_pack(requirements)) + AUDIT_SUFFIX,
            payload, temperature=0.0, reasoning="low")
    except (RuntimeError, ValueError, KeyError, TypeError, AttributeError) as error:
        console.show("Ultra-fast | Gap audit unavailable", str(error)[:400])
        return None
    gaps = answer.get("gaps") if isinstance(answer, dict) else None
    if not isinstance(gaps, list):
        return None
    return [str(gap).strip() for gap in gaps if str(gap).strip()]


def _audit_says_complete(report, gaps):
    """True only for a clean, fully generated pass whose audit found no gap."""
    return (gaps == [] and not report.get("failed_parts")
        and not report.get("skipped_parts"))


_DYNAMIC_LABEL = re.compile(
    r"aria-[Ll]abel\s*=\s*\{\s*(`[^`]*`|'[^']*'|\"[^\"]*\"|[^}]*)\}", re.S)


def _dynamic_entry(files, name):
    """True when an aria-label expression can render this name at runtime.

    Measured 2026-12-01 (SO): every build renders the answer region as
    aria-label={'Answer by ' + author}, so the literal "Answer by Helpful User"
    never appears in source while the built page exposes it. Treating that as a
    missing entry spent a repair call on a control that already worked.
    """
    needle = name.lower()
    for text in files.values():
        for match in _DYNAMIC_LABEL.finditer(text):
            expression = match.group(1)
            literals = re.findall(r"['\"]([^'\"]{3,})['\"]", expression)
            # A template literal keeps its static prefix before ${...}; that
            # prefix is what a runtime label starts with.
            literals += [part.split("${")[0] for part in
                re.findall(r"`([^`]{3,})`", expression)]
            for literal in literals:
                literal = " ".join(literal.split()).lower()
                if literal and (literal in needle or needle in literal):
                    return True
    return False


def _maybe_refine(model, requirements, output, arc_dir, console, report, leaf_count):
    if report.get("aborted"):
        report["refine"] = {"status": "SKIPPED", "reason": "upstream failures"}
        save_json(arc_dir / "ultra_fast.json", report)
        return report
    enabled = os.getenv("ULTRA_FAST_REFINE", "1").strip().lower() not in {"0", "false", "no", "off"}
    # PARTIAL means the budget stopped the queue early; the refine pass is the
    # only remaining chance to implement those requirement groups.
    if not enabled or leaf_count <= 8 or report.get("status") not in {"GREEN", "PARTIAL"}:
        return report
    # Experimental and off by default. Measured 2026-11-25: on a PrestaShop
    # build generated without refine the audit reported zero gaps, yet refine is
    # worth 41 of 86 tests there (cart 0/7 → 6/7, checkout 0/13 → 13/13).
    # Symbol names do not prove behaviour, so skipping refine on an audit pass
    # is unsafe until a behaviour-level audit exists.
    if os.getenv("ULTRA_FAST_REFINE_AUDIT", "0").strip().lower() not in {"0", "false", "no", "off"} \
            and report.get("status") == "GREEN":
        gaps = _gap_audit(model, requirements, output, console)
        report["refine_audit"] = {"gaps": gaps[:20], "count": len(gaps)} if gaps is not None \
            else {"status": "UNAVAILABLE"}
        if _audit_says_complete(report, gaps):
            console.show("Ultra-fast | Refine skipped",
                "Gap audit found no missing requirement in a complete pass.")
            report["refine"] = {"status": "SKIPPED", "reason": "audit found no gaps"}
            save_json(arc_dir / "ultra_fast.json", report)
            return report
    result = refine_application(model, requirements, output, arc_dir, console)
    report["refine"] = result
    save_json(arc_dir / "ultra_fast.json", report)
    return report


def _maybe_seed_repair(model, requirements, output, arc_dir, console, report, accounts):
    """Restore any declared account the generated application dropped or renamed."""
    if not accounts or report.get("status") not in {"GREEN", "PARTIAL"}:
        return report
    gaps = _seed_gaps(output, accounts)
    if not gaps:
        report["seed_accounts"] = {"status": "COMPLETE", "count": len(accounts)}
        save_json(arc_dir / "ultra_fast.json", report)
        return report
    console.show("Ultra-fast | Seed accounts incomplete",
        f"{len(gaps)}/{len(accounts)} need repair: " + ", ".join(gap["email"] for gap in gaps[:8]))
    existing = _source_files(output)
    contracts = _role_contracts(requirements) if role_contracts_enabled() else {}
    payload = _payload({"requirements_yaml": requirements, "existing_files": existing,
        "file_contract": _contract(), "seed_accounts": accounts,
        "role_contracts": contracts, "missing_seed_accounts": gaps})
    try:
        files = _request_part(model,
            _instructions(contracts, _shared_state(requirements),
                _formula_pack(requirements), _rules_v2(requirements),
                _competition_pack(requirements)) + SEED_REPAIR_SUFFIX,
            payload, require_app=False)
    except (RuntimeError, ValueError, KeyError, TypeError, AttributeError) as error:
        report["seed_accounts"] = {"status": "SKIPPED", "gaps": gaps,
            "error": str(error)[:1000]}
        save_json(arc_dir / "ultra_fast.json", report)
        return report
    _write(files, output)
    build = _build(output)
    if build["returncode"]:
        for path, content in existing.items():
            save_text(output / path, content)
        for path in set(files) - set(existing):
            (output / path).unlink(missing_ok=True)
        _build(output)
        report["seed_accounts"] = {"status": "REVERTED", "gaps": gaps,
            "error": build["output"][-4000:]}
        console.show("Ultra-fast | Seed repair reverted", build["output"][-2000:])
    else:
        remaining = _seed_gaps(output, accounts)
        report["seed_accounts"] = {"status": "GREEN" if not remaining else "PARTIAL",
            "gaps": remaining, "changed": sorted(files)}
        console.show("Ultra-fast | Seed accounts repaired",
            f"{len(gaps) - len(remaining)} corrected, {len(remaining)} remaining")
    save_json(arc_dir / "ultra_fast.json", report)
    return report


def _resume_state(arc_dir, output, chunked):
    """Return (existing files, completed leaves) for an interrupted chunked pass.

    A reboot or a killed process used to throw away every generated group even
    though the files were already written and building. Resuming keeps them and
    regenerates only the groups that never finished.
    """
    disabled = {"0", "false", "no", "off"}
    if not chunked or os.getenv("ULTRA_FAST_RESUME", "1").strip().lower() in disabled:
        return {}, set()
    try:
        report = json.loads((arc_dir / "ultra_fast.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}, set()
    if report.get("mode") != "chunked" or report.get("status") not in {"RUNNING", "PARTIAL"}:
        return {}, set()
    done = {leaf for group in report.get("parts", []) or [] for leaf in group}
    files = _source_files(output)
    if not done or not files:
        return {}, set()
    return files, done


def compile_ultra_fast(input_dir: Path, arc_dir: Path, output_dir: Path, pause: bool = False) -> dict:
    """Prefer one complete response; fall back to 4-leaf continuation groups."""
    source = input_dir / "requirements.yaml"
    if not source.is_file():
        raise ValueError(f"Missing requirement document: {source}")
    output = arc_dir.parent.resolve()
    console = DemoConsole(pause)
    requirements = source.read_text(encoding="utf-8-sig")
    save_text(arc_dir / "requirements.yaml", requirements)
    root = yaml.safe_load(requirements)
    tree = RequirementTree(root)
    nodes = _node_index(root)
    # Under parallel task runs the upstream proxy is slower than its typical
    # single-run latency; local single runs at 300 s complete without failures.
    # Allow that headroom, and fall back to smaller groups on real timeouts.
    os.environ.setdefault("FAST_MODEL_TIMEOUT_SECONDS",
        os.getenv("ULTRA_FAST_MODEL_TIMEOUT_SECONDS", "420"))
    model = TextModel()
    accounts = _seed_accounts(requirements)
    contracts = _role_contracts(requirements) if role_contracts_enabled() else {}
    single_char_limit = int(os.getenv("ULTRA_FAST_SINGLE_CHARS", "60000"))
    files = {}
    if len(requirements) <= single_char_limit:
        report, files = _compile_single(model, requirements, output, arc_dir, console,
            accounts, contracts)
        if report is not None:
            report = _maybe_refine(model, requirements, output, arc_dir, console, report,
                len(tree.leaves))
            return _maybe_seed_repair(model, requirements, output, arc_dir, console,
                report, accounts)
        console.show("Ultra-fast | Switching to 4-leaf continuation groups",
            "The single response either timed out or did not build. Existing files are preserved.")
    else:
        console.show("Ultra-fast | Large requirements; using 4-leaf continuation groups",
            f"{len(tree.leaves)} leaves, {len(requirements):,} characters")
    existing, done = _resume_state(arc_dir, output, len(requirements) > single_char_limit)
    if done:
        console.show("Ultra-fast | Resuming interrupted chunked pass",
            f"{len(done)} requirement leaves already generated; "
            f"{len(existing)} existing files preserved.")
        files = existing
    report = _compile_chunked(model, root, tree, nodes, requirements, output, arc_dir, console,
        files, accounts, done)
    report = _maybe_refine(model, requirements, output, arc_dir, console, report,
        len(tree.leaves))
    return _maybe_seed_repair(model, requirements, output, arc_dir, console, report, accounts)


def should_ultra_fast(input_dir: Path) -> bool:
    """Fast and competition runs always use the one-shot compiler.

    Size no longer selects the staged pipeline: a pack above the old 100-leaf
    limit fell through to eleven design/test stages that cost more, run slower
    and are not what the platform evaluates.
    """
    del input_dir  # kept for the caller's signature
    return ultra_fast_mode(None)
