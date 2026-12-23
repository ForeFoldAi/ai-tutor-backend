"""Word-based lesson scenes: processes, cycles, food chains, sorting, comparing, and parts.

These cover most of Science and EVS (water cycle, digestion, photosynthesis, separation,
classification, physical vs chemical change, parts of a plant...). The planner gives the
labels; every label must be words from the step's own text, so the picture can never add
a fact the lesson does not teach. Anything that is not found in the text is refused.
"""

from __future__ import annotations

import re

from app.services.lesson_scene import SceneCtx, SceneError, _claim, register

_STOP = frozenset(
    "a an the of to in on at by for and or with from into onto is are was were be been it its "
    "this that these those as than then so very more most some any each all our your their "
    "we you they he she his her them which who what when where how why not no".split()
)


def _words(text: str) -> list[str]:
    # "100th" / "2nd" are the numbers 100 / 2: "Toggles every 100th locker" was refused against "100".
    text = re.sub(r"(\d)(?:st|nd|rd|th)\b", r"\1", (text or "").lower())
    return re.findall(r"[a-z0-9]+", text)


def _stem(w: str) -> str:
    """Crude stem: enough to match 'roots'/'root', 'evaporates'/'evaporation'."""
    return w[:5] if len(w) > 5 else w.rstrip("s")


def _content(text: str) -> list[str]:
    # Single digits count: dropping them left the label "1" or "9" with no words, so it was always
    # refused (2026-12-21: most maths step pictures were lost to "item not in the step text: '1'").
    return [w for w in _words(text) if w not in _STOP and (len(w) > 1 or w.isdigit())]


def grounded_label(label: str, text: str) -> bool:
    """Every content word of the label appears (by stem) in the step text."""
    words = _content(label)
    if not words:
        return False
    have = {_stem(w) for w in _words(text)}
    return all(_stem(w) in have for w in words)


def grounded_note(note: str, text: str) -> bool:
    """A short note may add small words, but at least 80% of its content words come from the text."""
    words = _content(note)
    if not words:
        return True
    have = {_stem(w) for w in _words(text)}
    hits = sum(1 for w in words if _stem(w) in have)
    return hits / len(words) >= 0.8


def _label(raw, text: str, what: str, max_words: int = 6) -> str:
    s = re.sub(r"\s+", " ", str(raw or "")).strip().strip(".")
    if not s:
        raise SceneError(f"empty {what}")
    if len(s.split()) > max_words or len(s) > 48:
        raise SceneError(f"{what} too long: {s!r}")
    if not grounded_label(s, text):
        raise SceneError(f"{what} not in the step text: {s!r}")
    return s


# Headings that only organise a picture. They add no fact, so they need not be in the step.
_NEUTRAL = frozenset("step example meaning value number rule result answer method digit name type form use first second third".split())


def _aspect(raw, text: str) -> str:
    s = re.sub(r"\s+", " ", str(raw or "")).strip().strip(".")
    words = [w for w in _words(s) if w not in _STOP]
    if words and len(words) <= 3 and all(w.rstrip("s") in _NEUTRAL or w.isdigit() and len(w) == 1 for w in words) and not s.isdigit():
        return s
    return _label(raw, text, "aspect", 4)


def _note(raw, text: str) -> str:
    s = re.sub(r"\s+", " ", str(raw or "")).strip()
    if not s:
        return ""
    # A note is optional: leave out a bad one and keep the picture.
    if len(s.split()) > 12 or not grounded_note(s, text):
        return ""
    return s.rstrip(".")


def _list(p: dict, key: str, lo: int, hi: int) -> list:
    raw = p.get(key)
    if not isinstance(raw, list) or not lo <= len(raw) <= hi:
        raise SceneError(f"{key} must list {lo}-{hi} items")
    return raw


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


# ---------------------------------------------------------------------------


def _process_steps(p: dict, c: SceneCtx) -> dict:
    kind = str(p.get("kind") or "process").lower()
    if kind not in {"process", "cycle", "chain"}:
        raise SceneError("kind must be process, cycle or chain")
    nodes = []
    for raw in _list(p, "nodes", 2, 8):
        raw = raw if isinstance(raw, dict) else {"label": raw}
        nodes.append({"label": _label(raw.get("label"), c.text, "node"), "note": _note(raw.get("note"), c.text)})
    labels = [n["label"].lower() for n in nodes]
    if len(set(labels)) != len(labels):
        raise SceneError("repeated node")
    title = str(p.get("title") or "").strip()
    try:
        title = _label(title, c.text, "title", 6) if title else ""
    except SceneError:
        title = ""  # the default title is used instead
    steps: list[str] = []
    if kind == "chain":
        steps.append(f"Follow the arrows: each one points to what eats it.")
        for a, b in zip(nodes, nodes[1:]):
            steps.append(f"{_cap(a['label'])} is eaten by {b['label']}.")
        steps.append("Food energy passes along the chain, one step at a time.")
    else:
        for i, n in enumerate(nodes):
            lead = "First" if i == 0 else "Last" if i == len(nodes) - 1 and kind == "process" else "Then"
            line = f"{lead}: {n['label']}."
            if n["note"]:
                line = f"{lead}: {n['label']}. {_cap(n['note'])}."
            steps.append(line)
        if kind == "cycle":
            steps.append(f"Then it starts again from {nodes[0]['label']}. It goes round and round.")
    return {
        "title": title or None,
        "params": {"kind": kind, "nodes": nodes},
        "values": {"kind": kind, "nodes": nodes},
        "steps": steps,
        "sliders": [],
        "claims": [
            _claim("every label is in the lesson text", True),
            _claim("a cycle has at least 3 stages", kind != "cycle" or len(nodes) >= 3),
        ],
    }


def _sort_groups(p: dict, c: SceneCtx) -> dict:
    groups = []
    seen: set[str] = set()
    for raw in _list(p, "groups", 2, 4):
        if not isinstance(raw, dict):
            raise SceneError("group must be an object")
        name = _label(raw.get("name"), c.text, "group")
        items = [_label(x, c.text, "item", 5) for x in _list(raw, "items", 1, 8)]
        for it in items:
            if it.lower() in seen:
                raise SceneError(f"{it!r} is in two groups")
            seen.add(it.lower())
        groups.append({"name": name, "items": items})
    total = sum(len(g["items"]) for g in groups)
    if total > 16:
        raise SceneError("too many items to sort")
    steps = [f"Let's sort {total} things into {len(groups)} groups."]
    for g in groups:
        for i in range(0, len(g["items"]), 5):
            chunk = g["items"][i : i + 5]
            steps.append(f"{_cap(g['name'])}: {', '.join(chunk)}.")
    steps.append("Each thing goes in exactly one group.")
    return {
        "params": {"groups": groups},
        "values": {"groups": groups, "total": total},
        "steps": steps,
        "sliders": [],
        "claims": [_claim("no item in two groups", len(seen) == total)],
    }


def _compare_two(p: dict, c: SceneCtx) -> dict:
    left = _label(p.get("left"), c.text, "left")
    right = _label(p.get("right"), c.text, "right")
    if left.lower() == right.lower():
        raise SceneError("compare two different things")
    rows = []
    for raw in _list(p, "rows", 1, 6):
        if not isinstance(raw, dict):
            raise SceneError("row must be an object")
        rows.append(
            {
                "aspect": _aspect(raw.get("aspect"), c.text),
                "left": _label(raw.get("left"), c.text, "cell", 6),
                "right": _label(raw.get("right"), c.text, "cell", 6),
            }
        )
    steps = [f"Let's compare {left} and {right}."]
    for r in rows:
        steps.append(f"{_cap(r['aspect'])}. {_cap(left)}: {r['left']}. {_cap(right)}: {r['right']}.")
    return {
        "params": {"left": left, "right": right, "rows": rows},
        "values": {"left": left, "right": right, "rows": rows},
        "steps": steps,
        "sliders": [],
        "claims": [_claim("both sides filled", all(r["left"] and r["right"] for r in rows))],
    }


def _parts_walkthrough(p: dict, c: SceneCtx) -> dict:
    whole = _label(p.get("whole"), c.text, "whole")
    parts = []
    for raw in _list(p, "parts", 2, 8):
        raw = raw if isinstance(raw, dict) else {"name": raw}
        parts.append({"name": _label(raw.get("name"), c.text, "part", 4), "job": _note(raw.get("job"), c.text)})
    steps = [f"Let's look at the parts of the {whole}."]
    for part in parts:
        steps.append(f"{_cap(part['name'])}: {part['job']}." if part["job"] else f"This part is the {part['name']}.")
    steps.append(f"All {len(parts)} parts work together.")
    return {
        "params": {"whole": whole, "parts": parts},
        "values": {"whole": whole, "parts": parts},
        "steps": steps,
        "sliders": [],
        "claims": [_claim("parts are different", len({x["name"].lower() for x in parts}) == len(parts))],
    }


register("process_steps", _process_steps, 1, 10, subject="both", needs_text=True, title="Step by step",
         guide='{kind: process|cycle|chain, title, nodes:[{label, note}]} 2-8 nodes: a process (digestion, separation), '
               'a cycle (water cycle, life cycle) or a food chain (grass, goat, lion). Labels are words from this step')
register("sort_groups", _sort_groups, 1, 10, subject="both", needs_text=True, title="Sort into groups",
         guide="{groups:[{name, items:[...]}]} 2-4 groups, at most 16 items: classify (living/non-living, "
               "metals/non-metals, solids/liquids/gases). Names and items are words from this step")
register("compare_two", _compare_two, 3, 10, subject="both", needs_text=True, title="Compare side by side",
         guide="{left, right, rows:[{aspect, left, right}]} 1-6 rows: compare two things (physical vs chemical "
               "change, plant vs animal cell). Every cell is words from this step")
register("parts_walkthrough", _parts_walkthrough, 1, 10, subject="both", needs_text=True, title="Parts and their jobs",
         guide="{whole, parts:[{name, job}]} 2-8 parts: parts of a plant, flower, cell, eye, circuit. "
               "Names and jobs are words from this step")
