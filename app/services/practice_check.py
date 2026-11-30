"""Check a student's numeric answer to the tutor's last practice problem before it is graded.

The tutor model does arithmetic in its head and gets it wrong: for "three angles are 80°, 95°
and 110° — find the fourth" it told a student that 85° was correct (it is 75°). Models are good
at *setting up* the calculation and bad at *doing* it, so we split the two:

  1. a short LLM call writes the answer as one arithmetic expression ("360-(80+95+110)"),
  2. Python evaluates it exactly,
  3. the verdict goes into the tutor prompt as a fact it must grade against.

Fail-open: no number in the reply, no numeric problem, or any error -> no block, normal turn.
"""
from __future__ import annotations

import ast
import json
import logging
import math
import operator
import re

logger = logging.getLogger(__name__)

_NUM_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?")
# Replies that are not an attempt even if they contain a number ("give me 2 more").
_NOT_ATTEMPT_RE = re.compile(
    r"\b(?:give\s+me|another|next|more|harder|easier|new\s+(?:one|problem|question)|explain|why|hint|"
    r"solution|show\s+me|how\s+(?:do|to))\b",
    re.I,
)

_SYSTEM = (
    "You read a tutor's recent messages (oldest first). Find the maths practice problem the student "
    "is answering now: the most recently posed one (later messages may only be hints about it). "
    "For EVERY value that problem asks for, write one arithmetic expression using only numbers, + - * / ** ( ) and sqrt(), "
    "in the order the problem lists them (e.g. four angles -> four expressions). Do not compute them. "
    'Reply with ONLY JSON: {"expressions": ["..."], "unit": "° or cm or empty"}. '
    'If the problem has no numeric answer (proof, explanation, yes/no), reply {"expressions": []}.'
)

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_eval(expr: str) -> float | None:
    """Evaluate +, -, *, /, **, sqrt over numbers only; None for anything else."""
    expr = (expr or "").replace("×", "*").replace("÷", "/").replace("^", "**").replace("√", "sqrt")
    if not expr.strip() or len(expr) > 200:
        return None

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise ValueError("power too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt" and len(node.args) == 1:
            return math.sqrt(ev(node.args[0]))
        raise ValueError("unsupported")

    try:
        value = ev(ast.parse(expr, mode="eval"))
    except Exception:
        return None
    return value if math.isfinite(value) else None


def student_numbers(reply: str) -> list[float]:
    if not reply or _NOT_ATTEMPT_RE.search(reply):
        return []
    out = []
    for m in _NUM_RE.findall(reply):
        v = safe_eval(m.replace(" ", ""))
        if v is not None:
            out.append(v)
    return out


def _fmt(v: float) -> str:
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.2f}".rstrip("0").rstrip(".")


def _matches(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.01, abs(b) * 0.005)


def _parse(raw: str) -> dict:
    text = (raw or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        data = json.loads(text[start : end + 1])
    except (ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def _verdict(attempt: list[float], expected: list[float], unit: str) -> str:
    """Every expected value must appear in the attempt (any order); extra wrong values count."""
    shown = ", ".join(_fmt(a) for a in attempt)
    left = list(attempt)
    missing = []
    for v in expected:
        hit = next((a for a in left if _matches(a, v)), None)
        if hit is None:
            missing.append(v)
        else:
            left.remove(hit)
    if len(expected) == 1:
        # One asked value: right if they gave it (working numbers around it are fine).
        return f"The student's answer ({shown}) is " + ("WRONG." if missing else "CORRECT.")
    if not missing and not left:
        return f"The student's answers ({shown}) are all CORRECT."
    wrong = ", ".join(_fmt(a) for a in left) or "none"
    return (
        f"The student's answers ({shown}) are NOT all correct: wrong value(s) {wrong}; "
        f"{len(expected) - len(missing)} of {len(expected)} values are right. Do not say 'correct'."
    )


def last_problem(conversation_history: list[dict[str, str]] | None) -> str:
    """The tutor's last three messages (a hint after a wrong try no longer restates the problem)."""
    said = [
        (t.get("content") or "").strip()
        for t in (conversation_history or [])
        if (t.get("role") or "") == "assistant" and (t.get("content") or "").strip()
    ][-3:]
    text = "\n---\n".join(said)
    return text if re.search(r"\d", text) else ""


def answer_check_block(query: str, conversation_history: list[dict[str, str]] | None, *, timeout: float = 10.0) -> str:
    """Prompt block with the verified answer and the verdict on the student's attempt, or ""."""
    attempt = student_numbers(query)
    problem = last_problem(conversation_history)
    if not attempt or not problem:
        return ""
    try:
        from app.services.llm_client import complete_sync

        raw = complete_sync(
            [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": problem[-2500:]}],
            feature="assistant",
            max_tokens=200,
            timeout=timeout,
        )
    except Exception as exc:
        logger.info("[PRACTICE_CHECK] solver failed: %s", exc)
        return ""
    data = _parse(raw)
    exprs = data.get("expressions")
    if not isinstance(exprs, list):
        exprs = [data.get("expression")] if data.get("expression") else []
    values = [safe_eval(str(e)) for e in exprs[:8]]
    if not values or any(v is None for v in values):
        return ""
    unit = str(data.get("unit") or "").strip()
    verdict = _verdict(attempt, values, unit)
    logger.info("[PRACTICE_CHECK] exprs=%r values=%s attempt=%s verdict=%s", exprs, values, attempt, verdict)
    expected = ", ".join(f"{_fmt(v)}{unit}" for v in values)
    return (
        "ANSWER CHECK (computed exactly — trust it over your own arithmetic, and never contradict it):\n"
        f"- Correct answer to your last problem: {expected}.\n"
        f"- {verdict}\n"
        "- Grade this attempt against YOUR LAST problem only. If wrong, point to the step that went wrong and "
        "give one hint without stating the answer — unless this is already their second wrong try on this "
        "problem, then show the full working. Do not give a new problem in the same reply as a wrong answer."
    )
