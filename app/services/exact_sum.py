"""The result of a plain sum a student typed, worked out by the computer before the model answers.

The model explained 999999999999 + 1 well but wrote "10,00,00,00,000 (ten thousand crore)", and made up
"5 + 1 = 6" for "5+" (maths test, 2027-01-01). Nothing here guesses: anything but a plain sum gives "".
"""
from __future__ import annotations

import ast
import operator
import re
from fractions import Fraction

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_WORDS = (("divided by", "/"), ("multiplied by", "*"), ("plus", "+"), ("minus", "-"), ("times", "*"))
_ASKING = re.compile(r"\b(what|whats|is|find|solve|calculate|work out|the|value|answer|ans|of|please|plz|pls|just|give|only|me|how much)\b|[?:,'\"]", re.I)
_UNFINISHED = re.compile(r"^\s*[\d.]+\s*(?:[-+−–*/×÷x]\s*[\d.]+\s*)*[-+−–*/×÷x]\s*$", re.I)
_BIG = re.compile(r"(?<![\d.,])\d{6,13}(?![\d.])")


def _value(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return -_value(node.operand) if isinstance(node.op, ast.USub) else _value(node.operand)
    if isinstance(node, ast.BinOp):
        left, right = _value(node.left), _value(node.right)
        if isinstance(node.op, ast.Pow):
            if right.denominator != 1 or abs(right) > 64 or len(str(left)) > 6:
                raise ValueError("power")
            return left ** int(right)
        return _OPS[type(node.op)](left, right)
    raise ValueError("not a plain sum")


def both_systems(n: int) -> str:
    """Commas and words for a big whole number, Indian and international."""
    from app.services.lesson_scene_more import indian_commas

    def words(parts: list[tuple[int, str]]) -> str:
        return " ".join(f"{v} {name}".strip() for v, name in parts if v)

    a = abs(n)
    lakh_crore, rest = divmod(a, 10**12)
    indian = words([(lakh_crore, "lakh crore"), (rest // 10**7, "crore"), (rest // 10**5 % 100, "lakh"), (rest // 1000 % 100, "thousand"), (rest % 1000, "")])
    world = words([(a // 10**12, "trillion"), (a // 10**9 % 1000, "billion"), (a // 10**6 % 1000, "million"), (a // 1000 % 1000, "thousand"), (a % 1000, "")])
    sign = "-" if n < 0 else ""
    return f"Indian system: {sign}{indian_commas(a)} ({indian}). International system: {sign}{a:,} ({world})."


def exact_note(question: str) -> str:
    """A note with the exact result, or "" when the question is not just a sum."""
    if _UNFINISHED.match(question or ""):
        return "The student's sum is not finished. Say so in one short sentence and ask what number comes next. Do not make up a number."
    text = re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", (question or "").lower())
    text = text.translate(str.maketrans({"×": "*", "÷": "/", "−": "-", "–": "-", "²": "^2", "³": "^3"}))
    for word, sign in _WORDS:
        text = re.sub(rf"\b{word}\b", sign, text)
    text = re.sub(r"(?<=\d)\s*x\s*(?=\(?\d)|(?<=\d)\s+x\s+(?=[-(]+\d)", "*", text)
    text = _ASKING.sub(" ", text)
    text = re.sub(r"=\s*$", "", text.strip()).strip()
    if re.fullmatch(r"[\d.\s()+\-*/^]{3,80}", text) and re.search(r"\d\s*[-+*/^]", text) and not re.search(r"\d\s+\d|\*\*", text):
        try:
            value = _value(ast.parse(text.replace("^", "**"), mode="eval").body)
        except ZeroDivisionError:
            return "This divides by zero, so it has no answer (not defined). Say why with a small example."
        except (ValueError, SyntaxError, KeyError):
            return ""
        whole = value.denominator == 1
        shown = str(value)
        if not whole:
            d = value.denominator
            while d % 2 == 0:
                d //= 2
            while d % 5 == 0:
                d //= 5
            shown += f" (as a decimal {'exactly' if d == 1 else 'about'} {float(value):.6g})"
        note = f"Worked out by a computer, so your steps must end at this: {text} = {shown}."
        return note + (" " + both_systems(int(value)) if whole and 10**5 <= abs(value) < 10**17 else "")
    big = _BIG.findall(text)
    if 1 <= len(big) <= 3:
        return "These are exact, if you need to write the numbers: " + " ".join(f"{b} is, {both_systems(int(b))}" for b in big)
    return ""


_RESULT_FIRST = re.compile(r"^\W*(?!.*\b(?:no|not|yes|correct|right|wrong|quite|bigger|smaller)\b)[^\n]*(?:\*\*[^*\n]*\d[^*\n]*\*\*[^\n]{0,25}|\b(?:is|are)\b[^\n\d]{0,12}\d[^\n]{0,25})$", re.I)
_STEPS_NEXT = re.compile(r"^\W*(?:steps?\b|working\b|here (?:is|are)\b|let (?:us|me)\b|how\b|1[.)]\s|first\b|solution\b)", re.I)


class ResultLast:
    """Drop an opening line that gives the result when the steps follow it.

    "The mean is **14.5**. Steps: ... 320 ÷ 20 = **16**": the opening was written before the sum was done,
    and the student copied the wrong one. The steps end with the result anyway.
    """

    def __init__(self) -> None:
        self._held: str | None = ""

    def feed(self, piece: str) -> str:
        if self._held is None:
            return piece
        self._held += piece
        lines = [line for line in self._held.split("\n") if line.strip()]
        if not lines or (len(lines) == 1 and "\n" not in self._held.lstrip()):
            return "" if len(self._held) < 200 else self.flush()
        if not _RESULT_FIRST.match(lines[0].strip()):
            return self.flush()
        if len(lines) < 2:
            return ""
        if _STEPS_NEXT.match(lines[1]):
            self._held = self._held[self._held.index(lines[1]):]
        return self.flush()

    def flush(self) -> str:
        out, self._held = self._held or "", None
        return out
