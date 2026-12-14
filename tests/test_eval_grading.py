"""Regression gate (Phase 5, item 24): the grading code over the whole Class 8 test set.

No LLM calls. A change that lets a wrong answer be called correct, or that loses exact
grading for a topic, fails here before it reaches students.
Regenerate the set with: .venv/bin/python scripts/eval/build_testset.py
"""

import json
from pathlib import Path

from app.services.answer_guard import check_in_verdict
from app.services.answer_match import exact_verdict

TESTSET = Path(__file__).resolve().parents[1] / "scripts" / "eval" / "class8_testset.jsonl"


def _grade_rows():
    rows = [json.loads(line) for line in TESTSET.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r["kind"] == "grade"]


def test_testset_present_and_large():
    rows = [json.loads(line) for line in TESTSET.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len([r for r in rows if r["kind"] == "solve"]) >= 250
    assert len([r for r in rows if r["kind"] == "concept"]) >= 40


def test_grading_never_praises_a_wrong_answer_and_stays_exact():
    rows = _grade_rows()
    right = false_praise = 0
    for r in rows:
        v = check_in_verdict(r["student"], [{"role": "assistant", "content": r["question"]}])
        got = v.verdict if v else exact_verdict(r["expected"], r["student"])
        right += got == r["verdict"]
        false_praise += r["verdict"] == "INCORRECT" and got == "CORRECT"
    assert false_praise == 0
    assert right / len(rows) >= 0.98, f"exact grading fell to {right}/{len(rows)}"
