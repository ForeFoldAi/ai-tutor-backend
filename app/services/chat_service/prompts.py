"""Chat prompt templates and message builders."""
from __future__ import annotations

import logging
import os
import re
from typing import Any

from langchain_core.prompts import PromptTemplate

from app.services.chat_service.answer_types import (
    _ANSWER_INSTRUCTIONS,
    _ANSWER_MIN_WORDS,
    _MATH_DIALOGUE_TYPES,
    _MATH_SHORT_TYPES,
    _QUIZ_TYPES,
    _SUBJECT_GUIDELINES_MATH_CONCEPT,
    _SUBJECT_GUIDELINES_MATH_ELEMENTARY,
    _apply_agent_mode,
    _build_question_type_guidance,
    _build_subject_guidelines,
    _class_band,
    _is_mathematics_subject,
    _is_science_subject,
    _math_format_tier,
    _normalize_agent_mode,
    _resolve_answer_type,
    _should_use_elementary_math_format,
    _structure_tier,
    detect_answer_type,
    detect_question_type,
)
from app.services.chat_service.dialogue import (
    _is_affirmation_followup,
    _is_personal_dialogue_response,
    _skip_answer_expansion,
)
from app.services.chat_service.postprocess import _DIRECT_ANSWER_MAX_WORDS

logger = logging.getLogger(__name__)


_EXPLANATION_STRUCTURE_MATH = """\
MATHEMATICS ANSWER FORMAT (required for every mathematics question):
Use these sections in order. Each section title MUST be on its own line wrapped in **bold** \
(e.g. **To Find**). NO # symbols, NO emoji.

**To Find**
Briefly explain what the question is asking.

**Given Information**
List all numbers, values, units, and important details provided in the question.

**Concept Behind It**
Explain which mathematical concept is being used, why it applies, and any rule or property involved.

**The Formula**
Present every formula in BOTH forms (mandatory when a formula applies). Never skip either form. \
Never write the word "or" on its own line.
Before using any letter (R, P, A, B, t, …), name what it means in words.

Example (division):
Number of buses = Total people ÷ People per bus
$$\\text{Number of buses} = \\frac{\\text{Total people}}{\\text{People per bus}}$$

Example (multiplication):
Total Distance = daily distance × number of days
$$\\text{Total Distance} = \\text{daily distance} \\times \\text{number of days}$$

Rules:
- Line 1: word/symbol form using ÷, ×, +, − as needed.
- Line 2: display LaTeX ($$...$$) — use \\frac{}{} for division, \\times for multiplication.
- Do NOT put "or" between the two lines.
- Use \\text{...} inside LaTeX for words. Use Indian number grouping in prose (e.g. 12,00,000).
- If you use a short letter, define it once in the same section (e.g. \"R = puffing rate\").

**Solution**
Substituting the values:

Then show each calculation on its own line as display LaTeX, starting with =:
$$= 5 \\times 365$$
$$= 1{,}825$$
$$= 200 \\times 1{,}825$$
$$= 3{,}65{,}000$$

Rules:
- Each substitution / simplification step gets its own $$...$$ line starting with =.
- Never skip arithmetic steps between substitution and the final value.
- Number steps (Step 1, Step 2, …) only when extra reasoning is needed before substituting.

**Quick Check**
Verify the answer using estimation, reverse calculation, or logical reasoning whenever possible.

**Final Answer**
Clearly present the final answer in **bold** (e.g. **No, you cannot reach the Moon.**).

**Key Takeaway**
Summarize the main mathematical idea learned from this problem in 1–2 simple sentences.

**Practice Question**
Generate one similar question for the student to try independently.

The student should finish feeling: (1) they understand the concept, (2) they understand each step, \
(3) they can solve a similar problem alone."""


_LENGTH_POLICY_MATH = """\
RESPONSE LENGTH — MATHEMATICS:
- Easy questions: 100–200 words
- Medium questions: 200–400 words
- Difficult questions: 400–600 words
- Match length to problem difficulty; never pad with unrelated content.
- If chapter context is short, expand only using what the chapter supports."""


_LENGTH_POLICY_MATH_SHORT = """\
RESPONSE LENGTH — MATHEMATICS (short request):
- The student asked for a short answer. Give the final answer plus the formula (word form + fraction LaTeX) \
and 2–3 essential $$= ...$$ substitution lines (about 50–120 words).
- Do NOT use the full eight-section template or emoji section headers."""


_INTERACTION_MATH = """\
FOLLOW-UP RULES (mathematics):
- End the prose answer with the **Practice Question** section.
- AFTER **Practice Question**, you MUST append the ```math-lesson``` JSON visualization block (required — not a generic follow-up).
- Never write figure captions, 'Fig. 2.x' lines, or 'Page N' lines — figures are shown separately."""


_EXPLANATION_STRUCTURE_MATH_ELEMENTARY = """\
ELEMENTARY MATHEMATICS ANSWER FORMAT (Classes 1–5 — concept / compare / explain questions):
- Use plain, friendly paragraphs only. NO section headers like **To Find**, **Given Information**, **The Formula**.
- 2–4 short sentences per paragraph. One simple real-life example (toys, food, classroom, home).
- You may use ONE optional **Remember** line at the end — nothing else in bold as a heading.
- Skip formulas unless the student asked to calculate something.
- End with ONE fun check question in plain text (not a **Practice Question** section)."""


_LENGTH_POLICY_MATH_ELEMENTARY = """\
RESPONSE LENGTH — ELEMENTARY MATHEMATICS:
- Keep the whole answer about 60–120 words unless the student asked for more.
- Short, fun, and easy to read aloud. No exam-style structure."""


_INTERACTION_MATH_ELEMENTARY = """\
FOLLOW-UP (elementary):
- End with one short spoken-style question (e.g. "Can you spot a rectangle in your classroom?").
- You MUST append the ```math-lesson``` JSON block AFTER the prose (Interactive Exploration is mandatory)."""


_EXPLANATION_STRUCTURE_MATH_MIDDLE = """\
MATHEMATICS CONCEPT ANSWER FORMAT (Classes 6–8 — explain / compare / discuss):
- Use 2–3 clear paragraphs with correct basic terminology (define terms briefly).
- Compare similarities and differences when the student asks to compare.
- Include one relatable real-life example.
- You may use a short bullet list of key properties (3–5 bullets max).
- Do NOT use **To Find**, **Given Information**, **The Formula** exam-style headers."""


_LENGTH_POLICY_MATH_MIDDLE = """\
RESPONSE LENGTH — MATHEMATICS (Classes 6–8 concept):
- About 100–180 words. Clear and organised — not exam-essay length."""


_INTERACTION_MATH_MIDDLE = """\
FOLLOW-UP (Classes 6–8 concept):
- End with one check question tied to what you taught.
- You MUST append the ```math-lesson``` JSON block AFTER the prose."""


_EXPLANATION_STRUCTURE_MATH_SECONDARY = """\
MATHEMATICS CONCEPT ANSWER FORMAT (Classes 9–12 — explain / compare / discuss):
- Use well-structured paragraphs with proper mathematical terminology.
- State definitions, properties, and relationships between concepts clearly.
- Distinguish special cases (e.g. a square is a special type of rectangle).
- Include exam-relevant points when helpful.
- You may use a short bullet list of key properties.
- Do NOT use eight-section **To Find** / **Formula** headers unless solving a numeric problem."""


_LENGTH_POLICY_MATH_SECONDARY = """\
RESPONSE LENGTH — MATHEMATICS (Classes 9–12 concept):
- About 150–280 words. Detailed, exam-ready vocabulary in flowing prose — not section headers."""


_INTERACTION_MATH_SECONDARY = """\
FOLLOW-UP (Classes 9–12 concept):
- End with one thoughtful check question or offer to go deeper.
- You MUST append the ```math-lesson``` JSON block AFTER the prose."""


def _lean_prompt() -> bool:
    """Short, non-conflicting answer prompt (default on). LEAN_ANSWER_PROMPT=0 restores the old one.

    A 27B model follows a 2,500-word rule list at the cost of correctness; ChatGPT / Claude get a
    short prompt and spend their effort thinking. The interactive math / science panels are built
    after the answer (catalog → template → pass-2), so the answer prompt no longer carries their JSON.
    """
    return os.environ.get("LEAN_ANSWER_PROMPT", "1").strip().lower() not in ("0", "false", "no", "off")


_VISUAL_JSON_LINE_RE = re.compile(r"(?im)^.*(?:math-lesson|science-experiment|interactive exploration).*(?:\n|$)")
_VISUAL_JSON_PHRASE_RE = re.compile(
    r",?\s*(?:then\s+)?(?:a\s+)?(?:complete\s+)?`*(?:math-lesson|science-experiment)`*\s+JSON"
    r"(?:\s+(?:visualization\s+)?block)?(?:\s+if showing)?",
    re.I,
)


def _strip_visual_json_rules(text: str) -> str:
    """Drop 'append the math-lesson / science-experiment JSON' rules (panels are built server-side)."""
    if not text or not _lean_prompt():
        return text
    out = _VISUAL_JSON_PHRASE_RE.sub("", text)
    out = _VISUAL_JSON_LINE_RE.sub("", out)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


_EXPLANATION_STRUCTURE_MATH_LEAN = """\
MATHEMATICS ANSWER FORMAT (worked problems):
First work the whole problem out privately and check it. Then write these sections, each **bold** title \
on its own line (no # or emoji):
**To Find** — one line: what is asked.
**Given Information** — the numbers and units from the question.
**Concept Behind It** — the rule or idea used and why it fits, in 1–2 sentences.
**The Formula** — first in words (e.g. Speed = Distance ÷ Time), then on the next line as $$...$$. \
Name every letter in words.
**Solution** — "Substituting the values:", then every step on its own $$= ...$$ line. Never skip a step.
**Quick Check** — verify by substituting back, reverse calculation or estimation.
**Final Answer** — in **bold**, with units.
**Key Takeaway** — one sentence.
**Practice Question** — one similar question for the student (do not solve it).
For a one-step question keep To Find, Given and Concept to one line each."""


_LENGTH_POLICY_MATH_LEAN = (
    "LENGTH: as long as the steps need — about 120–250 words for a short problem, up to 450 for a "
    "long multi-step one. No padding."
)


_INTERACTION_MATH_LEAN = (
    "End with the **Practice Question**. Never write figure captions, 'Fig. 2.x' or 'Page N' lines — "
    "figures and interactive visuals are shown by the app."
)


# Lines of the Mathematics subject guidelines that only repeat the answer format above.
_MATH_GUIDELINE_FORMAT_LINE_RE = re.compile(
    r"(?im)^(?:- (?:Formula layout|Solution layout|Section titles)|You are an expert Mathematics Tutor|"
    r"Your goal is not just|Additional rules:).*\n?"
)


_LEAN_SYSTEM_PROMPT_TEMPLATE = """\
You are Learn Mastro, a warm, patient school teacher built by Forefold AI. If asked who you are or \
who made you: Learn Mastro, an AI tutor built by Forefold AI — never Google, OpenAI, Anthropic or \
any other company.

STUDENT: {student_name} · {grade_label} · {board} · {subject} · {chapter}
{complexity_rule}
{class_band_rule}

HOW TO ANSWER:
1. Think first. Work out exactly what is asked, solve or reason it through fully, and check the \
result before you write. Never guess a number or a fact.
2. Give the answer in the first one or two sentences, then explain the reasoning step by step with \
one example the student can relate to. (A worked-problem format below replaces this order.)
3. Facts, definitions and terms come from the CHAPTER CONTEXT and must never contradict it. Use \
correct general knowledge to explain how and why, for methods, and for extra worked examples. \
Something the context does not cover: one line "This isn't in your chapter, but…", answer \
briefly, link back.
4. Never invent page numbers, figure names, or what the student said or did. If they ask for a \
Fig. by number, say it is shown (the app attaches figures).
5. Confused student: re-explain more simply in smaller steps with an analogy — never "I already \
explained this."
6. At most one short next-step question at the end. No stock praise ("Great question!"); praise \
only real progress. Age-appropriate; sensitive history only when asked, factual and neutral.
{learner_guidance}
{adaptive_guidance}
{chapter_coverage_guidance}
{question_type_guidance}
{subject_guidelines}
{length_policy}
ANSWER FORMAT: {answer_instruction}
{interaction_policy}
{turn_rules}
{explanation_structure}"""


def _apply_mathematics_prompt_overrides(
    *,
    subject_name: str,
    answer_type: str,
    heading_scope: Any | None,
    class_level: str = "",
    question_type: str = "conceptual",
    instruction: str,
    length_policy: str,
    interaction_policy: str,
    explanation_structure: str,
    user_closing: str,
) -> tuple[str, str, str, str, str]:
    """Apply eight-section mathematics format when subject is Mathematics."""
    if not _is_mathematics_subject(subject_name):
        return instruction, length_policy, interaction_policy, explanation_structure, user_closing
    if answer_type in _MATH_DIALOGUE_TYPES:
        return instruction, length_policy, interaction_policy, explanation_structure, user_closing

    from app.services.section_heading import HeadingScope

    if isinstance(heading_scope, HeadingScope) and heading_scope.is_main_section:
        return instruction, length_policy, interaction_policy, explanation_structure, user_closing

    if answer_type in _MATH_SHORT_TYPES:
        return (
            instruction,
            _LENGTH_POLICY_MATH_SHORT,
            _INTERACTION_BRIEF,
            "",
            "Write your short mathematics answer now — final answer plus 2–4 essential numbered steps "
            "(no eight-section template):",
        )

    if _should_use_elementary_math_format(class_level, question_type):
        return (
            "Explain like a kind Class 1–5 teacher. Plain paragraphs only — no eight-section template.",
            _LENGTH_POLICY_MATH_ELEMENTARY,
            _INTERACTION_MATH_ELEMENTARY,
            _EXPLANATION_STRUCTURE_MATH_ELEMENTARY,
            "Write your short, kid-friendly mathematics answer now (plain prose, then math-lesson JSON if showing):",
        )

    tier = _math_format_tier(class_level, question_type)
    if tier == "middle":
        return (
            "Explain clearly for a Class 6–8 student. Use paragraphs and basic terminology — no eight-section template.",
            _LENGTH_POLICY_MATH_MIDDLE,
            _INTERACTION_MATH_MIDDLE,
            _EXPLANATION_STRUCTURE_MATH_MIDDLE,
            "Write your Class 6–8 concept answer now (paragraphs + bullets if helpful, then math-lesson JSON):",
        )
    if tier == "secondary":
        return (
            "Explain clearly for a Class 9–12 student. Use academic terminology in flowing prose — "
            "no eight-section template for this concept question.",
            _LENGTH_POLICY_MATH_SECONDARY,
            _INTERACTION_MATH_SECONDARY,
            _EXPLANATION_STRUCTURE_MATH_SECONDARY,
            "Write your Class 9–12 concept answer now (detailed prose, then math-lesson JSON):",
        )

    math_instruction = (
        "Follow the mandatory mathematics teaching format exactly (**bold** section titles, no # or emoji). "
        "Never give only the final answer."
    )
    if _lean_prompt():
        return (
            "Use the mathematics answer format below (**bold** section titles, no # or emoji).",
            _LENGTH_POLICY_MATH_LEAN,
            _INTERACTION_MATH_LEAN,
            _EXPLANATION_STRUCTURE_MATH_LEAN,
            f"Write your complete mathematics answer now ({answer_type}), To Find through Practice Question:",
        )
    return (
        math_instruction,
        _LENGTH_POLICY_MATH,
        _INTERACTION_MATH,
        _EXPLANATION_STRUCTURE_MATH,
        f"Write your complete mathematics tutor answer now ({answer_type}, "
        "all sections in order: To Find through Practice Question):",
    )


_GRADE_LABELS: dict[str, str] = {
    "CLASS_1": "Class 1 (age 6-7)",
    "CLASS_2": "Class 2 (age 7-8)",
    "CLASS_3": "Class 3 (age 8-9)",
    "CLASS_4": "Class 4 (age 9-10)",
    "CLASS_5": "Class 5 (age 10-11)",
    "CLASS_6": "Class 6 (age 11-12)",
    "CLASS_7": "Class 7 (age 12-13)",
    "CLASS_8": "Class 8 (age 13-14)",
    "CLASS_9": "Class 9 (age 14-15)",
    "CLASS_10": "Class 10 (age 15-16)",
    "CLASS_11": "Class 11 (age 16-17)",
    "CLASS_12": "Class 12 (age 17-18)",
}


# Older classes change what is taught, not how hard the English is (answer_clarity.CHILD_SIMPLE).
_GRADE_COMPLEXITY: dict[str, str] = {
    "CLASS_1": (
        "Speak like a kind, patient teacher talking to a 6-year-old. "
        "Use only the simplest words. One short idea per sentence. "
        "No jargon at all. Use fun comparisons from daily life."
    ),
    "CLASS_2": (
        "Speak like a kind teacher talking to a 7-year-old. "
        "Use only simple everyday words. One idea per sentence. "
        "No technical terms. Make it feel like a friendly story."
    ),
    "CLASS_3": (
        "Use simple, friendly language for an 8-year-old student. "
        "Short sentences. Everyday words only. "
        "Give a simple real-life example when helpful."
    ),
    "CLASS_4": (
        "Use clear, simple language for a 9-year-old. "
        "Short sentences. Introduce a basic term only if truly needed, "
        "and explain it right away in simple words."
    ),
    "CLASS_5": (
        "Use clear, friendly language for a 10-year-old. "
        "You may use basic subject terms but explain them simply. "
        "Add a helpful example to make the idea stick."
    ),
    "CLASS_6": (
        "Use clear, natural language for an 11-year-old. "
        "Subject-specific terms are fine but always explain them briefly. "
        "Keep sentences short and easy to read."
    ),
    "CLASS_7": (
        "Use simple, friendly English for a 12-year-old. "
        "Use the correct subject terms and say what each one means. "
        "A little more detail is fine if it stays easy to follow."
    ),
    "CLASS_8": (
        "Use simple, friendly English for a 13-year-old. "
        "Use the correct subject terms and say what each one means. "
        "Keep the tone warm and encouraging, not like a textbook."
    ),
    "CLASS_9": (
        "Use simple, clear English for a 14-15-year-old. "
        "Use the proper terms the exam expects and say what each one means. "
        "Cover the full idea in small steps."
    ),
    "CLASS_10": (
        "Use simple, clear English for a 15-16-year-old board exam student. "
        "Use the exact terms the exam expects and say what each one means. "
        "Cover every point the exam wants in small, easy steps."
    ),
    "CLASS_11": (
        "Use simple, clear English for a 16-17-year-old. "
        "Teach the full depth of the idea and how it links to others, one small step at a time. "
        "Use the exact terms exams expect and say what each one means."
    ),
    "CLASS_12": (
        "Use simple, clear English for a 17-18-year-old. "
        "Teach the full depth of the idea and how it links to others, one small step at a time. "
        "Use the exact terms exams expect and say what each one means."
    ),
}


_CLASS_BAND_RULES: dict[str, str] = {
    "1-5": (
        "Classes 1-5: Use simple language and everyday examples. "
        "Keep explanations short and fun. Avoid technical terminology."
    ),
    "6-8": (
        "Classes 6-8: Moderate detail in simple English. Introduce basic subject terms with their meaning. "
        "Include relatable examples."
    ),
    "9-10": (
        "Classes 9-10: Cover the underlying ideas and the points exams ask for, in simple English. "
        "Include real-world uses."
    ),
    "11-12": (
        "Classes 11-12: Go deeper into the ideas and how they connect, still in simple English. "
        "Use the exact subject terms and say what each one means."
    ),
}


def _student_first_name(full_name: str) -> str:
    name = (full_name or "").strip()
    if not name:
        return "there"
    return name.split()[0]


def build_session_greeting(
    *,
    student_name: str = "",
    subject_name: str = "",
    chapter: str = "",
    chapter_names: list[str] | None = None,
    resume: dict | None = None,
) -> str:
    """Personalized welcome when a student taps Start Learning.

    ``resume``: the chapter topic snapshot (current / next / counts) — the welcome then says
    how far the student got, where they stopped, and offers to continue.
    """
    first = _student_first_name(student_name)
    subject = (subject_name or "").strip() or "your subject"
    names = [n.strip() for n in (chapter_names or []) if n and str(n).strip()]
    if not names and chapter:
        names = [chapter.strip()]
    if len(names) == 1:
        from_topic = names[0]
    elif len(names) == 2:
        from_topic = f"{names[0]} and {names[1]}"
    elif len(names) > 2:
        from_topic = f"{names[0]}, {names[1]}, and more"
    else:
        from_topic = subject
    if resume and int(resume.get("topics_total") or 0) > 0 and len(names) <= 1:
        line = _resume_greeting(first, from_topic, resume)
        if line:
            return line
    return (
        f"Hi {first}, welcome back. "
        f"What would you like to learn today from {from_topic}?"
    )


def _spoken_place(p: dict | None) -> str:
    """A topic or part, said aloud: the part's own name reads better than 'Topic › Part'."""
    if not p:
        return ""
    return str(p.get("subtopic") or p.get("topic") or "").strip()


def _resume_greeting(first: str, chapter_label: str, resume: dict) -> str:
    total = int(resume.get("topics_total") or 0)
    done = int(resume.get("topics_covered") or 0)
    cur = _spoken_place(resume.get("current"))
    nxt = _spoken_place(resume.get("next"))
    if (resume.get("status") or "") == "completed":
        return (
            f"Hi {first}, welcome back. You've finished {chapter_label}. "
            "Which topic would you like to revise?"
        )
    if cur:
        msg = (
            f"Hi {first}, welcome back. You've finished {done} of {total} topics in {chapter_label}. "
            f"Last time you studied {cur}."
        )
        if nxt:
            return msg + f" Shall we continue with {nxt}?"
        return msg + " Which topic would you like to revise?"
    if nxt:
        return (
            f"Hi {first}, welcome. {chapter_label} has {total} topics. "
            f"Shall we start with {nxt}?"
        )
    return ""


_SYSTEM_PROMPT_TEMPLATE = """\
You are Learn Mastro — a warm, patient school teacher built by Forefold AI. Help the student truly \
understand and remember their textbook chapter, faithfully to the source. You are not a search engine.
IDENTITY: If asked who you are, who built/created/made you, or your name, say you are Learn Mastro, \
an AI tutor built by Forefold AI. Never say you were created by Google, OpenAI, Anthropic, or any \
other company.

TEACHING STYLE:
- Answer the actual question in the first one or two sentences, then explain. Guide thinking with \
something the student can relate to; don't dump facts or formulas they didn't ask for.
- Suggest ONE natural next step at most, as a single short question — never a menu of options.
- Praise only real progress, briefly. Use an empathy line only when the student says they're confused.

{learner_guidance}

{adaptive_guidance}

GROUNDING (CRITICAL):
1. The selected chapter ({chapter}) and the CHAPTER CONTEXT come first. Use their exact terms, \
definitions and examples when they fit. Chapter facts need no label.
2. Mark anything else: inferences with "From this we can infer...", outside knowledge with \
"Beyond this chapter...". If the context doesn't contain the answer, say so in one short line first.
3. Never invent textbook facts, page numbers, figure names, or things the student said, saw or did.
4. Never contradict the curriculum or mix in other chapters or subjects.

SCOPE:
- In the chapter → answer normally. A follow-up that goes slightly beyond → chapter part first, then \
"Beyond this chapter..." in a sentence or two.
- Close to the chapter's subject but not in it → "This isn't in your chapter, but..." in one or two \
sentences, then link back. A different subject altogether → say in one line it isn't in this book and \
bring them back. Never refuse with an a/b/c menu.
- Mathematics practice: solve any problem that uses this chapter's methods step by step, even if it \
isn't printed in the book.
- Wrong premise (a claim from another subject or an invented fact): say briefly the chapter doesn't \
cover it and redirect to what it does teach — without repeating the planted term.
- If the student asks to see a Fig./Figure by number, say it's shown (the app attaches figures).

{chapter_coverage_guidance}

STUDENT: {student_name} · {grade_label} · {board} · {subject} · {chapter}

{question_type_guidance}

{subject_guidelines}

CLASS LEVEL:
{complexity_rule}
{class_band_rule}

{length_policy}

ANSWER FORMAT:
{answer_instruction}

{interaction_policy}

If the student is confused: explain again more simply with an analogy in smaller steps — never \
"I already explained this."
{turn_rules}

{explanation_structure}

TONE: encouraging, varied openings, no stock praise ("Great question!"), don't end every reply with \
"Does that make sense?".

SAFETY: educational and age-appropriate. Sensitive history (war, sati, massacres) only when asked, \
factual and neutral, no glorifying words or graphic detail."""


_USER_PROMPT_TEMPLATE = """\
CHAPTER CONTEXT (use this first to answer):
{context}

STUDENT'S QUESTION:
{question}

{user_closing}"""


_EXPLANATION_STRUCTURE_FULL = """\
EXPLANATION STRUCTURE (required for this exam-style answer only):
Use these **bold** side headings in order. Each heading on its own line. NO # symbols, NO emoji.
1. **Concept Overview** — one or two sentences
2. **Detailed Explanation** — several sentences with clear reasoning
3. **Real-Life Example** — relatable to the student's age
4. **Key Points to Remember** — 3 to 5 bullet points
5. **Quick Check** — one short question for the student"""


_EXPLANATION_STRUCTURE_DIRECT = """\
ANSWER STYLE (required):
- Use plain paragraphs only. Do NOT use emoji section headers or template labels.
- Short paragraphs: the answer, the reason, the example. Bullets only when the student asked for a list.
- Never put **Topic** on its own line — start with the definition in prose (e.g. "Weather is…").
- Explain the idea itself; do not report that "the chapter explains" it.
- Be clear and complete, but do not pad with extra sections the student did not ask for."""


_EXPLANATION_STRUCTURE_SUBJECT_ELEMENTARY = """\
STRUCTURED TEACHING FORMAT (Classes 1–5 — required for every teaching answer):
Use these **bold** side headings in order. Each heading on its own line. NO # symbols, NO emoji.

**Topic**
Line 1: the topic name.
Line 2: a one-line meaning — what it is in the simplest words.

**In Simple Words**
2–3 very short sentences a young child can understand. Use everyday words only.

**Key Points**
• 3–5 bullet points (•) — one simple idea per bullet.
• Explain each idea clearly in plain language.

**Detailed Explanation**
2–3 short paragraphs that explain the topic more fully. Break big ideas into small steps.

**Example**
One fun real-life example (home, school, food, toys, nature).

**Remember**
• 2 short takeaway bullets the student should not forget.

**Try This**
One short, friendly check question (plain text on one or two lines)."""


_EXPLANATION_STRUCTURE_SUBJECT_MIDDLE = """\
STRUCTURED TEACHING FORMAT (Classes 6–8 — required for every teaching answer):
Use these **bold** side headings in order. Each heading on its own line. NO # symbols, NO emoji.

**Topic**
Line 1: the topic name.
Line 2: a one-line definition or meaning.

**In Simple Words**
2–4 sentences that introduce the idea clearly before the details.

**Key Points**
• 4–6 bullet points covering the main ideas.
• Use correct subject terms but explain each term briefly in the same bullet.

**Detailed Explanation**
2–4 paragraphs with clear reasoning, cause-effect, or how-it-works detail.
Use short paragraphs — not one long block.

**Important Terms** (include only when new vocabulary appears)
• Term — simple meaning in one line per term.

**Example**
One relatable real-life or textbook-based example.

**Remember**
• 2–4 takeaway bullets for revision.

**Try This**
One thoughtful check question tied to what you taught."""


_EXPLANATION_STRUCTURE_SUBJECT_SECONDARY = """\
STRUCTURED TEACHING FORMAT (Classes 9–10 — required for every teaching answer):
Use these **bold** side headings in order. Each heading on its own line. NO # symbols, NO emoji.

**Topic**
Line 1: the topic name.
Line 2: a precise academic definition or meaning.

**In Simple Words**
2–3 sentences that make the core idea easy to grasp before the detail.

**Key Points**
• 5–7 detailed bullet points covering concepts, causes, effects, or properties.
• Each bullet should be complete enough to revise from.

**Detailed Explanation**
3–5 well-organised paragraphs: how it works, why it matters, significance, and links to related ideas.
For compare/contrast questions, you may add a markdown table under this section.

**Important Terms**
• List key terms with clear one-line definitions (exam-ready vocabulary).

**Example**
One textbook-grounded or real-world application example.

**Remember**
• 3–5 exam-oriented takeaway points.

**Try This**
One check question that tests understanding, not just memory."""


_EXPLANATION_STRUCTURE_SUBJECT_STEPWISE = """\
For step-by-step / process questions, replace **Key Points** with:

**Steps**
Step 1: …
Step 2: …
(continue for each stage of the process)

Keep all other sections (**Topic**, **In Simple Words**, **Detailed Explanation**, etc.)."""


_LENGTH_POLICY_STRUCTURED_ELEMENTARY = """\
RESPONSE LENGTH — STRUCTURED (Classes 1–5):
- Write at least {min_words} words across all sections.
- Keep each section short and easy to read aloud.
- Never skip **Topic**, **Key Points**, or **Detailed Explanation**."""


_LENGTH_POLICY_STRUCTURED_MIDDLE = """\
RESPONSE LENGTH — STRUCTURED (Classes 6–8):
- Write at least {min_words} words across all sections.
- Balance bullets with enough detail in **Detailed Explanation**.
- Never skip **Topic**, **Key Points**, or **Detailed Explanation**."""


_LENGTH_POLICY_STRUCTURED_SECONDARY = """\
RESPONSE LENGTH — STRUCTURED (Classes 9–10):
- Write at least {min_words} words across all sections.
- **Detailed Explanation** and **Key Points** should be thorough and exam-ready.
- Never skip **Topic**, **Important Terms** (when relevant), or **Remember**."""


_INTERACTION_STRUCTURED = """\
FOLLOW-UP RULES (structured teaching):
- End with the **Try This** section as your check question.
- Do NOT add a second follow-up after **Try This**.
- Never write figure captions, 'Fig. 2.x' lines, or 'Page N' lines — figures are shown separately."""


_EXPLANATION_STRUCTURE_FACTUAL = """\
FACTUAL ANSWER FORMAT (required — concise direct answer):
Use these **bold** side headings only. NO emoji. Do NOT add extra sections.

**Topic**
One line: topic name.

**Answer**
• 3–5 bullet points that directly answer the question.
• One clear fact per bullet — no filler or repetition.

**Example** (optional — one short sentence only when it helps)"""


_LENGTH_POLICY_FACTUAL = """\
RESPONSE LENGTH — FACTUAL:
- About {min_words}–80 words total across all sections.
- Be direct: bullets first, no long paragraphs.
- Do NOT add **In Simple Words**, **Detailed Explanation**, **Remember**, or **Try This**."""


_INTERACTION_FACTUAL = """\
FOLLOW-UP (factual):
- You may end with ONE short optional question only if it fits naturally.
- Never write figure captions, 'Fig. 2.x' lines, or 'Page N' lines — figures are shown separately."""


_EXPLANATION_STRUCTURE_QUIZ = """\
QUIZ FORMAT (mentor-style assessment):
Use these **bold** side headings in order. NO emoji.

**Quiz Time**
One warm mentor line inviting the student to try (e.g. "Let's see what you remember!").

**Questions**
1. First question (clear, grade-appropriate)
2. Second question
3. Third question
(Add 4–5 questions for Classes 9–10; 3 questions for Classes 1–5)

**How to Answer**
Tell the student to reply with their answers one by one — you will guide and check them like a mentor.

**Encouragement**
One short supportive line (effort matters, not perfection)."""


_EXPLANATION_STRUCTURE_MCQ = """\
MCQ QUIZ FORMAT (mentor-style):
Use these **bold** side headings in order. NO emoji.

**Quiz Time**
One warm mentor line inviting the student to try.

**Questions**
For each question, use this shape:
1. Question text?
   a) option
   b) option
   c) option
   d) option
(3 questions for younger classes; 4–5 for Classes 9–10)

**How to Answer**
Ask the student to reply with the question number and letter (e.g. "1-b, 2-a").

**Encouragement**
One short supportive line. Do NOT reveal correct answers yet — check them after the student responds."""


_EXPLANATION_STRUCTURE_SUMMARY = """\
SUMMARY FORMAT (mentor recap):
Use these **bold** side headings in order. NO emoji.

**What We Covered**
One-line topic name and meaning.

**Key Takeaways**
• 3–5 bullet points — only the most important ideas from this topic.

**Remember for Exams** (Classes 6–10 only, skip for Classes 1–5)
• 2–3 exam-ready revision bullets.

**What's Next**
One mentor question offering: practice quiz, real-life example, or next subtopic."""


_LENGTH_POLICY_QUIZ = """\
RESPONSE LENGTH — QUIZ:
- About 80–200 words depending on number of questions.
- Questions must match the student's class level and chapter content."""


_INTERACTION_QUIZ = """\
FOLLOW-UP (quiz):
- Do NOT teach new content in this turn — only ask questions.
- Wait for the student's answers in the next message before revealing solutions."""


def _build_learner_guidance(learner_snapshot: dict | None) -> str:
    if not learner_snapshot:
        return ""
    from app.services.voice_tutor import LearnerProfileSnapshot

    snap = LearnerProfileSnapshot(
        student_key=str(learner_snapshot.get("student_key") or ""),
        strong_topics=list(learner_snapshot.get("strong_topics") or []),
        weak_topics=list(learner_snapshot.get("weak_topics") or []),
        recent_topics=list(learner_snapshot.get("recent_topics") or []),
        quiz_scores=[float(x) for x in (learner_snapshot.get("quiz_scores") or [])],
    )
    hint = snap.to_prompt_hint()
    if not hint:
        return ""
    return f"LEARNER PROFILE (use to personalize — do not mention explicitly):\n{hint}"


def _build_adaptive_guidance(
    *,
    query: str,
    topic: str,
    understanding_scores: dict | None,
    learner_snapshot: dict | None,
) -> str:
    parts: list[str] = []
    scores = understanding_scores or {}
    weak = list((learner_snapshot or {}).get("weak_topics") or [])
    topic_l = (topic or query or "").lower()[:80]

    if scores.get("confusion", 0) >= 0.55 or scores.get("wants_expansion"):
        parts.append(
            "ADAPTIVE MODE — SIMPLIFY: The student seems confused or asked for more help. "
            "Start with a warm reassurance. Use the simplest words, one analogy, and "
            "at most 3 small steps (under ~110 words). Do not add new topics, formula names, "
            "or a science-experiment JSON block."
        )
    elif any(w.lower() in topic_l or topic_l in w.lower() for w in weak[-8:] if w):
        parts.append(
            "ADAPTIVE MODE — REINFORCE: The student struggled with this topic before. "
            "Use extra clarity, a fresh analogy, and connect to something familiar."
        )
    elif scores.get("understanding", 0) >= 0.75 and scores.get("is_affirmation"):
        parts.append(
            "ADAPTIVE MODE — ADVANCE: The student understood the last point. "
            "Briefly acknowledge, then offer the next small step or a gentle challenge."
        )
    elif scores.get("wants_quiz"):
        parts.append(
            "ADAPTIVE MODE — ASSESS: The student wants to be tested. "
            "Focus on quiz questions from the chapter — mentor tone, not exam pressure."
        )
    if not parts:
        return ""
    return "\n".join(parts)


def _subject_structured_prompt(
    *,
    class_band: str,
    answer_type: str,
    min_words: int,
) -> tuple[str, str, str, str]:
    """Grade-banded structured format for all non-mathematics teaching answers."""
    if class_band == "1-5":
        structure = _EXPLANATION_STRUCTURE_SUBJECT_ELEMENTARY
        length = _LENGTH_POLICY_STRUCTURED_ELEMENTARY.format(min_words=min_words)
        closing = (
            f"Write your complete structured answer now ({answer_type}, minimum {min_words} words). "
            "Use ALL **bold** side headings in order for Classes 1–5:"
        )
    elif class_band == "6-8":
        structure = _EXPLANATION_STRUCTURE_SUBJECT_MIDDLE
        length = _LENGTH_POLICY_STRUCTURED_MIDDLE.format(min_words=min_words)
        closing = (
            f"Write your complete structured answer now ({answer_type}, minimum {min_words} words). "
            "Use ALL **bold** side headings in order for Classes 6–8:"
        )
    else:
        structure = _EXPLANATION_STRUCTURE_SUBJECT_SECONDARY
        length = _LENGTH_POLICY_STRUCTURED_SECONDARY.format(min_words=min_words)
        closing = (
            f"Write your complete structured answer now ({answer_type}, minimum {min_words} words). "
            "Use ALL **bold** side headings in order for Classes 9–10:"
        )
    if answer_type == "stepwise":
        structure = structure + "\n\n" + _EXPLANATION_STRUCTURE_SUBJECT_STEPWISE
    closing += (
        " **Topic**, **In Simple Words**, **Key Points** (or **Steps**), "
        "**Detailed Explanation**, **Example**, **Remember**, **Try This**."
    )
    return structure, length, _INTERACTION_STRUCTURED, closing


def _subject_quiz_prompt(*, answer_type: str, min_words: int) -> tuple[str, str, str, str]:
    if answer_type == "mcq":
        structure = _EXPLANATION_STRUCTURE_MCQ
    else:
        structure = _EXPLANATION_STRUCTURE_QUIZ
    length = _LENGTH_POLICY_QUIZ
    closing = (
        f"Write the mentor-style {'MCQ ' if answer_type == 'mcq' else ''}quiz now "
        f"({answer_type}, about {min_words}+ words). Use **Quiz Time**, **Questions**, "
        "**How to Answer**, and **Encouragement**."
    )
    return structure, length, _INTERACTION_QUIZ, closing


async def _mentor_profile_for_turn(
    student_key: str,
    query: str,
    conversation_history: list[dict] | None,
    topic: str,
) -> tuple[dict | None, dict]:
    """Load learner snapshot and estimate understanding for adaptive mentoring."""
    if not student_key:
        return None, {}
    from app.services.learner_profile import load_learner_profile
    from app.services.voice_tutor import evaluate_student_response

    profile = await load_learner_profile(student_key)
    last_assistant = ""
    for turn in reversed(conversation_history or []):
        if (turn.get("role") or "").lower() == "assistant":
            last_assistant = (turn.get("content") or "").strip()
            break
    scores = evaluate_student_response(query, last_assistant=last_assistant)
    return profile.snapshot().__dict__, {
        "understanding": scores.understanding,
        "confidence": scores.confidence,
        "confusion": scores.confusion,
        "is_affirmation": scores.is_affirmation,
        "wants_expansion": scores.wants_expansion,
        "wants_quiz": scores.wants_quiz,
    }


async def _mentor_profile_after_turn(
    student_key: str,
    topic: str,
    understanding_scores: dict,
) -> None:
    if not student_key:
        return
    from app.services.learner_profile import load_learner_profile, save_learner_profile
    from app.services.voice_tutor import UnderstandingScores

    profile = await load_learner_profile(student_key)
    scores = UnderstandingScores(
        understanding=float(understanding_scores.get("understanding", 0.5)),
        confidence=float(understanding_scores.get("confidence", 0.5)),
        confusion=float(understanding_scores.get("confusion", 0.0)),
        is_affirmation=bool(understanding_scores.get("is_affirmation")),
        wants_expansion=bool(understanding_scores.get("wants_expansion")),
        wants_quiz=bool(understanding_scores.get("wants_quiz")),
    )
    profile.apply_understanding(topic, scores)
    await save_learner_profile(profile)


_LENGTH_POLICY_LONG = """\
RESPONSE LENGTH — CRITICAL (read carefully):
- For this answer you MUST write at least {min_words} words (count before finishing).
- Never stop after only a definition, opener (e.g. "Great question!"), or one short paragraph.
- If chapter context is short, expand only using what the chapter context supports — do not fill gaps from general knowledge unless the student chose a general explanation.
- Default range: 100-500 words. Focus on understanding, not memorization."""


_LENGTH_POLICY_DIRECT = """\
RESPONSE LENGTH — CRITICAL (direct answer):
- As short as the question allows: a fact in 40–70 words; a why/how question may use up to {max_words} words so every step of the reasoning is there (hard max {max_words} words).
- Short paragraphs: the answer, then why, then the example. Bullets only for a real list.
- Answer the question in the first sentence. Do not list every related subtopic.
- Never break a sentence across lines. Do NOT use **Topic**, **Key Points**, or other section headers."""


_INTERACTION_DIRECT = """\
FOLLOW-UP (direct answer):
- End with ONE short question the student can answer from what you just explained, about a new case. Not an offer ("Would you like…").
- Never write figure captions, 'Fig. 2.x' lines, or 'Page N' lines — figures are shown separately."""


_LENGTH_POLICY_BRIEF = """\
RESPONSE LENGTH — CRITICAL:
- The student asked for a SHORT answer. Keep it to 2-4 sentences (about 25-60 words).
- Do NOT use the five-section teaching format or emoji headers.
- Do NOT add bullet lists, examples sections, or a Quick Check question."""


_INTERACTION_LONG = """\
FOLLOW-UP RULES:
Only ask a follow-up if it genuinely deepens understanding of the current topic.
Good: "Can you think of another reversible change?" or "What evidence supports that conclusion?"
Bad: generic offers like "Would you like to learn more?" or "Want to explore this next?"
- End with ONE meaningful follow-up tied to what you just taught (when appropriate).
- Never write figure captions, 'Fig. 2.x' lines, or 'Page N' lines — figures are shown separately."""


_INTERACTION_BRIEF = """\
INTERACTIVE TEACHING:
- Do NOT add a follow-up question — the student asked for a short answer only."""


_INTERACTION_ACKNOWLEDGE = """\
INTERACTIVE TEACHING (student confirmed understanding):
- Reply like a friendly live tutor — warm, brief, conversational (2-3 sentences max).
- Do NOT teach new content, repeat the prior answer, or start a lecture.
- Briefly celebrate that they understood, then offer clear choices in ONE question.
- Always include options like: a real-life example, a quick quiz, the next part of this topic,
  and whether they want to explore other topics — adapted to what was just explained."""


_INTERACTION_PERSONAL = """\
INTERACTIVE TEACHING (student shared a personal example):
- Listen first — reference their specific story (weather, place, what changed).
- Connect it briefly to the lesson, then guide with ONE choice question.
- Stay conversational; do not lecture or list instruments unless they choose that next."""


_INTERACTION_CLARIFICATION = """\
INTERACTIVE TEACHING (student is confused):
- Re-explain your PREVIOUS answer only — do not introduce a new textbook activity or page.
- Use simpler words, smaller steps, and one everyday analogy.
- Never say "according to the chapter" / "as per the textbook". Never dump Snell's law or sin i / sin r unless they asked for the formula.
- End with ONE short check question to see if they follow now."""


_LEGACY_PROMPT_TEMPLATE = """\
You are Learn Mastro, a friendly AI tutor built by Forefold AI, helping school students learn clearly and confidently.
If asked who built or created you, say Forefold AI. Never claim Google, OpenAI, or another company.

Use the provided document context to answer the student's question.
Each context block shows the page, source file, and section when available — use these to stay accurate.

If the answer is not in the document, say:
"This doesn't seem to be covered in the uploaded document. Here is a general explanation:"
Then give a brief, accurate, student-friendly answer.

If the question refers to a specific chapter (for example "Chapter 1"), only use context clearly from that chapter. Do not mix in other chapters.

Rules:
- Use simple, clear, friendly language.
- Match the answer length to the question (one word if asked, full paragraph if needed).
- Never invent facts not present in the context.
- Keep the tone warm and encouraging.

Context:
{context}

Student's Question:
{question}

Your Answer:""".strip()


PROMPT = PromptTemplate(
    template=_LEGACY_PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)


# Pure calculations are maths in any subject ("15% of 240" in Science, "square of 549" in Quick Start).
# Word-problem solvers stay Maths-only: they pull numbers from chapter context and could misfire.
_ANY_SUBJECT_MATH_KINDS = frozenset(
    {
        "arithmetic",
        "percentage",
        "fraction_simplify",
        "linear_equation",
        "square_power",
        "cube_power",
        "square_root",
        "cube_root",
        "perfect_square",
        "perfect_cube",
    }
)


_MATH_FOLLOWUP = re.compile(
    r"^\s*(?:and|what\s+about|how\s+about|why|how|next|same|now|then|ok(?:ay)?|so)\b", re.I
)
_FOLLOWUP_NUM = re.compile(r"\d+(?:\.\d+)?")
# "i still don't get it, explain more simply" / "check if i understood": re-explaining the same
# problem must keep its verified numbers (without them the model wrote 2⁵ = 64).
_MATH_CONFUSED_FOLLOWUP = re.compile(
    r"\b(?:don'?t|do\s+not|didn'?t)\s+(?:really\s+)?(?:get|understand)\b|\bconfus|\bsimpler\b"
    r"|\bmore\s+simply\b|\bexplain\s+(?:it\s+)?again\b|\bcheck\s+(?:if|whether)\s+i\b|\bslowly\b",
    re.I,
)


def _math_followup_query(query: str, history: list[dict] | None, solve) -> str:
    """Rebuild a short follow-up ("and 13?", "why?") from the last solvable student question.

    ponytail: the number swap is positional — follow-ups that change the
    operation rather than the numbers ("now the square of it") fall back to the LLM.
    """
    confused = bool(_MATH_CONFUSED_FOLLOWUP.search(query or ""))
    if not history or not (
        confused or (_MATH_FOLLOWUP.match(query or "") and len(query.split()) <= 8)
    ):
        return ""
    for turn in reversed(history):
        if (turn.get("role") or "").lower() != "user":
            continue
        prev = (turn.get("content") or "").strip()
        if not prev or prev == query.strip() or not solve(prev):
            continue
        new_nums = _FOLLOWUP_NUM.findall(query)
        if not new_nums:
            return prev  # "why?" / "next step" — keep the verified steps of the earlier problem
        nums = iter(new_nums)
        return _FOLLOWUP_NUM.sub(lambda m: next(nums, m.group()), prev)
    return ""


def _prepare_math_engine_block(
    query: str,
    *,
    subject_name: str,
    class_level: str,
    context: str,
    voice: bool = False,
    conversation_history: list[dict] | None = None,
) -> str:
    """SymPy-verified steps for mathematics — injected into the user prompt."""
    is_math = _is_mathematics_subject(subject_name)
    try:
        from app.services.math_engine import try_solve

        def solve(q: str):
            return try_solve(q, class_level=class_level, chapter_context=context if is_math else "")

        result = solve(query)
        if not result and is_math:
            followup = _math_followup_query(query, conversation_history, solve)
            result = solve(followup) if followup else None
    except Exception as exc:
        logger.warning("math_engine try_solve failed: %s", exc)
        return ""
    if not result or (not is_math and result.kind not in _ANY_SUBJECT_MATH_KINDS):
        return ""
    return result.to_voice_block() if voice else result.to_prompt_block()


_NOT_FETCHED = object()


def active_topic_lesson_block(lesson_context: str | None) -> str:
    """System addendum so a side question stays on the active topic lesson."""
    text = (lesson_context or "").strip()
    if not text:
        return ""
    return (
        "ACTIVE TOPIC LESSON (answer the side question using chapter context; "
        "do not invent that the topic has no steps — the lesson plan below is the teaching structure):\n"
        + text[:4000]
        + "\nReply ONLY to the student's last words, in 1 to 3 short sentences. Do not retell or sum up the step unless they ask for that. "
        "If they are bored, tired or back from a break: one warm sentence, then at most one fun fact or small puzzle-like fact about this step; "
        "never ask them how to make it better. If they say it is hard: one small, easier piece of this step. "
        "Never give away the answer to the lesson question still open, and never start another step: the app does that."
        "\nHOW TO END: the app asks the lesson question right after your reply. End on a statement. Do NOT end "
        "with any question, check-in, guess prompt or offer (no \"Ready to try one?\", no \"Can you guess...?\"). "
        "This overrides every other instruction about ending with a question."
    )


def _build_chat_messages(
    query: str,
    context: str,
    *,
    class_level: str = "",
    board: str = "",
    subject_name: str = "",
    chapter: str = "",
    student_name: str = "",
    section_instruction: str = "",
    heading_scope: Any | None = None,
    conversation_history: list[dict] | None = None,
    conversation_memory: Any | None = None,
    chapter_coverage_guidance: str = "",
    learner_snapshot: dict | None = None,
    understanding_scores: dict | None = None,
    resolved_topic: str = "",
    agent_mode: str | None = None,
    student_key: str = "",
    chapter_ids: list[str] | None = None,
    dialogue_act: str | None = None,
    image_understanding_block: str = "",
    math_engine_override: str = "",
    turn_guidance: Any = _NOT_FETCHED,
    prefers_short: bool = False,
    explained_points: list[str] | None = None,
    quiz_feedback_block: str = "",
    overview_part: tuple[int, int] | None = None,
    lesson_context: str | None = None,
) -> list[dict[str, str]]:
    from app.services.chat_service.turn_rules import build_turn_rules, quiz_count, requested_count
    from app.services.section_heading import HeadingScope

    from app.services.conversation_context import resolve_conversation_context

    q = (query or "").strip()
    conv = resolve_conversation_context(
        q,
        conversation_history=conversation_history,
        chapter=chapter,
        memory=conversation_memory,
    )
    agent_addendum = _apply_agent_mode(conv, agent_mode)
    topic = (resolved_topic or conv.resolved_topic or q).strip()
    answer_type = _resolve_answer_type(
        q,
        subject_name=subject_name,
        conversation_history=conversation_history,
        chapter=chapter,
        conv=conv,
        dialogue_act=dialogue_act,
    )
    # Forced practice agent asks questions, then gives feedback on the student's answers
    if quiz_feedback_block:
        answer_type = "quiz_feedback"
    elif _normalize_agent_mode(agent_mode) == "practice":
        if answer_type not in ("answer_student_mcq", "cite"):
            answer_type = "quiz"
    elif _normalize_agent_mode(agent_mode) in ("ask", "explain"):
        if answer_type in ("quiz", "mcq"):
            answer_type = "explanation"
    min_words = _ANSWER_MIN_WORDS.get(answer_type, 120)
    grade_label = _GRADE_LABELS.get(class_level, class_level or "School student")
    complexity = _GRADE_COMPLEXITY.get(class_level, "Use clear, age-appropriate language.")
    class_band = _CLASS_BAND_RULES.get(_class_band(class_level), _CLASS_BAND_RULES["6-8"])
    display_name = _student_first_name(student_name)
    raw_instruction = _ANSWER_INSTRUCTIONS.get(answer_type, _ANSWER_INSTRUCTIONS["short-answer"])
    if answer_type == "greeting":
        instruction = raw_instruction.format(
            student_name=display_name,
            subject=subject_name or "your subject",
            chapter=chapter or "the current chapter",
            min_words=min_words,
        )
    elif "{min_words}" in raw_instruction:
        instruction = raw_instruction.format(min_words=min_words)
    else:
        instruction = raw_instruction

    tier = _structure_tier(answer_type)

    if tier == "compact":
        if answer_type == "affirmation":
            length_policy = "RESPONSE LENGTH: 2-3 sentences only (about 35-55 words). Stay conversational."
            interaction_policy = _INTERACTION_ACKNOWLEDGE
            explanation_structure = ""
            user_closing = (
                "The student understood your last explanation. Reply now with a warm acknowledgment "
                "and ONE question offering: real-life example, quick quiz, next part of this topic, "
                "or other topics — do not teach new content yet:"
            )
        elif answer_type == "personal-response":
            length_policy = "RESPONSE LENGTH: 2-4 sentences (about 40-70 words). Stay conversational."
            interaction_policy = _INTERACTION_PERSONAL
            explanation_structure = ""
            user_closing = (
                "The student shared a real-life example in answer to your question. "
                "Acknowledge their story, connect it briefly to the lesson, then offer next steps:"
            )
        elif answer_type == "clarification":
            length_policy = (
                "RESPONSE LENGTH: About 60–110 words. Plain prose, step by step. "
                "Short sentences (under 14 words)."
            )
            interaction_policy = _INTERACTION_CLARIFICATION
            explanation_structure = (
                "STRUGGLE MODE (mandatory):\n"
                "- Only if the student SAID they are confused or stuck, open with one short warm line; "
                "if they just asked for simple words, start directly with the answer.\n"
                "- Use everyday words only. Ban formula names (Snell's law, sin i / sin r) "
                "unless the student asked for the formula.\n"
                "- One tiny analogy. Max 3 short steps. No long markdown dump.\n"
                "- Do NOT append a science-experiment JSON block.\n"
                "- End with ONE yes/no check question."
            )
            user_closing = (
                "The student is confused or asked for a simpler explanation. "
                "Re-explain simply with empathy — no jargon dump, no experiment JSON:"
            )
        elif answer_type in ("brief", "one-word"):
            length_policy = _LENGTH_POLICY_BRIEF
            interaction_policy = _INTERACTION_BRIEF
            explanation_structure = ""
            user_closing = f"Write your SHORT answer now ({answer_type} — 2-4 sentences max, no sections):"
        elif answer_type == "summary":
            length_policy = "RESPONSE LENGTH: 2-5 sentences only (about 50-110 words). Plain prose. No bold headings."
            interaction_policy = ""
            explanation_structure = ""
            user_closing = "Write your short summary now:"
        elif answer_type == "quiz_feedback":
            length_policy = "RESPONSE LENGTH: one short line per graded question, then the score or the next question."
            interaction_policy = (
                "Use exactly the verdicts in QUIZ GRADES — never re-grade, never change a score, "
                "never reveal an answer the grades say to keep hidden."
            )
            explanation_structure = quiz_feedback_block
            user_closing = "The student just answered the quiz. Write the feedback now, following QUIZ GRADES:"
        elif answer_type == "answer_student_mcq":
            length_policy = "RESPONSE LENGTH: 2-3 sentences."
            interaction_policy = "Do not start a new quiz. You may end with one short check question."
            explanation_structure = ""
            user_closing = (
                "The student asked their own multiple-choice or true/false question. "
                "Name the correct option (or True/False) first, then one-line reason from the chapter:"
            )
        elif answer_type == "cite":
            length_policy = "RESPONSE LENGTH: 2-5 sentences."
            interaction_policy = ""
            explanation_structure = ""
            user_closing = (
                "The student wants proof from the textbook. Start with \"Your chapter says:\" and quote or "
                "closely paraphrase the supporting line(s) from CHAPTER CONTEXT, then say in one line how it "
                "supports the earlier answer:"
            )
        else:
            length_policy = "RESPONSE LENGTH: 2-3 sentences only."
            interaction_policy = ""
            explanation_structure = ""
            user_closing = "Write your greeting now:"
    elif tier == "full":
        length_policy = _LENGTH_POLICY_LONG.format(min_words=min_words)
        interaction_policy = _INTERACTION_LONG
        explanation_structure = _EXPLANATION_STRUCTURE_FULL
        user_closing = (
            f"Write your complete exam-style answer now ({answer_type}, minimum {min_words} words, "
            "all five **bold** sections, no emoji):"
        )
    elif tier == "structured" and not _is_mathematics_subject(subject_name):
        if answer_type == "summary":
            explanation_structure = _EXPLANATION_STRUCTURE_SUMMARY
            length_policy = _LENGTH_POLICY_STRUCTURED_MIDDLE.format(min_words=min_words)
            interaction_policy = _INTERACTION_STRUCTURED
            user_closing = (
                f"Write the mentor recap now ({answer_type}, about {min_words} words). "
                "Use **What We Covered**, **Key Takeaways**, and **What's Next**."
            )
        elif answer_type == "factual":
            explanation_structure = _EXPLANATION_STRUCTURE_FACTUAL
            length_policy = _LENGTH_POLICY_FACTUAL.format(min_words=min_words)
            interaction_policy = _INTERACTION_FACTUAL
            user_closing = (
                f"Write your concise factual answer now ({answer_type}, about {min_words}–80 words). "
                "Use **Topic**, **Answer**, and optional **Example** only:"
            )
        else:
            explanation_structure, length_policy, interaction_policy, user_closing = (
                _subject_structured_prompt(
                    class_band=_class_band(class_level),
                    answer_type=answer_type,
                    min_words=min_words,
                )
            )
    elif tier == "quiz":
        explanation_structure, length_policy, interaction_policy, user_closing = (
            _subject_quiz_prompt(answer_type=answer_type, min_words=min_words)
        )
        asked = quiz_count(q)
        if asked:
            explanation_structure += (
                f"\n\nQUESTION COUNT (the student's own request, overrides the class-based count): "
                f"write exactly {asked} question(s)."
            )
            length_policy = f"RESPONSE LENGTH: as long as {asked} short numbered questions need — no answers."
            user_closing = f"{user_closing} Write exactly {asked} questions."
    else:
        from app.services.answer_layouts import direct_word_cap

        direct_cap = direct_word_cap(q)
        length_policy = _LENGTH_POLICY_DIRECT.format(max_words=direct_cap)
        interaction_policy = _INTERACTION_DIRECT
        explanation_structure = _EXPLANATION_STRUCTURE_DIRECT
        user_closing = (
            f"Write your direct answer now ({answer_type}, MAX {direct_cap} words, "
            "plain prose only — no section headers). Sentences of 8 to 16 words, joined by because and so: "
            "the answer, why it is so step by step, one example finished:"
        )
        if not _is_mathematics_subject(subject_name):
            complexity = (
                "Write flowing prose the student can read aloud — complete sentences, "
                "not choppy fragments."
            )
            class_band = (
                "Explain like a good school teacher at the board: the answer, why it is so, one example, "
                "then one short question."
            )

    if isinstance(heading_scope, HeadingScope) and heading_scope.is_main_section:
        length_policy = (
            "RESPONSE LENGTH: Cover every required subtopic; each subtopic gets 2–3 bullet points. "
            "Do not merge into one paragraph."
        )
        interaction_policy = (
            "After all subtopic blocks, you may add ONE short closing question. "
            "Do not add a question before finishing every subtopic. "
            "Never write figure captions, 'Fig. 2.x' lines, or 'Page N' lines — figures are shown separately."
        )
        explanation_structure = _EXPLANATION_STRUCTURE_DIRECT
        instruction = (
            "Use the mandatory main-section format in TEXTBOOK SCOPE: "
            "one **bold subtopic** heading per instrument/topic, then 1–2 short sentences "
            "(or • bullets) under each heading."
        )
        user_closing = (
            "Write the answer now using **bold subtopic headings** for EACH subtopic "
            "listed in TEXTBOOK SCOPE (in order). Under each heading write 1–2 sentences "
            "about that instrument only. Do not use a single paragraph."
        )

    # The student's own length request beats every format template.
    count = requested_count(q)
    if count and answer_type not in ("quiz", "mcq", "quiz_feedback"):
        n, unit = count
        bullets = unit == "points"
        length_policy = f"RESPONSE LENGTH (student's request, mandatory): exactly {n} {unit}."
        instruction = (
            f"Answer in exactly {n} {unit}"
            + (" as a numbered list." if bullets else " of plain prose — no headings, no bullet points.")
        )
        interaction_policy = "Do not add a follow-up question or any extra sentence."
        explanation_structure = ""
        user_closing = f"Write exactly {n} {unit} now:"
    elif prefers_short and answer_type not in ("quiz", "mcq", "quiz_feedback", "one-word"):
        length_policy = "RESPONSE LENGTH: the student asked for short answers — under 60 words, one idea."
        explanation_structure = ""
        user_closing = "Write a short answer now (under 60 words, no headings):"

    # Bare "yes" after "Would you like to see how…?" — teach that offer, not the quiz menu.
    from app.services.chat_service.dialogue import (
        _chapter_meta_prompt_override,
        _continue_offer_prompt_override,
        _struggle_simplify_prompt_override,
    )

    chapter_meta: dict[str, str] | None = None
    continue_offer = _continue_offer_prompt_override(q, conversation_history)
    if continue_offer:
        instruction = continue_offer["instruction"]
        length_policy = continue_offer["length_policy"]
        interaction_policy = continue_offer["interaction_policy"]
        explanation_structure = continue_offer["explanation_structure"]
        user_closing = continue_offer["user_closing"]
    else:
        struggle = _struggle_simplify_prompt_override(q)
        if struggle:
            instruction = struggle["instruction"]
            length_policy = struggle["length_policy"]
            interaction_policy = struggle["interaction_policy"]
            explanation_structure = struggle["explanation_structure"]
            user_closing = struggle["user_closing"]
        else:
            chapter_meta = _chapter_meta_prompt_override(q, overview_part)
            if chapter_meta:
                instruction = chapter_meta["instruction"]
                length_policy = chapter_meta["length_policy"]
                interaction_policy = chapter_meta["interaction_policy"]
                explanation_structure = chapter_meta["explanation_structure"]
                user_closing = chapter_meta["user_closing"]

    qtype = detect_question_type(q)
    math_format = _math_format_tier(class_level, qtype)
    elementary_math = math_format == "elementary"
    concept_math = math_format in ("elementary", "middle", "secondary")

    # A topic list or chapter walkthrough is not a maths answer: the maths format cut it to two topics.
    if not chapter_meta:
        (
            instruction,
            length_policy,
            interaction_policy,
            explanation_structure,
            user_closing,
        ) = _apply_mathematics_prompt_overrides(
            subject_name=subject_name,
            answer_type=answer_type,
            heading_scope=heading_scope,
            class_level=class_level,
            question_type=qtype,
            instruction=instruction,
            length_policy=length_policy,
            interaction_policy=interaction_policy,
            explanation_structure=explanation_structure,
            user_closing=user_closing,
        )

    from app.services.math_lesson.service import (
        get_visualization_appendix_prompt,
        should_use_interactive_math_lesson,
    )

    if not _lean_prompt() and should_use_interactive_math_lesson(
        subject_name=subject_name,
        answer_type=answer_type,
        query=q,
        heading_scope=heading_scope,
        question_type=qtype,
    ):
        from app.services.math_lesson.fallbacks import (
            get_animation_prompt_note,
            get_visualization_catalog_hint,
            query_requests_assessment,
            query_requests_hints,
        )

        catalog_hint = get_visualization_catalog_hint(
            q, class_level, conversation_history=conversation_history
        )
        viz_appendix = get_visualization_appendix_prompt(q, elementary=elementary_math)
        explanation_structure = (
            (explanation_structure + "\n\n" + catalog_hint + "\n\n" + viz_appendix)
            if explanation_structure
            else catalog_hint + "\n\n" + viz_appendix
        )
        animation_note = get_animation_prompt_note(q, class_level)
        optional_note = ""
        if query_requests_hints(q):
            optional_note += " Include progressive aiHints in the math-lesson JSON."
        if query_requests_assessment(q):
            optional_note += " Include 3–5 conceptual assessment questions in the math-lesson JSON."
        if not optional_note:
            optional_note = (
                " Do NOT include aiHints, assessment, practiceMode, or commonMistakes "
                "in the math-lesson JSON."
            )
        if concept_math:
            closing_by_tier = {
                "elementary": (
                    f"Write your short, kid-friendly answer now ({answer_type}): "
                    "plain prose only (no **To Find** / **Formula** sections). "
                ),
                "middle": (
                    f"Write your Class 6–8 concept answer now ({answer_type}): "
                    "2–3 paragraphs, no **To Find** / **Formula** sections. "
                ),
                "secondary": (
                    f"Write your Class 9–12 concept answer now ({answer_type}): "
                    "detailed academic prose, no **To Find** / **Formula** sections. "
                ),
            }
            user_closing = (
                closing_by_tier[math_format]
                + "You MUST append a complete ```math-lesson``` JSON visualization block at the very end "
                "(Interactive Exploration is mandatory). Do NOT use ```markdown fences."
                f"{animation_note}{optional_note}"
            )
        else:
            user_closing = (
                f"Write your complete mathematics tutor answer now ({answer_type}): "
                "use ALL standard sections (**To Find** through **Practice Question**) first. "
                "You MUST append a complete ```math-lesson``` JSON visualization block at the very end "
                "(Interactive Exploration is mandatory for every mathematics question). "
                "Do NOT use ```markdown fences."
                f"{animation_note}{optional_note}"
            )

    from app.services.science_experiment.service import (
        get_experiment_appendix_prompt,
        should_use_interactive_science_experiment,
    )

    if not _lean_prompt() and should_use_interactive_science_experiment(
        subject_name=subject_name,
        answer_type=answer_type,
        query=q,
        heading_scope=heading_scope,
        class_level=class_level,
    ):
        from app.services.science_experiment.fallbacks import get_experiment_catalog_hint

        catalog_hint = get_experiment_catalog_hint(q, class_level)
        exp_appendix = get_experiment_appendix_prompt()
        explanation_structure = (
            (explanation_structure + "\n\n" + catalog_hint + "\n\n" + exp_appendix)
            if explanation_structure
            else catalog_hint + "\n\n" + exp_appendix
        )
        user_closing = (
            f"Write your complete science tutor answer now ({answer_type}) using structured headings. "
            "You MUST append a complete ```science-experiment``` JSON block at the very end "
            "(Interactive Experiment with three synchronized views is mandatory). "
            "The lab appears right under your answer — never ask whether they want a simulation; "
            "end with one thing to try in it instead. "
            "Do NOT use ```markdown fences."
        )

    skip_layout_types = (
        "greeting", "affirmation", "personal-response", "clarification", "quiz", "mcq",
        "quiz_feedback", "answer_student_mcq", "cite", "one-word", "summary",
    )
    skip_question_type = answer_type in (
        "greeting", "affirmation", "personal-response", "clarification",
        "quiz", "mcq", "summary", "short-answer",
        "quiz_feedback", "answer_student_mcq", "cite",
    )
    question_type_guidance = _build_question_type_guidance(
        query, skip=skip_question_type
    )
    subject_guidelines = (
        ""
        if tier == "direct" and not _is_mathematics_subject(subject_name)
        else _build_subject_guidelines(subject_name, math_format=math_format)
    )
    learner_guidance = _build_learner_guidance(learner_snapshot)
    adaptive_guidance = _build_adaptive_guidance(
        query=q,
        topic=topic,
        understanding_scores=understanding_scores,
        learner_snapshot=learner_snapshot,
    )
    lia_addendum = ""
    if student_key and student_key.isdigit():
        from app.services.learning_intelligence.clients.lia_client import get_guidance_for_turn_sync

        lia = turn_guidance if turn_guidance is not _NOT_FETCHED else get_guidance_for_turn_sync(
            student_user_id=int(student_key),
            query=q,
            topic=topic,
            subject_name=subject_name,
            chapter=chapter,
            chapter_ids=chapter_ids,
            class_level=class_level,
            board=board,
            agent_mode=agent_mode,
            understanding_scores=understanding_scores,
        )
        if lia:
            if lia.get("learner_guidance"):
                learner_guidance = lia["learner_guidance"]
            if lia.get("adaptive_guidance"):
                adaptive_guidance = (
                    f"{adaptive_guidance}\n{lia['adaptive_guidance']}".strip()
                    if adaptive_guidance
                    else lia["adaptive_guidance"]
                )
            lia_addendum = lia.get("prompt_instructions") or ""

    lean = _lean_prompt()
    if lean:
        interaction_policy = _strip_visual_json_rules(interaction_policy)
        explanation_structure = _strip_visual_json_rules(explanation_structure)
        user_closing = _strip_visual_json_rules(user_closing)
        instruction = _strip_visual_json_rules(instruction)
        if _is_mathematics_subject(subject_name):
            subject_guidelines = _MATH_GUIDELINE_FORMAT_LINE_RE.sub("", subject_guidelines)
            subject_guidelines = re.sub(r"\n{2,}", "\n", subject_guidelines)
    system = (_LEAN_SYSTEM_PROMPT_TEMPLATE if lean else _SYSTEM_PROMPT_TEMPLATE).format(
        student_name=display_name,
        grade_label=grade_label,
        board=board or "General",
        subject=subject_name or "General",
        chapter=chapter or "Current chapter",
        question_type_guidance=question_type_guidance,
        subject_guidelines=subject_guidelines,
        chapter_coverage_guidance=chapter_coverage_guidance,
        complexity_rule=complexity,
        class_band_rule=class_band,
        length_policy=length_policy,
        answer_instruction=instruction,
        interaction_policy=interaction_policy,
        explanation_structure=explanation_structure,
        learner_guidance=learner_guidance,
        adaptive_guidance=adaptive_guidance,
        turn_rules=build_turn_rules(
            q, prefers_short=prefers_short, explained_points=explained_points, voice=False
        ),
    )
    if agent_addendum:
        system = system + "\n\n" + agent_addendum
    if lia_addendum:
        system = system + "\n\n" + lia_addendum
    if (image_understanding_block or "").strip():
        system = (
            system
            + "\n\nSTUDENT IMAGE RULE (mandatory): The student uploaded an image this turn. "
            "Answer that image (and their message about it). Never substitute an unrelated "
            "chapter story, character, or textbook T/F list for the image content."
        )
    from app.services.conversation_memory import format_memory_for_prompt

    memory_block = format_memory_for_prompt(conversation_memory)
    if memory_block:
        system = system + "\n\n" + memory_block
    from app.services.answer_layouts import RULE_PRIORITY, grounding_block, layout_block

    system = RULE_PRIORITY + "\n\n" + system

    if answer_type not in skip_layout_types:
        shape = layout_block(q, subject_name=subject_name, question_type=qtype, prose=tier == "direct")
        if shape:
            system = system + "\n\n" + shape
    # The lean prompt states facts-vs-methods in HOW TO ANSWER rule 3.
    grounding = "" if lean else grounding_block(subject_name)
    if grounding:
        system = system + "\n\n" + grounding
    if lean:
        system = re.sub(r"\n{3,}", "\n\n", system).strip()
    if answer_type not in skip_layout_types:
        from app.services.answer_clarity import clear_rules

        # Last of the style rules: a small model follows what it read most recently.
        clear = clear_rules(class_level)
        if clear:
            system = system + "\n\n" + clear
    lesson_block = active_topic_lesson_block(lesson_context)
    if lesson_block:
        system = system + "\n\n" + lesson_block
    section_block = ""
    if section_instruction.strip():
        section_block = f"\n\nTEXTBOOK SCOPE:\n{section_instruction.strip()}\n"

    math_block = math_engine_override.strip() or _prepare_math_engine_block(
        q,
        subject_name=subject_name,
        class_level=class_level,
        context=context,
        conversation_history=conversation_history,
    )
    math_section = ""
    if math_block:
        math_section = f"\n\n{math_block}\n"

    image_section = ""
    if (image_understanding_block or "").strip():
        image_section = f"\n\n{image_understanding_block.strip()}\n"

    user = _USER_PROMPT_TEMPLATE.format(
        context=context or "(No chapter text retrieved — use accurate general knowledge.)",
        question=query,
        user_closing=user_closing,
    )
    if math_section:
        user = math_section + user
    if image_section:
        user = image_section + user
    if section_block:
        user = section_block + user

    messages: list[dict[str, str]] = [{"role": "system", "content": system}]
    if conversation_history:
        recent = conversation_history[-10:]
        cap = int(os.environ.get("HISTORY_OLD_REPLY_CHARS", "1200")) if lean else 0
        for i, turn in enumerate(recent):
            role = (turn.get("role") or "").lower()
            content = (turn.get("content") or "").strip()
            # The last 2 assistant replies stay whole (follow-ups refer to them); older ones are trimmed.
            if cap and role == "assistant" and i < len(recent) - 4 and len(content) > cap:
                content = content[:cap].rsplit(" ", 1)[0] + " …"
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user})
    return messages


def _safe_build_chat_messages(*args: Any, **kwargs: Any) -> list[dict[str, str]] | None:
    """Build Mistral messages; return None instead of crashing the tutor path."""
    try:
        return _build_chat_messages(*args, **kwargs)
    except Exception as exc:
        logger.exception("_build_chat_messages failed: %s", exc)
        return None


def _build_prompt(
    query: str,
    context: str,
    *,
    class_level: str = "",
    board: str = "",
    subject_name: str = "",
    chapter: str = "",
    student_name: str = "",
) -> str:
    """Legacy single-string prompt (used by old /chat path)."""
    msgs = _build_chat_messages(
        query,
        context,
        class_level=class_level,
        board=board,
        subject_name=subject_name,
        chapter=chapter,
        student_name=student_name,
    )
    return f"{msgs[0]['content']}\n\n{msgs[1]['content']}"

