"""Neighbour passages, whole section, concept search, chapter brief, NCERT answer key."""

from langchain_core.documents import Document

from app.services import answer_key
from app.services.chapter_brief import brief_chars_for, build_brief, with_brief
from app.services.context_builder import (
    build_context_docs,
    concept_search_query,
    order_chunks,
    with_neighbours,
)


def _doc(text, page, seq=None, section="", uid="7"):
    meta = {"page": page, "textbook_upload_id": uid, "section_number": section, "section_hint": section}
    if seq is not None:
        meta["chunk_seq"] = seq
    return Document(page_content=text, metadata=meta)


# --- concept search ---------------------------------------------------------------------


def test_numerical_problem_searched_by_concept():
    q = concept_search_query("A train travels 60 km/h for 3.5 hours then 45 km/h for 2 hours. Average speed?")
    assert "60" not in q and "3.5" not in q
    assert "speed" in q and "distance" in q and "time" in q


def test_book_references_and_plain_questions_kept():
    assert concept_search_query("Solve Exercise 2.3 Q4") == "Solve Exercise 2.3 Q4"
    assert concept_search_query("What is Fig. 9.3 showing?") == "What is Fig. 9.3 showing?"
    assert concept_search_query("what is a prime number") == "what is a prime number"
    assert "Example 5" in concept_search_query("Explain Example 5 where 3x + 4 = 19")


# --- reading order, neighbours, whole section --------------------------------------------


def test_reading_order_recovered_from_overlap_without_seq():
    tail = "The splitter repeats about fifty tokens of this tail across every cut it makes."
    a = _doc("Alpha starts here. " * 10 + tail, 3)
    b = _doc(tail + " Bravo continues the page text.", 3)
    c = _doc("Charlie is on the next page.", 4)
    assert [d.page_content[:5] for d in order_chunks([c, b, a])] == ["Alpha", "The s", "Charl"]


def test_neighbours_added_in_reading_order():
    chapter = [_doc(f"chunk {i} text", page=i, seq=i) for i in range(10)]
    hits = [chapter[5]]
    out = with_neighbours(hits, order_chunks(chapter), char_budget=10_000)
    assert [d.page_content for d in out] == ["chunk 4 text", "chunk 5 text", "chunk 6 text"]


def test_neighbours_respect_budget():
    chapter = [_doc("x" * 500, page=i, seq=i) for i in range(10)]
    out = with_neighbours([chapter[5]], order_chunks(chapter), char_budget=700)
    assert len(out) == 1


def test_whole_section_sent_when_it_fits():
    chapter = [_doc(f"s1 part {i}", page=i, seq=i, section="2.1") for i in range(3)]
    chapter += [_doc(f"s2 part {i}", page=10 + i, seq=10 + i, section="2.2") for i in range(4)]
    out = build_context_docs([chapter[4]], chapter, char_budget=10_000, scope_kind="general")
    texts = [d.page_content for d in out]
    assert texts[:4] == ["s2 part 0", "s2 part 1", "s2 part 2", "s2 part 3"]


def test_large_section_falls_back_to_neighbours():
    chapter = [_doc("y" * 900, page=i, seq=i, section="3.1") for i in range(20)]
    out = build_context_docs([chapter[8]], chapter, char_budget=3000, scope_kind="general")
    assert 1 <= len(out) <= 3 and chapter[8].page_content in [d.page_content for d in out]


# --- chapter brief ----------------------------------------------------------------------

_CHAPTER = (
    "# 4.1 Magnetic effect\nWhen current flows in a wire it makes a magnetic field. "
    "This phenomenon is known as the magnetic effect of electric current. "
    + "More explanation text about coils and compasses. " * 10
    + "\n# 4.2 Heating effect\nA device that heats water using current is called an immersion rod. "
    + "Filler sentence about safety. " * 10
    + "\n# Snapshots\n � A current carrying coil that behaves as a magnet is called an electromagnet. "
    "� Generation of heat in conductors due to current is the heating effect of current. "
    "� A cell generates current because of chemical reactions.\n"
    "# Keep the curiosity alive\n1. Fill in the blanks: A coil is called ____."
)


def test_brief_has_summary_definitions_sections():
    chunks = [_doc(_CHAPTER, page=1, seq=0, section="4.1 Magnetic effect")]
    brief = build_brief(chunks, max_chars=2000)
    assert "Book's summary:" in brief and "electromagnet" in brief
    assert "chemical reactions" in brief
    assert "immersion rod" in brief  # definition outside the summary
    assert "____" not in brief  # exercise blanks are not definitions
    assert "Keep the curiosity" not in brief


def test_brief_size_and_placement():
    assert brief_chars_for(14000) == 2000 and brief_chars_for(6000) == 1000
    ctx = with_brief("PASSAGES", "BRIEF")
    assert ctx.index("BRIEF") < ctx.index("PASSAGES")
    assert with_brief("PASSAGES", "") == "PASSAGES"


# --- NCERT answer key -------------------------------------------------------------------

_ANSWERS = (
    "# Page No. 10 Page No. 10\n Which numbers are perfect squares? (i) 2032 (ii) 1089  Ans. (ii)  "
    "Find the length of the side of a square whose area is 441 m2.  Ans. 21 m  "
    "Find the smallest square number that is divisible by each of the following numbers: 4, 9, and 10  "
    "Ans. 900  Find the smallest number by which 9408 must be multiplied so that the product is a "
    "perfect square.  Ans. 3; 168"
)


def test_answers_extracted_and_matched():
    chunks = [_doc(_ANSWERS, page=20, seq=0)]
    assert len(answer_key.chapter_entries(chunks)) == 4
    hit = answer_key.find_answer("find the length of the side of a square whose area is 441 m2", chunks)
    assert hit is not None and hit.answer == "21 m"
    assert answer_key.find_answer("Find the side of a square whose area is 625 m2", chunks) is None
    assert answer_key.find_answer("what is a perfect square?", chunks) is None


def test_answer_block_and_disagreement_check():
    chunks = [_doc(_ANSWERS, page=20, seq=0, uid="8")]
    block = answer_key.answer_key_block("smallest square number divisible by 4, 9 and 10", chunks)
    assert "Official answer: 900" in block
    messages = [{"role": "user", "content": block + "\n\nCHAPTER CONTEXT: ..."}]
    assert answer_key.correction_note(messages, "**Final Answer**\n**900**") == ""
    assert "900" in answer_key.correction_note(messages, "**Final Answer**\n**360**")
    assert answer_key.correction_note([{"role": "user", "content": "no key"}], "anything") == ""
