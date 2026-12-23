"""Label grounding for word-based lesson pictures (live voice test 2026-12-21)."""

import app.services.lesson_scene  # noqa: F401  (registers templates; lesson_scene_text imports from it)
from app.services.lesson_scene_text import grounded_label, grounded_note


def test_single_digit_labels_are_checked_not_refused() -> None:
    text = "Person 1 opens every locker. Locker 9 has factors 1, 3, 9."
    assert grounded_label("1", text)
    assert grounded_label("9", text)
    assert not grounded_label("7", text)


def test_ordinals_match_their_numbers() -> None:
    text = "Person 100 toggles the last locker. Person n toggles every nth locker."
    assert grounded_note("Toggles every 100th locker", text)


def test_words_not_in_the_text_are_still_refused() -> None:
    text = "Square numbers have an odd number of factors."
    assert not grounded_label("Possible Square Endings", text)
