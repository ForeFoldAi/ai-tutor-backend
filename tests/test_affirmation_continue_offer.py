"""Yes-please-explain must continue teaching, not the affirmation choice menu."""

from app.services.chat_service import (
    _is_accepting_tutor_continue_offer,
    _is_affirmation_followup,
    _resolve_answer_type,
)
from app.services.chat_service.dialogue import _continue_offer_prompt_override
from app.services.voice_ack import resolve_dialogue_act

_WEATHER_OFFER = (
    "Weather is the state of the Earth’s atmosphere at a particular time and place. "
    "According to the chapter, weather is shaped by elements like temperature, "
    "precipitation, atmospheric pressure, wind, and humidity.\n\n"
    "Would you like to explore how one of these elements affects daily life?"
)

_LEGITIMATE_GOVT_OFFER = (
    "Take Nannu, a daily wage earner in Delhi. He used an RTI application to get a "
    "duplicate ration card after his was lost.\n\n"
    "- Democratic institutions provide legal tools like RTI.\n"
    "- They create conditions for responsiveness.\n\n"
    "Would you like to see how this connects to the broader concept of a legitimate government?"
)

_CHOICE_MENU = (
    "Great! Now that you know what weather is, would you like a real-life example, "
    "a quick quiz, or to learn how we measure weather — or explore other topics?"
)


def test_yes_please_explain_accepts_offer():
    history = [
        {"role": "user", "content": "what is weather"},
        {"role": "assistant", "content": _WEATHER_OFFER},
    ]
    assert _is_accepting_tutor_continue_offer("Yes please explain", history)
    assert not _is_affirmation_followup("Yes please explain", history)
    assert _resolve_answer_type("Yes please explain", conversation_history=history) == "paragraph"


def test_bare_yes_after_explore_offer_continues():
    history = [
        {"role": "user", "content": "what is weather"},
        {"role": "assistant", "content": _WEATHER_OFFER},
    ]
    assert _is_accepting_tutor_continue_offer("Yes", history)
    assert not _is_affirmation_followup("Yes", history)
    assert _resolve_answer_type("Yes", conversation_history=history) == "paragraph"


def test_bare_yes_after_specific_see_how_offer_continues_despite_ack_act():
    """Screenshot bug: yes to a specific offer must not become the quiz/choice menu."""
    history = [
        {"role": "user", "content": "Can you give me an example?"},
        {"role": "assistant", "content": _LEGITIMATE_GOVT_OFFER},
    ]
    assert resolve_dialogue_act("yes") == "ack"
    assert _is_accepting_tutor_continue_offer("yes", history)
    assert not _is_affirmation_followup("yes", history)
    assert (
        _resolve_answer_type("yes", conversation_history=history, dialogue_act="ack")
        == "paragraph"
    )
    override = _continue_offer_prompt_override("yes", history)
    assert override is not None
    assert "choice menu" in override["instruction"].lower() or "quiz" in override["instruction"].lower()
    assert "legitimate government" in override["instruction"].lower()


def test_bare_yes_after_choice_menu_starts_first_choice():
    """'yes' to a choice menu starts the first choice instead of re-asking the menu (loop bug)."""
    from app.services.chat_service.dialogue import accepted_offer

    history = [
        {"role": "user", "content": "what is weather"},
        {"role": "assistant", "content": _CHOICE_MENU},
    ]
    assert accepted_offer("Yes", history) == "a real-life example"
    assert _is_accepting_tutor_continue_offer("Yes", history)
    assert not _is_affirmation_followup("Yes", history)
    assert (
        _resolve_answer_type("Yes", conversation_history=history, dialogue_act="ack")
        == "paragraph"
    )
    # "thanks" to the same menu is still an acknowledgment
    assert _is_affirmation_followup("thanks", history)


_NATURAL_RESOURCES_OFFER = (
    "Natural resources are materials and substances that occur in nature and are valuable "
    "to humans.\n\nWould you like a real-life example of how a natural element becomes a resource?"
)


def test_yes_to_would_you_like_a_example_offer():
    """Reported bug: 'yes' got 'You're welcome! … would you like a real-life example, a quiz…'."""
    from app.services.chat_service.dialogue import accepted_offer, offer_followup_query

    history = [
        {"role": "user", "content": "what is natural resources"},
        {"role": "assistant", "content": _NATURAL_RESOURCES_OFFER},
    ]
    assert accepted_offer("yes", history) == (
        "a real-life example of how a natural element becomes a resource"
    )
    assert (
        _resolve_answer_type("yes", conversation_history=history, dialogue_act="ack")
        == "paragraph"
    )
    override = _continue_offer_prompt_override("yes", history)
    assert "you're welcome" in override["instruction"].lower()  # told NOT to say it
    q = offer_followup_query("yes", history)
    assert "real-life example" in q and "natural resources" in q


def test_offer_phrasings_are_recognised():
    from app.services.chat_service.dialogue import accepted_offer

    for offer, expect in [
        ("Do you want a quick quiz?", "a quick quiz"),
        ("Shall I give you an example?", "give you an example"),
        ("Would you like me to explain renewable resources next?", "explain renewable resources next"),
        ("Want me to show Fig. 1.7?", "show Fig. 1.7"),
    ]:
        history = [{"role": "user", "content": "x"}, {"role": "assistant", "content": offer}]
        assert accepted_offer("yes", history) == expect, offer


def test_no_or_thanks_does_not_accept_offer():
    from app.services.chat_service.dialogue import accepted_offer

    history = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": _NATURAL_RESOURCES_OFFER},
    ]
    assert accepted_offer("thanks", history) is None
    assert accepted_offer("no not now", history) is None
    # a check question is not an offer
    check = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "Does that make sense?"}]
    assert accepted_offer("yes", check) is None


def test_good_thanks_mid_lesson_is_affirmation_not_greeting():
    """Screenshot bug: 'Good thanks' must not reboot with Welcome back."""
    history = [
        {"role": "user", "content": "What is social health"},
        {
            "role": "assistant",
            "content": (
                "Social health means feeling connected with friends and community. "
                "Can you think of one way to improve your social health this week?"
            ),
        },
    ]
    assert _is_affirmation_followup("Good thanks", history)
    assert _resolve_answer_type("Good thanks", conversation_history=history) == "affirmation"
    assert _resolve_answer_type("thanks", conversation_history=history) == "affirmation"


def test_text_stream_yes_to_offer_still_retrieves():
    """Accepted continue-offer must retrieve chapter context (not skip like bare ack)."""
    import asyncio
    from unittest.mock import patch

    from app.services.chat_service import chapter_aware_qa_stream

    called = {"n": 0}

    def fake_retrieve(*_a, **_k):
        called["n"] += 1
        raise RuntimeError("stop-after-retrieve")

    history = [
        {"role": "user", "content": "Can you give me an example?"},
        {"role": "assistant", "content": _LEGITIMATE_GOVT_OFFER},
    ]

    async def collect() -> None:
        try:
            async for _t in chapter_aware_qa_stream(
                "yes",
                collection_name="t",
                voice_mode=False,
                conversation_history=history,
            ):
                pass
        except RuntimeError as e:
            if "stop-after-retrieve" not in str(e):
                raise

    with patch("app.services.section_retrieval.retrieve_for_tutor_query", fake_retrieve):
        asyncio.run(collect())
    assert called["n"] == 1
