"""Tests for voice STT post-processing."""

from app.services.voice_stt_postprocess import (
    is_meaningful_voice_transcript,
    is_whisper_hallucination,
    postprocess_voice_transcript,
)


def test_photo_synthesis_fix():
    assert postprocess_voice_transcript("what is photo synthesis") == "what is photosynthesis"


def test_multiplication_fix():
    assert postprocess_voice_transcript("explain multiply cation") == "explain multiplication"


def test_math_into_times():
    assert postprocess_voice_transcript("5 into 3", subject_name="Mathematics") == "5 * 3"


def test_math_spoken_operators():
    out = postprocess_voice_transcript(
        "solve 2x plus 5 equals 15",
        subject_name="Mathematics",
    )
    assert out == "solve 2x + 5 = 15"
    assert (
        postprocess_voice_transcript(
            "what is 20 percent of 500",
            subject_name="Mathematics",
        )
        == "what is 20 % of 500"
    )


def test_word_typo_fix():
    assert postprocess_voice_transcript("photosynthisis") == "photosynthesis"


def test_empty_passthrough():
    assert postprocess_voice_transcript("") == ""
    assert postprocess_voice_transcript("  hello  ") == "hello"


def test_whisper_junk_rejected():
    for junk in ("[BLANK_AUDIO]", "(clear throat)", "(music)"):
        assert is_whisper_hallucination(junk)
        assert not is_meaningful_voice_transcript(junk)
    for junk in ("()", "[]"):
        assert not is_meaningful_voice_transcript(junk)


def test_real_speech_accepted():
    assert is_meaningful_voice_transcript("what is photosynthesis")
    assert is_meaningful_voice_transcript("yes")
    assert is_meaningful_voice_transcript("hi")
    assert not is_meaningful_voice_transcript("you")
    assert is_meaningful_voice_transcript("You.", answering=True)
    for word in ("Red.", "Ice", "sun", "Cow."):
        assert is_meaningful_voice_transcript(word), word
    for noise in ("Um.", "uh", "Oh.", "Mm", "the", "K."):
        assert not is_meaningful_voice_transcript(noise), noise


def test_sign_words_stay_words_without_a_number():
    assert postprocess_voice_transcript("Why minus into minus is plus?", subject_name="Mathematics") == "Why minus into minus is plus?"
    assert postprocess_voice_transcript("five plus two", subject_name="Mathematics") == "five + two"
    assert postprocess_voice_transcript("one doubt, why minus into minus", subject_name="Mathematics") == "one doubt, why minus into minus"
    assert postprocess_voice_transcript("what is 7 times 8 minus x", subject_name="Mathematics") == "what is 7 * 8 - x"
