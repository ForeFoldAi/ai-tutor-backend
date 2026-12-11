from app.services.image_service.printed_captions import captions_from_text, is_shortened


def test_captions_from_chapter_text():
    text = (
        "Fig. 5.5: Friction acts between two surfaces and opposes the motion of the object.  moving or trying\n"
        "Fig. 5.7: Force between two ring magnets  We find that a magnet can exert force\n"
        "(Fig. 5.6). When placed in contact, the irregularities lock\n"
        "Fig. 1.12. Shared waters of the Brahmaputra river\n"
    )
    caps = captions_from_text([text])
    assert caps["5.5"] == "Friction acts between two surfaces and opposes the motion of the object"
    assert caps["5.7"] == "Force between two ring magnets"
    assert "5.6" not in caps  # a reference, not a caption


def test_only_shortened_captions_are_replaced():
    assert is_shortened("Force between", "Force between two ring magnets")
    assert is_shortened("Friction acts between motion of the object",
                        "Friction acts between two surfaces and opposes the motion of the object")
    assert not is_shortened("A cyclone", "A cyclone")
    assert not is_shortened("Ring magnets floating", "Force between two ring magnets")


def test_page_text_captions_are_flagged():
    from app.services.image_service.caption_search import caption_is_page_text as junk

    ch = "10. Light: Mirrors and Lenses"
    assert junk("Activity 10.4: Let us experiment We have observed images formed by three types of…", ch)
    assert junk("2. shows three different situations where a light ray falls on a mirror: (i)…", ch)
    assert junk("10. Light: Mirrors and Lenses", ch)
    assert junk("Chapter 10 — Light: Mirrors and Lenses 167", ch)
    assert not junk("Converging sunlight on paper using a convex lens", ch)
    assert not junk("(a) Concave mirror; (b) Its representation", ch)
    assert not junk("Multiple parallel beams of light fall upon the (a) Thin glass plate", ch)


def test_repeated_phrase_is_removed():
    from app.services.image_service.caption_search import tidy_caption

    assert tidy_caption("Reflected beam visible along the visible along the bent portion of paper") == (
        "Reflected beam visible along the bent portion of paper"
    )
    assert tidy_caption("Converging sunlight on paper using a convex lens") == "Converging sunlight on paper using a convex lens"


def test_cut_off_unnumbered_captions_are_broken():
    from app.services.image_service.caption_search import caption_looks_broken as broken

    ch = "2. The Baudhayana-Pythagoras Theorem"
    assert broken("Illustration of 2. The Baudhayana-Pythagoras Theorem: are on the hypotenuse using your pie", ch)
    assert broken("Illustration — Since AB ‖ CD, we", "7. Area")
    assert not broken("Rectangle and Triangles", "7. Area")
    assert not broken("Perfect Squares and Triangular Numbers", "1. A Square and A Cube")
    assert not broken("Force between two ring magnets", "5. Exploring Forces")
