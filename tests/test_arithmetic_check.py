

def test_sum_chain_steps_are_corrected():
    from app.services.arithmetic_check import fix_arithmetic_claims as f

    assert f("check: $5^2 + 12^2 = 144 + 144 = 169$.") == "check: $5^2 + 12^2 = 25 + 144 = 169$."
    assert f("3 + 4 = 8") == "3 + 4 = 7"
    assert f("5² + 12² = 25 + 144 = 170") == "5² + 12² = 25 + 144 = 169"
    for ok in [
        "$3^2 + 4^2 = 9 + 16 = 25$",
        "12 - 5 = 7",
        "a^2 + b^2 = c^2",
        "x = 5 + 3",
        "Area = 1/2 × 4 × (10 + 6) = 32",
        "$\\frac{1}{2} \\times 4 \\times 16 = 32$",
        "2.5 + 1 = 3.5",
        "1,000 + 200 = 1,200",
        "c^2 = 5^2 + 12^2 = 169",
    ]:
        assert f(ok) == ok, ok


def test_result_followed_by_more_working_is_left_alone():
    from app.services.arithmetic_check import fix_arithmetic_claims as f

    for ok in [
        "45 = 3 × 3 × 5 = 3^2 × 5. 50 = 2 × 5 × 5 = 2 × 5^2.",
        "2 × 6 = 12^2 is not the same thing",
        "3 × 4 = 12 + 0",
    ]:
        assert f(ok) == ok, ok
    assert f("3 × 4 = 11.") == "3 × 4 = 12."


def test_a_step_that_goes_on_is_not_a_result():
    """"2² = 8 ÷ 2 = 4" was turned into "2² = 4 ÷ 2 = 4" in front of a student (2027-01-01)."""
    from app.services.arithmetic_check import fix_arithmetic_claims

    for right in ("2² = 8 ÷ 2 = 4", "120 ÷ 3 × 2 = 80", "9² = 27 × 3", "2³ = 4 x 2"):
        assert fix_arithmetic_claims(right) == right
