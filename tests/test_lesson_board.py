import json

from app.services import lesson_board as b

STEP = {
    "title": "Building Cubes",
    "explain": "A 2 cm cube has two layers. Each layer is 2 by 2 blocks. So one layer has 4 blocks. 4 times 2 is 8.",
    "example": "A 3 cm cube has 3 layers of 9. 9 plus 9 plus 9 is 27.",
    "check": {"question": "How many blocks make a 4 cm cube?", "answer": "64, because 4 times 16 is 64."},
}
GOOD = "We build a cube from small blocks.\n\n**Cube with side 2 cm**\n1. Blocks in one layer: 2 × 2 = 4\n2. Total blocks: 4 × 2 = 8\n\n**Rule:** Total blocks = side³"


def test_a_right_board_is_kept_and_a_wrong_one_is_refused():
    assert b.check_board(GOOD, STEP) == (GOOD, "")
    for bad, why in [
        (GOOD.replace("4 × 2 = 8", "4 × 2 = 9"), "wrong sum"),
        (GOOD + "\n3. More: 77 blocks", "not in the lesson"),
        (GOOD + "\n\n**Cube with side 4 cm**\n1. Total: 4 × 4 × 4 = 64", "gives away"),
        ("You want to build a cube. It has layers. Each layer has some blocks in it.", "no numbered lines"),
    ]:
        board, reason = b.check_board(bad, STEP)
        assert not board and why in reason, (bad, reason)


def test_refused_board_is_asked_again_once_and_stale_board_is_dropped():
    plan, asked = {"steps": [STEP]}, []

    def complete(messages, **_):
        asked.append(messages[1]["content"])
        return json.dumps({"boards": [{"step": 1, "board": GOOD if len(asked) > 1 else GOOD.replace("= 8", "= 9")}]})

    boards, _ = b.write_boards(plan, "CLASS_8", "Mathematics - I", complete)
    assert len(asked) == 2 and "wrong sum" in asked[1]
    shown = {"steps": [{**STEP, "board": boards[0]}]}
    assert b.fit_boards(shown)["steps"][0]["board"] == GOOD
    assert not b.missing(shown, "Mathematics - I")
    shown["steps"][0]["explain"] += " New words."
    assert "board" not in b.fit_boards(shown)["steps"][0]
    assert b.missing(shown, "Social") == []


def test_a_board_does_not_work_out_the_number_the_question_asks_about():
    step = {**STEP, "explain": STEP["explain"] + " 4 times 4 times 4 is 64.", "check": {"question": "Is 64 a perfect cube?", "answer": "Yes."}}
    assert "asks about" in b.check_board(GOOD + "\n\n**Number 4**\n1. Cube: 4 × 4 × 4 = 64", step)[1]
    easy = json.dumps({"boards": [{"step": 1, "board": GOOD + "\n\n**Number 4**\n1. Cube: 4 × 4 × 4 = 64"}]})
    assert b.write_boards({"steps": [step]}, "CLASS_8", "Mathematics - I", lambda *_a, **_k: easy)[0][0]["text"]
    assert b.check_board(GOOD, step)[0]


def test_lesson_is_written_by_the_backup_when_the_daily_limit_is_used_up(monkeypatch):
    import httpx
    from app.services import llm_client as c

    def full(*_a, **_k):
        raise httpx.HTTPStatusError("429", request=httpx.Request("POST", "http://x"), response=httpx.Response(429))

    class Client:
        def post(self, url, **kw):
            assert url == "http://backup/chat/completions" and kw["json"]["model"] == "big"
            return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    monkeypatch.setattr(c, "_complete_sync_primary", full)
    monkeypatch.setattr(c, "_sync_client", Client())
    monkeypatch.setattr(c, "llm_fallback_for", lambda f: {"name": "nvidia", "base_url": "http://backup", "key": "k", "keys": ["k"], "model": "big"})
    monkeypatch.delenv("LLM_FALLBACK_MODEL", raising=False)
    assert c.complete_sync([{"role": "user", "content": "x"}], feature="topic_lesson") == "{}"
