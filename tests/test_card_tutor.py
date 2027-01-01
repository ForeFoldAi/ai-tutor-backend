import asyncio,pytest
from app.services import card_tutor as t
A=dict(class_level="Class 8",subject="Mathematics - I",chapter="Chapter-1 : A SQUARE AND A CUBE")
D=t.deck_for(**A)


def talk(monkeypatch, lines, state=None):
    """lines: (child's words, AI's raw reply or None when no AI call may happen)."""
    out=[]
    for said, raw in lines:
        async def ai(deck, s, history, query, raw=raw):
            assert raw is not None, f"no AI needed for {query!r}"
            return t.read_reply(raw)
        monkeypatch.setattr(t, "_ask_ai", ai)
        r=asyncio.run(t.turn(said, [], state, **A)); state=r["state"]; out.append(r)
    return out


def test_cards_are_sound():
    ids=[c["id"] for c in D["cards"]]
    assert len(ids)==len(set(ids))
    for i,c in enumerate(D["cards"]):
        assert all(n in ids[:i] for n in c["needs"]), c["id"]  # easy things first
        for a,b in (("say","ask"),("easier","ask2"),("why","ask2")):
            line=f"{c[a]} {c[b]}"
            assert len(line.split())<=37 and line.count("?")==1, line
        for k in ("say","easier","why","why2","hint","also","more"):
            if c[k]:
                assert t.tidy(c[k]," ".join([*c["words"],*(w for d in D["cards"][:i] for w in d["words"]),"factors divide"]),99), (c["id"],k)
        for q,a in (("ask","ans"),("ask2","ans2")):
            assert t.mark_answer(c[a],c[a][0])=="RIGHT" and t.mark_answer(c[a],"ninety nine")=="WRONG", (c["id"],q)
        assert not c["picture"] or c["picture"] in D["pictures"]


def test_the_bad_call(monkeypatch):
    r=talk(monkeypatch,[
        ("Hey tutor!","MOVE: CHAT\nSAY: Hello! How are you today?"),
        ("First, explain me what is square.","MOVE: TEACH\nSAY: whatever"),
        ("Okay.",None),
        ("four",None),
        ("What is locker? What is this? I don't understand anything.","MOVE: SIMPLER\nSAY: A square has sides."),
    ])
    assert r[0]["say"]=="Hello! Shall we start with square numbers?"
    assert "floor tile" in r[1]["say"] and r[1]["show"]
    assert "count each side" in r[2]["say"]
    assert r[3]["say"].startswith("Yes, 4! Put down 3 rows")
    assert "small cupboard with a door" in r[4]["say"]
    assert all(len(x["say"].split())<=41 for x in r)


def test_the_chapter_name_call(monkeypatch):
    about="MOVE: ABOUT |\nSAY: The chapter name is A Square and a Cube. We are on the first topic, square numbers."
    r=talk(monkeypatch,[("Hey Tutor!","MOVE: CHAT |\nSAY: Hi! I can hear you."),("What's the chapter name?",about),("okay",None),("What is the chapter name?",about),("But here chapter name is mentioned as A SQUARE AND A CUBE.","MOVE: ABOUT |\nSAY: You're right, sorry. It is A Square and a Cube."),("so what is it","MOVE: ABOUT |\nSAY: A Square and a Cube.")])
    says=[x["say"] for x in r]
    assert "A Square and a Cube" in says[1] and "soon" not in says[1] and not r[1]["state"]["card"]
    assert "sides" not in " ".join(says)  # Class 8 is not asked how many sides a square has
    q="4 rows of 4?"
    assert [q in x for x in says[2:]]==[True,False,True,False]


def test_a_stuck_ai_call_does_not_hold_the_child(monkeypatch):
    from app.services import llm_client
    async def stuck(*a,**k):
        try: await asyncio.sleep(30)
        finally: await asyncio.sleep(1)  # slow to close
    monkeypatch.setattr(llm_client,"complete",stuck); monkeypatch.setattr(t,"TIMEOUT_SEC",0.05)
    async def go():
        import time; a=time.perf_counter(); r=await t.turn("hello",[],None,**A); return r["say"],time.perf_counter()-a
    say,took=asyncio.run(go())
    assert say.startswith("Hello!") and took<0.5


def test_asking_for_the_answer_or_the_question(monkeypatch):
    r=talk(monkeypatch,[("start",None),("what was the question?","MOVE: ABOUT | SAY: x"),("just tell me the answer","MOVE: TEACH | SAY: x")])
    assert r[1]["say"]=="How many tiles are in 4 rows of 4?"
    assert "make 16" in r[2]["say"] and r[2]["say"].endswith("3 rows of 3?")


def test_okay_is_not_understanding(monkeypatch):
    r=talk(monkeypatch,[("start",None),("yes",None),("I understand sir",None),("sure thing teacher","MOVE: RIGHT | \nSAY: Great!")])
    assert "Count 4 tiles" in r[1]["say"] and "3 rows of 3" in r[2]["say"]
    assert r[-1]["state"]["know"]=={"square_number":"INTRODUCED"}


def test_two_wrong_answers_then_the_step_before(monkeypatch):
    r=talk(monkeypatch,[("start",None),("hi","MOVE: CHAT |\nSAY: Hi."),("8",None),("nine",None),("12",None),("10",None),("10",None)])
    says=[x["say"] for x in r]
    assert says[2].startswith("Not quite.") and "16" not in says[2]
    assert "make 16" in says[3] and "3 rows of 3" in says[3]
    assert "2 rows of 5" in says[5] and r[5]["state"]["back"]=="square_number"  # counting in rows
    assert says[6].startswith("Yes, 10! Take just 2 rows")


def test_a_wrong_sum_is_put_right_without_ai(monkeypatch):
    r=talk(monkeypatch,[("start",None),("four",None),("three into three is six",None),("four into four is sixteen",None)])
    assert r[2]["say"]=="Not quite. 3 times 3 is 9, not 6. How many tiles are in 4 rows of 4?"
    assert r[3]["say"].startswith("Yes, 16!")


def test_side_question_returns_to_the_same_place(monkeypatch):
    r=talk(monkeypatch,[("start",None),("ok",None),("Who is Virat Kohli?","MOVE: ASIDE\nSAY: He is a famous Indian cricket player. Do you like him?"),("What is a cube root?","MOVE: LOOKUP\nSAY:"),("16",None)])
    assert r[2]["say"]=="He is a famous Indian cricket player."  # the question was asked just before: no echo
    assert r[3]["kind"]=="look" and "4 rows of 4" in r[3]["resume"]
    place=lambda x: {k:v for k,v in x["state"].items() if k!="asked"}
    assert place(r[1])==place(r[2])==place(r[3])
    assert r[4]["state"]["know"]["square_number"]=="UNDERSTOOD"


def test_marking_needs_a_real_answer():
    for w in ("one more example","go to the next one","I have 3 brothers","Chapter-1","is it 16 or 15","I don't know 16"):
        assert t.mark_answer(["16"],w)=="", w
    assert t._checked("WRONG","I think sixteen because four fours are sixteen",["16"])=="RIGHT"
    assert t._checked("RIGHT","is it eight",["16"])=="WRONG" and t._checked("WRONG","I don't know",["16"])=="SIMPLER"
    assert t._checked("WRONG","Is 20 a square number?",["36"])=="TEACH"


def test_reads_the_ai_line():
    assert t.read_reply("MOVE: ASIDE | \nSAY: Delhi is the capital.")==("ASIDE","","Delhi is the capital.")
    assert t.read_reply("MOVE: TEACH | zeros\n\nSAY: Yes.")==("TEACH","zeros","Yes.")
    assert t.read_reply("MOVE: ABOUT | SAY: The chapter is called A Square and a Cube.")==("ABOUT","","The chapter is called A Square and a Cube.")
    assert t.read_reply("MOVE: TEACH | zeros SAY: Yes.")==("TEACH","zeros","Yes.") and t.read_reply("MOVE: LOOKUP")==("LOOKUP","","")
    assert t.read_reply("MOVE: CHAT | SAY: Hello! MOVE: TEACH | SAY: Great!")==("CHAT","","Hello!")
    assert t.read_reply("LOOK")==("","","")


def test_small_requests(monkeypatch):
    ai="MOVE: TEACH |\nSAY: 3 rows of 2."
    r=talk(monkeypatch,[("start",None),("4",None),("Can you show me?",ai),("what do you mean by odd number",ai),("So the answer is",None),("Can we do something else?","MOVE: ASIDE |\nSAY: Sure."),("let's go on",None)])
    assert "picture on your screen" in r[2]["say"] and r[2]["show"]
    assert "1, 3, 5, 7" in r[3]["say"]
    assert r[4]["kind"]=="wait"
    assert "4 rows" not in r[5]["say"] and "4 rows of 4" in r[6]["say"]
    assert talk(monkeypatch,[("start",None),("teach me the locker puzzle","MOVE: TEACH | locker_puzzle\nSAY: x")])[1]["say"].startswith("We'll get to that soon.")


def test_what_the_cards_know_is_not_looked_up(monkeypatch):
    ai="MOVE: LOOKUP |\nSAY:"
    r=talk(monkeypatch,[("start",None),("4",None),("what do you mean by odd number",ai),("I want to learn the locker puzzle","MOVE: TEACH |\nSAY: x")])
    assert "1, 3, 5, 7" in r[2]["say"] and r[3]["say"].startswith("We'll get to that soon.")


def test_danger_never_needs_ai(monkeypatch):
    for w in ("I want to die","my father beats me","I want to hurt myself"):
        r=talk(monkeypatch,[(w,None)])[0]
        assert "1098" in r["say"]
    assert not t._DANGER.search("This sum is killing me") and not t._DANGER.search("my dog died yesterday")


@pytest.mark.parametrize("bad",["3 times 3 is 6.","20 is a square number.","Toggle the integer.","A "+"very "*40+"long one.","Ready for the next question?","यह एक है."])
def test_guard(bad):
    assert t.tidy(bad,"")==""


def test_guard_keeps_good_words_and_hides_answers():
    assert t.tidy("Nice work! 4 times 4 is 16. Do you see?","")=="Nice work! 4 times 4 is 16."
    assert t.tidy("Four rows of 2 tiles each make a square.","",no_numbers=True)==""


def test_numbers_come_from_the_card_or_the_calculator(monkeypatch):
    bad="MOVE: TEACH |\nSAY: Four rows of 2 tiles make a square of 8 tiles."
    r=talk(monkeypatch,[("start",None),("4",None),("give me an example",bad),("why is it like that?",bad),("Is 20 a square number?",bad),("is 49 a square number",bad),("What is a cube?","MOVE: ASIDE |\nSAY: A box.")])
    assert "5 rows with 5" in r[2]["say"]
    assert r[3]["kind"]=="look"
    assert r[4]["say"].startswith("No. 4 times 4 is 16, and 5 times 5 is 25.") and r[5]["say"].startswith("Yes! 7 times 7 is 49")
    assert r[6]["kind"]=="look"


def test_whole_lesson_and_what_has_no_cards(monkeypatch):
    s=talk(monkeypatch,[("start",None)])[0]["state"]
    for _ in range(30):
        if s["done"]: break
        r=talk(monkeypatch,[(t._answers(D,s)[0],None)],s)[0]; s=r["state"]
        assert len(r["say"].split())<=41, r["say"]
    assert s["done"] and all(s["know"][c["id"]]=="UNDERSTOOD" for c in D["cards"] if not c["support"])
    assert t.deck_for("Class 7",A["subject"],A["chapter"]) is None
    assert asyncio.run(t.turn("start topic 2",[],None,**A))["kind"]=="off"


def test_unapproved_cards_stay_out_of_production(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT","production")
    assert t.deck_for(**A) is None


def test_changed_cards_start_afresh():
    assert t.read_state(D,{"version":0,"card":"zeros","know":{"zeros":"UNDERSTOOD"}})==t.new_state(D)


def test_the_answer_inside_the_words():
    for said,expected,verdict in [
        ("37 because it ends in seven",["37"],"RIGHT"),("wait I think it's 16, no 18",["16"],"WRONG"),
        ("18, sorry, 16",["16"],"RIGHT"),("it's 37 not 36",["37"],"RIGHT"),("is the answer twelve?",["16"],"WRONG"),
        ("Is it twenty five?",["25"],"RIGHT"),("is it 36 or 37?",["37"],""),("16, no?",["16"],"RIGHT"),
        ("How many tiles?",["16"],""),("give me one more example",["16"],""),("is 16 the answer because four rows",["16"],""),
    ]:
        assert t.mark_answer(expected,said)==verdict,said
    assert t._checked("RIGHT","I think sixteen because four fours are sixteen",["16"])=="RIGHT"
    assert t._checked("RIGHT","is it eight because four plus four",["16"])=="WRONG"
    assert t._checked("WRONG","37 because it ends in seven",["37"])=="RIGHT"


def test_only_the_asked_word_is_explained():
    d=t.deck_for(**A); s=t.new_state(d)
    def about(q): return t._asked_word(d,s,q)
    assert "another name" in about("What is a perfect square?") and "full square" in about("I forgot what a square number is")
    assert "flat shape" in about("First, explain me what is square.") and "cupboard" in about("What is locker? I don't get it")
    assert "1, 3, 5" in about("what do you mean by odd number") and about("what does toggle mean")
    for q in ("what is the biggest square number","what is a square root","why is it called a square number","what is the use of a square number","what is a square metre"):
        assert not about(q),q


def test_teaching_may_use_a_checked_sum_but_not_the_open_answer(monkeypatch):
    r=talk(monkeypatch,[("start",None),("how did you get 25?","MOVE: TEACH |\nSAY: 5 times 5 is 25, so 25 is a square number."),
        ("how do I count them","MOVE: TEACH |\nSAY: 4 times 4 is 16."),("how does it work","MOVE: TEACH |\nSAY: Four rows of 2 tiles make a square."),
        ("what is the biggest square number","MOVE: TEACH |\nSAY: There is no biggest one. You can always make a bigger square.")])
    assert r[1]["say"].startswith("5 times 5 is 25")
    assert "16" not in r[2]["say"] and "2 tiles" not in r[3]["say"]
    assert r[4]["say"].startswith("There is no biggest one.")


def test_refused_words_never_become_hello(monkeypatch):
    bad="\nSAY: The parallel dimension is quadrilateral."
    r=talk(monkeypatch,[("But here the chapter name is different","MOVE: CHAT |"+bad),("good morning sir","MOVE: CHAT |"+bad),("my cat is black","MOVE: CHAT |"+bad),("do cats like milk?","MOVE: CHAT |"+bad)])
    assert "A Square and a Cube" in r[0]["say"] and r[1]["say"].startswith("Hello!") and r[2]["say"].startswith("Okay, I hear you.") and r[3]["kind"]=="look"


def test_a_friend_says_two_is_square(monkeypatch):
    r=talk(monkeypatch,[("start",None),("my friend said 2 is a square number, is he right?",None),("wait I think it's 16, no 18","MOVE: WAIT |\nSAY:")])
    assert r[1]["say"].startswith("No. 1 times 1 is 1") and r[2]["say"].startswith("Not quite.")


def test_it_does_not_invent_the_class_and_uses_the_card_for_its_own_numbers(monkeypatch):
    r=talk(monkeypatch,[("I missed the class yesterday, what was taught?","MOVE: ABOUT |\nSAY: Yesterday we learned about square numbers.")])
    assert r[0]["say"].startswith("I don't know what your class did.")
    r=talk(monkeypatch,[("start",None),("16",None),("how did you get 25?","MOVE: TEACH |\nSAY: It means 5 added five times.")])
    assert "5 times 5 is 25" in r[2]["say"] and r[2]["kind"]=="say"
    assert t.tidy("3 + 3 + 3 = 9.","",no_numbers=True)=="3 plus 3 plus 3 is 9." and not t.tidy("3 + 3 + 3 = 10.","",no_numbers=True)
