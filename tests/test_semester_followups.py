"""Follow-up questions that switch between semesters (no models needed).

The language model is replaced by a fake that returns a fixed context. Several
fakes deliberately return the OLD semester, as a small model sometimes does,
to check that the rules still keep the semester the user asked for last.
"""
import json
import re

from src.query_transform import mentioned_semester, restore_question


def fake(context):
    return lambda prompt: json.dumps({"context": context})


def context_of(result):
    return result.split("Context for the request:", 1)[1] if "Context for the request:" in result else ""


def semesters_in(text):
    found = set()
    if re.search(r"\bfall\b", text, re.IGNORECASE):
        found.add("fall")
    if re.search(r"\bspring\b", text, re.IGNORECASE):
        found.add("spring")
    return found


SPRING_Q = {"role": "user", "content": "When is the application period for spring semester exchange at BIT?"}
SPRING_A = {"role": "assistant", "content": "October 15 to December 1 of the previous year [1]."}
WINTER_Q = {"role": "user", "content": "And for the winter semester?"}
FALL_A = {"role": "assistant", "content": "For the fall semester it is March 1 to June 1 of the same year [1]."}


def test_semester_words():
    assert mentioned_semester("winter semester") == "fall"
    assert mentioned_semester("autumn intake") == "fall"
    assert mentioned_semester("summer semester") == "spring"
    assert mentioned_semester("first spring, then fall") == "fall"
    assert mentioned_semester("during winter vacation") is None
    assert mentioned_semester("summer school") is None
    assert mentioned_semester("Spring Festival holiday") is None


def test_switch_spring_to_winter_even_if_the_model_copies_spring():
    result = restore_question(WINTER_Q["content"], [SPRING_Q, SPRING_A],
                              generate=fake("BIT exchange spring semester application period"))
    context = context_of(result)
    assert semesters_in(context) == {"fall"}
    assert "BIT calls the winter semester the fall semester" in context
    assert result.startswith(WINTER_Q["content"])  # the user's words are kept


def test_switch_back_to_spring_even_if_the_model_copies_fall():
    history = [SPRING_Q, SPRING_A, WINTER_Q, FALL_A]
    result = restore_question("Ok, back to spring. What was the nomination deadline?", history,
                              generate=fake("BIT exchange fall semester nomination deadline"))
    assert semesters_in(context_of(result)) == {"spring"}


def test_follow_up_without_a_semester_keeps_the_latest_one():
    history = [SPRING_Q, SPRING_A, WINTER_Q, FALL_A]
    result = restore_question("And when are transcripts sent?", history,
                              generate=fake("BIT exchange transcripts"))
    assert semesters_in(context_of(result)) == {"fall"}


def test_topic_switch_does_not_drag_the_semester_along():
    history = [SPRING_Q, SPRING_A]
    result = restore_question("What is the undergraduate application fee?", history, generate=fake(""))
    assert result == "What is the undergraduate application fee?"


def test_winter_semester_without_history():
    result = restore_question("When does the winter semester start at BIT?", None, generate=None)
    assert semesters_in(context_of(result)) == {"fall"}


def test_question_without_semester_or_history_is_unchanged():
    assert restore_question("How much is the application fee?", None, generate=None) == "How much is the application fee?"


def test_model_failure_still_maps_the_semester_alias():
    def broken(prompt):
        raise RuntimeError("model crashed")
    result = restore_question("And the winter semester?", [SPRING_Q, SPRING_A], generate=broken)
    assert semesters_in(context_of(result)) == {"fall"}


def test_long_conversation_spring_winter_spring_winter():
    history = []
    turns = [
        ("When is the spring semester application period?", "BIT exchange application period", "spring"),
        ("What about winter?", "BIT exchange spring application period", "fall"),
        ("And spring again?", "BIT exchange fall application period", "spring"),
        ("How about the nomination deadline?", "BIT exchange nomination deadline", "spring"),
        ("Winter semester then?", "BIT exchange spring nomination deadline", "fall"),
    ]
    for question, model_context, expected in turns:
        result = restore_question(question, history, generate=fake(model_context))
        if history:
            assert semesters_in(context_of(result)) == {expected}, question
        else:
            assert mentioned_semester(result) == expected
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": "..."}]
