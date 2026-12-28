"""The citation step: numbering, parsing, fallbacks, and both systems end to end."""

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agent.baseline_rag import run_single_pass_rag
from agent.citation import (
    add_citation_step,
    format_citation_request,
    parse_citation_output,
    split_citations,
    title_candidates,
)
from agent.engine import run_react_agent
from tools.local_retriever import LocalHotpotRetriever

QUESTION = "Were Scott Derrickson and Ed Wood born in the same state?"
CONTEXT = [
    {"title": "Scott Derrickson", "sentences": [
        "Scott Derrickson (born July 16, 1966) is an American filmmaker.",
        " He was born in Denver, Colorado.",
    ]},
    {"title": "Ed Wood", "sentences": [
        "Edward Davis Wood Jr. was an American filmmaker.",
        "He was born in Poughkeepsie, New York.",
    ]},
]


def _retriever():
    return LocalHotpotRetriever(context_paragraphs=CONTEXT)


def test_request_numbers_sentences_across_pages_and_maps_back_to_corpus_ids():
    request, numbered = format_citation_request(
        "Who?", "AT&T", [("AT&amp;T", ["AT&amp;T is a company.", "  ", " It is big."]), ("Ed Wood", ["Ed."])]
    )
    assert request.splitlines() == [
        "Question: Who?", "Answer: AT&T",
        "Page: AT&T", "[1] AT&T is a company.", "[2] It is big.",
        "Page: Ed Wood", "[3] Ed.",
    ]
    # Entities are decoded for the model only; the pairs keep the corpus title and sent_id.
    assert numbered == {1: ["AT&amp;T", 0], 2: ["AT&amp;T", 2], 3: ["Ed Wood", 0]}


def test_parse_reads_json_in_prose_and_ignores_numbers_not_shown():
    numbered = {1: ["A", 0], 2: ["A", 1], 3: ["B", 0]}
    reply = 'Here you go:\n```json\n{"sentences": [3, "1", 3, 99]}\n```'
    assert parse_citation_output(reply, numbered) == [["B", 0], ["A", 0]]
    assert parse_citation_output("[2, 3]", numbered) == [["A", 1], ["B", 0]]
    assert parse_citation_output('{"answer": "no"}', numbered) == []
    assert parse_citation_output("I cannot tell.", numbered) == []


def test_citation_step_reads_full_intros_and_keeps_the_systems_own_citations():
    state = {
        "question": QUESTION,
        "final_answer": "no",
        "predicted_supporting_facts": [["Scott Derrickson", 1]],
        "observed_supporting_facts": [["Scott Derrickson", 1], ["Ed Wood", 1]],  # part of each page shown
    }
    state = add_citation_step(state, FakeListChatModel(responses=['{"sentences": [1, 3]}']), _retriever())

    assert state["predicted_supporting_facts"] == [["Scott Derrickson", 0], ["Ed Wood", 0]]
    assert state["agent_supporting_facts"] == [["Scott Derrickson", 1]]
    assert state["observed_supporting_facts"] == [
        ["Scott Derrickson", 1], ["Ed Wood", 1], ["Scott Derrickson", 0], ["Ed Wood", 0],
    ]
    citation = state["citation"]
    assert citation["raw_model_output"] == '{"sentences": [1, 3]}'
    assert (citation["candidate_pages"], citation["candidate_sentences"]) == (2, 4)
    assert {"llm_latency_seconds", "llm_usage"} <= citation.keys()


def test_citation_step_falls_back_or_is_skipped():
    def finished(answer):
        return {
            "question": QUESTION,
            "final_answer": answer,
            "predicted_supporting_facts": [["Ed Wood", 1]],
            "observed_supporting_facts": [["Ed Wood", 1]],
        }

    unusable = add_citation_step(finished("no"), FakeListChatModel(responses=["It is clear."]), _retriever())
    assert unusable["predicted_supporting_facts"] == [["Ed Wood", 1]]  # the system's own citations stand
    assert unusable["citation"]["supporting_facts"] == []

    never_called = FakeListChatModel(responses=[])  # would raise if invoked
    assert "citation" not in add_citation_step(finished(""), never_called, _retriever())
    assert "citation" not in add_citation_step(finished("no"), never_called, object())  # e.g. live Wikipedia


def test_own_citations_must_name_a_sentence_that_was_shown():
    shown = [["AT&amp;T", 0], ["'Tis the Fifteenth Season", 2], ["St. Louis, Missouri", 1]]
    cited = [["AT&T", 0], ["tis the fifteenth season", 2], ["St Louis Missouri", 1],
             ["AT&T", 0], ["AT&T", 1], ["Missouri", 1]]
    valid, invalid = split_citations(cited, shown)
    assert valid == shown  # the corpus titles, each fact once
    assert invalid == [["AT&T", 1], ["Missouri", 1]]


def test_own_citations_that_name_exactly_two_pages_stand_without_a_model_call():
    def finished(facts):
        return {
            "question": QUESTION, "final_answer": "no", "predicted_supporting_facts": facts,
            "observed_supporting_facts": [["Scott Derrickson", 1], ["Ed Wood", 1]],
        }

    two_pages = [["Scott Derrickson", 0], ["Scott Derrickson", 1], ["Ed Wood", 1]]
    state = add_citation_step(finished(list(two_pages)), FakeListChatModel(responses=[]), _retriever())
    assert state["predicted_supporting_facts"] == two_pages
    assert "citation" not in state and "agent_supporting_facts" not in state

    # HotpotQA evidence never lies on one page or on three, so those go to the step.
    for facts in ([["Ed Wood", 1]], [["Scott Derrickson", 1], ["Ed Wood", 1], ["Sinister", 0]]):
        state = add_citation_step(finished(facts), FakeListChatModel(responses=['{"sentences": [2, 4]}']), _retriever())
        assert state["predicted_supporting_facts"] == [["Scott Derrickson", 1], ["Ed Wood", 1]]
        assert state["agent_supporting_facts"] == facts


def test_both_systems_run_the_citation_step_when_asked():
    react_llm = FakeListChatModel(responses=[
        "Thought: No page says where Ed Wood was born.\nAction: search[Ed Wood]",
        'Thought: Denver and Poughkeepsie differ.\nAction: finish[no]\nSupport: [["Scott Derrickson", 1]]',
        '{"sentences": [2, 4]}',
    ])
    state = run_react_agent(QUESTION, react_llm, _retriever(), cite=True)
    assert state["final_answer"] == "no"
    assert state["agent_supporting_facts"] == [["Scott Derrickson", 1]]
    assert state["predicted_supporting_facts"] == [["Scott Derrickson", 1], ["Ed Wood", 1]]

    baseline_llm = FakeListChatModel(responses=[
        '{"answer": "no", "supporting_facts": [["Scott Derrickson", 0]]}',
        '{"sentences": [2]}',
    ])
    state = run_single_pass_rag(QUESTION, baseline_llm, _retriever(), cite=True)
    assert state["agent_supporting_facts"] == [["Scott Derrickson", 0]]
    assert state["predicted_supporting_facts"] == [["Scott Derrickson", 1]]


def test_title_candidates_are_the_answer_and_multi_word_names_in_the_question():
    assert title_candidates("Were Scott Derrickson and Ed Wood of the same nationality?", "yes") == [
        "Scott Derrickson and Ed Wood", "Scott Derrickson", "Ed Wood",
    ]
    assert title_candidates(
        "What position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?",
        "Chief of Protocol",
    ) == ["Chief of Protocol", "Corliss Archer", "Kiss and Tell"]
    assert title_candidates('Which band released "Hail to the Thief" in 2003?', "2003") == ["Hail to the Thief"]
    assert title_candidates("Who commanded Apollo 11?", "Neil Armstrong") == ["Neil Armstrong", "Apollo 11"]


def test_citation_step_adds_pages_named_by_the_question_that_were_never_shown():
    state = {
        "question": QUESTION,
        "final_answer": "no",
        "predicted_supporting_facts": [],
        "observed_supporting_facts": [["Scott Derrickson", 1]],  # Ed Wood's page was never shown
    }
    state = add_citation_step(state, FakeListChatModel(responses=['{"sentences": [2, 4]}']), _retriever())

    assert state["citation"]["added_pages"] == ["Ed Wood"]
    assert state["citation"]["candidate_pages"] == 2
    assert state["predicted_supporting_facts"] == [["Scott Derrickson", 1], ["Ed Wood", 1]]
    assert ["Ed Wood", 1] in state["observed_supporting_facts"]
