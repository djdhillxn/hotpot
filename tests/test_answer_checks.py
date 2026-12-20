"""Answer checks and the fallback reader, alone and inside both systems."""

from langchain_core.messages import AIMessage

from agent.answer_checks import (
    answer_problem,
    check_answer,
    drop_title_disambiguator,
    parse_reader_output,
    question_kind,
)
from agent.baseline_rag import run_single_pass_rag
from agent.engine import run_react_agent
from agent.prompt import READER_PROMPT
from tools.local_retriever import LocalHotpotRetriever

CONTEXT = [
    {"title": "Scott Derrickson", "sentences": [
        "Scott Derrickson (born July 16, 1966) is an American filmmaker.",
        "He was born in Denver, Colorado.",
    ]},
    {"title": "Ed Wood", "sentences": [
        "Edward Davis Wood Jr. was an American filmmaker.",
        "He was born in Poughkeepsie, New York.",
    ]},
]
OPEN_QUESTION = "In which city was Scott Derrickson born?"


class RecordingLLM:
    """Gives its replies in order, records every request, and fails if asked once more."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def bind(self, **kwargs):
        return self

    def invoke(self, request, **kwargs):
        self.requests.append(request)
        return AIMessage(content=self.replies.pop(0))


def test_question_kinds_and_answer_types():
    assert question_kind("Were Scott Derrickson and Ed Wood of the same nationality?") == "yesno"
    assert question_kind("Who was born first, Scott Derrickson or Ed Wood?") == "choice"
    assert question_kind("Is Kiss and Tell a play or a film?") == "choice"
    assert question_kind(OPEN_QUESTION) == "open"

    assert answer_problem("Was Ed Wood a filmmaker?", "Yes.") is None
    assert answer_problem("Was Ed Wood a filmmaker?", "American") == "yes/no question without a yes/no answer"
    assert answer_problem(OPEN_QUESTION, "no") == "yes/no answer to a question that is not yes/no"
    assert answer_problem("Who was born first, Scott Derrickson or Ed Wood?", "yes") is not None
    assert answer_problem(OPEN_QUESTION, " ") == "no answer"
    assert answer_problem(OPEN_QUESTION, "Denver") is None


def test_reader_output_is_read_from_its_answer_line():
    assert parse_reader_output("Nolan was born in London.\nAnswer: London") == "London"
    assert parse_reader_output("**Answer:** London") == "London"
    assert parse_reader_output("Final answer: London.") == "London"
    assert parse_reader_output("Some reasoning.\nThe answer is London.") == "London"
    assert parse_reader_output("") == ""


def test_a_copied_page_title_loses_only_its_disambiguator():
    assert drop_title_disambiguator("Andy (2001 album)", ["Andy (2001 album)"]) == "Andy"
    assert drop_title_disambiguator("Hello (song)", ["hello (song)"]) == "Hello"
    assert drop_title_disambiguator("Andy (2001 album)", ["Andy"]) == "Andy (2001 album)"  # not a title shown
    assert drop_title_disambiguator("(magazine)", ["(magazine)"]) == "(magazine)"
    assert drop_title_disambiguator("Ed Wood", ["Ed Wood"]) == "Ed Wood"


def test_a_passing_answer_needs_no_model_call():
    state = {
        "question": "Which magazine did she found?",
        "final_answer": "Tea Moderna (magazine)",
        "observed_supporting_facts": [["Tea Moderna (magazine)", 0]],
        "visited_pages": [],
    }
    state = check_answer(state, RecordingLLM([]), LocalHotpotRetriever(CONTEXT))
    assert state["final_answer"] == "Tea Moderna"
    assert state["agent_answer"] == "Tea Moderna (magazine)"
    assert state["answer_check"] == {"problem": None, "dropped_disambiguator": "Tea Moderna (magazine)"}


def test_baseline_yes_no_answer_to_an_open_question_goes_to_the_reader():
    llm = RecordingLLM([
        '{"answer": "no", "supporting_facts": [["Scott Derrickson", 0]]}',
        "Derrickson was born in Denver.\nAnswer: Denver",
    ])
    state = run_single_pass_rag(OPEN_QUESTION, llm, LocalHotpotRetriever(CONTEXT), checks=True)

    assert state["final_answer"] == "Denver"
    assert state["agent_answer"] == "no"
    check = state["answer_check"]
    assert check["problem"] == "yes/no answer to a question that is not yes/no"
    assert check["raw_model_output"].endswith("Answer: Denver")
    assert {"llm_latency_seconds", "llm_usage"} <= check.keys()
    system, human = llm.requests[1]
    assert system == ("system", READER_PROMPT)
    assert "Page: Scott Derrickson" in human[1] and "He was born in Denver, Colorado." in human[1]
    assert "do not answer yes or no" in human[1]


def test_react_answer_failing_a_check_is_re_asked_but_keeps_the_agents_citations():
    llm = RecordingLLM([
        "Thought: I need Scott Derrickson.\nAction: search[Scott Derrickson]",
        'Thought: Done.\nAction: finish[no]\nSupport: [["Scott Derrickson", 1]]',
        "Answer: Denver",
    ])
    state = run_react_agent(OPEN_QUESTION, llm, LocalHotpotRetriever(CONTEXT), checks=True)
    assert (state["final_answer"], state["agent_answer"]) == ("Denver", "no")
    assert not state.get("answered_by_reader")
    assert state["predicted_supporting_facts"] == [["Scott Derrickson", 1]]


def test_a_reader_answer_is_never_sent_back_to_the_reader():
    llm = RecordingLLM([
        "Thought: I need Scott Derrickson.\nAction: search[Scott Derrickson]",
        "Answer: yes",  # the step budget ran out; the reader breaks the type rule anyway
    ])
    state = run_react_agent(OPEN_QUESTION, llm, LocalHotpotRetriever(CONTEXT), max_hops=1, checks=True)
    assert state["answered_by_reader"] is True
    assert state["final_answer"] == "yes"
    assert state["answer_check"] == {"problem": "yes/no answer to a question that is not yes/no"}
    assert len(llm.requests) == 2
