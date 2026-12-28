"""The voting reader: reading samples, choosing pages, counting votes, and both systems end to end."""

import re
import threading
from functools import partial

import pytest

import agent.vote as vote
from agent.baseline_rag import run_single_pass_rag
from agent.engine import run_react_agent
from tools.local_retriever import LocalHotpotRetriever

QUESTION = "In which city was the director of Sinister born?"
CONTEXT = [
    {"title": "Sinister (film)", "sentences": ["Sinister is a horror film.", "Scott Derrickson directed it."]},
    {"title": "Scott Derrickson", "sentences": ["He is a filmmaker.", "", "He was born in Denver &amp; lives there."]},
    {"title": "Ed Wood", "sentences": ["Ed Wood was born in Poughkeepsie."]},
    {"title": "Denver", "sentences": ["Denver is a city."]},
]
PAGES = [(page["title"], page["sentences"]) for page in CONTEXT]
FILM, DIRECTOR = ["Sinister (film)", 1], ["Scott Derrickson", 2]


def sample(answer, *facts):
    return {"answer": answer, "supporting_facts": [list(fact) for fact in facts]}


class Sampler:
    """A sampling LLM: replies with the answer planned for a seed, citing sentences by their text."""

    def __init__(self, plan, default=("Denver", ["directed it", "born in Denver"])):
        self.plan, self.default = plan, default
        self.requests, self.lock = {}, threading.Lock()

    def bind(self, **options):
        assert set(options) == {"seed", "max_tokens"}
        return type("Bound", (), {"invoke": lambda _, messages: self.reply(options["seed"], messages)})()

    def reply(self, seed, messages):
        (role, system), (_, request) = messages
        assert role == "system" and system == vote.VOTE_PROMPT
        with self.lock:
            assert seed not in self.requests
            self.requests[seed] = request
        answer, cites = self.plan.get(seed, self.default)
        numbers = [n for text in cites for n, line in re.findall(r"\[(\d+)\] (.*)", request) if text in line]
        content = (f"<reason>Because.</reason>\n<support>{', '.join(f'[{n}]' for n in numbers)}</support>\n"
                   f"<answer>{answer}</answer>")
        return type("Reply", (), {"content": content, "usage_metadata": {"input_tokens": 50, "output_tokens": 9}})()


def test_a_sample_is_read_from_its_tags():
    numbered = {1: ["A", 0], 2: ["A", 2], 3: ["B", 0]}
    text = "<reason>Since [1].</reason>\n<support>[3], [2], [3], [9]</support>\n<answer>The \"Big\" One.</answer>"
    assert vote.parse_sample(text, numbered) == ('The "Big" One', [["B", 0], ["A", 2]])
    # Missing closing tags, another case, no answer, nothing at all.
    assert vote.parse_sample("<Support>[1]\n<Answer>yes", numbered) == ("yes", [["A", 0]])
    assert vote.parse_sample("<reason>Too long [1]", numbered) == ("", [])
    assert vote.parse_sample(None, numbered) == ("", [])


def test_pages_are_scored_by_the_agreement_of_the_samples_that_cite_them():
    samples = [sample("Denver", FILM, DIRECTOR), sample("denver.", FILM, DIRECTOR), sample("Denver", DIRECTOR),
               sample("Poughkeepsie", ["Ed Wood", 0], ["Denver", 0]), sample("Boulder", ["Ed Wood", 0])]
    # Scott Derrickson 3 x 0.6 = 1.8, the film 1.2, Ed Wood 0.4 and Denver 0.2: under 30% of the best.
    assert [title for title, _ in vote.best_pages(PAGES, samples)] == ["Scott Derrickson", "Sinister (film)"]
    # A page that more samples cite is kept as a third.
    samples[2] = sample("Denver", DIRECTOR, ["Denver", 0])
    assert [title for title, _ in vote.best_pages(PAGES, samples)] == ["Scott Derrickson", "Sinister (film)", "Denver"]
    # There are always two pages, taken in reading order where nothing was cited.
    assert vote.best_pages(PAGES, [sample("Denver", DIRECTOR)]) == [PAGES[1], PAGES[0]]
    assert vote.best_pages(PAGES, []) == PAGES[:2]
    assert vote.best_pages(PAGES[:1], samples) == PAGES[:1]


def test_the_majority_answer_wins_with_the_citations_behind_it():
    votes = [sample("Denver", FILM, DIRECTOR), sample("denver", ["Scott Derrickson", 0], DIRECTOR),
             sample("Denver", FILM, DIRECTOR, ["Ed Wood", 0]), sample("Boulder", ["Denver", 0]),
             sample("Boulder", ["Denver", 0])]
    answer, facts = vote.majority(votes, "Boulder")
    assert answer == "Denver"
    # Two pages only, and only sentences that at least half of a page's samples cite.
    assert facts == [DIRECTOR, FILM]
    # A tie goes to the system's own answer if it is one of the tied, else to the first sampled.
    tied = [sample("Boulder"), sample("Denver", FILM, DIRECTOR)]
    assert vote.majority(tied, "the Denver") == ("Denver", [FILM, DIRECTOR])
    assert vote.majority(tied, "Aspen") == ("Boulder", [])


def test_samples_of_the_wrong_type_vote_only_when_there_are_no_others():
    samples = [sample("yes"), sample("Denver"), sample("the")]  # "the" is empty once normalized
    assert vote.usable_samples(QUESTION, samples) == [samples[1]]
    assert vote.usable_samples("Was Ed Wood a director?", samples) == [samples[0]]
    assert vote.usable_samples(QUESTION, [samples[0], samples[2]]) == [samples[0]]


def _state(answer="", facts=(), shown=("Sinister (film)", "Ed Wood")):
    return {
        "question": QUESTION, "final_answer": answer, "predicted_supporting_facts": list(facts),
        "observed_supporting_facts": [[title, i] for title, texts in PAGES if title in shown
                                      for i, text in enumerate(texts) if text],
    }


def test_two_rounds_read_all_pages_then_only_the_winners():
    # The agent answered "Scott Derrickson", so his page joins the candidates by its title.
    state = _state("Scott Derrickson", [["Sinister (film)", 0]])
    llm = Sampler({1: ("Poughkeepsie", ["Poughkeepsie"])})
    assert vote.vote_on_answer(state, LocalHotpotRetriever(CONTEXT), llm, samples=3, final_samples=4) is True

    assert (state["final_answer"], state["agent_answer"]) == ("Denver", "Scott Derrickson")
    assert state["predicted_supporting_facts"] == [FILM, DIRECTOR]
    assert state["agent_supporting_facts"] == [["Sinister (film)", 0]]
    assert DIRECTOR in state["observed_supporting_facts"] and ["Scott Derrickson", 1] not in state["observed_supporting_facts"]
    record = state["vote"]
    assert record["added_pages"] == ["Scott Derrickson"]
    assert set(record["kept_pages"]) == {"Sinister (film)", "Scott Derrickson"}
    assert [s["seed"] for s in record["samples"]] == list(range(7))
    assert [s["pages"] for s in record["samples"]] == [3, 3, 3, 2, 2, 2, 2]
    assert record["samples"][1]["supporting_facts"] == [["Ed Wood", 0]]
    assert {"raw_model_output", "llm_latency_seconds", "llm_usage"} <= record["samples"][0].keys()

    request = llm.requests[3]
    assert request.startswith(f"Question: {QUESTION}\nPage: ") and "Ed Wood" not in request
    assert "He was born in Denver & lives there." in request
    assert request.endswith(
        f"\n\nQuestion: {QUESTION}\nThis is not a yes/no question, so do not answer yes or no.\n"
        "Reply with <reason>, <support> and <answer>."
    )


def test_page_order_is_shuffled_per_sample_and_the_same_on_every_run():
    def orders(shuffle):
        llm = Sampler({})
        vote.read_pages(QUESTION, PAGES, llm, range(6), shuffle)
        return [re.findall(r"^Page: (.*)$", llm.requests[seed], re.M) for seed in range(6)]

    shuffled = orders(True)
    assert orders(True) == shuffled
    assert len({tuple(order) for order in shuffled}) > 2
    assert all(sorted(order) == sorted(title for title, _ in PAGES) for order in shuffled)
    assert orders(False) == [[title for title, _ in PAGES]] * 6


def test_a_vote_without_usable_samples_keeps_the_systems_own_output():
    state = _state("Aspen", [FILM])
    vote.vote_on_answer(state, LocalHotpotRetriever(CONTEXT), Sampler({}, default=("", [])), 2, 2)
    assert state["final_answer"] == "Aspen" and state["predicted_supporting_facts"] == [FILM]
    assert len(state["vote"]["samples"]) == 4


class Script:
    """The system's own LLM: gives its replies in order and fails if asked once more."""

    def __init__(self, *replies):
        self.replies = list(replies)

    def bind(self, **kwargs):
        return self

    def invoke(self, request):
        return type("Reply", (), {"content": self.replies.pop(0)})()


@pytest.mark.parametrize("system", ["react", "react out of steps", "baseline"])
def test_the_vote_replaces_the_reader_the_checks_and_the_citation_step(system):
    voter = partial(vote.vote_on_answer, llm=Sampler({}), samples=2, final_samples=3)
    options = {"toolset": LocalHotpotRetriever(CONTEXT), "checks": True, "cite": True, "vote": voter}
    question = "In which city was Scott Derrickson, the director of Sinister, born?"
    search = "Thought: What did he direct?\nAction: search[Sinister (film)]"
    if system == "react":
        state = run_react_agent(question, Script(search, "Thought: Sure.\nAction: finish[yes]"), **options)
        assert state["agent_answer"] == "yes" and state["steps"][-1]["action_type"] == "finish"
    elif system == "react out of steps":
        state = run_react_agent(question, Script(search), max_hops=1, **options)
        assert state["agent_answer"] == "" and state["steps"][-1]["action_type"] == "search"
    else:
        state = run_single_pass_rag(question, Script('{"answer": "Hollywood", "supporting_facts": []}'), **options)
        assert state["agent_answer"] == "Hollywood"
    assert state["final_answer"] == "Denver" and len(state["vote"]["samples"]) == 5
    assert state["predicted_supporting_facts"][-1] == DIRECTOR
    assert not {"answer_check", "citation", "answered_by_reader"} & state.keys()


def test_without_pages_the_usual_steps_run_instead():
    class NoFullPages:  # like live Wikipedia
        def search(self, query):
            self.last_result = {"hits": [{"title": "Denver", "sentences": []}]}
            return "Observation: Denver is a city."

    voter = partial(vote.vote_on_answer, llm=Sampler({}), samples=2, final_samples=2)
    llm = Script('{"answer": "yes", "supporting_facts": []}', "Answer: Denver")
    state = run_single_pass_rag(QUESTION, llm, NoFullPages(), checks=True, cite=True, vote=voter)
    assert state["final_answer"] == "Denver" and "vote" not in state and state["answer_check"]["problem"]
