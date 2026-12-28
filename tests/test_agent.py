import json

try:
    import pytest
except ImportError:
    class FakePytest:
        @staticmethod
        def approx(val, abs=1e-6):
            return val
    pytest = FakePytest()
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agent.baseline_rag import run_single_pass_rag
from agent.engine import run_react_agent
from agent.parser import parse_baseline_output, parse_react_output, parse_supporting_facts
from eval.artifacts import context_diagnostics, write_official_files
from eval.metrics import (
    evaluate_prediction,
    exact_match_score,
    f1_score,
    supporting_document_score,
    supporting_fact_score,
)
from tools.local_retriever import LocalHotpotRetriever


def test_parse_react_output_standard():
    llm_output = """Thought: I need to search for Scott Derrickson to find his birthplace.
Action: search[Scott Derrickson]"""

    thought, raw_action, action_type, action_arg = parse_react_output(llm_output)

    assert thought == "I need to search for Scott Derrickson to find his birthplace."
    assert raw_action == "search[Scott Derrickson]"
    assert action_type == "search"
    assert action_arg == "Scott Derrickson"


def test_parse_react_output_preserves_parentheses_inside_brackets():
    llm_output = """Thought: I need the film page.
Action: search[Kiss and Tell (1945 film)]"""

    thought, raw_action, action_type, action_arg = parse_react_output(llm_output)

    assert thought == "I need the film page."
    assert raw_action == "search[Kiss and Tell (1945 film)]"
    assert action_type == "search"
    assert action_arg == "Kiss and Tell (1945 film)"


def test_parse_react_finish_and_supporting_facts():
    llm_output = """Thought: The evidence supports the answer.
Action: finish[no]
Support: [["Scott Derrickson", 1], ["Ed Wood", 1]]"""

    thought, raw_action, action_type, action_arg = parse_react_output(llm_output)
    supporting_facts = parse_supporting_facts(llm_output)

    assert thought == "The evidence supports the answer."
    assert raw_action == "finish[no]"
    assert action_type == "finish"
    assert action_arg == "no"
    assert supporting_facts == [["Scott Derrickson", 1], ["Ed Wood", 1]]


def test_parse_baseline_json_output():
    answer, supporting_facts = parse_baseline_output(
        '{"answer": "no", "supporting_facts": [["Scott Derrickson", 1], ["Ed Wood", 1]]}'
    )
    assert answer == "no"
    assert supporting_facts == [["Scott Derrickson", 1], ["Ed Wood", 1]]


def test_parse_baseline_repairs_rendered_sentence_labels():
    answer, supporting_facts = parse_baseline_output(
        '{"answer": "The answer is Thom Yorke", "supporting_facts": '
        '[["Radiohead | sent 1", 999], ["Thom Yorke | sent 0", "wrong"]]}'
    )
    assert answer == "Thom Yorke"
    assert supporting_facts == [["Radiohead", 1], ["Thom Yorke", 0]]


def test_parse_react_finish_strips_only_common_answer_wrapper():
    _, raw_action, action_type, action_arg = parse_react_output(
        "Thought: Done.\nAction: finish[The answer is Thom Yorke]"
    )
    assert action_type == "finish"
    assert action_arg == "Thom Yorke"
    assert raw_action == "finish[Thom Yorke]"


def test_local_retriever_preserves_hotpot_sentence_ids():
    context = [
        {
            "title": "Scott Derrickson",
            "sentences": [
                "Scott Derrickson is a director.",
                "He was born in Denver, Colorado.",
            ],
        }
    ]
    retriever = LocalHotpotRetriever(context_paragraphs=context)

    assert retriever.search("Scott Derrickson") == (
        "Observation: Loaded [Scott Derrickson].\n"
        "[Scott Derrickson | sent 0] Scott Derrickson is a director.\n"
        "[Scott Derrickson | sent 1] He was born in Denver, Colorado."
    )
    assert retriever.last_result["hits"] == [{
        "title": "Scott Derrickson",
        "sentences": [
            {"sent_id": 0, "text": "Scott Derrickson is a director."},
            {"sent_id": 1, "text": "He was born in Denver, Colorado."},
        ],
    }]
    assert "Could not find page" in retriever.search("Ed Wood") and retriever.last_result["hits"] == []


def test_hotpot_answer_f1_categorical_behavior():
    assert exact_match_score("Denver, Colorado", "denver colorado") is True
    precision, recall, f1 = f1_score("No, they were different.", "no")
    assert (precision, recall, f1) == (0.0, 0.0, 0.0)


def test_official_supporting_fact_score_uses_title_sentence_pairs():
    precision, recall, f1, em = supporting_fact_score(
        [["A", 0], ["B", 2]],
        [["A", 0], ["B", 1]],
    )
    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)
    assert f1 == pytest.approx(0.5)
    assert em == 0.0


def test_joint_f1_uses_official_joint_precision_and_recall_formula():
    result = evaluate_prediction(
        prediction="alpha beta",
        ground_truth="alpha",
        predicted_supporting_facts=[["A", 0]],
        gold_supporting_facts=[["A", 0], ["B", 0]],
        visited_pages=["A"],
        gold_titles=["A", "B"],
    )

    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(1.0)
    assert result["sp_precision"] == pytest.approx(1.0)
    assert result["sp_recall"] == pytest.approx(0.5)
    assert result["joint_precision"] == pytest.approx(0.5)
    assert result["joint_recall"] == pytest.approx(0.5)
    assert result["joint_f1"] == pytest.approx(0.5)


def test_document_score_is_separate_diagnostic():
    precision, recall, f1 = supporting_document_score(
        ["Scott Derrickson", "Ed Wood"],
        ["Scott Derrickson", "Ed Wood"],
    )
    assert (precision, recall, f1) == (1.0, 1.0, 1.0)


def test_context_diagnostics_records_candidate_pool_oracle_coverage():
    sample = {
        "supporting_facts": [["A", 1], ["B", 0]],
        "context": [
            {"title": "A", "sentences": ["a0", "a1"]},
            {"title": "C", "sentences": ["c0"]},
        ],
    }
    diagnostics = context_diagnostics(sample)
    assert diagnostics["hotpot_supplied_context_gold_document_recall"] == pytest.approx(0.5)
    assert diagnostics["hotpot_supplied_context_gold_supporting_fact_recall"] == pytest.approx(0.5)
    assert diagnostics["hotpot_supplied_context_has_all_gold_supporting_facts"] is False


def test_single_pass_rag_baseline_returns_answer_and_support():
    fake_llm = FakeListChatModel(
        responses=['{"answer": "no", "supporting_facts": [["Scott Derrickson", 0]]}']
    )
    context = [
        {"title": "Scott Derrickson", "sentences": ["Scott Derrickson was born in Denver, Colorado."]}
    ]
    retriever = LocalHotpotRetriever(context_paragraphs=context)

    question = "Were Scott Derrickson and Ed Wood born in the same state?"
    state = run_single_pass_rag(question=question, llm=fake_llm, toolset=retriever)

    assert state["final_answer"] == "no"
    assert state["predicted_supporting_facts"] == [["Scott Derrickson", 0]]
    assert state["step_count"] == 1
    assert len(state["steps"]) == 1
    assert "raw_model_output" in state["steps"][0]
    assert state["steps"][0]["retrieval"]["hits"][0]["title"] == "Scott Derrickson"
    assert state["visited_pages"] == ["Scott Derrickson"]


def test_react_agent_end_to_end_with_supporting_facts():
    fake_responses = [
        "Thought: Scott Derrickson was born in Denver, Colorado. No page says where Ed Wood was born.\nAction: search[Ed Wood]",
        'Thought: They were born in different states.\nAction: finish[no]\nSupport: [["Scott Derrickson", 0], ["Ed Wood", 0]]',
    ]
    fake_llm = FakeListChatModel(responses=fake_responses)

    context = [
        {"title": "Scott Derrickson", "sentences": ["Scott Derrickson was born in Denver, Colorado."]},
        {"title": "Ed Wood", "sentences": ["Ed Wood was born in Poughkeepsie, New York."]},
    ]
    retriever = LocalHotpotRetriever(context_paragraphs=context)

    question = "Were Scott Derrickson and Ed Wood born in the same state?"
    final_state = run_react_agent(question=question, llm=fake_llm, toolset=retriever)

    assert final_state["final_answer"] == "no"
    assert final_state["predicted_supporting_facts"] == [["Scott Derrickson", 0], ["Ed Wood", 0]]
    assert final_state["visited_pages"] == ["Scott Derrickson", "Ed Wood"]
    # Step 0 is the question's own search, which no model call asked for.
    assert [(step["step"], step["action"]) for step in final_state["steps"]] == [
        (0, f"search[{question}]"), (1, "search[Ed Wood]"), (2, "finish[no]"),
    ]
    assert "llm_latency_seconds" not in final_state["steps"][0]
    assert final_state["steps"][0]["retrieval"]["hits"][0]["title"] == "Scott Derrickson"
    assert final_state["step_count"] == 1


def test_react_agent_hands_the_question_to_the_reader_when_the_step_budget_runs_out():
    fake_responses = [
        "Thought: I need to search for Derrickson's films.\nAction: search[Sinister]",
        "Derrickson is described as an American filmmaker.\nAnswer: American",
    ]
    fake_llm = FakeListChatModel(responses=fake_responses)

    context = [
        {"title": "Scott Derrickson", "sentences": ["Scott Derrickson is an American filmmaker."]},
    ]
    retriever = LocalHotpotRetriever(context_paragraphs=context)

    final_state = run_react_agent(
        question="What nationality is Scott Derrickson?",
        llm=fake_llm,
        toolset=retriever,
        max_hops=1,
    )

    assert final_state["step_count"] == 1
    assert final_state["final_answer"] == "American"
    assert final_state["answered_by_reader"] is True
    assert final_state["predicted_supporting_facts"] == []  # the reader cites nothing
    assert final_state["steps"][-1]["action_type"] == "finish"
    assert final_state["steps"][-1]["action"] == "finish[American]"
    assert "llm_latency_seconds" in final_state["steps"][-1]  # counted as an LLM call
    assert [step["step"] for step in final_state["steps"]] == [0, 1, 2]


def test_official_prediction_artifacts_have_hotpot_schema(tmp_path):
    samples = [
        {
            "id": "q1",
            "answer": "no",
            "supporting_facts": [["A", 0], ["B", 1]],
        }
    ]
    records = [
        {
            "id": "q1",
            "pred_answer": "no",
            "predicted_supporting_facts": [["A", 0], ["B", 1]],
        }
    ]

    prediction_path, gold_path = write_official_files(samples, records, str(tmp_path))
    prediction = json.loads(open(prediction_path).read())
    gold = json.loads(open(gold_path).read())

    assert prediction == {
        "answer": {"q1": "no"},
        "sp": {"q1": [["A", 0], ["B", 1]]},
    }
    assert gold[0]["_id"] == "q1"
    assert gold[0]["supporting_facts"] == [["A", 0], ["B", 1]]


def test_repeated_searches_and_unknown_actions_are_answered_without_a_search():
    class CountingSearchTool:
        def reset(self):
            self.queries = []
            self.current_page_title = None
            self.last_result = None

        def search(self, query):
            self.queries.append(query)
            self.current_page_title = f"Page {len(self.queries)}"
            self.last_result = {
                "action": "search",
                "query": query,
                "hits": [{"title": self.current_page_title, "sentences": [{"sent_id": 0, "text": "A fact."}]}],
            }
            return f"Observation: [{self.current_page_title} | sent 0] A fact."

    question = "What is the answer?"
    fake_llm = FakeListChatModel(responses=[
        "Thought: Open the page.\nAction: search[Example]",
        f"Thought: Search the question.\nAction: search[{question}]",
        "Thought: Search again.\nAction: search['example']",
        "Thought: Look for a word.\nAction: lookup[target]",
        "Thought: Now an unparseable action.\nAction: dance",
        'Thought: Done.\nAction: finish[answer]\nSupport: [["page 2", 0], ["Page 9", 0]]',
    ])
    toolset = CountingSearchTool()
    state = run_react_agent(question=question, llm=fake_llm, toolset=toolset, max_hops=6)

    steps = state["steps"]
    assert toolset.queries == [question, "Example"]
    assert [step["action_type"] for step in steps] == [
        "search", "search", "search", "search", "lookup", "invalid", "finish",
    ]
    for step in steps[2:4]:  # the question itself, then any earlier search in another spelling
        assert "You already searched for" in step["observation"]
    for step in steps[4:6]:
        assert step["observation"] == (
            "Observation: Invalid action. Use Action: search[query] or Action: finish[answer]."
        )
    # Steps that ran no search log no retrieval, but the model still reads every reply.
    assert [("retrieval" in step) for step in steps] == [True, True, False, False, False, False, False]
    assert state["scratchpad"].count("Observation: ") == 6
    assert all("llm_usage" in step for step in steps[1:])
    assert state["step_count"] == 5 and state["final_answer"] == "answer"
    assert state["predicted_supporting_facts"] == [["Page 2", 0]]  # the title as shown
    assert state["invalid_supporting_facts"] == [["Page 9", 0]]
