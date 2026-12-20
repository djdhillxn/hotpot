"""The evaluation harness: settings, resumable records, artifacts and cost accounting."""

import json

import pytest

import eval.run_eval as harness
from agent.citation import CITATION_PROMPT
from agent.prompt import READER_PROMPT
from eval.artifacts import compact_step, usage_from_steps


class _Reply:
    def __init__(self, content):
        self.content = content
        self.usage_metadata = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}


class StubLLM:
    """Answers the Scott Derrickson sample correctly and everything else with 'unknown'.

    In the citation step it picks the first two numbered sentences; as the fallback
    reader it answers "yes".
    """

    def bind(self, **kwargs):
        return self

    def invoke(self, prompt, **kwargs):
        if isinstance(prompt, list) and prompt[0] == ("system", CITATION_PROMPT):
            return _Reply('{"sentences": [1, 2]}')
        if isinstance(prompt, list) and prompt[0] == ("system", READER_PROMPT):
            return _Reply("The pages do not say.\nAnswer: yes")
        if "Scott Derrickson" in str(prompt):
            return _Reply('{"answer": "no", "supporting_facts": [["Scott Derrickson", 0]]}')
        return _Reply('{"answer": "unknown", "supporting_facts": []}')


@pytest.fixture
def offline_settings(monkeypatch):
    monkeypatch.setattr(harness, "get_llm", lambda settings: StubLLM())
    return harness.resolve_settings(
        None, {"retrieval_mode": "offline", "dataset_source": "sample", "concurrency": 2}
    )


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_settings_precedence_types_and_falsy_values(tmp_path):
    config_path = tmp_path / "exp.yaml"
    config_path.write_text("react_top_k: 10\nmax_tool_steps: 0\nuse_graph_expansion: true\n")

    settings = harness.resolve_settings(str(config_path), {"use_graph_expansion": False})
    assert settings["react_top_k"] == 10
    assert settings["max_tool_steps"] == 0  # an explicit 0 is kept, not replaced by the default
    assert settings["use_graph_expansion"] is False  # command line beats YAML
    assert settings["rrf_k"] == harness.DEFAULTS["rrf_k"]

    with pytest.raises(ValueError, match="react_topk"):
        harness.resolve_settings(None, {"react_topk": 5})
    with pytest.raises(TypeError, match="concurrency"):
        harness.resolve_settings(None, {"concurrency": "4"})
    with pytest.raises(FileNotFoundError):
        harness.resolve_settings(str(tmp_path / "missing.yaml"))


def test_parse_overrides_reads_yaml_scalars():
    overrides = harness.parse_overrides(
        ["react_top_k=10", "use_graph_expansion=false", "model_name=Qwen/Qwen3-8B", "dense_nprobe=null"]
    )
    assert overrides == {
        "react_top_k": 10,
        "use_graph_expansion": False,
        "model_name": "Qwen/Qwen3-8B",
        "dense_nprobe": None,
    }
    with pytest.raises(SystemExit):
        harness.parse_overrides(["react_top_k"])


def test_run_writes_artifacts_that_agree_with_official_evaluator(tmp_path, offline_settings):
    out = tmp_path / "baseline"
    manifest = harness.run("baseline", offline_settings, str(out))

    for name in ("trajectories.jsonl", "results.json", "official_predictions.json",
                 "official_gold.json", "run_manifest.json", "run.log"):
        assert (out / name).is_file(), name

    records = _read_jsonl(out / "trajectories.jsonl")
    assert len(records) == 4
    results = json.loads((out / "results.json").read_text())
    assert [r["idx"] for r in results] == [1, 2, 3, 4]
    assert all("steps" not in r for r in results)

    assert manifest["status"] == "complete"
    assert manifest["runner"] == "single_pass_rag"
    assert manifest["official_evaluator_agrees"] is True
    assert manifest["official_evaluator"]["em"] == pytest.approx(0.5)
    assert manifest["settings"]["retrieval_mode"] == "offline"

    # The citation step (on by default) is one more model call per question that saw a page.
    # Offline search finds no page for the Avatar/Titanic question, so 3 of 4 get the call.
    # The baseline loads one page here, so citing its sentences 0 and 1 hits one of two gold facts.
    # The answer checks (on by default) send that yes/no question's "unknown" to the fallback
    # reader, whose "yes" is right: one more call there, and Answer EM goes from 0.25 to 0.5.
    assert manifest["generation_calls_per_question"] == 2
    assert manifest["answer_checks"] is True
    assert manifest["usage"]["llm_calls_per_question"] == 2.0
    assert manifest["usage"]["prompt_tokens_per_question"] == 200.0
    by_id = {record["id"]: record for record in records}  # the JSONL is in completion order
    assert by_id["sample_4"]["visited_pages"] == [] and "citation" not in by_id["sample_4"]
    checked = by_id["sample_4"]
    assert (checked["agent_answer"], checked["pred_answer"]) == ("unknown", "yes")
    assert (checked["agent_exact_match"], checked["exact_match"]) == (False, True)
    assert checked["answer_check"]["problem"] == "yes/no question without a yes/no answer"
    assert "answer_check" not in results[3] and results[3]["agent_answer"] == "unknown"
    assert "without the answer checks: Answer EM 25.00" in (out / "run.log").read_text()
    first = by_id["sample_1"]
    assert first["agent_supporting_facts"] == [["Scott Derrickson", 0]]
    assert first["predicted_supporting_facts"] == [["Scott Derrickson", 0], ["Scott Derrickson", 1]]
    assert first["sp_f1"] == pytest.approx(0.5) and first["agent_sp_f1"] == pytest.approx(2 / 3)
    assert first["citation"]["raw_model_output"] == '{"sentences": [1, 2]}'
    assert "citation" not in results[0] and "agent_sp_f1" in results[0]
    assert "system's own citations" in (out / "run.log").read_text()

    plain = harness.run(
        "baseline", dict(offline_settings, citation_step=False, answer_checks=False), str(tmp_path / "plain")
    )
    assert plain["usage"]["llm_calls_per_question"] == 1.0
    assert plain["generation_calls_per_question"] == 1
    plain_records = {r["id"]: r for r in _read_jsonl(tmp_path / "plain" / "trajectories.jsonl")}
    assert plain_records["sample_1"]["predicted_supporting_facts"] == [["Scott Derrickson", 0]]
    assert plain_records["sample_4"]["pred_answer"] == "unknown"
    assert not {"citation", "agent_supporting_facts", "agent_sp_f1", "answer_check", "agent_answer"} & (
        plain_records["sample_1"].keys() | plain_records["sample_4"].keys()
    )


def test_resume_skips_saved_questions_and_survives_a_torn_line(tmp_path, offline_settings):
    out = tmp_path / "run"
    harness.run("baseline", offline_settings, str(out))

    with pytest.raises(SystemExit, match="--resume"):
        harness.run("baseline", offline_settings, str(out))

    path = out / "trajectories.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:2]) + '\n{"id": "sample_9", "idx"')  # crash mid-write

    manifest = harness.run("baseline", offline_settings, str(out), resume=True)
    records = _read_jsonl(path)
    assert manifest["resumed_records"] == 2
    assert manifest["usage"]["session_questions"] == 2
    assert sorted(r["id"] for r in records) == ["sample_1", "sample_2", "sample_3", "sample_4"]

    changed = dict(offline_settings, baseline_top_k=5)
    with pytest.raises(SystemExit, match="baseline_top_k"):
        harness.run("baseline", changed, str(out), resume=True)

    harness.run("baseline", offline_settings, str(out), overwrite=True)
    assert len(_read_jsonl(path)) == 4


def test_resume_retries_failed_questions(tmp_path, offline_settings, monkeypatch):
    class OutageLLM(StubLLM):
        def invoke(self, prompt):
            if "lead singer of Radiohead" in str(prompt):
                raise ConnectionError("inference server unreachable")
            return super().invoke(prompt)

    out = tmp_path / "run"
    monkeypatch.setattr(harness, "get_llm", lambda settings: OutageLLM())
    assert harness.run("baseline", offline_settings, str(out))["failed_records"] == 1

    monkeypatch.setattr(harness, "get_llm", lambda settings: StubLLM())
    manifest = harness.run("baseline", offline_settings, str(out), resume=True)
    assert manifest["failed_records"] == 0
    assert manifest["resumed_records"] == 3
    assert manifest["total_evaluation_seconds"] is None  # no single-session wall time to report
    assert len(_read_jsonl(out / "trajectories.jsonl")) == 4


def test_test_split_writes_predictions_only(tmp_path, offline_settings, monkeypatch):
    unlabeled = [
        {"id": "t1", "question": "Were Scott Derrickson and Ed Wood born in the same state?",
         "answer": "", "supporting_facts": [], "type": "", "level": "",
         "context": [{"title": "Scott Derrickson", "sentences": ["He was born in Denver."]}]},
    ]
    monkeypatch.setattr(harness, "load_hotpot_dataset", lambda **kwargs: unlabeled)
    settings = dict(offline_settings, evaluation_split="test")
    out = tmp_path / "test"

    manifest = harness.run("baseline", settings, str(out))

    prediction = json.loads((out / "official_predictions.json").read_text())
    assert prediction == {"answer": {"t1": "no"}, "sp": {"t1": [["Scott Derrickson", 0]]}}
    assert not (out / "official_gold.json").exists()
    assert "official_evaluator" not in manifest
    assert "exact_match" not in json.loads((out / "results.json").read_text())[0]


def test_compact_step_keeps_ranking_and_shown_ids_but_no_texts():
    step = {
        "thought": "t",
        "action": "search[Scott Derrickson]",
        "action_type": "search",
        "observation": "Observation: ...",
        "retrieval": {
            "action": "search",
            "query": "Scott Derrickson",
            "status": "loaded",
            "current_page": "Scott Derrickson",
            "current_page_selection_reason": "exact_title",
            "exact_title_injected": True,
            "graph_expansion_info": [{"source_title": "Sinister (film)", "target_title": "Scott Derrickson"}],
            "local_reranked_hits": [
                {"doc_id": "1", "title": "Scott Derrickson", "retrieval_rank": 1,
                 "local_rerank_score": 0.987654, "bm25_rank": 1, "dense_rank": 4},
                {"doc_id": "2", "title": "Sinister (film)", "retrieval_rank": 3,
                 "local_rerank_score": 0.5},
            ],
            "retrieved_hits": [{"doc_id": "1", "sentences": [{"sent_id": 0, "text": "long text"}]}],
            "hits": [{"title": "Scott Derrickson",
                      "sentences": [{"sent_id": 0, "text": "a"}, {"sent_id": 2, "text": "b"}]}],
            "active_memory_snippets": [{"title": "Scott Derrickson", "sent_id": 0, "text": "a"}],
            "new_evidence_snippets": [{"title": "Scott Derrickson", "sent_id": 0}],
            "local_page_pair_count": 15,
            "local_sentence_pair_count": 12,
            "local_reranker": {"total_pairs_scored": 999},
            "latency_ms": {"total": 131.4, "bm25": 100.0},
        },
    }
    compact = compact_step(step)["retrieval"]

    assert compact["ranked"] == [
        ["1", "Scott Derrickson", 1, 1, 4, 0.9877],
        ["2", "Sinister (film)", 3, None, None, 0.5],
    ]
    assert compact["shown"] == [["Scott Derrickson", 0], ["Scott Derrickson", 2]]
    assert compact["memory_added"] == [["Scott Derrickson", 0]]
    assert compact["reranker_pairs"] == 27
    # Small fields pass through unchanged, including the full latency breakdown.
    assert compact["current_page_selection_reason"] == "exact_title"
    assert compact["exact_title_injected"] is True
    assert compact["latency_ms"] == {"total": 131.4, "bm25": 100.0}
    assert compact["graph_expansion_info"][0]["target_title"] == "Scott Derrickson"
    assert not {"hits", "retrieved_hits", "active_memory_snippets", "local_reranker"} & set(compact)
    assert '"text"' not in json.dumps(compact)
    assert compact_step(step)["observation"] == "Observation: ..."


def test_usage_from_steps_sums_tokens_and_marks_unknown():
    steps = [
        {"action_type": "search", "llm_latency_seconds": 1.0,
         "llm_usage": {"prompt_tokens": 100, "completion_tokens": 10},
         "retrieval": {"local_page_pair_count": 15, "local_sentence_pair_count": 12}},
        {"action_type": "finish", "llm_latency_seconds": 1.0,
         "llm_usage": {"prompt_tokens": 150, "completion_tokens": 20}},
    ]
    assert usage_from_steps(steps) == {
        "llm_calls": 2, "prompt_tokens": 250, "completion_tokens": 30,
        "tool_calls": 1, "reranker_pairs": 27,
    }
    steps[1]["llm_usage"] = {"prompt_tokens": None, "completion_tokens": None}
    assert usage_from_steps(steps)["prompt_tokens"] is None
    assert usage_from_steps([])["llm_calls"] == 0
