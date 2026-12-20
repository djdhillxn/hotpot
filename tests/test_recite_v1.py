"""Re-citing a frozen v1 run: page reconstruction from v1 logs, streaming, scoring."""

import json

import eval.recite_v1 as recite
import eval.run_eval as harness
from agent.citation import CITATION_PROMPT


class FirstSentenceLLM:
    """Citation replies that pick the first numbered sentence of each page."""

    def invoke(self, messages):
        assert messages[0] == ("system", CITATION_PROMPT)
        lines = messages[1][1].splitlines()
        firsts = [int(lines[i + 1].split("]")[0][1:]) for i, line in enumerate(lines[:-1])
                  if line.startswith("Page: ") and lines[i + 1].startswith("[")]
        return type("Reply", (), {"content": json.dumps({"sentences": firsts}), "usage_metadata": None})()


def _hit(title, texts):
    return {"title": title, "sentences": [{"sent_id": i, "text": text} for i, text in enumerate(texts)]}


V1_RECORD = {  # the v1 trajectory layout, trimmed to the fields re-citing reads
    "id": "q1",
    "question": "Were Scott Derrickson and Ed Wood born in the same state?",
    "observed_supporting_facts": [["Scott Derrickson", 1], ["Ed Wood", 1], ["Denver", 2]],
    "steps": [{"retrieval": {
        "retrieved_hits": [
            _hit("Scott Derrickson", ["Scott Derrickson is a filmmaker.", "He was born in Denver."]),
            _hit("Ed Wood", ["Ed Wood was a filmmaker.", "He was born in Poughkeepsie."]),
        ],
        "hits": [  # what the observation showed; "Denver" was never logged in full
            {"title": "Scott Derrickson", "sentences": [{"sent_id": 1, "text": "He was born in Denver."}]},
            {"title": "Denver", "sentences": [{"sent_id": 2, "text": "Denver is in Colorado."}]},
        ],
    }}],
}


def test_seen_pages_uses_logged_intros_and_falls_back_to_shown_sentences():
    assert recite.seen_pages(V1_RECORD) == [
        ("Scott Derrickson", ["Scott Derrickson is a filmmaker.", "He was born in Denver."]),
        ("Ed Wood", ["Ed Wood was a filmmaker.", "He was born in Poughkeepsie."]),
        ("Denver", ["", "", "Denver is in Colorado."]),
    ]


def test_iter_json_array_streams_across_chunk_boundaries(tmp_path):
    items = [V1_RECORD, {"id": "q2", "text": "x" * 50}, []]
    path = tmp_path / "array.json"
    path.write_text(json.dumps(items, indent=2))
    assert list(recite.iter_json_array(str(path), chunk_size=7)) == items


def test_recite_run_rescores_the_same_answers_with_new_citations(tmp_path, monkeypatch):
    run = tmp_path / "v1"
    run.mkdir()
    unanswered = {"id": "q2", "question": "Who?", "observed_supporting_facts": [], "steps": []}
    (run / "trajectories.json").write_text(json.dumps([V1_RECORD, unanswered]))
    (run / "official_predictions.json").write_text(json.dumps({
        "answer": {"q1": "no", "q2": "No Answer"},
        "sp": {"q1": [["Scott Derrickson", 1]], "q2": []},
    }))
    (run / "official_gold.json").write_text(json.dumps([
        {"_id": "q1", "answer": "no", "supporting_facts": [["Scott Derrickson", 0], ["Ed Wood", 0]]},
        {"_id": "q2", "answer": "Tom", "supporting_facts": [["A", 0], ["B", 0]]},
        {"_id": "q3", "answer": "left out by limit", "supporting_facts": [["C", 0], ["D", 0]]},
    ]))
    monkeypatch.setattr(recite, "get_llm", lambda settings: FirstSentenceLLM())
    settings = harness.resolve_settings(None, {"concurrency": 2})

    v1_scores, new_scores, counts = recite.recite_run(str(run), str(tmp_path / "out"), settings)

    assert counts == {"questions": 2, "re_cited": 1, "skipped": 1, "unusable_reply": 0, "failed": 0}
    assert v1_scores["em"] == new_scores["em"] == 0.5  # answers untouched
    assert v1_scores["sp_em"] == 0.0
    # q1 now cites Scott Derrickson 0, Ed Wood 0 and Denver 2: all gold, one extra fact.
    assert new_scores["sp_f1"] > v1_scores["sp_f1"]
    predictions = json.loads((tmp_path / "out" / "official_predictions.json").read_text())
    assert predictions["sp"]["q1"] == [["Scott Derrickson", 0], ["Ed Wood", 0], ["Denver", 2]]
    assert predictions["sp"]["q2"] == []
    gold = json.loads((tmp_path / "out" / "official_gold.json").read_text())
    assert [example["_id"] for example in gold] == ["q1", "q2"]
