"""eval/metrics.py must reproduce the unmodified official HotpotQA evaluator."""

import json

import pytest

from eval.metrics import evaluate_prediction, official_metric_means, run_official_evaluator


# (prediction, gold answer, predicted facts, gold facts): normalization, partial
# overlap, the yes/no/noanswer rule, duplicate and missing facts, empty sets.
CASES = [
    ("no", "no", [["A", 0], ["B", 1]], [["A", 0], ["B", 1]]),
    ("yes", "no", [["A", 0]], [["A", 0], ["B", 1]]),
    ("noanswer", "noanswer", [], [["A", 0]]),
    ("The Beatles.", "beatles", [["A", 0], ["A", 0], ["B", 2]], [["A", 0], ["B", 1]]),
    ("London, England", "London", [["A", 0], ["C", 3]], [["A", 0], ["B", 1]]),
    ("Paris", "Rome", [["B", 1]], [["A", 0], ["B", 1]]),
    ("7 October 1968", "7 October 1968", [["Thom Yorke", 0]], [["Radiohead", 1], ["Thom Yorke", 0]]),
    ("an American filmmaker", "American", [], []),
    ("yes", "yes", [["A", 0], ["B", 0], ["C", 0]], [["A", 0], ["B", 0]]),
]


def test_metrics_match_official_evaluator(tmp_path):
    prediction = {"answer": {}, "sp": {}}
    gold = []
    records = []
    for i, (pred, answer, pred_facts, gold_facts) in enumerate(CASES):
        qid = f"q{i}"
        prediction["answer"][qid] = pred
        prediction["sp"][qid] = pred_facts
        gold.append({"_id": qid, "answer": answer, "supporting_facts": gold_facts})
        records.append(evaluate_prediction(pred, answer, pred_facts, gold_facts))

    prediction_path = tmp_path / "pred.json"
    gold_path = tmp_path / "gold.json"
    prediction_path.write_text(json.dumps(prediction))
    gold_path.write_text(json.dumps(gold))

    official = run_official_evaluator(str(prediction_path), str(gold_path))
    ours = official_metric_means(records)

    assert set(official) == set(ours)
    for key in official:
        assert ours[key] == pytest.approx(official[key], abs=1e-12), key
