import json
import os
import tempfile
import unittest

from eval.compare_results import (
    ComparisonValidationError,
    compare_results,
    validate_manifests,
    validate_record_alignment,
    validate_settings,
)
from eval.run_eval import resolve_settings


class TestCompareResults(unittest.TestCase):
    def _record(self, qid, qtype, answer_correct, joint_correct, joint_f1, latency, hops):
        return {
            "id": qid,
            "question": f"Question {qid}?",
            "question_type": qtype,
            "gold_answer": f"gold-{qid}",
            "gold_supporting_facts": [[f"Title {qid}", 0]],
            "exact_match": answer_correct,
            "f1": 1.0 if answer_correct else 0.25,
            "sp_em": joint_correct,
            "sp_f1": 1.0 if joint_correct else 0.5,
            "joint_em": joint_correct,
            "joint_f1": joint_f1,
            "doc_f1": 0.5,
            "observed_gold_document_recall": 1.0,
            "observed_gold_supporting_fact_recall": 0.75,
            "all_gold_supporting_facts_observed": joint_correct,
            "step_count": hops,
            "latency": latency,
        }

    def _manifest(self, runner, total_pairs):
        manifest = {
            "runner": runner,
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "dataset_source": "official_json",
            "dataset_size": 2,
            "completed_records": 2,
            "failed_records": 0,
            "retrieval_mode": "fullwiki",
            "retriever": "hybrid",
            "concurrency": 64,
            "retrieval_backend": {
                "candidate_k": 50,
                "rrf_k": 60,
                "dense_model": "BAAI/bge-base-en-v1.5",
                "dense_query_device": "cpu",
                "dense_nprobe": 32,
                "local_reranker": {
                    "model": "BAAI/bge-reranker-base",
                    "device": "cuda",
                    "max_length": 512,
                    "batch_size": 32,
                    "total_pairs_scored": total_pairs,
                },
                "index_manifest": {
                    "corpus": {"corpus_sha256": "abc123", "source_archive_md5": "md5"},
                    "bm25": {
                        "engine": "Lucene/Anserini via Pyserini",
                        "parameters": "default BM25",
                        "document_count": 5233235,
                    },
                    "dense": {
                        "factory": "IVF4096,PQ96x8",
                        "dimension": 768,
                        "document_count": 5233235,
                    },
                },
            },
        }
        manifest["settings"] = resolve_settings("config/fullwiki.yaml")
        searches = 1.0 if runner == "single_pass_rag" else 2.4
        manifest["usage"] = {
            "llm_calls_per_question": searches + 1, "tool_calls_per_question": searches,
            "prompt_tokens_per_question": 2000.0 * searches, "completion_tokens_per_question": None,
        }
        return manifest

    def test_both_runs_must_use_the_same_settings(self):
        baseline = self._manifest("single_pass_rag", 30)
        react = self._manifest("react", 80)
        self.assertEqual(validate_settings(baseline, react)["rerank_top_k"], 50)

        # Where a run took place and what only ReAct reads may differ.
        react["settings"].update({"api_base": "http://elsewhere/v1", "max_tool_steps": 5, "pages_per_search": 4})
        self.assertEqual(validate_settings(baseline, react)["max_tool_steps"], 5)

        for key, value in (("citation_step", False), ("answer_checks", False), ("voting", True),
                           ("rerank_top_k", 15), ("question_top_k", 5), ("repetition_penalty", 1.0),
                           ("evaluation_split", "train")):
            changed = {**react, "settings": {**react["settings"], key: value}}
            with self.assertRaisesRegex(ComparisonValidationError, key):
                validate_settings(baseline, changed)

        with self.assertRaisesRegex(ComparisonValidationError, "ReAct runner"):
            validate_settings(baseline, baseline)
        with self.assertRaisesRegex(ComparisonValidationError, "must record their settings"):
            validate_settings({"runner": "single_pass_rag"}, {"runner": "react"})

    def test_dense_search_must_match_but_exact_search_needs_no_nprobe(self):
        baseline = self._manifest("single_pass_rag", 30)
        react = self._manifest("react", 80)
        self.assertIsNone(validate_manifests(baseline, react)["dense search"])  # runs before the field

        for manifest in (baseline, react):
            manifest["retrieval_backend"].update({"dense_search": "exact", "dense_nprobe": None})
        shared = validate_manifests(baseline, react)
        self.assertEqual((shared["dense search"], shared["dense nprobe"]), ("exact", None))

        react["retrieval_backend"].update({"dense_search": "ivfpq", "dense_nprobe": 64})
        with self.assertRaises(ComparisonValidationError):
            validate_manifests(baseline, react)

    def test_record_alignment_rejects_gold_mismatch(self):
        baseline = [self._record("q1", "bridge", False, False, 0.0, 1.0, 1)]
        react = [self._record("q1", "bridge", True, True, 1.0, 2.0, 2)]
        react[0]["gold_answer"] = "different"
        with self.assertRaises(ComparisonValidationError):
            validate_record_alignment(baseline, react)

    def test_final_comparison_generates_publication_artifacts(self):
        baseline = [
            self._record("q1", "bridge", False, False, 0.10, 10.0, 1),
            self._record("q2", "comparison", True, True, 0.80, 12.0, 1),
        ]
        react = [
            self._record("q1", "bridge", True, True, 0.90, 20.0, 2),
            self._record("q2", "comparison", True, True, 1.00, 24.0, 0),  # answered from the first pages
        ]

        with tempfile.TemporaryDirectory() as tmp:
            baseline_dir = os.path.join(tmp, "baseline")
            react_dir = os.path.join(tmp, "react")
            output_dir = os.path.join(tmp, "comparison")
            publish_dir = os.path.join(tmp, "publish")
            os.makedirs(baseline_dir)
            os.makedirs(react_dir)

            with open(os.path.join(baseline_dir, "results.json"), "w") as f:
                json.dump(baseline, f)
            with open(os.path.join(react_dir, "results.json"), "w") as f:
                json.dump(react, f)
            with open(os.path.join(baseline_dir, "run_manifest.json"), "w") as f:
                json.dump(self._manifest("single_pass_rag", 30), f)
            with open(os.path.join(react_dir, "run_manifest.json"), "w") as f:
                json.dump(self._manifest("react", 80), f)

            summary = compare_results(
                os.path.join(baseline_dir, "results.json"),
                os.path.join(react_dir, "results.json"),
                output_dir=output_dir,
                publish_dir=publish_dir,
            )

            self.assertEqual(summary["comparison_validation"]["status"], "PASSED")
            self.assertEqual(summary["comparison_validation"]["question_count"], 2)
            self.assertEqual(
                summary["paired_outcomes"]["answer_exact_match"]["react_only"], 1
            )
            self.assertAlmostEqual(
                summary["official_metrics"]["delta_pp"]["joint_f1"], 50.0
            )

            expected = [
                "comparison_summary.json",
                "comparison_report.md",
                "official_metrics_comparison.svg",
                "joint_f1_by_question_type.svg",
                "evidence_coverage_comparison.svg",
                "paired_outcome_transitions.svg",
                "quality_cost_tradeoff.svg",
                "react_quality_by_hops.svg",
            ]
            for filename in expected:
                self.assertTrue(os.path.exists(os.path.join(output_dir, filename)))
                self.assertTrue(os.path.exists(os.path.join(publish_dir, filename)))

            with open(os.path.join(output_dir, "comparison_report.md"), encoding="utf-8") as f:
                report = f.read()
            for text in (
                "2 HotpotQA FullWiki dev questions", "**95.00** and the reranked", "**+50.00 percentage points**",
                "scores its first 50 pages and the best 7", "stand when they name exactly two pages",
                "| Net change for ReAct | **+1** | **+1** |", "| Searches / question | 1.00 | 2.40 |",
                "| Completion tokens / question | n/a | n/a |", "| 0 | 1 | 100.00 | 80.00 |",
            ):
                self.assertIn(text, report)
            self.assertNotIn("voting reader", report)


if __name__ == "__main__":
    unittest.main()
