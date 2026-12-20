"""Evaluate the ReAct agent or the single-pass RAG baseline on HotpotQA.

    python eval/run_eval.py --system react --config config/fullwiki.yaml
    python eval/run_eval.py --system baseline --config config/fullwiki.yaml
    python eval/run_eval.py --system react --mode offline --source sample   # smoke test, no indexes

Settings resolve as code defaults < --config YAML < command-line overrides
(--mode, --source, --concurrency, --set key=value). Each finished question is
appended to <output-dir>/trajectories.jsonl, so an interrupted run continues with
--resume. Once every question is done the run writes results.json, the official
prediction and gold files (scored by the unmodified official evaluator),
run_manifest.json and plots. With evaluation_split: test there are no gold labels,
and official_predictions.json is the leaderboard submission file.
"""

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import yaml
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import config
from eval.artifacts import (
    compact_step,
    context_diagnostics,
    fact_pairs,
    observed_evidence_diagnostics,
    usage_from_steps,
    write_official_files,
    write_run_manifest,
)
from eval.dataset import load_hotpot_dataset
from eval.metrics import (
    compute_metrics_by_type,
    evaluate_prediction,
    official_metric_means,
    print_segmented_report,
    run_official_evaluator,
)
from eval.plot_results import generate_eval_plots_and_report


SYSTEMS = ("react", "baseline")
RUNNER_NAMES = {"react": "react", "baseline": "single_pass_rag"}  # checked by compare_results.py
RUN_LABELS = {"react": "ReAct Agent", "baseline": "Reranked Single-Pass RAG Baseline"}
RECORDS_FILE = "trajectories.jsonl"
TRACE_FIELDS = ("steps", "evidence_graph", "active_memory_snippets", "citation", "answer_check")  # kept out of results.json
RESUMABLE_CHANGES = {"concurrency", "api_base", "index_dir"}  # may differ between sessions of one run
AGENT_CITATION_METRICS = ("sp_em", "sp_f1", "joint_em", "joint_f1")

DEFAULTS = {
    "model_name": config.LLM_MODEL_NAME,
    "api_base": config.OPENAI_API_BASE,
    "dataset_source": "sample",
    "evaluation_split": "validation",
    "concurrency": 16,
    "retrieval_mode": "offline",
    "retriever": "hybrid",
    "index_dir": config.FULLWIKI_INDEX_DIR,
    "candidate_k": config.FULLWIKI_SEARCH_CANDIDATES,
    "rrf_k": config.FULLWIKI_RRF_K,
    "dense_query_device": config.DENSE_QUERY_DEVICE,
    "dense_search": "ivfpq",  # or "exact": brute force over stored embeddings (dense_embeddings.npy)
    "dense_nprobe": None,  # None: use the nprobe stored in the index manifest (ivfpq only)
    "local_reranker_model": config.REACT_LOCAL_RERANKER_MODEL,
    "local_reranker_device": config.REACT_LOCAL_RERANKER_DEVICE,
    "local_reranker_max_length": config.REACT_LOCAL_RERANKER_MAX_LENGTH,
    "local_reranker_batch_size": config.REACT_LOCAL_RERANKER_BATCH_SIZE,
    "baseline_rerank_top_k": config.BASELINE_RERANK_TOP_K,
    "baseline_top_k": config.BASELINE_SEARCH_TOP_K,
    "citation_step": True,  # a separate model call picks the supporting facts (agent/citation.py)
    "answer_checks": True,  # answer-type checks with a fallback reader (agent/answer_checks.py)
    "max_tool_steps": config.MAX_AGENT_HOPS,
    "react_top_k": config.REACT_SEARCH_TOP_K,
    "local_rerank_page_count": config.REACT_LOCAL_RERANK_PAGE_COUNT,
    "max_evidence_snippets": config.REACT_MAX_EVIDENCE_SNIPPETS,
    "max_evidence_chars": config.REACT_MAX_EVIDENCE_CHARS,
    "max_observation_chars": config.REACT_MAX_OBSERVATION_CHARS,
    "use_graph_expansion": config.USE_GRAPH_EXPANSION,
    "graph_focus_doc_count": config.GRAPH_FOCUS_DOC_COUNT,
    "graph_candidate_quota": config.GRAPH_CANDIDATE_QUOTA,
    "graph_weight_source_sent_score": config.GRAPH_WEIGHT_SOURCE_SENT_SCORE,
    "graph_weight_anchor_overlap": config.GRAPH_WEIGHT_ANCHOR_OVERLAP,
    "graph_weight_title_overlap": config.GRAPH_WEIGHT_TITLE_OVERLAP,
    "graph_weight_outdegree_penalty": config.GRAPH_WEIGHT_OUTDEGREE_PENALTY,
}

CHOICES = {
    "retrieval_mode": {"offline", "fullwiki", "live"},
    "retriever": {"bm25", "dense", "hybrid"},
    "dense_search": {"ivfpq", "exact"},
    "dataset_source": {"sample", "huggingface", "official_json"},
    "evaluation_split": {"validation", "test"},
}


# ---------------------------------------------------------------- settings

def _check(values, source):
    unknown = sorted(set(values) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown setting(s) in {source}: {', '.join(unknown)}")
    for key, value in values.items():
        default = DEFAULTS[key]
        if default is None:  # optional setting, such as dense_nprobe
            continue
        if isinstance(default, float):
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        else:
            ok = type(value) is type(default)
        if not ok:
            raise TypeError(f"{source}: {key} must be {type(default).__name__}, got {value!r}")
    return values


def resolve_settings(config_path=None, overrides=None):
    """Code defaults < YAML file < overrides. Unknown keys and wrong types are errors."""
    settings = dict(DEFAULTS)
    if config_path:
        settings.update(_check(config.load_eval_config(config_path), config_path))
    settings.update(_check(overrides or {}, "command-line overrides"))
    return settings


def validate_settings(system, settings):
    for key, allowed in CHOICES.items():
        if settings[key] not in allowed:
            raise ValueError(f"{key} must be one of {sorted(allowed)}, got {settings[key]!r}")
    if settings["concurrency"] < 1:
        raise ValueError("concurrency must be >= 1")
    if system == "react":
        if settings["react_top_k"] < 1:
            raise ValueError("react_top_k must be >= 1")
        if not 1 <= settings["local_rerank_page_count"] <= settings["react_top_k"]:
            raise ValueError("local_rerank_page_count must be between 1 and react_top_k")
        for key in ("max_evidence_snippets", "max_evidence_chars", "max_observation_chars"):
            if settings[key] < 1:
                raise ValueError(f"{key} must be >= 1")
    else:
        if settings["baseline_top_k"] < 1:
            raise ValueError("baseline_top_k must be >= 1")
        if settings["baseline_rerank_top_k"] < settings["baseline_top_k"]:
            raise ValueError("baseline_rerank_top_k must be >= baseline_top_k")


# ---------------------------------------------------------------- components

def get_llm(settings):
    import httpx
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model_name=settings["model_name"],
        temperature=0.0,
        base_url=settings["api_base"],
        api_key=config.OPENAI_API_KEY or "EMPTY",
        http_client=httpx.Client(
            limits=httpx.Limits(max_connections=250, max_keepalive_connections=150),
            timeout=180.0,
        ),
        extra_body={"temperature": 0.0, "top_p": 1.0},
    )


def build_backend(settings):
    if settings["retrieval_mode"] != "fullwiki":
        return None
    from retrieval.fullwiki_retriever import FullWikiSearchBackend

    index_dir = settings["index_dir"]
    return FullWikiSearchBackend(
        bm25_index_dir=os.path.join(index_dir, "bm25"),
        dense_index_path=os.path.join(index_dir, "dense.faiss"),
        manifest_path=os.path.join(index_dir, "manifest.json"),
        mode=settings["retriever"],
        candidate_k=settings["candidate_k"],
        rrf_k=settings["rrf_k"],
        dense_query_device=settings["dense_query_device"],
        dense_search=settings["dense_search"],
        dense_nprobe=settings["dense_nprobe"],
        local_reranker_model=settings["local_reranker_model"],
        local_reranker_device=settings["local_reranker_device"],
        local_reranker_max_length=settings["local_reranker_max_length"],
        local_reranker_batch_size=settings["local_reranker_batch_size"],
    )


def load_runner(system):
    """Return run(question, llm, toolset, settings) -> final agent state."""
    if system == "baseline":
        from agent.baseline_rag import run_single_pass_rag

        return lambda question, llm, toolset, settings: run_single_pass_rag(
            question=question, llm=llm, toolset=toolset, cite=settings["citation_step"],
            checks=settings["answer_checks"],
        )
    from agent.engine import run_react_agent

    return lambda question, llm, toolset, settings: run_react_agent(
        question=question, llm=llm, toolset=toolset, max_hops=settings["max_tool_steps"],
        cite=settings["citation_step"], checks=settings["answer_checks"],
    )


def make_toolset(system, settings, backend, sample):
    mode = settings["retrieval_mode"]
    if mode == "offline":
        from tools.local_retriever import LocalHotpotRetriever

        return LocalHotpotRetriever(context_paragraphs=sample.get("context", []))
    if mode == "live":
        from tools.wikipedia import WikipediaToolSet

        return WikipediaToolSet()
    if system == "baseline":
        return backend.create_baseline_session(
            rerank_top_k=settings["baseline_rerank_top_k"],
            output_top_k=settings["baseline_top_k"],
        )
    return backend.create_session(
        search_top_k=settings["react_top_k"],
        local_rerank_page_count=settings["local_rerank_page_count"],
        max_evidence_snippets=settings["max_evidence_snippets"],
        max_evidence_chars=settings["max_evidence_chars"],
        max_observation_chars=settings["max_observation_chars"],
        duplicate_search_guard=True,
        question=sample["question"],
        use_graph_expansion=settings["use_graph_expansion"],
        graph_focus_doc_count=settings["graph_focus_doc_count"],
        graph_candidate_quota=settings["graph_candidate_quota"],
        graph_weight_source_sent_score=settings["graph_weight_source_sent_score"],
        graph_weight_anchor_overlap=settings["graph_weight_anchor_overlap"],
        graph_weight_title_overlap=settings["graph_weight_title_overlap"],
        graph_weight_outdegree_penalty=settings["graph_weight_outdegree_penalty"],
    )


# ---------------------------------------------------------------- one question

def question_id(sample, idx):
    return str(sample.get("id", f"sample_{idx}"))


def build_record(sample, idx, state, latency, labeled, toolset=None, error=None):
    """One saved line of trajectories.jsonl; results.json is these minus TRACE_FIELDS."""
    state = state or {}
    steps = state.get("steps") or []
    citation = state.get("citation")
    check = state.get("answer_check")
    extra_calls = [call for call in (citation, check) if call and "llm_latency_seconds" in call]
    record = {
        "id": question_id(sample, idx),
        "idx": idx,
        "question": sample.get("question", ""),
        "question_type": sample.get("type", "unknown"),
        "difficulty_level": sample.get("level", "unknown"),
        "pred_answer": state.get("final_answer") or "No Answer",
        "predicted_supporting_facts": state.get("predicted_supporting_facts") or [],
        "invalid_supporting_facts": state.get("invalid_supporting_facts") or [],
        "observed_supporting_facts": state.get("observed_supporting_facts") or [],
        "visited_pages": state.get("visited_pages") or [],
        "step_count": state.get("step_count", 0),
        "latency": round(latency, 3),
        "usage": usage_from_steps(steps + extra_calls),
        "failed": error is not None,
        "error": None if error is None else str(error),
        "timestamp": datetime.now().isoformat(),
    }
    record["invalid_supporting_fact_count"] = len(record["invalid_supporting_facts"])
    if citation:  # the system's own citations, before the citation step replaced them
        record["agent_supporting_facts"] = state.get("agent_supporting_facts") or []
    if check:  # the system's own answer, before the answer checks
        record["agent_answer"] = state.get("agent_answer") or "No Answer"

    if labeled:
        gold_facts = sample.get("supporting_facts") or []
        gold_titles = list(dict.fromkeys(
            fact[0] for fact in gold_facts if isinstance(fact, (list, tuple)) and len(fact) == 2
        ))
        record.update(evaluate_prediction(
            prediction=record["pred_answer"],
            ground_truth=sample.get("answer", ""),
            predicted_supporting_facts=record["predicted_supporting_facts"],
            gold_supporting_facts=gold_facts,
            visited_pages=record["visited_pages"],
            gold_titles=gold_titles,
            step_count=record["step_count"],
        ))
        record["gold_answer"] = sample.get("answer", "")
        record["gold_supporting_facts"] = gold_facts
        if citation:  # same answer scored with the system's own citations: a free ablation
            own = evaluate_prediction(record["pred_answer"], record["gold_answer"],
                                      record["agent_supporting_facts"], gold_facts)
            record.update({f"agent_{key}": own[key] for key in AGENT_CITATION_METRICS})
        if check:  # the system's own answer scored too: the answer checks' free ablation
            own = evaluate_prediction(record["agent_answer"], record["gold_answer"])
            record.update({"agent_exact_match": own["exact_match"], "agent_f1": own["f1"]})
        record.update(observed_evidence_diagnostics(
            gold_facts, gold_titles, record["observed_supporting_facts"], record["visited_pages"]
        ))
        record.update(context_diagnostics(sample))

    if toolset is not None and hasattr(toolset, "active_memory_snapshot"):
        record["active_memory_snippets"] = fact_pairs(toolset.active_memory_snapshot())
    record["evidence_graph"] = state.get("evidence_graph") or []
    if citation:
        record["citation"] = citation
    if check:
        record["answer_check"] = check
    record["steps"] = [compact_step(step) for step in steps]
    return record


def run_question(sample, idx, system, settings, runner, llm, backend, labeled, logger):
    started = time.perf_counter()
    toolset = state = error = None
    try:
        toolset = make_toolset(system, settings, backend, sample)
        state = runner(sample["question"], llm, toolset, settings)
    except Exception as exc:
        logger.exception(f"Question {idx} failed: {exc}")
        error = exc
    record = build_record(sample, idx, state, time.perf_counter() - started, labeled, toolset, error)

    scores = ""
    if labeled:
        scores = (
            f" | Gold: {record['gold_answer']!r} | EM: {record['exact_match']}"
            f" | SP F1: {record['sp_f1']:.3f} | Joint F1: {record['joint_f1']:.3f}"
        )
    logger.info(
        f"Question [{idx}]: {record['question']!r} | Pred: {record['pred_answer']!r}{scores}"
        f" | Steps: {record['step_count']} | Latency: {record['latency']:.2f}s"
    )
    return record


# ---------------------------------------------------------------- saved records

def read_records(path):
    """Records from a JSONL file. A line torn by a crash mid-write is skipped and counted."""
    records, unreadable = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                unreadable += 1
    return records, unreadable


def open_records(output_dir, system, settings, resume, overwrite):
    """Prepare trajectories.jsonl and return the records an earlier session already saved."""
    path = os.path.join(output_dir, RECORDS_FILE)
    if overwrite or not os.path.isfile(path) or os.path.getsize(path) == 0:
        open(path, "w").close()
        return []
    if not resume:
        raise SystemExit(
            f"{path} already holds results. Pass --resume to continue that run, "
            "or --overwrite to start over."
        )

    manifest_path = os.path.join(output_dir, "run_manifest.json")
    previous = {}
    if os.path.isfile(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            previous = json.load(f)
    if previous.get("system") != system or not isinstance(previous.get("settings"), dict):
        raise SystemExit(f"Cannot resume: {manifest_path} does not describe a {system} run of this harness.")
    changed = [
        f"{key}: {previous['settings'].get(key)!r} -> {settings[key]!r}"
        for key in DEFAULTS
        if key not in RESUMABLE_CHANGES and previous["settings"].get(key) != settings[key]
    ]
    if changed:
        raise SystemExit("Cannot resume with different settings: " + "; ".join(changed))

    records, unreadable = read_records(path)
    kept = {}
    for record in records:
        if not record.get("failed"):  # failed questions (e.g. the server went down) run again
            kept.setdefault(record["id"], record)
    retry = len({record["id"] for record in records} - set(kept))
    records = list(kept.values())
    # Rewrite without torn lines so new records never append onto a partial line.
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)
    notes = [f"dropped {unreadable} unreadable line(s)"] * bool(unreadable)
    notes += [f"retrying {retry} failed question(s)"] * bool(retry)
    print(f"Resuming: {len(records)} questions already done" + "".join(f"; {n}" for n in notes) + ".")
    return records


# ---------------------------------------------------------------- summary

def summarize_usage(records, session_questions, session_seconds):
    n = len(records) or 1

    def per_question(key):
        values = [(record.get("usage") or {}).get(key) for record in records]
        return None if None in values else round(sum(values) / n, 2)

    return {
        "llm_calls_per_question": per_question("llm_calls"),
        "prompt_tokens_per_question": per_question("prompt_tokens"),
        "completion_tokens_per_question": per_question("completion_tokens"),
        "tool_calls_per_question": per_question("tool_calls"),
        "reranker_pairs_per_question": per_question("reranker_pairs"),
        "mean_latency_seconds": round(sum(record["latency"] for record in records) / n, 3),
        "session_questions": session_questions,
        "session_seconds": round(session_seconds, 3),
        "questions_per_second": (
            round(session_questions / session_seconds, 4) if session_seconds > 0 else None
        ),
    }


def protocol_fields(system, settings):
    """Protocol description that compare_results.py validates before pairing two runs."""
    fullwiki = settings["retrieval_mode"] == "fullwiki"
    if system == "baseline":
        return {
            "retrieval_calls_per_question": 1,
            # answer (+ citation); the answer checks add a reader call only where an answer fails them
            "generation_calls_per_question": 2 if settings["citation_step"] else 1,
            "documents_per_search": settings["baseline_top_k"] if fullwiki else 1,
            "documents_hydrated_for_page_reranking": settings["baseline_rerank_top_k"] if fullwiki else 1,
            "documents_in_reader_context": settings["baseline_top_k"] if fullwiki else 1,
            "retrieval_top_k": settings["baseline_rerank_top_k"] if fullwiki else 1,
            "page_reranker_enabled": fullwiki,
            "page_reranker_model": settings["local_reranker_model"] if fullwiki else None,
            "sentence_reranker_enabled": False,
            "exact_title_promotion": False,
            "citation_step": settings["citation_step"],
            "answer_checks": settings["answer_checks"],
        }
    return {
        "max_hops": settings["max_tool_steps"],
        "documents_per_search": settings["react_top_k"] if fullwiki else 1,
        "retrieval_top_k": settings["react_top_k"] if fullwiki else 1,
        "local_rerank_page_count": settings["local_rerank_page_count"] if fullwiki else None,
        "max_working_evidence_snippets": settings["max_evidence_snippets"] if fullwiki else None,
        "max_working_evidence_characters": settings["max_evidence_chars"] if fullwiki else None,
        "working_evidence_policy": (
            "lookup_protected_then_within_search_sentence_rank" if fullwiki else None
        ),
        "max_observation_characters": settings["max_observation_chars"] if fullwiki else None,
        "duplicate_search_guard": fullwiki,
        "exact_title_current_page_override": True,
        "citation_step": settings["citation_step"],
        "answer_checks": settings["answer_checks"],
    }


def format_summary(system, settings, records, usage, official):
    def pct(key):
        return sum(float(record[key]) for record in records) / len(records) * 100 if records else 0.0

    lines = [f"\n=== {RUN_LABELS[system]} ({settings['model_name']}) on HotpotQA {settings['evaluation_split']} ==="]
    if official is not None:
        lines += [
            "Official evaluator (eval/hotpot_evaluate_v1.py):",
            f"  Answer EM {official['em'] * 100:.2f} | F1 {official['f1'] * 100:.2f}",
            f"  Supporting facts EM {official['sp_em'] * 100:.2f} | F1 {official['sp_f1'] * 100:.2f}",
            f"  Joint EM {official['joint_em'] * 100:.2f} | F1 {official['joint_f1'] * 100:.2f}",
        ]
        if any("agent_sp_em" in r for r in records):
            def own(key):  # where the step was skipped, the system's own citations stood anyway
                return sum(float(r.get(f"agent_{key}", r[key])) for r in records) / len(records) * 100
            lines.append(
                f"  Same answers with the system's own citations (no citation step):"
                f" SP EM {own('sp_em'):.2f} | SP F1 {own('sp_f1'):.2f}"
                f" | Joint EM {own('joint_em'):.2f} | Joint F1 {own('joint_f1'):.2f}"
            )
        if any("agent_exact_match" in r for r in records):
            def unchecked(key):  # a run without a check record (a failed run) counts as it is
                return sum(float(r.get(f"agent_{key}", r[key])) for r in records) / len(records) * 100
            changed = sum(r.get("agent_answer", r["pred_answer"]) != r["pred_answer"] for r in records)
            lines.append(
                f"  Same runs without the answer checks: Answer EM {unchecked('exact_match'):.2f}"
                f" | F1 {unchecked('f1'):.2f} ({changed} answers changed)"
            )
        lines += [
            "Diagnostics (not leaderboard metrics):",
            f"  Supporting-document F1 {pct('doc_f1'):.1f}%"
            f" | observed gold document recall {pct('observed_gold_document_recall'):.1f}%",
            f"  Observed gold SP recall {pct('observed_gold_supporting_fact_recall'):.1f}%"
            f" | all gold SP observed {pct('all_gold_supporting_facts_observed'):.1f}%",
            f"  HotpotQA-supplied context: gold SP recall"
            f" {pct('hotpot_supplied_context_gold_supporting_fact_recall'):.1f}%"
            f" | has all gold SP {pct('hotpot_supplied_context_has_all_gold_supporting_facts'):.1f}%",
        ]
        budget = [r for r in records if system == "react" and r["step_count"] >= settings["max_tool_steps"]]
        if budget:  # these runs end without an answer, and the fallback reader answers them
            lines.append(
                f"  Step budget used up: {len(budget)} runs ({len(budget) / len(records) * 100:.1f}%),"
                f" answered by the fallback reader with Answer EM"
                f" {sum(float(r['exact_match']) for r in budget) / len(budget) * 100:.2f}"
            )

    def show(value, digits=2):
        return "n/a" if value is None else f"{value:,.{digits}f}"

    lines += [
        f"Questions: {len(records)} | failed: {sum(bool(r.get('failed')) for r in records)}"
        f" | mean steps {sum(r['step_count'] for r in records) / max(len(records), 1):.2f}",
        f"Cost per question: {show(usage['llm_calls_per_question'])} LLM calls"
        f" | {show(usage['prompt_tokens_per_question'], 0)} prompt + "
        f"{show(usage['completion_tokens_per_question'], 0)} completion tokens"
        f" | {show(usage['tool_calls_per_question'])} tool calls"
        f" | {show(usage['reranker_pairs_per_question'], 1)} reranker pairs",
        f"Throughput: {show(usage['questions_per_second'], 3)} questions/s at concurrency"
        f" {settings['concurrency']} ({usage['session_questions']} questions in"
        f" {usage['session_seconds']:.0f}s this session) | mean latency"
        f" {usage['mean_latency_seconds']:.2f}s",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- run

def run(system, settings, output_dir, num_samples=None, resume=False, overwrite=False):
    validate_settings(system, settings)
    os.makedirs(output_dir, exist_ok=True)
    saved = open_records(output_dir, system, settings, resume, overwrite)
    labeled = settings["evaluation_split"] != "test"
    started_at = datetime.now().isoformat()
    write_run_manifest(output_dir, {
        "status": "running",
        "system": system,
        "runner": RUNNER_NAMES[system],
        "started_at": started_at,
        "settings": settings,
    })

    logger = logging.getLogger("eval_runner")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(os.path.join(output_dir, "run.log"), mode="a" if saved else "w")
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s"))
    logger.addHandler(handler)

    print(
        f"=== {RUN_LABELS[system]} | model {settings['model_name']} | retrieval "
        f"{settings['retrieval_mode']} | data {settings['dataset_source']}/{settings['evaluation_split']} | "
        f"samples {num_samples or 'all'} | concurrency {settings['concurrency']} | output {output_dir} ==="
    )
    logger.info("Settings: %s", json.dumps(settings, sort_keys=True))
    if settings["retrieval_mode"] == "live":
        note = ("NOTE: live Wikipedia sentence IDs differ from HotpotQA's, so supporting-fact "
                "scores in live mode are qualitative, not benchmark-comparable.")
        print(note)
        logger.info(note)
    samples = load_hotpot_dataset(
        num_samples=num_samples,
        source=settings["dataset_source"],
        split=settings["evaluation_split"],
    )
    done = {record["id"] for record in saved}
    pending = [(idx, s) for idx, s in enumerate(samples, 1) if question_id(s, idx) not in done]

    runner = load_runner(system)
    llm = get_llm(settings)
    backend = build_backend(settings)
    work = (system, settings, runner, llm, backend, labeled, logger)

    records = list(saved)
    em_sum = sum(float(r.get("exact_match", 0)) for r in records)
    joint_f1_sum = sum(float(r.get("joint_f1", 0)) for r in records)
    session_started = time.time()
    with open(os.path.join(output_dir, RECORDS_FILE), "a", encoding="utf-8") as sink, tqdm(
        total=len(samples), initial=len(samples) - len(pending), desc=RUN_LABELS[system],
        unit="question", dynamic_ncols=True,
    ) as pbar:

        def save(record):
            nonlocal em_sum, joint_f1_sum
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()
            records.append(record)
            pbar.update(1)
            if labeled:
                em_sum += float(record["exact_match"])
                joint_f1_sum += float(record["joint_f1"])
                pbar.set_postfix(
                    EM=f"{em_sum / len(records) * 100:.1f}%",
                    Joint_F1=f"{joint_f1_sum / len(records) * 100:.1f}%",
                )

        if settings["concurrency"] == 1:
            for idx, sample in pending:
                save(run_question(sample, idx, *work))
        else:
            executor = ThreadPoolExecutor(max_workers=settings["concurrency"])
            try:
                futures = [executor.submit(run_question, sample, idx, *work) for idx, sample in pending]
                for future in as_completed(futures):
                    save(future.result())
            except BaseException:
                # Ctrl-C: drop queued questions; saved ones stay in trajectories.jsonl for --resume.
                executor.shutdown(wait=False, cancel_futures=True)
                raise
            executor.shutdown()
    session_seconds = time.time() - session_started

    sample_ids = {question_id(s, idx) for idx, s in enumerate(samples, 1)}
    final = sorted((r for r in records if r["id"] in sample_ids), key=lambda r: r["idx"])
    results = [{k: v for k, v in r.items() if k not in TRACE_FIELDS} for r in final]
    results_path = os.path.join(output_dir, "results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    prediction_path, gold_path = write_official_files(samples, final, output_dir, include_gold=labeled)

    usage = summarize_usage(final, len(pending), session_seconds)
    fullwiki = settings["retrieval_mode"] == "fullwiki"
    manifest = {
        "status": "complete",
        "system": system,
        "runner": RUNNER_NAMES[system],
        "started_at": started_at,
        "finished_at": datetime.now().isoformat(),
        "settings": settings,
        "model": settings["model_name"],
        "inference_base_url": settings["api_base"],
        "retrieval_mode": settings["retrieval_mode"],
        "retriever": settings["retriever"] if fullwiki else settings["retrieval_mode"],
        "dataset_source": settings["dataset_source"],
        "evaluation_split": settings["evaluation_split"],
        "requested_samples": num_samples,
        "dataset_size": len(samples),
        "completed_records": len(final),
        "failed_records": sum(bool(r.get("failed")) for r in final),
        "resumed_records": len(saved),
        "concurrency": settings["concurrency"],
        "retrieval_backend": backend.describe() if backend is not None else None,
        # Wall time of one uninterrupted session; a resumed run has no single figure,
        # so compare_results.py leaves its throughput out instead of overstating it.
        "total_evaluation_seconds": None if saved else round(session_seconds, 3),
        "usage": usage,
        "official_prediction_file": os.path.basename(prediction_path),
        "official_gold_file": os.path.basename(gold_path) if gold_path else None,
        **protocol_fields(system, settings),
    }

    official = None
    agrees = True
    if labeled:
        segmented = compute_metrics_by_type(results)
        official = run_official_evaluator(prediction_path, gold_path)
        ours = official_metric_means(results)
        agrees = all(abs(official[key] - ours[key]) <= 1e-9 for key in official)
        manifest.update({
            "segmented_metrics": segmented,
            "official_evaluator": official,
            "official_evaluator_agrees": agrees,
        })
    manifest_path = write_run_manifest(output_dir, manifest)

    summary = format_summary(system, settings, results, usage, official)
    print(summary)
    logger.info(summary)
    if labeled:
        print_segmented_report(segmented, model_name=f"{RUN_LABELS[system]} ({settings['model_name']})")
        generate_eval_plots_and_report(results, output_dir=output_dir, run_label=RUN_LABELS[system])
    print(f"Saved {RECORDS_FILE}, results.json, {os.path.basename(prediction_path)}"
          f"{', ' + os.path.basename(gold_path) if gold_path else ''}, run_manifest.json and run.log"
          f" to {output_dir}")
    if not agrees:
        raise RuntimeError(
            f"eval/metrics.py disagrees with the official evaluator; compare 'official_evaluator' "
            f"with results.json ({manifest_path})."
        )
    return manifest


def parse_overrides(items):
    overrides = {}
    for item in items or []:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        overrides[key.strip()] = yaml.safe_load(raw)
    return overrides


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate the ReAct agent or the single-pass RAG baseline on HotpotQA."
    )
    parser.add_argument("--system", choices=SYSTEMS, default="react")
    parser.add_argument("--config", help="Experiment YAML, e.g. config/fullwiki.yaml")
    parser.add_argument("--samples", type=int, help="Evaluate only the first N questions")
    parser.add_argument("--output-dir", help="Default: eval_results/<system>")
    parser.add_argument("--mode", choices=sorted(CHOICES["retrieval_mode"]),
                        help="Shorthand for --set retrieval_mode=...")
    parser.add_argument("--source", choices=sorted(CHOICES["dataset_source"]),
                        help="Shorthand for --set dataset_source=...")
    parser.add_argument("--concurrency", type=int, help="Shorthand for --set concurrency=...")
    parser.add_argument("--set", dest="overrides", action="append", metavar="KEY=VALUE",
                        help="Override any YAML setting, e.g. --set react_top_k=10 (repeatable)")
    restart = parser.add_mutually_exclusive_group()
    restart.add_argument("--resume", action="store_true",
                         help="Continue the run saved in --output-dir")
    restart.add_argument("--overwrite", action="store_true",
                         help="Discard results already saved in --output-dir")
    args = parser.parse_args(argv)
    if args.samples is not None and args.samples < 1:
        parser.error("--samples must be >= 1")

    overrides = parse_overrides(args.overrides)
    for key, value in (("retrieval_mode", args.mode), ("dataset_source", args.source),
                       ("concurrency", args.concurrency)):
        if value is not None:
            overrides[key] = value
    settings = resolve_settings(args.config, overrides)
    run(
        args.system,
        settings,
        args.output_dir or os.path.join("eval_results", args.system),
        num_samples=args.samples,
        resume=args.resume,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
