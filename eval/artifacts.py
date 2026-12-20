import json
import os


def context_diagnostics(sample):
    context = sample.get("context", []) or []
    context_map = {}

    for paragraph in context:
        if isinstance(paragraph, dict):
            title = paragraph.get("title", "")
            sentences = paragraph.get("sentences", [])
        elif isinstance(paragraph, (list, tuple)) and len(paragraph) >= 2:
            title = paragraph[0]
            sentences = paragraph[1]
        else:
            continue

        if title:
            context_map[str(title)] = list(sentences) if isinstance(sentences, list) else [str(sentences)]

    gold_facts = []
    for fact in sample.get("supporting_facts", []) or []:
        if not isinstance(fact, (list, tuple)) or len(fact) != 2:
            continue
        try:
            gold_facts.append((str(fact[0]), int(fact[1])))
        except (TypeError, ValueError):
            continue

    gold_titles = {title for title, _ in gold_facts}
    context_titles = list(context_map.keys())
    available_titles = gold_titles & set(context_titles)
    available_facts = {
        (title, sent_id)
        for title, sent_id in gold_facts
        if title in context_map and 0 <= sent_id < len(context_map[title])
    }

    doc_recall = len(available_titles) / len(gold_titles) if gold_titles else 1.0
    fact_recall = len(available_facts) / len(set(gold_facts)) if gold_facts else 1.0

    return {
        "hotpot_supplied_context_titles": context_titles,
        "gold_titles_in_hotpot_supplied_context": sorted(available_titles),
        "hotpot_supplied_context_gold_document_recall": doc_recall,
        "hotpot_supplied_context_gold_supporting_fact_recall": fact_recall,
        "hotpot_supplied_context_has_all_gold_supporting_facts": fact_recall == 1.0,
    }


def observed_evidence_diagnostics(gold_supporting_facts, gold_titles, observed_supporting_facts, visited_pages):
    """Measure gold evidence actually exposed to the model by the retrieval/tool path."""
    gold_fact_set = {tuple(fact) for fact in gold_supporting_facts or []}
    observed_fact_set = {tuple(fact) for fact in observed_supporting_facts or []}
    gold_title_set = set(gold_titles or [])
    visited_title_set = set(visited_pages or [])

    return {
        "observed_gold_document_recall": (
            len(gold_title_set & visited_title_set) / len(gold_title_set) if gold_title_set else 1.0
        ),
        "observed_gold_supporting_fact_recall": (
            len(gold_fact_set & observed_fact_set) / len(gold_fact_set) if gold_fact_set else 1.0
        ),
        "all_gold_supporting_facts_observed": gold_fact_set.issubset(observed_fact_set),
    }


def write_official_files(samples, records, output_dir, include_gold=True):
    """Write predictions in the official HotpotQA format, plus the matching gold file.

    official_predictions.json is {"answer": {id: answer}, "sp": {id: [[title, sent_id], ...]}},
    the format hotpot_evaluate_v1.py scores and the only file a FullWiki leaderboard
    submission needs. Without gold labels (the test split) no gold file is written.
    """
    os.makedirs(output_dir, exist_ok=True)

    prediction = {"answer": {}, "sp": {}}
    for record in records:
        qid = str(record["id"])
        prediction["answer"][qid] = record.get("pred_answer", "No Answer")
        prediction["sp"][qid] = record.get("predicted_supporting_facts", [])

    prediction_path = os.path.join(output_dir, "official_predictions.json")
    with open(prediction_path, "w") as f:
        json.dump(prediction, f, indent=2, ensure_ascii=False)

    if not include_gold:
        return prediction_path, None

    gold = []
    for sample in samples:
        gold.append(
            {
                "_id": str(sample["id"]),
                "answer": sample.get("answer", ""),
                "supporting_facts": sample.get("supporting_facts", []),
            }
        )

    gold_path = os.path.join(output_dir, "official_gold.json")
    with open(gold_path, "w") as f:
        json.dump(gold, f, indent=2, ensure_ascii=False)

    return prediction_path, gold_path


def write_run_manifest(output_dir, manifest):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "run_manifest.json")
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return path


def fact_pairs(items):
    """[[title, sent_id], ...] from logged sentence or snippet dicts."""
    return [[item.get("title"), item.get("sent_id")] for item in items or [] if isinstance(item, dict)]


def _shown_facts(retrieval):
    hits = retrieval.get("hits") or []
    if not hits and retrieval.get("title"):
        hits = [{"title": retrieval["title"], "sentences": retrieval.get("sentences")}]
    return [
        [hit.get("title"), sentence.get("sent_id")]
        for hit in hits
        for sentence in hit.get("sentences") or []
        if isinstance(sentence, dict)
    ]


# Telemetry that compact_retrieval() replaces with a compact projection or drops.
_HEAVY_TELEMETRY = {
    "hits", "sentences", "retrieved_hits", "local_reranked_hits",  # -> "shown", "ranked"
    "new_evidence_snippets", "evicted_evidence_snippets",  # -> "memory_added", "memory_evicted"
    "active_memory_snippets",  # per-step snapshot; the record keeps the final one
    "local_reranker",  # run-wide counters, also in run_manifest.json
}


def compact_retrieval(retrieval):
    """Summarize one tool call's telemetry for the saved trajectory.

    Every other field is kept as logged: status, query, the current page and why it
    was chosen, exact-title flags, evidence and reranker-pair counts, the latency
    breakdown and any graph-expansion log. Sentence texts are dropped: "shown" lists
    the (title, sent_id) pairs the model was shown, the corpus restores any text, and
    the step's observation holds exactly what the model read. "ranked" lists the
    reranked pages as [doc_id, title, first-stage rank, BM25 rank, dense rank,
    reranker score].
    """
    def score(value):
        return None if value is None else round(float(value), 4)

    compact = {key: value for key, value in retrieval.items() if key not in _HEAVY_TELEMETRY}
    ranked = retrieval.get("local_reranked_hits") or retrieval.get("retrieved_hits") or []
    compact["ranked"] = [
        [hit.get("doc_id"), hit.get("title"), hit.get("retrieval_rank", hit.get("rank")),
         hit.get("bm25_rank"), hit.get("dense_rank"), score(hit.get("local_rerank_score"))]
        for hit in ranked
    ]
    compact["shown"] = _shown_facts(retrieval)
    compact["reranker_pairs"] = (
        int(retrieval.get("local_page_pair_count") or 0)
        + int(retrieval.get("local_sentence_pair_count") or 0)
    )
    for source, target in (("new_evidence_snippets", "memory_added"),
                           ("evicted_evidence_snippets", "memory_evicted")):
        if retrieval.get(source):
            compact[target] = fact_pairs(retrieval[source])
    return compact


def compact_step(step):
    """A trajectory step as saved: everything the model wrote and read, compact retrieval."""
    step = dict(step)
    if isinstance(step.get("retrieval"), dict):
        step["retrieval"] = compact_retrieval(step["retrieval"])
    return step


def usage_from_steps(steps):
    """Per-question cost: LLM calls and tokens, tool calls, cross-encoder pairs scored.

    tool_calls counts the search/lookup actions the model issued (a blocked repeat
    search counts but runs no retrieval). Token totals are None when the server did
    not report usage for some call.
    """
    llm_steps = [step for step in steps if "llm_latency_seconds" in step]

    def tokens(key):
        values = [(step.get("llm_usage") or {}).get(key) for step in llm_steps]
        return None if None in values else sum(values)

    retrievals = [step["retrieval"] for step in steps if isinstance(step.get("retrieval"), dict)]
    return {
        "llm_calls": len(llm_steps),
        "prompt_tokens": tokens("prompt_tokens"),
        "completion_tokens": tokens("completion_tokens"),
        "tool_calls": sum(1 for step in steps if step.get("action_type") in {"search", "lookup"}),
        "reranker_pairs": sum(
            int(r.get("local_page_pair_count") or 0) + int(r.get("local_sentence_pair_count") or 0)
            for r in retrievals
        ),
    }
