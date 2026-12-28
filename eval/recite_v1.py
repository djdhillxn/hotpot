"""Measure the citation step on a frozen v1 run: the same answers, re-cited.

The v1 runs (August 2026) predate agent/citation.py. Their trajectories logged the full
intro of every page each search retrieved, so re-citing needs only the inference server,
not the FullWiki indexes. Each answered question gets the citation step's model call
(a new run would skip it where the system itself cited two pages), and the official
evaluator scores the v1 predictions and the re-cited ones on the same questions.

    python eval/recite_v1.py --run eval_results/react --output-dir eval_results/react_recited

Writes to --output-dir: official_predictions.json (v1 answers, new supporting facts),
v1_predictions.json and official_gold.json (the same questions), and citations.jsonl.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tqdm import tqdm

from agent.citation import cite_supporting_facts
from eval.metrics import run_official_evaluator
from eval.run_eval import get_llm, resolve_settings

METRICS = ("em", "f1", "sp_em", "sp_f1", "joint_em", "joint_f1")


def iter_json_array(path, chunk_size=1 << 22):
    """Yield the items of a JSON array one at a time (the v1 ReAct file is ~700 MB)."""
    decoder = json.JSONDecoder()
    with open(path, encoding="utf-8") as f:
        buffer = f.read(chunk_size)
        pos = buffer.index("[") + 1
        while True:
            while pos < len(buffer) and buffer[pos] in " \r\n\t,":
                pos += 1
            if pos < len(buffer) and buffer[pos] == "]":
                return
            try:
                item, pos = decoder.raw_decode(buffer, pos)
            except json.JSONDecodeError:
                more = f.read(chunk_size)
                if not more:
                    if buffer[pos:].strip():
                        raise ValueError(f"{path} ends inside an item")
                    return
                buffer, pos = buffer[pos:] + more, 0
                continue
            yield item


def seen_pages(record):
    """(title, sentences) for each page a v1 run showed, in first-seen order.

    Full intros come from the retrieval logs. A page shown but never logged in full (0.7%
    of v1 ReAct pages, e.g. one reached by exact title) offers only the sentences shown.
    """
    intros, shown = {}, {}
    for step in record.get("steps") or []:
        retrieval = step.get("retrieval") or {}
        for hit in retrieval.get("retrieved_hits") or []:
            sentences = hit.get("sentences") or []
            if hit.get("title") and [s.get("sent_id") for s in sentences] == list(range(len(sentences))):
                intros.setdefault(hit["title"], [s.get("text", "") for s in sentences])
        for hit in retrieval.get("hits") or []:
            for sentence in hit.get("sentences") or []:
                if isinstance(sentence, dict):
                    shown[(hit.get("title"), sentence.get("sent_id"))] = sentence.get("text", "")

    pages = []
    for title in dict.fromkeys(fact[0] for fact in record.get("observed_supporting_facts") or []):
        if title in intros:
            pages.append((title, intros[title]))
        else:
            ids = [sent_id for (page, sent_id) in shown if page == title]
            if ids:
                pages.append((title, [shown.get((title, i), "") for i in range(max(ids) + 1)]))
    return pages


def recite_run(run_dir, output_dir, settings, limit=None):
    """Re-cite a v1 run; returns (v1 scores, re-cited scores, counts)."""
    with open(os.path.join(run_dir, "official_predictions.json"), encoding="utf-8") as f:
        v1 = json.load(f)
    tasks = []
    for record in iter_json_array(os.path.join(run_dir, "trajectories.json")):
        if limit is not None and len(tasks) >= limit:
            break
        tasks.append((str(record["id"]), record["question"], seen_pages(record)))

    llm = get_llm(settings)

    def recite(task):
        qid, question, pages = task
        answer = v1["answer"].get(qid, "")
        if answer in ("", "No Answer") or not pages:  # the systems skip these too
            return qid, None
        try:
            return qid, cite_supporting_facts(question, answer, pages, llm)
        except Exception as exc:  # keep the v1 citations for this question
            return qid, {"error": f"{type(exc).__name__}: {exc}"}

    with ThreadPoolExecutor(max_workers=settings["concurrency"]) as pool:
        results = list(tqdm(pool.map(recite, tasks), total=len(tasks), desc="Re-citing"))

    ids = [qid for qid, _, _ in tasks]
    before = {"answer": {qid: v1["answer"][qid] for qid in ids}, "sp": {qid: v1["sp"][qid] for qid in ids}}
    after = {"answer": dict(before["answer"]), "sp": dict(before["sp"])}
    counts = {"questions": len(ids), "re_cited": 0, "skipped": 0, "unusable_reply": 0, "failed": 0}
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "citations.jsonl"), "w", encoding="utf-8") as f:
        for qid, citation in results:
            if citation is None:
                counts["skipped"] += 1
                continue
            citation.pop("shown_facts", None)
            f.write(json.dumps({"id": qid, **citation}, ensure_ascii=False) + "\n")
            if "error" in citation:
                counts["failed"] += 1
            elif citation["supporting_facts"]:
                after["sp"][qid] = citation["supporting_facts"]
                counts["re_cited"] += 1
            else:
                counts["unusable_reply"] += 1

    with open(os.path.join(run_dir, "official_gold.json"), encoding="utf-8") as f:
        wanted = set(ids)
        gold = [example for example in json.load(f) if str(example["_id"]) in wanted]
    paths = {}
    for name, payload in (("official_gold", gold), ("v1_predictions", before), ("official_predictions", after)):
        paths[name] = os.path.join(output_dir, f"{name}.json")
        with open(paths[name], "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
    v1_scores = run_official_evaluator(paths["v1_predictions"], paths["official_gold"])
    new_scores = run_official_evaluator(paths["official_predictions"], paths["official_gold"])
    return v1_scores, new_scores, counts


def main(argv=None):
    parser = argparse.ArgumentParser(description="Re-cite a frozen v1 run with the citation step.")
    parser.add_argument("--run", required=True, help="v1 run directory (trajectories.json, official_*.json)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default="config/fullwiki.yaml", help="supplies model_name and concurrency")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions (a smoke test)")
    args = parser.parse_args(argv)

    settings = resolve_settings(args.config)
    v1_scores, new_scores, counts = recite_run(args.run, args.output_dir, settings, args.limit)
    print(f"\n{counts}")
    print(f"{'Official metric':<16} {'v1':>8} {'re-cited':>9} {'change':>8}")
    for key in METRICS:
        print(f"{key:<16} {v1_scores[key] * 100:>8.2f} {new_scores[key] * 100:>9.2f}"
              f" {(new_scores[key] - v1_scores[key]) * 100:>+8.2f}")


if __name__ == "__main__":
    main()
