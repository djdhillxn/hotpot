# ReAct Multi-Hop Question Answering on HotpotQA FullWiki

A FullWiki multi-hop QA project comparing a **reranked single-pass RAG baseline** with a **ReAct agent** under a controlled retrieval stack. Both systems use the same frozen `Qwen/Qwen2.5-7B-Instruct` reader, the same Lucene BM25 + BGE/FAISS hybrid retrieval backend, and the same `BAAI/bge-reranker-base` page reranker. The key experimental difference is **one-shot evidence acquisition versus adaptive Thought → Action → Observation retrieval**.

No LLM fine-tuning or post-training is used.

## Final Result

Evaluated on all **7,405 HotpotQA FullWiki dev questions** (v1, August 2026). These runs predate the December changes described below (exact dense search, [shared answer rules and answer checks](#answer-format-and-checks-both-systems), the [citation step](#citation-step-both-systems)), so each system's supporting facts are the ones it cited while answering. The December runs come from the [Colab notebook](#reproduce-on-colab).

| Metric | Reranked RAG | ReAct | Gain |
| :--- | ---: | ---: | ---: |
| Answer EM | 40.45 | **46.67** | **+6.23 pp** |
| Answer F1 | 51.80 | **60.48** | **+8.68 pp** |
| Supporting Fact EM | 9.66 | **14.91** | **+5.25 pp** |
| Supporting Fact F1 | 43.97 | **52.25** | **+8.28 pp** |
| Joint EM | 6.08 | **9.44** | **+3.36 pp** |
| **Joint F1** | 26.86 | **37.11** | **+10.25 pp** |

The same Joint-F1 gain persists across both major HotpotQA question types:

| Question type | n | Reranked RAG | ReAct | Gain |
| :--- | ---: | ---: | ---: | ---: |
| Bridge | 5,918 | 22.71 | **32.94** | **+10.23 pp** |
| Comparison | 1,487 | 43.38 | **53.71** | **+10.33 pp** |

The quality gain has a systems cost: mean latency increases from **23.64 s** for the single-pass baseline to **64.40 s** for ReAct, while average trajectory length increases from **1.00** to **3.35** actions.

> The final comparison figures and data-driven report are generated from `results.json` and `run_manifest.json` by `eval/compare_results.py`; no result values are hard-coded in the plotting pipeline.

After running the comparison command below, GitHub-ready SVGs are published to `docs/results/`:

- `official_metrics_comparison.svg` — headline official metrics
- `joint_f1_by_question_type.svg` — bridge/comparison breakdown
- `evidence_coverage_comparison.svg` — retrieved evidence exposure
- `paired_outcome_transitions.svg` — rescues versus regressions
- `quality_cost_tradeoff.svg` — quality/latency tradeoff
- `react_quality_by_hops.svg` — trajectory-length diagnostic

---

## Architecture

```mermaid
flowchart LR
    Q["HotpotQA question"]

    subgraph Shared["Shared retrieval stack"]
        BM25["Lucene BM25<br/>top 50"]
        Dense["BGE dense, exact search<br/>top 50"]
        RRF["Reciprocal Rank Fusion<br/>k = 60"]
        Hydrate["Hydrate top 15"]
        PageCE["BGE page-level reranker<br/>15 query-page pairs"]
    end

    Q --> BM25
    Q --> Dense
    BM25 --> RRF
    Dense --> RRF
    RRF --> Hydrate --> PageCE

    subgraph Baseline["Reranked single-pass RAG"]
        Top7["Top 7 pages"]
        Context7["All non-empty sentences<br/>from 7 Hotpot intro paragraphs"]
        OneShot["One Qwen2.5-7B generation"]
    end

    PageCE --> Top7 --> Context7 --> OneShot

    subgraph Agent["ReAct multi-hop agent"]
        Current["Current page<br/>local page rank 1"]
        Top4["Top 4 pages"]
        SentenceCE["Sentence-level reranking<br/>all non-empty sentences"]
        Memory["Persistent evidence memory<br/>12 snippets / 6K chars"]
        Reason["Thought → Action → Observation"]
        Tools["search[...] / lookup[...]"]
    end

    PageCE --> Current
    PageCE --> Top4 --> SentenceCE --> Memory
    Current --> Reason
    Memory --> Reason
    Reason --> Tools
    Tools -->|"next search"| BM25
    Tools -->|"lookup current page"| Current

    Checks["Answer checks<br/>wrong answer type: one fallback<br/>reader call; drop title disambiguator"]
    Cite["Citation step<br/>one Qwen call picks the supporting<br/>sentences from all pages shown<br/>and pages named in question or answer"]
    OneShot -->|"answer"| Checks
    Reason -->|"finish[...], or the fallback<br/>reader at the step budget"| Checks
    Checks --> Cite
    Cite --> Output["Answer + supporting facts"]
    Output --> Eval["HotpotQA answer / support / joint EM & F1"]
```

The editable Mermaid source is also stored at [`docs/architecture.mmd`](docs/architecture.mmd).

### Shared retrieval stack

1. **BM25:** Lucene/Pyserini retrieves top 50 candidates.
2. **Dense:** `BAAI/bge-base-en-v1.5` retrieves top 50 candidates by exact inner-product search over all 5.2M stored embeddings on the GPU (`dense_search: exact`). The FAISS IVF-PQ index that v1 searched at nprobe 32 is still built, now probed at 64, as `dense_search: ivfpq`; in v1's retrieval check its dense recall@20 was 66.0% at nprobe 32 and 70.0% at 64.
3. **Fusion:** reciprocal-rank fusion with `rrf_k=60`.
4. **Hydration:** top 15 fused Wikipedia intro documents are loaded with original HotpotQA sentence IDs.
5. **Page reranking:** `BAAI/bge-reranker-base` scores one full-intro query/page pair for each of the 15 pages.

### Reranked single-pass RAG baseline

The baseline deliberately shares the strong page-level retrieval/reranking stack with ReAct:

- one retrieval from the original question;
- page-level BGE reranking over 15 hydrated pages;
- top 7 pages passed to the reader;
- every non-empty sentence from each stored HotpotQA intro paragraph is exposed with its original `[title, sentence_id]`;
- one Qwen generation;
- no sentence reranker, memory, lookup, second search, or iterative reasoning.

This makes the baseline a controlled **RAG + reranking** comparator rather than a straw-man retrieval system.

### ReAct agent

For every `search[...]` action:

1. retrieve/fuse/hydrate using the shared stack;
2. page-rerank all 15 candidates **locally for the current query**;
3. establish one current page for ReAct navigation;
4. exhaustively sentence-rerank every non-empty sentence in exactly the top 4 pages;
5. update a bounded persistent evidence memory of at most **12 snippets / 6,000 characters**;
6. let the next Thought choose `search[...]`, `lookup[...]`, or `finish[...]`.

Important invariants:

- Cross-encoder logits are **never compared across different search queries**.
- Persistent evidence memory can never change which page `lookup[...]` operates on.
- `lookup[...]` always searches the current page selected by the latest search.
- Sentence scores select evidence snippets but do not feed back into page ranking.
- All original HotpotQA sentence IDs are preserved.
- Maximum tool budget is 7 actions; a run that uses it up without finishing is answered by the fallback reader (below).

### Answer format and checks (both systems)

Both systems share one set of answer rules (`ANSWER_RULES` in `agent/prompt.py`): the shortest exact span from the evidence, no qualifier the question does not ask for, and "yes"/"no" only for yes/no questions. v1's rules told both systems to answer comparison questions with yes or no, though about half of them (725 of 1,487) ask to choose between options joined by "or". v1's ReAct examples ended in "London, England" and "Redmond, Washington", and ReAct then added a comma qualifier to an answer whose gold was the bare name 113 times, against 11 times for the baseline.

Each answer then passes two checks (`agent/answer_checks.py`):

- **Answer type.** A question that starts with an auxiliary verb ("Is ...", "Did ...") and names no options joined by "or" is a yes/no question. A yes/no question needs a yes/no answer, and any other question must not get one. On v1's dev runs these rules held for 97.4% and 99.8% of gold answers. ReAct broke them 391 times and the baseline 103 times, nearly always with a yes or no to a question that was not yes/no; those answers scored 2.8% and 13.6% EM. An answer that fails gets one fallback reader call: up to three sentences of reasoning over the full intros of every page the system was shown, then the answer.
- **Title disambiguators.** An answer copied from a page title loses the title's disambiguator: "Tea Moderna (magazine)" becomes "Tea Moderna". On v1's runs this turns 12 of ReAct's answers and 5 of the baseline's into exact matches, and breaks none.

The fallback reader also answers every ReAct run that uses up its 7-step budget without finishing, whatever the setting. These were 14% of v1's ReAct runs, answered at 24.6 EM by a forced synthesis from the bounded evidence memory. Backing off from the agent to a reader at the budget follows the ReAct paper (Yao et al., 2023).

`answer_checks: true` in `config/fullwiki.yaml` turns the checks on for both systems, and `compare_results.py` refuses to pair a run that has them with one that does not. Each run also scores the answers from before the checks, so every run reports what the checks changed.

### Citation step (both systems)

Once a system has answered, one more Qwen call picks the supporting facts (`agent/citation.py`). It sees the question, the answer, and the full intro of every page the system was shown, as numbered sentences grouped by page. It replies with sentence numbers as JSON, which code maps back to `[title, sentence_id]`. The prompt asks for exactly two pages, one sentence each unless a fact spans two, and gives one bridge and one comparison example. If the reply holds no usable number, the system's own citations stand.

Up to four more pages join the candidates when the answer or a multi-word name in the question is exactly a page title, found through the index's title map, even if the system never opened them: for "Were Scott Derrickson and Ed Wood of the same nationality?", the pages "Scott Derrickson" and "Ed Wood". On v1's runs, this raises the share of questions whose two gold pages both reach the citation step from 65.3% to 71.5% for ReAct and from 57.8% to 64.4% for the baseline.

Why: every HotpotQA question has exactly two gold pages, yet in v1 both systems cited a single page for about two thirds of questions. ReAct reached 14.9 supporting-fact EM even though all gold sentences had been shown to it for 63.7% of questions. Choosing evidence after the answer is known, with the answer as input, follows Quark (Groeneveld et al., EMNLP 2020); the original HotpotQA baseline also predicts supporting facts with a separate layer.

`citation_step: true` in `config/fullwiki.yaml` turns it on for both systems; `compare_results.py` refuses to pair a run that has it with one that does not. Each run also scores the same answers with the system's own citations, so every run reports the step's effect on supporting-fact and joint scores.

**Measuring it on the v1 runs.** The v1 trajectories logged the full intro of every page each search retrieved, so the step can be measured on the frozen v1 answers without the FullWiki indexes; only a vLLM server is needed (set in `.env`):

```bash
python eval/recite_v1.py --run eval_results/react --output-dir eval_results/react_recited
python eval/recite_v1.py --run eval_results/baseline --output-dir eval_results/baseline_recited
```

Each command makes one citation call per answered question. It prints the official evaluator's scores for the v1 predictions and for the re-cited ones, on the same questions. `eval_results/` is not in git, so run it where the v1 run directories are, for example on a laptop pointed at a remote vLLM server; it streams the files in under 1 GB of memory.

---

## Dataset and Retrieval Corpus

The reported experiment uses HotpotQA's **FullWiki** setting and the official October 1, 2017 Wikipedia introductory-paragraph archive:

`enwiki-20171001-pages-meta-current-withlinks-abstracts.tar.bz2`

The project preserves the source sentence segmentation and 0-based sentence IDs so predicted supporting facts remain compatible with the official HotpotQA evaluator.

The archive's only official host, nlp.stanford.edu, was down in December 2026. With `--mirror`, the build instead downloads [a Hugging Face copy](https://huggingface.co/datasets/LovinYou/enwiki-20171001-pages-meta-current-withlinks-abstracts) of the archive's records, which are unmodified but sorted by page id in one JSON-lines file. The build keeps the corpus only if it has exactly the official 5,233,235 documents and every one of the 66,573 context paragraphs in HotpotQA's dev set is present with identical sentences. The dev paragraphs are an independent check: all 32,670 that v1's runs also saw match v1's corpus exactly. Before adopting the copy, 1,058 of its pages, sampled across the whole file, were compared with the same pages as v1's corpus served them, and all were identical, sentences and page ids alike. The corpus fingerprint (`corpus_sha256`) also matches v1's only if the order of records does, and the build reports whether it does.

The final index contains approximately **5.23 million** Wikipedia intro documents:

- Lucene BM25 through Pyserini/Anserini;
- BGE dense embeddings (`BAAI/bge-base-en-v1.5`, 768-D), all stored in fp16 (`dense_embeddings.npy`, 8 GB) for exact search;
- FAISS IVF-PQ (`IVF4096,PQ96x8`, `nprobe=64`; v1 used 32);
- a title map (`title_to_doc_id.json`) for exact-title page lookups, which v1's index lacked;
- reciprocal-rank fusion over sparse and dense rankings.

Dense corpus encoding is performed once during index construction. v1 encoded queries on the CPU so that its L4 could hold vLLM and the cross-encoder; on an A100 80 GB, query encoding and exact dense search run on the GPU next to vLLM.

---

## Evaluation

Both final runs use:

- **dataset:** official HotpotQA FullWiki dev, 7,405 questions;
- **reader:** `Qwen/Qwen2.5-7B-Instruct`;
- **serving:** vLLM;
- **concurrency:** 64;
- **retrieval:** BM25 top-50 + dense top-50 + RRF;
- **page reranker:** `BAAI/bge-reranker-base`;
- **failures:** 0 in both final runs.

Official HotpotQA formulas are used for:

- Answer EM / F1
- Supporting Fact EM / F1
- Joint EM / F1

The project also records clearly labeled diagnostics that are **not** official leaderboard metrics:

- supporting-document F1;
- observed gold-document recall;
- observed gold supporting-fact recall;
- percentage of questions for which all gold supporting facts were exposed to the model.

"Observed" means shown to the model at any point, including the full page intros the citation step reads.

### Final post-processing command

After `eval_results/baseline/` and `eval_results/react/` contain their final `results.json` and `run_manifest.json` files:

```bash
python eval/compare_results.py \
  --baseline eval_results/baseline/results.json \
  --react eval_results/react/results.json \
  --output-dir eval_results/comparison \
  --publish-dir docs/results
```

The script first performs strict comparability checks. It refuses to generate a report if the two runs disagree on question IDs, question/gold content, dataset, model, concurrency, corpus hash, BM25/dense corpus size, hybrid retrieval parameters, dense search method, page-reranker configuration, or use of the answer checks or the citation step.

It then generates:

```text
eval_results/comparison/
├── comparison.log
├── comparison_report.md
├── comparison_summary.json
├── official_metrics_comparison.{png,svg}
├── joint_f1_by_question_type.{png,svg}
├── evidence_coverage_comparison.{png,svg}
├── paired_outcome_transitions.{png,svg}
├── quality_cost_tradeoff.{png,svg}
└── react_quality_by_hops.{png,svg}
```

Trackable publication artifacts are copied automatically to:

```text
docs/results/
├── comparison_report.md
├── comparison_summary.json
├── official_metrics_comparison.svg
├── joint_f1_by_question_type.svg
├── evidence_coverage_comparison.svg
├── paired_outcome_transitions.svg
├── quality_cost_tradeoff.svg
└── react_quality_by_hops.svg
```

The final Markdown report includes the experimental-validity table, official metric deltas in **percentage points**, question-type analysis, evidence acquisition diagnostics, paired rescue/regression counts, latency percentiles, reranker workload, and ReAct quality by trajectory length.

---

## Setup

### Any machine: development, tests and offline runs

```bash
git clone https://github.com/djdhillxn/hotpot.git
cd hotpot
conda env create -f environment.yml
conda activate hotpot
cp .env.example .env   # then set OPENAI_API_BASE to your vLLM server
PYTHONPATH=. pytest tests/
```

`environment.yml` creates the `hotpot` environment (Python 3.11 from conda-forge plus `requirements.txt`): the agent, baseline, evaluation harness, tests, web UI and plots. It works on macOS and Linux and needs no GPU. To try a system without indexes, point `.env` at any OpenAI-compatible server and run the built-in sample questions:

```bash
python eval/run_eval.py --system react --mode offline --source sample
```

To update an existing environment after `requirements.txt` changes: `conda env update -f environment.yml --prune`.

### GPU server: FullWiki retrieval and vLLM

FullWiki runs need the retrieval stack (Pyserini with Java 21, sentence-transformers with PyTorch, FAISS), the indexes (tens of GB) and a vLLM server. On the GPU machine, add the retrieval stack to the `hotpot` environment:

```bash
conda env create -f environment.yml
conda activate hotpot
conda install -c conda-forge openjdk=21 libstdcxx-ng sysroot_linux-64
pip install -r requirements-fullwiki.txt
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
```

vLLM pins its own PyTorch, so give it a separate environment, for example `python -m venv ~/vllm-env && ~/vllm-env/bin/pip install vllm`.

## Reproduce on Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/djdhillxn/hotpot/blob/main/notebooks/hotpot_colab.ipynb)

[`notebooks/hotpot_colab.ipynb`](notebooks/hotpot_colab.ipynb) runs the whole experiment on a Colab A100 80 GB with High-RAM. It installs Java 21 and the two environments (`scripts/colab.sh setup`), builds the indexes once (from the Hugging Face copy of the Wikipedia archive unless the archive itself is on Drive) and keeps a copy on Google Drive, serves Qwen2.5-7B-Instruct with vLLM, checks retrieval, then runs and compares both systems. The notebook only calls repository code: to change the experiment, change the repository and pull. Results are copied to Drive every 10 minutes, and after a disconnect, rerunning the cells resumes each run. Optional sections rerun the code from before the December changes as a reference, re-cite the v1 runs, and write test-split predictions for the leaderboard.

## Reproduce on your own GPU machine

v1 ran on an NVIDIA L4 (24 GB) with 32 GB of system RAM; the December runs use a Colab A100 80 GB.

### 1. Environment

Set up the GPU server as described under [Setup](#gpu-server-fullwiki-retrieval-and-vllm).

### 2. Build the FullWiki index

```bash
python retrieval/build_fullwiki_index.py
```

The build downloads the official archive from nlp.stanford.edu, its only official host, unless a copy is already at `FULLWIKI_ARCHIVE_PATH` (default `data/fullwiki/`), and verifies its MD5. When that server is down, add `--mirror` to build from the checked Hugging Face copy described under [Dataset and Retrieval Corpus](#dataset-and-retrieval-corpus). The build preserves sentence IDs, builds the Lucene BM25 and FAISS dense indexes, stores every dense embedding for exact search, writes the title map, and writes `indexes/fullwiki/manifest.json`.

Optional hyperlink-graph infrastructure remains available for separate experiments:

```bash
python tools/build_hyperlink_graph.py --output-dir indexes/fullwiki
```

**Graph expansion is disabled in the reported final ReAct benchmark.**

### 3. Retrieval sanity check

```bash
python retrieval/evaluate_retrieval.py \
  --source official_json \
  --modes bm25 dense hybrid \
  --ks 1 5 10 15 20 \
  --dense-search exact --dense-query-device cuda
```

### 4. Launch Qwen/vLLM

```bash
~/vllm-env/bin/vllm serve Qwen/Qwen2.5-7B-Instruct \
  --port 8000 \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.70 \
  --max-model-len 16384
```

These are the A100 80 GB settings. Exact dense search keeps 8 GB of embeddings on the GPU, which does not fit next to vLLM on a 24 GB card: there, use v1's settings (`--gpu-memory-utilization 0.85 --max-model-len 8192`) and add `--set dense_search=ivfpq --set dense_query_device=cpu` to the runs below.

### 5. Tests

```bash
PYTHONPATH=. pytest tests/
```

### 6. Final reranked RAG baseline

```bash
python eval/run_eval.py --system baseline --config config/fullwiki.yaml
```

### 7. Final ReAct benchmark

```bash
python eval/run_eval.py --system react --config config/fullwiki.yaml
```

`config/fullwiki.yaml` holds every experiment setting (model, dataset, concurrency, retrieval and agent knobs); `.env` holds only machine-specific values such as the vLLM address and index paths (see `.env.example`). Override a setting for one run with `--set key=value`, for example `--set react_top_k=10`; unknown keys are rejected and the resolved settings are recorded in `run_manifest.json`.

Each finished question is appended to `eval_results/<system>/trajectories.jsonl`. If a run is interrupted, rerun the same command with `--resume`; it skips saved questions and refuses to continue if any setting changed. Each run also reports cost per question (LLM calls, prompt and completion tokens, tool calls, reranker pairs; the citation step is one more LLM call, and so is each fallback reader call) and throughput at the configured concurrency. With the citation step on, the summary adds a line scoring the same answers with the system's own citations; with the answer checks on, a line scoring the answers from before the checks; for ReAct, a line on the runs that used up the step budget.

### 8. Final comparison and publication artifacts

```bash
python eval/compare_results.py \
  --baseline eval_results/baseline/results.json \
  --react eval_results/react/results.json \
  --output-dir eval_results/comparison \
  --publish-dir docs/results
```

Every labeled run scores its `official_predictions.json` with the unmodified official evaluator (`eval/hotpot_evaluate_v1.py`, from the HotpotQA repository), records the scores in `run_manifest.json`, and fails if `eval/metrics.py` disagrees. To rerun it by hand:

```bash
python eval/hotpot_evaluate_v1.py \
  eval_results/react/official_predictions.json \
  eval_results/react/official_gold.json
```

### 9. Test-set predictions for the leaderboard

```bash
python eval/run_eval.py --system react --config config/fullwiki.yaml \
  --set evaluation_split=test --output-dir eval_results/react_test
```

The test split has no answers, so this run writes `official_predictions.json`, the only file a FullWiki leaderboard submission needs, without scoring it.

---

## Key Implementation Safeguards

- Native ChatML message structure for Qwen.
- Hard generation stop sequences at `Observation:` to prevent the model from inventing tool outputs.
- Robust action parser preserving parentheses inside `search[...]` / `lookup[...]` payloads.
- Consecutive duplicate-search guard.
- A fallback reader for ReAct runs that use up the step budget and for answers of the wrong type for their question.
- Exact dense search over every stored embedding, instead of an approximate index.
- Query-local page reranking instead of cross-query score accumulation.
- Current-page navigation strictly separated from persistent evidence memory.
- Sentence-level evidence memory with original HotpotQA sentence IDs.
- The same answer-conditioned citation step for both systems, scored next to each system's own citations.
- Shared cross-worker cross-encoder batching for efficient GPU inference.
- Run manifests containing exact corpus/index/model/configuration metadata.
- Every run scored by the unmodified official evaluator, failing on any disagreement with the project metrics.
- Resumable per-question JSONL records; a crash loses at most the questions in flight.
- Final comparison validation that fails closed on mismatched experiments.

---

## Repository Structure

```text
hotpot/
├── agent/
│   ├── answer_checks.py        # answer checks and fallback reader, both systems
│   ├── baseline_rag.py
│   ├── citation.py             # citation step shared by both systems
│   ├── engine.py
│   ├── parser.py
│   ├── prompt.py
│   └── state.py
├── retrieval/
│   ├── build_fullwiki_index.py
│   ├── corpus.py
│   ├── evaluate_retrieval.py
│   ├── fullwiki_retriever.py
│   └── reranker.py
├── eval/
│   ├── artifacts.py
│   ├── compare_results.py
│   ├── dataset.py
│   ├── metrics.py
│   ├── hotpot_evaluate_v1.py   # official evaluator, unmodified
│   ├── plot_results.py
│   ├── recite_v1.py            # measure the citation step on frozen v1 runs
│   └── run_eval.py             # both systems: --system react|baseline
├── docs/
│   └── architecture.mmd
├── notebooks/
│   └── hotpot_colab.ipynb      # the full experiment on a Colab A100
├── portfolio/
├── scripts/
│   └── colab.sh                # Colab setup, vLLM, index copies on Drive
├── tests/
├── config/
│   └── fullwiki.yaml
├── config.py
├── environment.yml             # the hotpot conda environment (any machine)
├── requirements.txt            # agent, evaluation, tests, web UI, plots
├── requirements-fullwiki.txt   # FullWiki retrieval stack (GPU server)
└── README.md
```

---

## Final Takeaway

With the reader and first-stage retrieval/reranking stack held fixed, adaptive ReAct retrieval improves **Joint F1 by 10.25 percentage points** over the reranked single-pass baseline on the complete 7,405-question HotpotQA FullWiki dev set. The improvement appears in both bridge and comparison questions and is accompanied by higher observed gold-evidence coverage, at the explicit cost of additional tool calls and approximately 2.7× mean latency.

## License

MIT License. The HotpotQA Wikipedia corpus is distributed separately under the license stated by the HotpotQA authors; generated corpus/index files are not committed to this repository.
