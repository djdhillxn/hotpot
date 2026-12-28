# ReAct Multi-Hop Question Answering on HotpotQA FullWiki

A FullWiki multi-hop QA project comparing a **reranked single-pass RAG baseline** with a **ReAct agent** under a controlled retrieval stack. Both systems use the same frozen `Qwen/Qwen2.5-7B-Instruct` reader, the same Lucene BM25 + BGE/FAISS hybrid retrieval backend, and the same `BAAI/bge-reranker-base` page reranker, and both start from the same search for the question itself. The key experimental difference is what comes next: **one answer from those pages, or adaptive Thought → Action → Observation retrieval**.

No LLM fine-tuning or post-training is used.

## Results

All **7,405 HotpotQA FullWiki dev questions**, scored by the official evaluator:

| Run | System | Answer EM | Answer F1 | Support EM | Support F1 | Joint EM | Joint F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| v2, December 2026 | Reranked RAG | 42.17 | 53.48 | 22.00 | 53.62 | 12.87 | 33.21 |
| v2, December 2026 | **ReAct** | **50.78** | **63.58** | **23.70** | **55.47** | **15.65** | **40.00** |
| v1, August 2026 | Reranked RAG | 40.45 | 51.80 | 9.66 | 43.97 | 6.08 | 26.86 |
| v1, August 2026 | ReAct | 46.67 | 60.48 | 14.91 | 52.25 | 9.44 | 37.11 |

In v2, ReAct's Joint F1 is ahead on both question types: 35.89 against 29.64 on the 5,918 bridge questions, and 56.35 against 47.46 on the 1,487 comparison questions. On an A100 80 GB, 64 questions at a time, the baseline answered 5.7 questions a second and ReAct 2.9.

**The code here is v3, which has not been run on dev yet.** Its changes come from what v2's saved runs showed:

- **v2's agent missed pages that the baseline had read.** On 18% of the questions, the baseline's 7 pages held a gold page that the agent never saw. The agent saw both gold pages on 65.8% of the questions; replaying its searches from those 7 pages, with 3 new pages per search, raises that to 82.9%. So [the agent](#react-agent) now starts there.
- **Showing sentence snippets instead of pages did not pay off.** 80% of v2's `lookup` actions, meant to find the rest of a page, found nothing. Pages are now shown whole, and `lookup` is gone.
- **The citation step replaced good citations.** A system's own citations now stand when they name two pages ([below](#citation-step-both-systems)).
- **The reranker now scores 50 candidate pages** per search instead of 15.
- New, and off until it proves itself: [a voting reader](#voting-reader-both-systems-off-by-default).

`docs/results/` holds v1's figures and report until the next final comparison is published there. The comparison script writes them from the saved runs; no result values are hard-coded.

---

## Architecture

```mermaid
flowchart TB
    Q["HotpotQA question"]

    subgraph Shared["Shared retrieval stack"]
        BM25["Lucene BM25<br/>top 50"]
        Dense["BGE dense, exact search<br/>top 50"]
        RRF["Reciprocal Rank Fusion<br/>k = 60"]
        PageCE["BGE page-level reranker<br/>scores the first 50 pages"]
    end

    Q --> BM25
    Q --> Dense
    BM25 --> RRF
    Dense --> RRF
    RRF --> PageCE
    PageCE --> Own["7 best pages for the<br/>question, shown whole"]

    subgraph Baseline["Reranked single-pass RAG"]
        OneShot["One Qwen2.5-7B<br/>generation"]
    end

    subgraph Agent["ReAct multi-hop agent"]
        Reason["Thought → Action, reading<br/>every page shown so far"]
        New["3 best new pages,<br/>shown whole"]
    end

    Own --> OneShot
    Own --> Reason
    Reason -->|"search[...]:<br/>the same stack again"| New
    New --> Reason

    Draft["The system's own<br/>answer and citations"]
    OneShot --> Draft
    Reason -->|"finish[...], or the<br/>step budget is used up"| Draft

    subgraph Finish["Finishing steps, the same for both systems"]
        Checks["Answer checks<br/>no answer or a wrong type:<br/>one fallback reader call"]
        Cite["Citation step<br/>two pages cited: kept;<br/>else one call picks them"]
        Vote["Voting reader (optional)<br/>5 + 10 samples vote on<br/>pages, answer, citations"]
    end

    Draft --> Checks
    Checks --> Cite
    Draft -.-> Vote
    Cite --> Output["Answer + supporting facts"]
    Vote -.-> Output
    Output --> Eval["Official answer, support<br/>and joint EM & F1"]
```

The editable Mermaid source is also stored at [`docs/architecture.mmd`](docs/architecture.mmd).

### Shared retrieval stack

1. **BM25:** Lucene/Pyserini retrieves top 50 candidates.
2. **Dense:** `BAAI/bge-base-en-v1.5` retrieves top 50 candidates by exact inner-product search over all 5.2M stored embeddings on the GPU (`dense_search: exact`). The FAISS IVF-PQ index that v1 searched at nprobe 32 is still built, now probed at 64, as `dense_search: ivfpq`; in v1's retrieval check its dense recall@20 was 66.0% at nprobe 32 and 70.0% at 64.
3. **Fusion:** reciprocal-rank fusion with `rrf_k=60`.
4. **Page reranking:** `BAAI/bge-reranker-base` scores the full intro of each of the first 50 fused pages, loaded with their original HotpotQA sentence IDs.

Both systems open with the same search, for the question itself. Its 7 best pages are shown whole: every non-empty sentence, labeled with its original `[title, sentence_id]`.

### Reranked single-pass RAG baseline

The baseline answers from those 7 pages in one Qwen generation, with no second search and no iterative reasoning. Because it shares the agent's retrieval and reranking, it is a controlled **RAG + reranking** comparator rather than a straw-man retrieval system.

### ReAct agent

The agent starts from the same 7 pages, so the two systems differ only in what it does next. Each step is a Thought and one Action:

- `search[...]` runs the shared stack for the agent's own query, scores the candidates against the question and the query together, and shows the 3 best pages that are not shown yet. A page whose title is exactly the query comes first.
- `finish[...]` ends the run with an answer and the sentences that support it.

Important invariants:

- Pages are shown whole and stay in the history, so the agent's memory is simply the list of pages it has read. The history only grows, which lets vLLM reuse its cached prefix.
- Cross-encoder logits are **never compared across different search queries**.
- All original HotpotQA sentence IDs are preserved.
- A repeated search runs no retrieval; the agent is told that its pages are already shown.
- The budget is 7 actions after the question's own search. A run that uses it up without finishing is answered by the fallback reader (below).

### Answer format and checks (both systems)

Both systems share one set of answer rules (`ANSWER_RULES` in `agent/prompt.py`): the shortest exact span from the evidence, no qualifier the question does not ask for, and "yes"/"no" only for yes/no questions. v1's rules told both systems to answer comparison questions with yes or no, though about half of them (725 of 1,487) ask to choose between options joined by "or". v1's ReAct examples ended in "London, England" and "Redmond, Washington", and ReAct then added a comma qualifier to an answer whose gold was the bare name 113 times, against 11 times for the baseline.

Each answer then passes two checks (`agent/answer_checks.py`):

- **Answer type.** A question that starts with an auxiliary verb ("Is ...", "Did ...") and names no options joined by "or" is a yes/no question. A yes/no question needs a yes/no answer, and any other question must not get one. On v1's dev runs these rules held for 97.4% and 99.8% of gold answers. ReAct broke them 391 times and the baseline 103 times, nearly always with a yes or no to a question that was not yes/no; those answers scored 2.8% and 13.6% EM. An answer that fails gets one fallback reader call: up to three sentences of reasoning over the full intros of every page the system was shown, then the answer.
- **Title disambiguators.** An answer copied from a page title loses the title's disambiguator: "Tea Moderna (magazine)" becomes "Tea Moderna". On v1's runs this turns 12 of ReAct's answers and 5 of the baseline's into exact matches, and breaks none.

The fallback reader also answers every ReAct run that uses up its 7-step budget without finishing, whether or not the checks are on. These were 14% of v1's ReAct runs, answered at 24.6 EM by a forced synthesis from the sentence snippets it kept. Backing off from the agent to a reader at the budget follows the ReAct paper (Yao et al., 2023).

`answer_checks: true` in `config/fullwiki.yaml` turns the checks on for both systems, and `compare_results.py` refuses to pair a run that has them with one that does not. Each run also scores the answers from before the checks, so every run reports what the checks changed.

### Citation step (both systems)

Both systems cite sentences along with their answer. **Citations that name exactly two pages stand as they are**, because every HotpotQA question has exactly two gold pages. On v2's dev runs, such citations scored 59.5 Joint F1 for ReAct against 51.5 for what the citation step replaced them with (2,155 questions), and 44.7 against 44.2 for the baseline (2,021 questions). Applied to v2's runs, the rule gives 42.3 Joint F1 instead of 40.0 for ReAct, and 33.4 instead of 33.2 for the baseline.

For all other answers, one more Qwen call picks the supporting facts (`agent/citation.py`). It sees the question, the answer, and the full intro of every page the system was shown, as numbered sentences grouped by page. It replies with sentence numbers as JSON, which code maps back to `[title, sentence_id]`. The prompt asks for exactly two pages, one sentence each unless a fact spans two, and gives one bridge and one comparison example. If the reply holds no usable number, the system's own citations stand.

Up to four more pages join the candidates when the answer or a multi-word name in the question is exactly a page title, found through the index's title map, even if the system never opened them: for "Were Scott Derrickson and Ed Wood of the same nationality?", the pages "Scott Derrickson" and "Ed Wood". On v1's runs, this raises the share of questions whose two gold pages both reach the citation step from 65.3% to 71.5% for ReAct and from 57.8% to 64.4% for the baseline.

Why a separate step: in v1 both systems cited a single page for about two thirds of questions, and ReAct reached 14.9 supporting-fact EM even though all gold sentences had been shown to it for 63.7% of questions. Choosing evidence after the answer is known, with the answer as input, follows Quark (Groeneveld et al., EMNLP 2020); the original HotpotQA baseline also predicts supporting facts with a separate layer.

`citation_step: true` in `config/fullwiki.yaml` turns it on for both systems; `compare_results.py` refuses to pair a run that has it with one that does not. Each run also scores the same answers with the system's own citations, so every run reports the step's effect on supporting-fact and joint scores.

**Measuring it on the v1 runs.** The v1 trajectories logged the full intro of every page each search retrieved, so the step can be measured on the frozen v1 answers without the FullWiki indexes; only a vLLM server is needed (set in `.env`):

```bash
python eval/recite_v1.py --run eval_results/react --output-dir eval_results/react_recited
python eval/recite_v1.py --run eval_results/baseline --output-dir eval_results/baseline_recited
```

Each command makes one citation call per answered question, including those whose own citations would now stand. It prints the official evaluator's scores for the v1 predictions and for the re-cited ones, on the same questions. `eval_results/` is not in git, so run it where the v1 run directories are, for example on a laptop pointed at a remote vLLM server; it streams the files in under 1 GB of memory.

### Voting reader (both systems, off by default)

`voting: true` hands the pages a system was shown to a voting reader (`agent/vote.py`), in place of the fallback reader, the answer checks and the citation step:

1. **Five samples** (temperature 0.7, top-p 0.95) read all the pages, each in its own order. Each one reasons briefly, cites the sentences that prove its answer, and answers.
2. **The samples vote on pages.** A sample's vote counts for more the more samples gave the same answer. Ten more samples then read only the best two to four pages.
3. **The most common answer of all 15 samples wins**, with the sentences that the samples behind it cited most, on two pages. Answers of the wrong type for the question (yes/no or not) do not count.

It follows SVote-2S ([Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1741/)), which took this 7B model from 48.93 to 56.45 Answer EM in HotpotQA's distractor setting. Each sample gets its own page order because position matters to the model: 46.5% of the wrong pages that v2's citation step picked were the last page listed. A run with voting also scores the system's own answers and citations from before the vote.

---

## Dataset and Retrieval Corpus

The experiments use HotpotQA's **FullWiki** setting and the official October 1, 2017 Wikipedia introductory-paragraph archive:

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

Every reported run uses:

- **dataset:** official HotpotQA FullWiki dev, 7,405 questions;
- **reader:** `Qwen/Qwen2.5-7B-Instruct`;
- **serving:** vLLM;
- **concurrency:** 64;
- **retrieval:** BM25 top-50 + dense top-50 + RRF;
- **page reranker:** `BAAI/bge-reranker-base`;
- **failures:** 0 in every run.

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

### Comparing variants

Variants are compared on 2,000 *training* questions, so that dev is not used to pick settings:

```bash
python eval/run_eval.py --system react --config config/fullwiki.yaml \
  --set evaluation_split=train --samples 2000 --set voting=true \
  --output-dir eval_results/sample/voting/react
```

The sample is always the same: the training questions of level "hard", the level of every dev and test question, sorted by the MD5 of their id. On 2,000 paired questions, a difference below about 2 points of Answer EM or 1.5 points of Joint F1 is within noise.

### Final post-processing command

After `eval_results/baseline/` and `eval_results/react/` contain their final `results.json` and `run_manifest.json` files:

```bash
python eval/compare_results.py \
  --baseline eval_results/baseline/results.json \
  --react eval_results/react/results.json \
  --output-dir eval_results/comparison \
  --publish-dir docs/results
```

The script first performs strict comparability checks. It refuses to generate a report if the two runs disagree on question IDs, question/gold content, corpus hash, index sizes, or any setting that both systems use: model, dataset, concurrency, retrieval, reranking, answer checks, citation step and voting.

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

The final Markdown report includes the experimental-validity table, official metric deltas in **percentage points**, question-type analysis, evidence acquisition diagnostics, paired rescue/regression counts, latency percentiles, searches, model calls and tokens per question, reranker workload, and ReAct quality by trajectory length.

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

With it, `--set use_graph_expansion=true` adds pages linked from the pages in focus to the candidates of the agent's searches. **It is off in every reported run.**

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

These are the A100 80 GB settings. Exact dense search keeps 8 GB of embeddings on the GPU, which does not fit next to vLLM on a 24 GB card: there, use `--gpu-memory-utilization 0.85` and add `--set dense_search=ivfpq --set dense_query_device=cpu` to the runs below. Keep the 16,384-token window: whole pages can take a ReAct prompt past the 8,192 tokens that v1 ran with.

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

`config/fullwiki.yaml` holds every experiment setting (model, dataset, concurrency, retrieval and agent knobs); `.env` holds only machine-specific values such as the vLLM address and index paths (see `.env.example`). Override a setting for one run with `--set key=value`, for example `--set rerank_top_k=15`; unknown keys are rejected and the resolved settings are recorded in `run_manifest.json`.

Each finished question is appended to `eval_results/<system>/trajectories.jsonl`. If a run is interrupted, rerun the same command with `--resume`; it skips saved questions and refuses to continue if any setting changed. Each run also reports cost per question (LLM calls, prompt and completion tokens, searches, reranker pairs; a citation or fallback reader call is one more LLM call, and each vote sample is one) and throughput at the configured concurrency. With the citation step on, the summary adds a line scoring the same answers with the system's own citations; with the answer checks on, a line scoring the answers from before the checks; with voting on, one line scoring both from before the vote; for ReAct, a line on the runs that used up the step budget.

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
- Robust action parser preserving parentheses inside `search[...]` payloads.
- Repeated-search guard over the whole run.
- A fallback reader for ReAct runs that use up the step budget and for answers of the wrong type for their question.
- Exact dense search over every stored embedding, instead of an approximate index.
- Query-local page reranking instead of cross-query score accumulation.
- Whole pages with original HotpotQA sentence IDs in the history, which only grows.
- The same finishing steps for both systems, scored next to each system's own answers and citations.
- Every sampling parameter stated in every request. vLLM fills in missing ones from the model's `generation_config.json`: v1 and v2 ran with its repetition penalty of 1.05 unnoticed, which is now the setting `repetition_penalty`.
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
│   ├── state.py
│   └── vote.py                 # voting reader shared by both systems, optional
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

## Takeaway

With the reader and the retrieval and reranking stack held fixed, adaptive ReAct retrieval beats the reranked single-pass baseline on every official metric of the complete HotpotQA FullWiki dev set, in v1 and in v2, and its Joint F1 is ahead on bridge and comparison questions alike. In v2 it adds **6.8 points of Joint F1** and **8.6 points of Answer EM**, at 1.9× the mean latency.

## License

MIT License. The HotpotQA Wikipedia corpus is distributed separately under the license stated by the HotpotQA authors; generated corpus/index files are not committed to this repository.
