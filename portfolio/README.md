# HotpotQA portfolio export

The evaluator saves one compact record per question in
`eval_results/<system>/trajectories.jsonl`: answers, scores, supporting facts,
every Thought/Action/Observation, and a short retrieval summary (ranked pages and
the sentence IDs the model was shown; sentence texts stay in the corpus).

The GitHub Pages quiz needs less than that. Build its browser artifact with:

```bash
python3 portfolio/export_quiz_data.py \
  eval_results/react/trajectories.jsonl \
  ../djdhillxn.github.io/assets/json/hotpot/react_trajectories.json
```

By default the exporter retains every question and every displayed observation
in full. Use `--observation-chars` only when an explicitly shortened build is
needed, `--limit` for a smaller development fixture, and `--pretty` when the
output is intended for manual inspection. Older `trajectories.json` files from
the first run are also accepted.

The compact schema contains run-level metrics and an `examples` array. Each
example keeps only what the quiz renders:

- question type and difficulty;
- gold and agent answers;
- answer, supporting-fact, and joint EM/F1;
- visited pages and predicted supporting facts; and
- Thought, Action, and Observation steps.

## Local viewer

`index.html` is a small trajectory viewer for the same export. Write an export to
`portfolio/quiz_data.json` (ignored by git) and serve the folder:

```bash
python3 portfolio/export_quiz_data.py eval_results/react/trajectories.jsonl portfolio/quiz_data.json
python3 -m http.server 8000 --directory portfolio
```

Without `quiz_data.json` it shows the bundled `sample_quiz_data.json`.

## Portfolio site

The quiz page lives in the sibling portfolio repository:

```text
_projects/hotpot.md
assets/css/hotpot/project.css
assets/js/hotpot/quiz.js
assets/json/hotpot/react_trajectories.json
```
