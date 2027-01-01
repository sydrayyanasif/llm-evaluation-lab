# Hallucination audit

[**Open live demo**](https://sydrayyanasif.github.io/llm-evaluation-lab/) · [**Benchmark results**](https://sydrayyanasif.github.io/llm-evaluation-lab/benchmark.html) · [Watch the walkthrough](https://sydrayyanasif.github.io/media/llm-evaluation-lab.mp4)

Select a detector and move the threshold to see how precision, recall and F1 change. Review false positives and false negatives, then export the filtered predictions as CSV. The browser uses saved test predictions.

![Detector scores, F1 curves and confusion matrix](docs/preview.png)

How much of a hallucination detector’s apparent skill comes from answer length?

On **4,000 held-out answers**, the combined classifier reached **0.989 F1**. A control that sees only the number of unique answer tokens already reached **0.942**. The overlap baseline scored **0.391**. Each used threshold 0.5.

![Experiment comparison](comparison.png)

## Explore the results

Use Python 3.13 in a fresh virtual environment. Run these commands in the repository root. The dashboard starts from the included scores and needs no training run.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Design

```mermaid
flowchart LR
  HaluEval QA --> QuestionGroups --> Features --> Controls --> Thresholds
```

Logistic regression combines token coverage, unsupported numbers, unique token count, verbatim inclusion and TF-IDF similarity. Only training evidence fits the vocabulary. Compare precision, recall, F1 and ROC AUC while adjusting the threshold. Label 1 denotes the dataset’s hallucinated answer. See [Li et al., 2023](https://arxiv.org/abs/2305.11747).

## Data and reproduction

[HaluEval](https://github.com/RUCAIBox/HaluEval) · 10,000 QA records, each expanded to a supported and a hallucinated answer. An 80/20 grouped split keeps both answers to every question together. Supply a local qa_data.json path to skip downloading.

```bash
python -m unittest -v
python experiment.py
```

Cache and local files must match the SHA-256 recorded in experiment.py for [the pinned revision](https://github.com/RUCAIBox/HaluEval/tree/207f479c555a68b8d2431631a95083b84b2accbe). The experiment writes scores.csv, comparison.png, docs/data.js and docs/grouped.csv. The web export includes question and context IDs derived from normalized text.

## Interpretation

Correct answers averaged 2.23 unique tokens and hallucinations 10.65 on this split. The benchmark rewards a visible shortcut. These scores do not establish factuality on new models.

### Exact evidence holdout

The [second split](docs/grouped.csv) groups rows sharing a normalized question or evidence string, including transitive links. The test set has 4,002 answers across 1,988 groups. The combined detector scored 0.990 F1 at threshold 0.5 with a 95% percentile interval of 0.986–0.993 over 1,000 bootstrap resamples of held-out groups (seed 17). The interval describes variation within this test population with a fixed model. Different passages from one underlying article and paraphrases may still cross the split. The interactive detector panel retains the original question split.

## Run with Docker

```bash
docker build -t llm-evaluation-lab .
docker run --rm -p 127.0.0.1:8501:8501 llm-evaluation-lab
```

Open [the local dashboard](http://localhost:8501). The included workflow runs unit tests on pushes and pull requests.

## Reproduce the benchmark

### Can answer length explain the score?

Matching the two classes by unique word count reduced the length-only detector’s AUC from 0.970 to 0.500.

```mermaid
flowchart TD
A["Question groups"] --> B["Train and test split"] --> C["Evidence features"]
C --> D["Detector scores"] --> E["Length matching"] --> F["Weighted metrics"]
```

Start with 4,000 held-out HaluEval answers. For each unique word count, give each class the weight of the smaller class at that count. Counts present in only one class get zero weight. The matched weights sum to 464. F1 uses a fixed 0.5 threshold.

The length-only ranking falls to chance by construction. The combined detector retains an AUC of 0.968, suggesting its overlap features contribute information. Matching changes the population. The result cannot establish factual accuracy on other datasets.

Install the project requirements first, then run the following from the repository root.

```bash
python benchmark.py
```

The saved predictions in scores.csv are sufficient. Use experiment.py to regenerate them. The run writes [benchmark.csv](docs/benchmark.csv). The web report shows the published reference run.

[Data source · HaluEval QA](https://github.com/RUCAIBox/HaluEval) · [Interactive report](https://sydrayyanasif.github.io/llm-evaluation-lab/benchmark.html) · [Browser checks](https://github.com/sydrayyanasif/llm-evaluation-lab/actions/workflows/browser.yml)

The browser workflow uses Playwright to exercise the demo, review mobile widths, change report metrics and download the results. To run locally, install Node.js 22 and run `npm install --no-save --package-lock=false playwright@1.56.1`, `npx playwright install chromium` and `node browser.cjs`.

## Licensing and attribution

Copyright © 2026 Syed Rayyan Ali. No open-source license has been granted for the original code. Third-party materials retain their respective terms.

The answer pairs belong to the [HaluEval corpus](https://github.com/RUCAIBox/HaluEval). This repository includes prediction scores, labels and length features. Reproduction from raw answers requires the upstream corpus.

After a benchmark rerun, use `python test_report.py` to refresh the chart and review the written conclusions. The unit suite checks the displayed values against the CSV.
