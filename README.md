# Hallucination audit

[**Open live demo**](https://sydrayyanasif.github.io/llm-evaluation-lab/) · [Watch the walkthrough](https://sydrayyanasif.github.io/media/llm-evaluation-lab.mp4)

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

The experiment replaces scores.csv and comparison.png. The dashboard reads scores.csv when it starts.

## Interpretation

Correct answers averaged 2.23 unique tokens and hallucinations 10.65 on this split. The benchmark rewards a visible shortcut. The scores describe these labelled pairs only. They do not establish factuality on new models. A stronger next test would match answer lengths and split by document source.

## Run with Docker

```bash
docker build -t llm-evaluation-lab .
docker run --rm -p 127.0.0.1:8501:8501 llm-evaluation-lab
```

Open [the local dashboard](http://localhost:8501). The included workflow runs unit tests on pushes and pull requests.
