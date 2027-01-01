"""Test whether answer support is detectable using lexical evidence."""

import hashlib
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

URL = "https://raw.githubusercontent.com/RUCAIBox/HaluEval/207f479c555a68b8d2431631a95083b84b2accbe/data/qa_data.json"
SHA = "89ed139ec5e3a3169a0b30e45569ac1283846f76f27f7bb5e908ee6deed57e88"


def load(path=None):
    if path is None:
        from urllib.request import urlretrieve

        path = Path("runs/qa.json")
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            urlretrieve(URL, path)
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != SHA:
        raise ValueError(
            "Unexpected HaluEval checksum. Check the pinned revision or replace a damaged cache."
        )
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokens(s):
    return set(re.findall(r"\w+", s.lower()))


def evidence(context, answer):
    a = tokens(answer)
    c = tokens(context)
    nums = {x for x in a if x.isdecimal()}
    return [
        len(a & c) / max(1, len(a)),
        len(nums - c),
        len(a),
        int(bool(a) and answer.lower() in context.lower()),
    ]


def expand(records):
    return [
        (r["knowledge"], r[key], y)
        for r in records
        for y, key in enumerate(["right_answer", "hallucinated_answer"])
    ]


def split(records):
    groups = [r["question"].lower().strip() for r in records]
    return next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=17).split(
            records, groups=groups
        )
    )


def matrix(pairs, vec):
    c, a, y = zip(*pairs)
    sim = np.asarray(vec.transform(c).multiply(vec.transform(a)).sum(axis=1)).ravel()
    return np.column_stack([[evidence(i, j) for i, j in zip(c, a)], sim]), np.array(y)


def measure(y, s, t=0.5):
    pred = s >= t
    return dict(
        precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0),
        F1=f1_score(y, pred, zero_division=0),
        AUC=roc_auc_score(y, s),
    )


def identity(value):
    clean = " ".join(value.lower().split())
    return hashlib.sha256(clean.encode()).hexdigest()[:20]


def source_groups(records):
    """Group linked questions and identical normalized contexts transitively."""
    parents = list(range(len(records)))
    seen = {}

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, row in enumerate(records):
        for field in ["question", "knowledge"]:
            prior = seen.setdefault((field, identity(row[field])), i)
            parents[root(i)] = root(prior)
    return np.array([root(i) for i in range(len(records))])


def score(records, tr, te):
    train, test = [expand([records[i] for i in ids]) for ids in [tr, te]]
    vec = TfidfVectorizer(max_features=40000).fit([r[0] for r in train])
    x, y = matrix(train, vec)
    z, gold = matrix(test, vec)
    model = LogisticRegression(max_iter=500).fit(x, y)
    length_only = LogisticRegression().fit(x[:, [2]], y)
    out = pd.DataFrame(
        {
            "label": gold,
            "overlap": 1 - z[:, 0],
            "logistic": model.predict_proba(z)[:, 1],
            "length_only": length_only.predict_proba(z[:, [2]])[:, 1],
            "unique_words": z[:, 2],
        }
    )
    for col, key in [("question_id", "question"), ("context_id", "knowledge")]:
        out[col] = np.repeat([identity(records[i][key]) for i in te], 2)
    return out


def group_study(records):
    groups = source_groups(records)
    tr, te = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=17).split(
            records, groups=groups
        )
    )
    scored = score(records, tr, te)
    labels = np.repeat(groups[te], 2)
    rows = []
    for detector in ["overlap", "logistic", "length_only"]:
        y = scored.label.to_numpy()
        p = scored[detector].to_numpy()
        flag = p >= 0.5
        counts = (
            pd.DataFrame(dict(hits=flag * y, total=flag.astype(int) + y))
            .groupby(labels)
            .sum()
            .to_numpy()
        )
        rng = np.random.default_rng(17)
        draws = []
        for _ in range(1000):
            hit, total = counts[rng.integers(0, len(counts), len(counts))].sum(axis=0)
            draws.append(2 * hit / total)
        lo, hi = np.quantile(draws, [0.025, 0.975])
        rows.append(
            dict(
                detector=detector,
                answers=len(scored),
                groups=len(counts),
                **measure(y, p),
                lower=lo,
                upper=hi,
            )
        )
    return pd.DataFrame(rows)


def run(path=None):
    records = load(path)
    out = score(records, *split(records))
    gold = out.label
    out.to_csv("scores.csv", index=False, lineterminator="\n")
    Path("docs/data.js").write_text(
        "const rows="
        + json.dumps(out.to_dict("records"), separators=(",", ":"))
        + ";\n",
        encoding="utf8",
        newline="\n",
    )
    group_study(records).to_csv(
        "docs/grouped.csv", index=False, float_format="%.6f", lineterminator="\n"
    )
    print(len(records), len(out))
    fig, ax = plt.subplots(figsize=(9, 4))
    for key in ["overlap", "logistic", "length_only"]:
        print(key, measure(gold, out[key]))
        ts = np.linspace(0.01, 0.99, 50)
        ax.plot(ts, [f1_score(gold, out[key] >= t) for t in ts], label=key)
    ax.set(xlabel="Flag threshold", ylabel="Hallucination F1", ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig("comparison.png")


if __name__ == "__main__":
    import sys

    run(*sys.argv[1:])
