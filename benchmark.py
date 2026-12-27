"""Measure performance after matching the label groups on unique token count."""

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score


def benchmark():
    df = pd.read_csv("scores.csv")
    bins = df.groupby(["unique_words", "label"]).size().unstack(fill_value=0)
    # Equal class mass within each bin, without discarding observations at random.
    weights = np.array(
        [bins.loc[k].min() / bins.loc[k, y] for k, y in zip(df.unique_words, df.label)]
    )
    rows = []
    for group, w in [("Original", np.ones(len(df))), ("Matched", weights)]:
        for model in ["overlap", "logistic", "length_only"]:
            y = df.label
            p = df[model]
            rows.append(
                dict(
                    group=group,
                    detector=model,
                    weight=round(w.sum()),
                    AUC=roc_auc_score(y, p, sample_weight=w),
                    F1=f1_score(y, p >= 0.5, sample_weight=w),
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    result = benchmark()
    assert len(result) and not result.isna().any().any()
    result.to_csv("docs/benchmark.csv", index=False, float_format="%.6f", lineterminator="\n")
    print(result.to_string(index=False))
