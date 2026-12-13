"""Retrospective recommendation check. Publish aggregated ranks only."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import ndcg_score
from sklearn.model_selection import KFold

DATA = Path(__file__).resolve().parent / "data"


def evaluate(group, sex):
    # Rate spelling patterns on unseen names. Average repeat ratings before splitting.
    labels = defaultdict(list)
    with (DATA / f"baby_name_{group}.txt").open(encoding="utf-8-sig") as stream:
        for name, rating, category in csv.reader(stream):
            assert category == sex
            labels[name.casefold().strip()].append(int(rating))
    population = defaultdict(int)
    with (DATA / "Extracted/yob2022.txt").open(encoding="utf-8-sig") as stream:
        for name, category, count in csv.reader(stream):
            if category == sex:
                population[name.casefold()] = int(count)
    names = np.array(sorted(labels))
    y = np.array([np.mean(labels[name]) for name in names])
    scores = []
    for train, test in KFold(n_splits=5, shuffle=True, random_state=42).split(names):
        features = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        fit = features.fit_transform(names[train])
        prediction = Ridge(alpha=1, solver="lsqr").fit(fit, y[train]).predict(features.transform(names[test]))
        baseline = [population[key] for key in names[test]]
        scores.append([ndcg_score([y[test]], [model], k=10) for model in [baseline, prediction]])
    print(group, len(names), "popularity, spelling", np.mean(scores, axis=0).round(4))


if __name__ == "__main__":
    evaluate("boy", "M")
    evaluate("girl", "F")
