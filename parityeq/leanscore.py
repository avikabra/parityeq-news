"""Article-level lean estimation for outlets with no AllSides rating.

Two-level labels: an article from a rated outlet carries that outlet's
AllSides label (source level). An article from an unrated outlet gets an
estimate from its own text (article level): a TF-IDF logistic regression
trained on the pool's rated articles, predicting the label the article's
language most resembles. This replaces the old assumption that unrated
articles are a neutral blob — their content still tilts, and the tilt is
measurable, if noisily. Cross-validated accuracy on the rated articles is
reported with every run so the noise level is on the record.

Tilt here is the POLITICAL dimension only (the AllSides scale). The model
says nothing about any other kind of affiliation or bias.
"""
import numpy as np

from .scoring import LEAN_LABELS

RATED = [l for l in LEAN_LABELS if l != "Unrated"]
MIN_PER_CLASS = 5
MIN_TOTAL = 40


def estimate_article_lean(articles):
    """articles: DataFrame with text and lean (source-level label).
    Returns (labels, info): a label per article — source label where rated,
    model estimate where Unrated — plus training diagnostics. Falls back to
    the source labels unchanged when there is too little rated data."""
    labels = list(articles["lean"])
    info = {"n_rated": 0, "cv_accuracy": None, "classes": []}
    rated_mask = articles["lean"].isin(RATED).values
    info["n_rated"] = int(rated_mask.sum())
    if info["n_rated"] < MIN_TOTAL or not (~rated_mask).any():
        return labels, info
    y_all = articles["lean"].values
    classes = sorted(set(y_all[rated_mask]))
    per_class = {c: int((y_all[rated_mask] == c).sum()) for c in classes}
    classes = [c for c in classes if per_class[c] >= MIN_PER_CLASS]
    if len(classes) < 2:
        return labels, info
    train_idx = [i for i in np.where(rated_mask)[0] if y_all[i] in classes]
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score

        texts = articles["text"].fillna("").tolist()
        vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2),
                              max_features=5000, min_df=2, sublinear_tf=True)
        X = vec.fit_transform(texts)
        y = y_all[train_idx]
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        n_folds = max(2, min(5, min(per_class[c] for c in classes)))
        if n_folds >= 2:
            scores = cross_val_score(clf, X[train_idx], y, cv=n_folds)
            info["cv_accuracy"] = float(scores.mean())
        clf.fit(X[train_idx], y)
        pred = clf.predict(X)
        for i in np.where(~rated_mask)[0]:
            labels[i] = str(pred[i])
        info["classes"] = classes
    except Exception as exc:  # never let the estimator kill a run
        info["error"] = str(exc)
        return list(articles["lean"]), info
    return labels, info
