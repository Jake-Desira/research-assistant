
import numpy as np
from array import array
from collections import Counter

from sklearn.linear_model import SGDClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.feature_extraction.text import (CountVectorizer, ENGLISH_STOP_WORDS, TfidfTransformer,)
from sklearn.metrics import f1_score

import scipy.sparse as sp

from .data import text_column

TOKEN = r"(?u)\b[^\W\d_][\w\-]*\w\b"
STOP = sorted(ENGLISH_STOP_WORDS)

analyse = CountVectorizer(
    token_pattern=TOKEN,
    stop_words=STOP,
).build_analyzer()


class Counts:
    '''Sparse term counts in one pass, in compact C arrays; the term list grows as documents arrive.'''
    def __init__(self):
        self.vocab = {}
    def _count(self, docs, grow):
        indptr, indices, data = array("q", [0]), array("i"), array("f")
        lookup = self.vocab.setdefault if grow else self.vocab.get
        for d in docs:
            c = Counter(lookup(t, len(self.vocab)) if grow else lookup(t) for t in analyse(d))
            c.pop(None, None)
            indices.extend(c.keys())
            data.extend(c.values())
            indptr.append(len(indices))
        return sp.csr_matrix((np.frombuffer(data, np.float32), np.frombuffer(indices, np.int32), np.frombuffer(indptr, np.int64)),
                             shape=(len(indptr) - 1, len(self.vocab)))
    def fit_transform(self, docs):
        return self._count(docs, grow=True)
    def transform(self, docs):
        return self._count(docs, grow=False)


def build_text_counts(keep_mask, config):
    """Build aligned title-plus-abstract and abstract-only counts."""
    counts = Counts()

    title_counts = counts.fit_transform(
        text_column("title", keep_mask, config)
    )
    abstract_counts = counts.fit_transform(
        text_column("abstract", keep_mask, config)
    )

    # Abstracts may introduce terms not encountered in the titles.
    title_counts.resize(abstract_counts.shape)
    all_counts = (title_counts + abstract_counts).tocsr()

    return counts, all_counts, abstract_counts

def fit_router_features(all_counts, train_rows):
    """Select training vocabulary and fit the notebook's TF-IDF."""
    document_frequency = np.bincount(
        all_counts[train_rows].indices,
        minlength=all_counts.shape[1],
    )

    keep = np.flatnonzero(document_frequency >= 5)

    tfidf = TfidfTransformer(sublinear_tf=True).fit(
        all_counts[train_rows][:, keep]
    )

    return keep, tfidf

def fit_router(X_train, y_train, config):
    clf = SGDClassifier(loss="log_loss", alpha=2e-5, max_iter=20, tol=None, random_state=config["SEED"])
    return OneVsRestClassifier(clf, n_jobs=config["N_JOBS"]).fit(X_train, y_train)

def top1(P):
    out = np.zeros(P.shape, dtype=np.int8)
    out[np.arange(len(P)), P.argmax(1)] = 1
    return out


def choose_thresholds(y_valid, probabilities):
    """Choose the notebook's thresholds using validation data only."""
    grid = np.round(np.arange(0.05, 0.951, 0.025), 3)

    per_category = np.array([
        grid[np.argmax([
            f1_score(
                y_valid[:, column],
                probabilities[:, column] >= threshold,
                zero_division=0,
            )
            for threshold in grid
        ])]
        for column in range(y_valid.shape[1])
    ])

    global_threshold = grid[np.argmax([
        f1_score(
            y_valid,
            probabilities >= threshold,
            average="micro",
            zero_division=0,
        )
        for threshold in grid
    ])]

    return per_category, global_threshold