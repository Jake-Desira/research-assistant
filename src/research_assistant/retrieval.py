import numpy as np
import re

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

from .model import TOKEN, analyse

def bm25_weights(C, k1=1.5, b=0.75, eps=0.25):
    '''BM25 (Okapi, as rank_bm25 computes it) as a sparse document × term matrix: score = W @ query_counts.'''
    C = C.tocsr().astype(np.float32)
    n = C.shape[0]
    df = np.bincount(C.indices, minlength=C.shape[1])
    idf = np.log(n - df + 0.5) - np.log(df + 0.5)
    idf = np.where(idf < 0, eps * idf.mean(), idf)
    dl = np.asarray(C.sum(1)).ravel()
    row = np.repeat(np.arange(n), np.diff(C.indptr))
    W = C.copy()
    W.data = (idf[C.indices] * C.data * (k1 + 1) / (C.data + k1 * (1 - b + b * dl[row] / dl.mean()))).astype(np.float32)
    return W

def make_questions(idx, month, n, seed):
    '''Three families with exact answers: a title lookup; a remembered paper (first author, year, three title words);
    and the same paper remembered with one detail wrong (year one too early, a co-author's name, or a misspelt surname).'''
    pos = pd.Series(np.arange(len(idx)), index=idx.id)
    r, r_err = np.random.default_rng(seed), np.random.default_rng(seed + 100)
    rows = []
    for j, p in enumerate(idx[idx.month == month].sample(n, random_state=seed).itertuples()):
        rows.append({"family": "title lookup", "question": p.title, "target": pos[p.id], "surname": "", "error": ""})
        words = [w for w in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", p.title) if w.lower() not in ENGLISH_STOP_WORDS]
        names = p.surnames.split("|")
        sur = names[0]
        if words and sur:
            kw = " ".join(r.choice(words, min(3, len(words)), replace=False))
            rows.append({"family": "remembered paper", "question": f"the {p.v1.year} paper by {sur} about {kw}",
                         "target": pos[p.id], "surname": sur, "error": ""})
            error = ["year one too early", "a co-author's name", "surname misspelt"][j % 3]
            if (error == "a co-author's name" and len(names) < 2) or (error == "surname misspelt" and len(sur) < 4):
                error = "year one too early"                  # (a later year would be in the future: nobody misremembers that way)
            yr, name = p.v1.year, sur
            if error == "year one too early":
                yr -= 1
            elif error == "a co-author's name":
                name = names[1 + r_err.integers(len(names) - 1)]
            else:                                             # drop one inner letter
                i = 1 + r_err.integers(len(sur) - 2)
                name = sur[:i] + sur[i + 1:]
            rows.append({"family": "remembered, one detail wrong", "question": f"the {yr} paper by {name} about {kw}",
                         "target": pos[p.id], "surname": name, "error": error})
    return pd.DataFrame(rows)

def scores(M, transform, questions, batch=100):
    '''Dense document × question score matrix, in batches.'''
    for s in range(0, len(questions), batch):
        Q = transform(list(questions[s:s + batch]))
        yield s, (M @ Q.T).toarray()

def ranks_of(score_fn, qs):
    '''Pessimistic rank of the target (ties count against it), one per question.'''
    out = np.zeros(len(qs), dtype=int)
    tgt = qs.target.to_numpy()
    for s, S in score_fn(qs.question.tolist()):
        j = np.arange(S.shape[1])
        t = S[tgt[s:s + S.shape[1]], j]
        out[s:s + S.shape[1]] = (S >= t).sum(0)
    return out

def summarise(rk, qs, k, families):
    d = pd.DataFrame({"family": qs.family.values, "recall@1": rk <= 1, f"recall@{k}": rk <= k, "MRR": 1 / rk})
    return d.groupby("family").mean().reindex(families)

def top_ranks(S, depth=1000):
    '''Rank of each document in each column's top `depth` (1 = best); documents below it get no rank (inf).'''
    top = np.argpartition(-S, depth, axis=0)[:depth]
    order = np.take_along_axis(top, np.argsort(-np.take_along_axis(S, top, 0), axis=0, kind="stable"), 0)
    R = np.full(S.shape, np.inf, dtype=np.float32)
    np.put_along_axis(R, order, np.arange(1, depth + 1, dtype=np.float32)[:, None], 0)
    return R

def rrf_fn(fn_a, fn_b, k=60):
    def run(qs):
        for (s, Sa), (_, Sb) in zip(fn_a(qs), fn_b(qs)):
            yield s, 1 / (k + top_ranks(Sa)) + 1 / (k + top_ranks(Sb))
    return run

def answer(question, idx, W_abs, counts, n_ver, pin, k):
    '''Retrieve with BM25, cite the top paper at the version the index holds, and quote its best-matching sentence.'''
    s = (W_abs @ counts.transform([question]).T).toarray().ravel()
    top = np.argsort(-s)[:k]
    p, q_terms = idx.iloc[top[0]], set(analyse(question))
    sentences = re.split(r"(?<=[.!?])\s+", p.abstract)
    best = max(sentences, key=lambda t: len(q_terms & set(analyse(t))))
    return {"cite": f"arXiv:{p.id}v{n_ver[top[0]]}", "version posted": f"{pd.Timestamp(p.versions[-1]):%Y-%m-%d}", "title": p.title,
            "evidence": best[:220], "as of snapshot": pin["newest_update_date"], "also retrieved": [idx.id[i] for i in top[1:]]}

NUM = re.compile(r"\d+(?:\.\d+)?")
NEGATIONS = {"not", "no", "nor", "never", "none", "cannot", "without"}

analyse_claim = CountVectorizer(
    token_pattern=TOKEN,
    stop_words=sorted(ENGLISH_STOP_WORDS - NEGATIONS),
).build_analyzer()

def claim_evidence(claim, abstract):
    '''Share of the claim's content words found in the cited abstract; whether its numbers are there; whether any
    negation in it also appears in the abstract sentence that matches it best.'''
    c_terms = set(analyse_claim(claim))
    coverage = len(c_terms & set(analyse_claim(abstract))) / max(len(c_terms), 1)
    best = max(re.split(r"(?<=[.!?])\s+", abstract), key=lambda t: len(c_terms & set(analyse_claim(t))))
    return coverage, set(NUM.findall(claim)) <= set(NUM.findall(abstract)), (c_terms & NEGATIONS) <= set(analyse_claim(best))

def verify_claim(claim, abstract, tau):
    coverage, numbers_ok, negation_ok = claim_evidence(claim, abstract)
    return coverage >= tau and numbers_ok and negation_ok