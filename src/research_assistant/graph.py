import re
import unicodedata

import pandas as pd

def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", s)).strip()

def build_graph(idx):
    """Build the notebook's four graph tables and contract counts."""
    n_ver = idx.versions.map(len).to_numpy()
    papers = idx[["id", "title", "v1", "primary"]].assign(
        n_versions=n_ver
    )

    versions = (
        idx[["id", "versions"]]
        .explode("versions")
        .rename(columns={"versions": "created"})
        .assign(
            created=lambda d: pd.to_datetime(d.created),
            v=lambda d: d.groupby("id").cumcount() + 1,
        )
    )

    authorship = (
        idx[["id"]]
        .assign(
            surname=idx.surnames.str.split("|"),
            forename=idx.forenames.str.split("|"),
        )
        .explode(["surname", "forename"])
    )

    authorship["pos"] = authorship.groupby("id").cumcount()
    authorship["sn"] = authorship.surname.map(norm_name)
    fn = authorship.forename.fillna("").map(norm_name)

    authorship["key_naive"] = authorship.sn + "," + fn.str[:1]
    authorship["key_strict"] = authorship.sn + "," + fn
    authorship["initials_only"] = (
        authorship.forename.fillna("")
        .str.fullmatch(r"(?:[A-Z]\.?[\s\-]*)+")
    )

    categories = (
        idx[["id", "labels", "primary"]]
        .explode("labels")
        .rename(columns={"labels": "category"})
    )
    categories["is_primary"] = (
        categories.category == categories.primary
    )

    checks = {
        "papers with version dates out of order": versions.id[
            (versions.created.diff() < pd.Timedelta(0))
            & (versions.v > 1)
        ].nunique(),
        "papers whose primary category is not among its categories": int(
            (~categories.groupby("id").is_primary.any()).sum()
        ),
        "author rows with an empty surname": int(
            (authorship.sn == "").sum()
        ),
    }

    return papers, versions, authorship, categories, checks

def understand(q):
    m = re.match(r"the (\d{4}) paper by (.+?) about (.+)$", q)
    return (int(m[1]), m[2], m[3]) if m else (None, None, q)

def graph_fn(*, W_abs, counts, router, tfidf_router, keep, category_matrix, by_surname, year_of, author=True, year_weight=0.0,cat_weight=0.0,):
    def score_batch(questions):
        parsed = [understand(q) for q in questions]
        S = (W_abs @ counts.transform([c for _, _, c in parsed]).T).toarray()
        if cat_weight:                                         # the router's categories for the query's own words
            P = router.predict_proba(tfidf_router.transform(counts.transform([c for _, _, c in parsed])[:, keep]))
            S += cat_weight * (category_matrix @ P.T)
        for j, (yr, sur, _) in enumerate(parsed):
            if author and sur:
                S[by_surname.get(norm_name(sur), []), j] += 1000     # entity link: a filter expressed as a boost
            if year_weight and yr:
                S[year_of == yr, j] += year_weight                   # 500 acts as a filter; a small weight only nudges
        return S
    def run(questions, batch=100):
        for s in range(0, len(questions), batch):
            yield s, score_batch(questions[s:s + batch])
    return run
