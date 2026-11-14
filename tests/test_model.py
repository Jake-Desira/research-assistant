import numpy as np
from scipy.sparse import csr_matrix

from research_assistant.model import fit_router_features


def test_router_features_use_training_papers_only():
    # Rows 0–5 are training; rows 6–7 represent later papers.
    counts = csr_matrix([
        [1, 1, 0],
        [1, 1, 0],
        [1, 1, 0],
        [1, 1, 0],
        [1, 0, 0],
        [0, 0, 0],
        [0, 1, 100],
        [0, 1, 100],
    ], dtype=float)

    train_rows = np.arange(6)
    keep, tfidf = fit_router_features(counts, train_rows)

    # Only column 0 occurs in at least five training papers.
    np.testing.assert_array_equal(keep, [0])

    # IDF must use six training papers, with five containing the term.
    expected_idf = np.log((1 + 6) / (1 + 5)) + 1
    np.testing.assert_allclose(tfidf.idf_, [expected_idf])

    # Later papers contain only terms excluded from the router.
    later_features = tfidf.transform(counts[6:][:, keep])
    assert later_features.nnz == 0