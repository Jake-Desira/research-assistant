import numpy as np
import pandas as pd
import pytest

from research_assistant.retrieval import ranks_of, verify_claim


@pytest.mark.parametrize(
    "claim, expected",
    [
        ("The model achieves 90 percent accuracy.", True),
        ("The model achieves 97 percent accuracy.", False),
        ("The model never achieves 90 percent accuracy.", False),
        ("Penguins inhabit Antarctic coastal regions.", False),
    ],
)
def test_claim_verifier(claim, expected):
    abstract = (
        "The model achieves 90 percent accuracy "
        "on scientific documents."
    )

    assert verify_claim(claim, abstract, tau=0.55) == expected


def test_target_ranks_count_ties_and_handle_batches():
    questions = pd.DataFrame({
        "question": ["tied target", "lowest target", "best target"],
        "target": [0, 1, 2],
    })

    # Rows are documents; columns are questions.
    matrix = np.array([
        [0.9, 0.9, 0.1],
        [0.9, 0.1, 0.2],
        [0.1, 0.8, 0.8],
    ])

    def score_fn(_questions):
        yield 0, matrix[:, :2]
        yield 2, matrix[:, 2:]

    np.testing.assert_array_equal(
        ranks_of(score_fn, questions),
        [2, 3, 1],
    )