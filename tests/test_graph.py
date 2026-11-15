import pandas as pd
import pytest

from research_assistant.graph import build_graph


@pytest.fixture
def graph_tables():
    idx = pd.DataFrame({
        "id": ["p1", "p2"],
        "title": ["First paper", "Second paper"],
        "v1": pd.to_datetime(["2025-10-01", "2025-11-01"]),
        "primary": ["cs.IR", "cs.LG"],
        "labels": [["cs.IR"], ["cs.LG"]],
        "surnames": ["Smith", "Smith"],
        "forenames": ["John", "Jane"],
        "versions": [
            ["2025-10-01", "2025-10-15"],
            ["2025-11-01"],
        ],
    })
    return build_graph(idx)


def test_strict_author_keys_keep_different_full_forenames_separate(
    graph_tables,
):
    _, _, authorship, _, _ = graph_tables

    # Both names have the same surname and first initial.
    assert authorship.key_naive.nunique() == 1

    # The strict keys must preserve their different full forenames.
    assert authorship.key_strict.nunique() == 2


def test_graph_retains_every_version_date(graph_tables):
    papers, versions, _, _, _ = graph_tables

    assert papers.set_index("id").n_versions.to_dict() == {
        "p1": 2,
        "p2": 1,
    }

    expected = pd.DataFrame({
        "id": ["p1", "p1", "p2"],
        "v": [1, 2, 1],
        "created": pd.to_datetime([
            "2025-10-01",
            "2025-10-15",
            "2025-11-01",
        ]),
    })

    pd.testing.assert_frame_equal(
        versions[["id", "v", "created"]].reset_index(drop=True),
        expected,
    )