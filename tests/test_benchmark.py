import pandas as pd
import pytest

from research_assistant.benchmark import choose_week


def test_week_selection_excludes_incomplete_and_out_of_year_weeks():
    rows = [{"id": f"older-{i}", "v1": "2025-10-01"} for i in range(8)]
    rows += [{"id": f"incomplete-{i}", "v1": "2026-10-20"} for i in range(10)]
    rows += [{"id": f"full-{i}", "v1": "2026-09-28"} for i in range(3)]
    rows += [{"id": f"tie-{i}", "v1": "2026-10-12"} for i in range(3)]
    week, papers = choose_week(pd.DataFrame(rows), "2026-10-23", 2026)
    assert str(week) == "2026-09-28/2026-10-04"
    assert papers.id.tolist() == ["full-0", "full-1", "full-2"]


def test_duplicate_paper_ids_cannot_inflate_the_workload():
    frame = pd.DataFrame({"id": ["same", "same"], "v1": ["2026-10-01"] * 2})
    with pytest.raises(ValueError, match="one row per paper ID"):
        choose_week(frame, "2026-10-23", 2026)
