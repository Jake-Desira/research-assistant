from hashlib import sha256

from datetime import datetime

import pandas as pd
from rdflib import Graph

from research_assistant.knowledge import (
    build_knowledge_graph,
    build_version_graph,
    citation_version_at,
    count_papers_by_category,
    AUTHOR,
    authors_across_primary_categories,
)


def test_citation_version_at_uses_latest_eligible_version(tmp_path):
    paper_id = "2510.00375"
    papers = pd.DataFrame({"id": [paper_id]})
    versions = pd.DataFrame({
        "id": [paper_id] * 3,
        "v": [1, 2, 3],
        "created": [
            "2025-10-01T00:48:14+00:00",
            "2026-06-11T20:47:23+00:00",
            "2026-10-09T12:10:31+00:00",
        ],
    })

    path = tmp_path / "paper.ttl"
    build_version_graph(papers, versions).serialize(destination=path, format="turtle")
    saved = Graph().parse(path, format="turtle")

    october = datetime.fromisoformat("2025-10-31T00:48:14+00:00")
    v2_submission = datetime.fromisoformat("2026-06-11T20:47:23+00:00")
    paper_uri = f"https://arxiv.org/abs/{paper_id}"

    assert citation_version_at(saved, paper_id, october) == f"{paper_uri}v1"
    assert citation_version_at(saved, paper_id, v2_submission) == f"{paper_uri}v2"



def test_count_papers_by_category_includes_secondary_tags_and_respects_dates(tmp_path):
    papers = pd.DataFrame(
        [
            ("p1", "2025-10-06T00:00:00+00:00"),  # exactly at the start
            ("p2", "2025-10-12T23:59:59+00:00"),  # last second of Sunday
            ("p3", "2025-10-13T00:00:00+00:00"),  # exactly at the end
            ("p4", "2025-10-05T23:59:59+00:00"),  # just before the start
            ("p5", "2025-10-08T12:00:00+00:00"),  # inside the week, different tag
        ],
        columns=["id", "v1"],
    )
    versions = papers.rename(columns={"v1": "created"}).assign(v=1)
    categories = pd.DataFrame(
        [
            ("p1", "cs.IR", True),
            ("p2", "cs.LG", True),
            ("p2", "cs.IR", False),
            ("p3", "cs.IR", True),
            ("p4", "cs.IR", True),
            ("p5", "cs.CL", True),
        ],
        columns=["id", "category", "is_primary"],
    )

    path = tmp_path / "q2.ttl"
    build_knowledge_graph(papers, versions, categories).serialize(
        destination=path, format="turtle"
    )
    graph = Graph().parse(path, format="turtle")

    start = datetime.fromisoformat("2025-10-06T00:00:00+00:00")
    end = datetime.fromisoformat("2025-10-13T00:00:00+00:00")

    assert count_papers_by_category(graph, "cs.IR", start, end) == 2
    assert count_papers_by_category(graph, "cs.LG", start, end) == 1


def test_authors_across_primary_categories_requires_distinct_papers_and_categories(tmp_path):
    papers = pd.DataFrame(
        [
            ("p1", "2025-10-06T00:00:00+00:00"),
            ("p2", "2025-10-07T00:00:00+00:00"),
            ("p3", "2025-10-08T00:00:00+00:00"),
            ("p4", "2025-10-13T00:00:00+00:00"),
            ("p5", "2025-10-09T00:00:00+00:00"),
        ],
        columns=["id", "v1"],
    )
    versions = papers.rename(columns={"v1": "created"}).assign(v=1)
    categories = pd.DataFrame(
        [
            ("p1", "cs.IR", True),
            ("p1", "cs.LG", False),
            ("p2", "cs.LG", True),
            ("p3", "cs.IR", True),
            ("p4", "cs.LG", True),
            ("p5", "math.OC", True),
        ],
        columns=["id", "category", "is_primary"],
    )
    authorship = pd.DataFrame(
        [
            ("p1", "sample,alex"), ("p2", "sample,alex"),
            ("p1", "crosslisted,casey"),
            ("p1", "same,devon"), ("p3", "same,devon"),
            ("p1", "late,jordan"), ("p4", "late,jordan"),
            ("p1", "outside,robin"), ("p5", "outside,robin"),
            ("p1", "surnameonly,"), ("p2", "surnameonly,"),
        ],
        columns=["id", "key_strict"],
    )

    path = tmp_path / "q3.ttl"
    build_knowledge_graph(papers, versions, categories, authorship=authorship).serialize(
        destination=path, format="turtle"
    )
    graph = Graph().parse(path, format="turtle")
    start = datetime.fromisoformat("2025-10-06T00:00:00+00:00")
    end = datetime.fromisoformat("2025-10-13T00:00:00+00:00")

    expected = AUTHOR[sha256(b"sample,alex").hexdigest()]
    assert authors_across_primary_categories(graph, start, end) == [expected]