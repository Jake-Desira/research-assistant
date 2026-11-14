import hashlib
import json

import pandas as pd

from research_assistant.config import load_config
from research_assistant.data import build_caches, load_cached_data


def test_build_caches_filters_papers_and_preserves_versions(tmp_path):
    config = load_config()

    # Redirect all input and output to pytest's temporary folder.
    config["RAW"] = tmp_path / "raw"
    config["PROCESSED"] = tmp_path / "processed"
    config["SAMPLE_START"] = pd.Timestamp("2024-07-01")
    config["TEAM_CATS"] = ["cs.CL"]
    config["RAW"].mkdir()

    def paper(paper_id, category, created):
        return {
            "id": paper_id,
            "title": "A   synthetic\npaper",
            "abstract": "An   abstract\nfor testing.",
            "categories": category,
            "authors_parsed": [["Example", "Synthetic", ""]],
            "versions": [{"version": "v1", "created": created}],
            "update_date": "2024-07-03",
            "license": "http://creativecommons.org/licenses/by/4.0/",
            "submitter": "Synthetic submitter",
            "comments": "Do not retain this field",
            "report-no": "TEST-ONLY",
            "authors": "Synthetic Example",
        }

    kept = paper(
        "test-kept", "cs.CL", "Tue, 02 Jul 2024 12:00:00 GMT",
    )
    kept["versions"].append({
        "version": "v2",
        "created": "Wed, 03 Jul 2024 12:00:00 GMT",
    })

    too_old = paper(
        "test-old", "cs.CL", "Sun, 30 Jun 2024 12:00:00 GMT",
    )
    other_category = paper(
        "test-other", "astro-ph.GA", "Tue, 02 Jul 2024 12:00:00 GMT",
    )

    records = [kept, too_old, other_category]
    raw_bytes = "".join(
        json.dumps(record) + "\n" for record in records
    ).encode("utf-8")

    raw_path = config["RAW"] / config["SNAPSHOT_FILE"]
    raw_path.write_bytes(raw_bytes)

    build_caches(config)

    census = pd.read_parquet(
        config["PROCESSED"] / "27_arxiv_census.parquet"
    )
    team = pd.read_parquet(
        config["PROCESSED"] / "27_arxiv_team.parquet"
    )
    metadata, pin = load_cached_data(config)

    assert set(census["id"]) == {"test-kept", "test-old", "test-other"}
    assert team["id"].tolist() == ["test-kept"]
    assert len(team.iloc[0]["versions"]) == 2
    assert team.iloc[0]["title"] == "A synthetic paper"
    assert team.iloc[0]["abstract"] == "An abstract for testing."

    unwanted = {"submitter", "comments", "report-no", "authors"}
    assert unwanted.isdisjoint(team.columns)
    assert unwanted.isdisjoint(census.columns)

    assert metadata["id"].tolist() == ["test-kept"]
    assert pin["lines"] == 3
    assert pin["md5"] == hashlib.md5(raw_bytes).hexdigest()