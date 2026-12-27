import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

import pandas as pd
from rdflib import BNode

from research_assistant.config import load_config
from research_assistant.graph import build_graph
from research_assistant.knowledge import build_knowledge_graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("release")
    args = parser.parse_args()
    if not re.fullmatch(r"kg-v[0-9]+\.[0-9]+", args.release):
        parser.error("Use a release name like kg-v1.0")

    config = load_config()
    start, end = config["VALID_END"], config["TEST_END"]
    cache = config["PROCESSED"] / "27_arxiv_team.parquet"
    snapshot = json.loads(cache.with_name("27_snapshot.json").read_text(encoding="utf-8"))
    if snapshot["md5"] != config["SNAPSHOT_MD5"]:
        raise ValueError("Cache snapshot fingerprint differs from config")

    records = pd.read_parquet(
        cache,
        columns=["id", "title", "v1", "versions", "categories", "surnames", "forenames"],
        filters=[("v1", ">=", start.to_pydatetime()), ("v1", "<", end.to_pydatetime())],
    )
    records["labels"] = records["categories"].str.split()
    records["primary"] = records["labels"].str[0]

    papers, versions, authorship, categories, _ = build_graph(records)
    versions = versions.loc[versions["created"] < end]
    graph = build_knowledge_graph(papers, versions, categories, authorship=authorship)

    if any(isinstance(term, BNode) for triple in graph for term in triple):
        raise ValueError("This fingerprint method requires named nodes")
    lines = sorted(line for line in graph.serialize(format="nt").splitlines() if line)
    graph_bytes = ("\n".join(lines) + "\n").encode("utf-8")

    graph_path = Path("artifacts/knowledge") / f"{args.release}.nt"
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    graph_path.write_bytes(graph_bytes)

    manifest = {
        "release": args.release,
        "snapshot_version": snapshot["kaggle_version"],
        "snapshot_md5": snapshot["md5"],
        "first_submission_utc_start_inclusive": start.date().isoformat(),
        "first_submission_utc_end_exclusive": end.date().isoformat(),
        "version_submission_utc_end_exclusive": end.date().isoformat(),
        "paper_count": len(papers),
        "triple_count": len(graph),
        "fingerprint_method": "SHA-256 of sorted UTF-8 N-Triples with LF line endings",
        "graph_sha256": sha256(graph_bytes).hexdigest(),
    }
    manifest_path = Path("docs/results") / f"{args.release}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(manifest_path)
    print(manifest["graph_sha256"])


if __name__ == "__main__":
    main()