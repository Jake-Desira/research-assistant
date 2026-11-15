"""Check the monitored image against host predictions and save RD1 evidence."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def events(stderr, papers, model_version):
    records = [json.loads(line) for line in stderr.splitlines() if line.strip()]
    predictions = [record for record in records if record["event"] == "prediction"]
    summaries = [record for record in records if record["event"] == "request_completed"]
    assert len(records) == len(papers) + 1, "Unexpected log events."
    assert len(predictions) == len(papers) and len(summaries) == 1
    summary = summaries[0]
    assert summary["paper_count"] == len(papers)
    assert [record["paper_index_in_request"] for record in predictions] == list(range(len(papers)))
    assert all(record["request_id"] == summary["request_id"] for record in records)
    assert all(record["model_version"] == model_version for record in records)
    assert summary["total_input_characters"] == sum(len(p["title"]) + len(p["abstract"]) for p in papers)
    for paper in papers:
        for field in ("title", "abstract"):
            assert not paper[field] or paper[field] not in stderr, "Raw input text was logged."
    return predictions, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="research-assistant:0.2.0")
    parser.add_argument("--input", default="artifacts/container-check-input.json")
    parser.add_argument("--output", default="docs/results/router-monitored-container-check.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / args.output
    if output.exists():
        parser.error(f"Preserving existing evidence: {output}; choose another --output path.")
    # Authenticate in Jake's terminal; the assistant never receives the password.
    subprocess.run(["sudo", "-v"], check=True)
    docker = ["sudo", "-n", "docker"]
    inspection = subprocess.run(
        docker + ["image", "inspect", args.image],
        capture_output=True, text=True, check=True,
    )
    image = json.loads(inspection.stdout)[0]
    input_text = (root / args.input).read_text(encoding="utf-8")
    papers = json.loads(input_text)
    assert papers, "The check needs at least one paper."
    model_version = "sha256:" + sha256(root / "artifacts/router.joblib")
    host = subprocess.run(
        [sys.executable, "-m", "research_assistant.predict"],
        cwd=root, input=input_text, capture_output=True, text=True, check=True,
    )
    started = perf_counter()
    container = subprocess.run(
        docker + ["run", "--rm", "-i", image["Id"]],
        input=input_text, capture_output=True, text=True, check=True,
    )
    container_seconds = perf_counter() - started
    host_output = json.loads(host.stdout)["predictions"]
    container_output = json.loads(container.stdout)["predictions"]
    assert len(host_output) == len(container_output) == len(papers)
    differences = []
    for left, right in zip(host_output, container_output):
        assert [c["category"] for c in left["categories"]] == [c["category"] for c in right["categories"]]
        for a, b in zip(left["categories"], right["categories"]):
            differences.append(abs(a["probability"] - b["probability"]))
            assert math.isclose(a["probability"], b["probability"], rel_tol=1e-7, abs_tol=1e-9)
    host_predictions, host_summary = events(host.stderr, papers, model_version)
    container_predictions, container_summary = events(container.stderr, papers, model_version)
    assert [event["categories"] for event in host_predictions] == [p["categories"] for p in host_output]
    assert [event["categories"] for event in container_predictions] == [p["categories"] for p in container_output]
    hash_code = (
        "import hashlib, pathlib; import research_assistant.predict as p; "
        "print(hashlib.sha256(pathlib.Path(p.__file__).read_bytes()).hexdigest())"
    )
    source = subprocess.run(
        docker + ["run", "--rm", "--entrypoint", "python", image["Id"], "-c", hash_code],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert source == sha256(root / "src/research_assistant/predict.py"), "Image contains different prediction code."
    run = root / "artifacts/container-monitoring-check" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run.mkdir(parents=True)
    for name, result in [("host", host), ("container", container)]:
        (run / f"{name}-predictions.json").write_text(result.stdout, encoding="utf-8")
        (run / f"{name}-events.jsonl").write_text(result.stderr, encoding="utf-8")
    report = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "image": {"tag": args.image, "id": image["Id"], "size_bytes": image["Size"],
                  "created": image["Created"], "user": image["Config"]["User"]},
        "model_version": model_version, "prediction_source_sha256": source,
        "papers_checked": len(papers), "input_sha256": sha256(root / args.input),
        "returned_categories_match": True,
        "max_returned_probability_difference": max(differences, default=0.0),
        "comparison_scope": "Returned above-threshold categories/probabilities, not all raw category scores or model accuracy.",
        "container_prediction_events": len(container_predictions),
        "container_completed_requests": 1, "raw_input_text_logged": False,
        "host_prediction_seconds": host_summary["prediction_seconds"],
        "container_prediction_seconds": container_summary["prediction_seconds"],
        "container_process_wall_seconds": container_seconds,
        "timing_scope": "One smoke check. Process wall time includes Docker startup and model loading; prediction_seconds excludes them. Neither is an online p95 measurement.",
        "raw_outputs": str(run),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
