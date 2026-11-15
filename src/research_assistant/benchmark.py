"""Measure the saved router on the busiest complete submission week."""

import argparse
import hashlib
import json
import math
import platform
import subprocess
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from research_assistant.config import load_config
from research_assistant.predict import model_fingerprint, predict_batch, write_event


def choose_week(frame, snapshot_date, year):
    """Exclude incomplete weeks, choose the largest, and break ties by date."""
    dates = pd.to_datetime(frame["v1"], errors="raise")
    if dates.isna().any():
        raise ValueError("Every paper needs a submission date.")
    weeks = dates.dt.to_period("W-SUN")
    eligible = (
        (weeks.dt.start_time >= pd.Timestamp(year=year, month=1, day=1))
        & (weeks.dt.end_time < pd.Timestamp(year=year + 1, month=1, day=1))
        & (weeks.dt.end_time < pd.Timestamp(snapshot_date).normalize())
    )
    counts = weeks[eligible].value_counts().sort_index()
    if counts.empty:
        raise ValueError("No complete submission week is available for this year.")
    week = counts.idxmax()
    selected = frame.loc[weeks.eq(week)].sort_values("id").reset_index(drop=True)
    if selected["id"].isna().any() or selected["id"].duplicated().any():
        raise ValueError("The workload must contain one row per paper ID.")
    return week, selected


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_output(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def validate_logs(path, batches, model_version):
    """Read the recorded events back and check every completed request."""
    expected = {batch["request_id"]: batch["paper_count"] for batch in batches}
    indices = {request_id: [] for request_id in expected}
    completed = Counter()
    observed = Counter()
    counts = Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            counts[record["event"]] += 1
            if record["model_version"] != model_version:
                raise ValueError("A log event names a different model.")
            request_id = record["request_id"]
            if request_id not in expected:
                raise ValueError("A log event names an unexpected request.")
            if record["event"] == "prediction":
                indices[request_id].append(record["paper_index_in_request"])
            elif record["event"] == "request_completed":
                completed[request_id] += 1
                if record["paper_count"] != expected[request_id]:
                    raise ValueError("A request summary has the wrong paper count.")
            elif record["event"] == "batch_observed":
                observed[request_id] += 1
            else:
                raise ValueError("An unexpected or failed event was logged.")
    for request_id, paper_count in expected.items():
        if indices[request_id] != list(range(paper_count)):
            raise ValueError("A paper prediction is missing or duplicated in the logs.")
        if completed[request_id] != 1 or observed[request_id] != 1:
            raise ValueError("A request summary is missing or duplicated.")
    return dict(counts)


def save_panel(report, lengths, batches, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = report["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    fig.suptitle(
        "Weekly paper router | batch monitoring\n"
        f"{report['workload']['week_start']} to {report['workload']['week_end']} | "
        f"{report['workload']['unique_papers']:,} unique papers replayed "
        f"{report['settings']['repeats']} times",
        fontsize=14, fontweight="bold",
    )
    for repeat in report["runs"]:
        rows = [batch for batch in batches if batch["repeat"] == repeat["repeat"]]
        axes[0].plot(
            [batch["batch"] for batch in rows],
            [batch["wall_seconds"] * 1000 for batch in rows],
            marker=".", linewidth=1, label=f"Replay {repeat['repeat']}",
        )
    axes[0].set(xlabel="Batch in each replay (last batch is smaller)",
                ylabel="Batch duration including prediction logs (ms)")
    axes[0].legend(fontsize=8, ncols=2)
    axes[0].grid(alpha=0.2)
    axes[1].hist(lengths, bins=25, color="#277c8e", edgecolor="white")
    axes[1].set(xlabel="Title + abstract length (characters)",
                ylabel="Unique papers in the selected week")
    fig.supxlabel(
        f"Completed requests: {summary['completed_requests']:,} | "
        f"Logged predictions: {summary['logged_predictions']:,} | Failures: 0\n"
        f"Median weekly throughput: {summary['median_papers_per_second']:,.1f} papers/s | "
        f"Mean input: {np.mean(lengths):,.0f} characters\n"
        "Model loaded once; data reading, model loading and plotting excluded from throughput.",
        fontsize=10,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--model", default="artifacts/router.joblib")
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output-dir", default="artifacts/monitoring")
    args = parser.parse_args()
    if args.batch_size < 1 or args.repeats < 1:
        parser.error("batch-size and repeats must both be positive")

    config = load_config(args.config)
    root = Path(args.config).resolve().parent.parent
    cache = config["PROCESSED"] / "27_arxiv_team.parquet"
    pin = json.loads((config["PROCESSED"] / "27_snapshot.json").read_text())
    if (pin["md5"] != config["SNAPSHOT_MD5"]
            or pin["kaggle_version"] != config["KAGGLE_VERSION"]):
        raise ValueError("The cache pin does not match the configured snapshot.")
    frame = pd.read_parquet(cache, columns=["id", "v1", "title", "abstract"])
    week, selected = choose_week(frame, pin["newest_update_date"], args.year)
    papers = selected[["title", "abstract"]].to_dict("records")
    if not all(isinstance(value, str) for paper in papers for value in paper.values()):
        raise ValueError("Every title and abstract must be a string.")
    lengths = [len(paper["title"]) + len(paper["abstract"]) for paper in papers]
    content = json.dumps(
        selected[["id", "title", "abstract"]].to_dict("records"),
        sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    ).encode()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    run_dir = output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_dir.mkdir()
    model_version = model_fingerprint(args.model)
    started = perf_counter()
    bundle = joblib.load(args.model)
    model_load_seconds = perf_counter() - started
    runs, batches = [], []
    log_path = run_dir / "predictions.jsonl"
    with log_path.open("x", encoding="utf-8") as stream:
        for repeat in range(1, args.repeats + 1):
            repeat_started = perf_counter()
            prediction_seconds = 0.0
            for batch, offset in enumerate(range(0, len(papers), args.batch_size), 1):
                chunk = papers[offset:offset + args.batch_size]
                batch_started = perf_counter()
                predictions, metrics = predict_batch(
                    chunk, bundle, model_version, log_stream=stream,
                )
                wall_seconds = perf_counter() - batch_started
                if len(predictions) != len(chunk):
                    raise ValueError("Prediction count differs from input count.")
                row = {"repeat": repeat, "batch": batch,
                       "request_id": metrics["request_id"], "paper_count": len(chunk),
                       "wall_seconds": wall_seconds,
                       "prediction_seconds": metrics["prediction_seconds"]}
                batches.append(row)
                prediction_seconds += metrics["prediction_seconds"]
                write_event(stream, {"event": "batch_observed",
                                     "model_version": model_version, **row})
            stream.flush()
            elapsed = perf_counter() - repeat_started
            runs.append({"repeat": repeat, "paper_count": len(papers),
                         "requests": math.ceil(len(papers) / args.batch_size),
                         "wall_seconds_including_logs": elapsed,
                         "prediction_seconds_excluding_logs": prediction_seconds,
                         "papers_per_second": len(papers) / elapsed})

    events = validate_logs(log_path, batches, model_version)
    sources = sorted((root / "src/research_assistant").glob("*.py"))
    sources += [Path(args.config).resolve(), root / "requirements.txt"]
    source_hashes = {str(path.relative_to(root)): file_hash(path) for path in sources}
    report = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "settings": {"batch_size": args.batch_size, "repeats": args.repeats,
                     "warmup_requests": 0, "model_loads": 1},
        "workload": {"selection": "busiest complete Monday-Sunday submission week within the chosen year",
                     "date_field": "v1 submission timestamp; not an exact public-announcement timestamp",
                     "year": args.year, "week_start": str(week.start_time.date()),
                     "week_end": str(week.end_time.date()), "unique_papers": len(papers),
                     "input_content_sha256": hashlib.sha256(content).hexdigest(),
                     "input_characters": {"mean": float(np.mean(lengths)),
                                          "median": float(np.median(lengths)),
                                          "p95": float(np.percentile(lengths, 95)),
                                          "min": min(lengths), "max": max(lengths)}},
        "model": {"file": str(Path(args.model).resolve()), "version": model_version,
                  "load_seconds": model_load_seconds},
        "timing_scope": "Weekly replay includes input slicing, preprocessing, scoring, threshold formatting, prediction logs, batch timing events and stream flushing. Excludes data reading, model hashing/loading, validation, plotting and external transport. No fsync durability or online endpoint latency is measured.",
        "summary": {"completed_requests": events["request_completed"],
                    "logged_predictions": events["prediction"], "failed_requests": 0,
                    "median_week_wall_seconds": float(np.median([r["wall_seconds_including_logs"] for r in runs])),
                    "median_papers_per_second": float(np.median([r["papers_per_second"] for r in runs]))},
        "runs": runs, "batches": batches, "log_event_counts": events,
        "provenance": {"git_revision": git_output(root, "rev-parse", "HEAD"),
                       "git_status": git_output(root, "status", "--short"),
                       "source_sha256": source_hashes, "cache_file": str(cache),
                       "cache_sha256": file_hash(cache), "cache_pin": pin,
                       "raw_snapshot_rehashed": False,
                       "platform": platform.platform(), "processor": platform.processor(),
                       "python": platform.python_version(),
                       "packages": {name: version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "matplotlib"]}},
        "outputs": {"prediction_logs": str(log_path), "panel": str(run_dir / "panel.png")},
    }
    save_panel(report, lengths, batches, run_dir / "panel.png")
    report_path = run_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "panel": report["outputs"]["panel"],
                      "week": f"{week.start_time.date()} to {week.end_time.date()}",
                      "unique_papers": len(papers), "model_load_seconds": model_load_seconds,
                      **report["summary"]}, indent=2))


if __name__ == "__main__":
    main()
