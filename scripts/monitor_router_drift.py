import hashlib
import json
import subprocess
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import f1_score

from research_assistant.config import load_config
from research_assistant.data import ALIASES
from research_assistant.monitoring import INPUT_BUCKETS
from research_assistant.predict import predict_probabilities, model_fingerprint


config = load_config("config/config.yaml")

# Load the currently registered champion model.
mlflow.set_tracking_uri("sqlite:///artifacts/mlflow.db")
mlflow.set_experiment("rd2-router")

client = MlflowClient()
version = client.get_model_version_by_alias("arxiv-router", "champion")

model_path = Path(
    mlflow.artifacts.download_artifacts(
        artifact_uri=f"runs:/{version.run_id}/router.joblib"
    )
)
bundle = joblib.load(model_path)

print(f"Champion version: {version.version}")

# Load the validation reference and frozen holdout.
cache = config["PROCESSED"] / "27_arxiv_team.parquet"
columns = ["id", "v1", "title", "abstract", "categories"]

records = pd.read_parquet(
    cache,
    columns=columns,
    filters=[
        ("v1", ">=", config["TRAIN_END"]),
        ("v1", "<", config["TEST_END"]),
    ],
)

reference = records[records["v1"] < config["VALID_END"]]
holdout = records[
    records["v1"] >= config["VALID_END"]
].sort_values("id")

# Verify that the frozen holdout has not changed.
digest = hashlib.sha256()

for paper_id, v1, title, abstract, categories in holdout[columns].itertuples(
    index=False, name=None
):
    row = [
        paper_id,
        v1.isoformat(timespec="seconds") + "Z",
        title,
        abstract,
        categories,
    ]
    line = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
    digest.update(line.encode("utf-8"))

if digest.hexdigest() != config["HOLDOUT_SHA256"]:
    raise SystemExit("Holdout fingerprint mismatch")


def length_distribution(frame):
    lengths = frame["title"].str.len() + frame["abstract"].str.len()

    bins = np.searchsorted(INPUT_BUCKETS, lengths, side="left")
    counts = np.bincount(bins, minlength=len(INPUT_BUCKETS))

    # A small pseudocount avoids taking the logarithm of zero.
    counts = counts.astype(float) + 0.5

    return counts / counts.sum()


expected = length_distribution(reference)
results = []

# Group the holdout into Monday-Sunday weeks.
for week, batch in holdout.groupby(
    holdout["v1"].dt.to_period("W-SUN")
):
    observed = length_distribution(batch)

    psi = np.sum(
        (observed - expected) * np.log(observed / expected)
    )

    papers = batch[["title", "abstract"]].to_dict("records")
    probabilities = predict_probabilities(papers, bundle)
    predicted = probabilities >= bundle["thresholds"]

    label_sets = [
        {ALIASES.get(label, label) for label in categories.split()}
        for categories in batch["categories"]
    ]

    actual = np.array([
        [label in labels for label in bundle["labels"]]
        for labels in label_sets
    ])

    macro_f1 = f1_score(
        actual, predicted, average="macro", zero_division=0
    )

    results.append({
        "week_start": str(week.start_time.date()),
        "papers": len(batch),
        "psi": float(psi),
        "macro_f1": float(macro_f1),
    })

report = pd.DataFrame(results)

output_dir = Path("artifacts/rd2/monitoring")
output_dir.mkdir(parents=True, exist_ok=True)

report_path = output_dir / "weekly-drift.csv"
report.to_csv(report_path, index=False)

print(report.to_string(index=False))

# Preserve the experiment evidence in MLflow.
with mlflow.start_run(run_name="weekly-drift") as run:
    mlflow.log_params({
        "model_version": version.version,
        "model_run_id": version.run_id,
        "model_fingerprint": model_fingerprint(model_path),
        "holdout_sha256": config["HOLDOUT_SHA256"],
        "reference_papers": len(reference),
        "holdout_papers": len(holdout),
        "input_feature": "title_plus_abstract_characters",
        "psi_buckets": str(INPUT_BUCKETS),
        "psi_pseudocount": 0.5,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
    })

    mlflow.log_artifact(str(report_path))
    print(f"MLflow run ID: {run.info.run_id}")