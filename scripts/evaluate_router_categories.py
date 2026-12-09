import hashlib
import json
import subprocess
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import precision_recall_fscore_support

from research_assistant.config import load_config
from research_assistant.data import ALIASES
from research_assistant.predict import predict_probabilities, model_fingerprint


config = load_config("config/config.yaml")

mlflow.set_tracking_uri("sqlite:///artifacts/mlflow.db")
mlflow.set_experiment("rd2-router")

client = MlflowClient()
version = client.get_model_version("arxiv-router", "1")

model_path = mlflow.artifacts.download_artifacts(
    artifact_uri=f"runs:/{version.run_id}/router.joblib"
)
bundle = joblib.load(model_path)

# Load the frozen holdout.
cache = config["PROCESSED"] / "27_arxiv_team.parquet"
columns = ["id", "v1", "title", "abstract", "categories"]

holdout = pd.read_parquet(
    cache,
    columns=columns,
    filters=[
        ("v1", ">=", config["VALID_END"]),
        ("v1", "<", config["TEST_END"]),
    ],
).sort_values("id")

# Verify the holdout fingerprint.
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

# Predict categories in batches.
papers = holdout[["title", "abstract"]].to_dict("records")

probabilities = np.concatenate([
    predict_probabilities(papers[i:i + 512], bundle)
    for i in range(0, len(papers), 512)
])

predicted = probabilities >= bundle["thresholds"]

label_sets = [
    {ALIASES.get(label, label) for label in categories.split()}
    for categories in holdout["categories"]
]

actual = np.array([
    [label in labels for label in bundle["labels"]]
    for labels in label_sets
])

precision, recall, f1, support = precision_recall_fscore_support(
    actual, predicted, average=None, zero_division=0
)

report = pd.DataFrame({
    "category": bundle["labels"],
    "support": support,
    "precision": precision,
    "recall": recall,
    "f1": f1,
})

output_dir = Path("artifacts/rd2/category-evaluation")
output_dir.mkdir(parents=True, exist_ok=True)

report_path = output_dir / "category-metrics.csv"
report.to_csv(report_path, index=False)

print(report.to_string(index=False, float_format="%.4f"))

with mlflow.start_run(run_name="registered-v1-category-evaluation") as run:
    mlflow.log_params({
        "model_version": version.version,
        "source_model_run": version.run_id,
        "model_fingerprint": model_fingerprint(model_path),
        "holdout_sha256": config["HOLDOUT_SHA256"],
        "holdout_papers": len(holdout),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
    })

    mlflow.log_metric("macro_f1", float(f1.mean()))
    mlflow.log_artifact(str(report_path))

    print(f"MLflow run ID: {run.info.run_id}")