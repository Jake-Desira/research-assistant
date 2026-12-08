import hashlib
import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import argparse

from research_assistant.config import load_config
from research_assistant.data import ALIASES
from research_assistant.model import top1
from research_assistant.predict import predict_probabilities


parser = argparse.ArgumentParser()
parser.add_argument("--gate", choices=("per-category", "global"))
parser.add_argument("--model", type=Path)
args = parser.parse_args()

config = load_config("config/config.yaml")
output_dir = Path("artifacts/rd2/chronological")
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

digest = hashlib.sha256()
for paper_id, v1, title, abstract, categories in holdout[columns].itertuples(
    index=False, name=None
):
    row = [paper_id, v1.isoformat(timespec="seconds") + "Z",
           title, abstract, categories]
    line = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
    digest.update(line.encode("utf-8"))

holdout_sha256 = digest.hexdigest()
if holdout_sha256 != config["HOLDOUT_SHA256"]:
    raise SystemExit(f"Holdout fingerprint mismatch. Computed {holdout_sha256}")

model_path = args.model or (output_dir / "router.joblib")
bundle = joblib.load(model_path)
papers = holdout[["title", "abstract"]].to_dict("records")
probabilities = np.concatenate([
    predict_probabilities(papers[i:i + 512], bundle)
    for i in range(0, len(papers), 512)
])

label_sets = [
    {ALIASES.get(label, label) for label in categories.split()}
    for categories in holdout["categories"]
]
actual = np.array([
    [label in labels for label in bundle["labels"]]
    for labels in label_sets
])

predictions = {
    "Top-1": top1(probabilities).astype(bool),
    "Global threshold": probabilities >= bundle["global_threshold"],
    "Per-category thresholds": probabilities >= bundle["thresholds"],
}

# F1 = 2 × true positives / (actual positives + predicted positives).
# Each array is shaped (papers, policies, categories).
predicted = np.stack(list(predictions.values()), axis=1)
true_positives = actual[:, None, :] & predicted
positive_counts = actual[:, None, :].astype(np.uint8) + predicted


def f1_scores(tp, counts):
    per_category = np.divide(
        2 * tp, counts, out=np.zeros_like(counts, dtype=float), where=counts > 0
    )
    micro = 2 * tp.sum(axis=1) / counts.sum(axis=1)
    macro = per_category.mean(axis=1)
    return np.column_stack((micro, macro))


point = f1_scores(true_positives.sum(axis=0), positive_counts.sum(axis=0))
if args.gate:
    policy = {
        "per-category": "Per-category thresholds",
        "global": "Global threshold",
    }[args.gate]

    metric = config["GATE_METRIC"]
    metric_column = {"micro_f1": 0, "macro_f1": 1}[metric]
    score = float(point[list(predictions).index(policy), metric_column])
    minimum = config["GATE_MIN_SCORE"]
    passed = score >= minimum

    print(f"{policy}: {metric}={score:.4f}, minimum={minimum:.3f}")
    print("Gate passed" if passed else "Gate failed")
    raise SystemExit(0 if passed else 1)
rng = np.random.default_rng(config["SEED"])
draws = np.empty((1_000, len(predictions), 2))

for i in range(len(draws)):
    rows = rng.integers(0, len(holdout), size=len(holdout))
    draws[i] = f1_scores(
        true_positives[rows].sum(axis=0),
        positive_counts[rows].sum(axis=0),
    )

low, high = np.percentile(draws, [2.5, 97.5], axis=0)
summary = {
    "source_training_run_id": "5caf8eb9dfe14ada8986e7cf2d477efc",
    "holdout_rows": len(holdout),
    "holdout_sha256": holdout_sha256,
    "bootstrap_draws": len(draws),
    "bootstrap_seed": config["SEED"],
    "results": {},
}

for i, policy in enumerate(predictions):
    summary["results"][policy] = {}
    for j, metric in enumerate(("micro_f1", "macro_f1")):
        summary["results"][policy][metric] = {
            "score": float(point[i, j]),
            "ci95": [float(low[i, j]), float(high[i, j])],
        }
        print(f"{policy} | {metric}: {point[i, j]:.4f} "
              f"(95% CI {low[i, j]:.4f}–{high[i, j]:.4f})")

report_path = output_dir / "gate-metrics.json"
report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

mlflow.set_tracking_uri("sqlite:///artifacts/mlflow.db")
mlflow.set_experiment("rd2-router")
with mlflow.start_run(run_name="chronological-gate-evaluation") as run:
    mlflow.log_param("source_training_run_id", summary["source_training_run_id"])
    mlflow.log_artifact(str(report_path))
    print("MLflow evaluation run ID:", run.info.run_id)