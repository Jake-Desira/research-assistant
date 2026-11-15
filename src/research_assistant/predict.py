import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import joblib


def predict_probabilities(papers, bundle):
    """Apply the saved preprocessing and router to new papers."""
    if not papers:
        raise ValueError("Provide at least one paper.")
    counts = bundle["counts"]
    title_counts = counts.transform([
        paper["title"] for paper in papers
    ])
    abstract_counts = counts.transform([
        paper["abstract"] for paper in papers
    ])
    all_counts = (title_counts + abstract_counts).tocsr()
    features = bundle["tfidf"].transform(
        all_counts[:, bundle["keep"]]
    )
    return bundle["router"].predict_proba(features)


def model_fingerprint(model_path):
    """Identify the exact saved model file used for a prediction."""
    digest = hashlib.sha256()
    with Path(model_path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def format_predictions(probabilities, bundle):
    predictions = []
    for row in probabilities:
        categories = [
            {
                "category": label,
                "probability": float(probability),
            }
            for label, probability, threshold in zip(
                bundle["labels"], row, bundle["thresholds"]
            )
            if probability >= threshold
        ]
        predictions.append({"categories": categories})
    return predictions


def write_event(stream, event):
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **event,
    }
    stream.write(json.dumps(record) + "\n")


def predict_batch(papers, bundle, model_version, *, log_stream=None):
    """Predict one request, logging each paper and one request summary.

    prediction_seconds measures preprocessing, scoring and threshold formatting.
    Model loading, input reading, log writing and stdout writing are outside it.
    An outer batch benchmark can also time this entire function, including logs.
    """
    if log_stream is None:
        log_stream = sys.stderr
    request_id = uuid4().hex
    context = {
        "request_id": request_id,
        "model_version": model_version,
        "paper_count": len(papers),
    }
    started = perf_counter()
    try:
        probabilities = predict_probabilities(papers, bundle)
        predictions = format_predictions(probabilities, bundle)
    except Exception as error:
        write_event(log_stream, {
            "event": "request_failed",
            **context,
            "prediction_seconds": perf_counter() - started,
            "error_type": type(error).__name__,
        })
        log_stream.flush()
        raise

    prediction_seconds = perf_counter() - started
    input_lengths = []
    for index, (paper, prediction) in enumerate(zip(papers, predictions)):
        title_characters = len(paper["title"])
        abstract_characters = len(paper["abstract"])
        input_characters = title_characters + abstract_characters
        input_lengths.append(input_characters)
        write_event(log_stream, {
            "event": "prediction",
            "request_id": request_id,
            "model_version": model_version,
            "paper_index_in_request": index,
            "title_characters": title_characters,
            "abstract_characters": abstract_characters,
            "input_characters": input_characters,
            "categories": prediction["categories"],
        })

    metrics = {
        **context,
        "prediction_seconds": prediction_seconds,
        "total_input_characters": sum(input_lengths),
        "mean_input_characters": sum(input_lengths) / len(input_lengths),
        "predicted_category_count": sum(
            len(prediction["categories"]) for prediction in predictions
        ),
    }
    write_event(log_stream, {"event": "request_completed", **metrics})
    log_stream.flush()
    return predictions, metrics


def main():
    parser = argparse.ArgumentParser(description="Route new papers.")
    parser.add_argument("--model", default="artifacts/router.joblib")
    parser.add_argument(
        "--log-file",
        help="Append JSONL prediction logs to this file; default: stderr.",
    )
    args = parser.parse_args()
    bundle = joblib.load(args.model)
    version = model_fingerprint(args.model)
    papers = json.load(sys.stdin)

    if args.log_file:
        log_path = Path(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as stream:
            predictions, _ = predict_batch(
                papers, bundle, version, log_stream=stream
            )
    else:
        predictions, _ = predict_batch(papers, bundle, version)

    print(json.dumps({"predictions": predictions}, indent=2))


if __name__ == "__main__":
    main()
