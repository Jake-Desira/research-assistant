import argparse
import json
import sys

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


def main():
    parser = argparse.ArgumentParser(description="Route new papers.")
    parser.add_argument("--model", default="artifacts/router.joblib")
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    papers = json.load(sys.stdin)
    probabilities = predict_probabilities(papers, bundle)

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

    print(json.dumps({"predictions": predictions}, indent=2))


if __name__ == "__main__":
    main()