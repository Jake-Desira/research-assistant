import argparse
import time
import json
from pathlib import Path

import joblib
import numpy as np

from sklearn.metrics import f1_score

from .predict import predict_probabilities
from .config import load_config
from .data import load_cached_data, prepare_router_data, text_column
from .model import (build_text_counts, fit_router, fit_router_features, choose_thresholds, top1)


def main():
    parser = argparse.ArgumentParser(description="Train the given router.")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    team, pin = load_cached_data(config)
    prepared = prepare_router_data(team, config)

    splits = prepared["splits"]
    targets = prepared["targets"]

    for name, rows in splits.items():
        print(f"{name}: {len(rows):,}")

    print("Building text counts...")
    counts, all_counts, _ = build_text_counts(
        prepared["keep_mask"], config
    )

    keep, tfidf = fit_router_features(all_counts, splits["train"])
    print(f"Router vocabulary: {len(keep):,} terms")

    X_train = tfidf.transform(all_counts[splits["train"]][:, keep])
    X_valid = tfidf.transform(all_counts[splits["valid"]][:, keep])
    X_test = tfidf.transform(all_counts[splits["test"]][:, keep])

    start = time.perf_counter()
    router = fit_router(X_train, targets[splits["train"]], config)
    training_seconds = time.perf_counter() - start

    print(f"Model fitting time: {training_seconds:.3f} seconds")
    P_valid = router.predict_proba(X_valid)
    P_test = router.predict_proba(X_test)

    per_category, global_threshold = choose_thresholds(
        targets[splits["valid"]], P_valid
    )

    print(f"Global threshold: {global_threshold:.3f}")

    policies = {
        "Top-1": top1,
        "Fixed 0.5": lambda probabilities: probabilities >= 0.5,
        "Global threshold": (
            lambda probabilities: probabilities >= global_threshold
        ),
        "Per-category thresholds": (
            lambda probabilities: probabilities >= per_category
        ),
    }

    results = []
    for policy, rule in policies.items():
        for name, probabilities in (
            ("valid", P_valid),
            ("test", P_test),
        ):
            actual = targets[splits[name]]
            predictions = rule(probabilities)

            micro = f1_score(
                actual, predictions, average="micro", zero_division=0,
            )
            macro = f1_score(
                actual, predictions, average="macro", zero_division=0,
            )

            results.append({
                "policy": policy,
                "split": name,
                "micro_f1": float(micro),
                "macro_f1": float(macro),
            })

            print(
                f"{policy} | {name}: "
                f"micro-F1={micro:.3f}, macro-F1={macro:.3f}"
            )

    output_dir = Path("artifacts")
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle = {
        "counts": counts,
        "keep": keep,
        "tfidf": tfidf,
        "router": router,
        "labels": prepared["labels"],
        "thresholds": per_category,
        "global_threshold": float(global_threshold),
        "config": config,
        "snapshot": pin,
    }

    model_path = output_dir / "router.joblib"
    joblib.dump(bundle, model_path, compress=3)

    report = {
        "seed": config["SEED"],
        "snapshot": pin,
        "split_sizes": {
            name: len(rows) for name, rows in splits.items()
        },
        "router_terms": len(keep),
        "model_fitting_seconds": training_seconds,
        "global_threshold": float(global_threshold),
        "metrics": results,
    }

    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    # Check that saving and loading preserves predictions.
    restored = joblib.load(model_path)
    sample_rows = splits["test"][:10]

    restored_features = restored["tfidf"].transform(
        all_counts[sample_rows][:, restored["keep"]]
    )
    restored_probabilities = restored["router"].predict_proba(
        restored_features
    )

    np.testing.assert_allclose(
        restored_probabilities,
        P_test[:10],
    )

    print(f"Saved model: {model_path}")
    print(f"Saved results: {metrics_path}")
    print("Reload check passed: probabilities match")

    # Find these test papers' original positions in the Parquet cache.
    source_positions = np.flatnonzero(
        prepared["keep_mask"]
    )[sample_rows]

    sample_mask = np.zeros(
        len(prepared["keep_mask"]), dtype=bool
    )
    sample_mask[source_positions] = True

    papers = [
        {"title": title, "abstract": abstract}
        for title, abstract in zip(
            text_column("title", sample_mask, config),
            text_column("abstract", sample_mask, config),
        )
    ]

    assert len(papers) == len(sample_rows)

    # Process the raw text through the prediction entry point.
    serving_probabilities = predict_probabilities(papers, restored)
    expected_probabilities = P_test[:len(sample_rows)]

    np.testing.assert_allclose(
        serving_probabilities,
        expected_probabilities,
        rtol=1e-7,
        atol=1e-9,
    )

    np.testing.assert_array_equal(
        serving_probabilities >= restored["thresholds"],
        expected_probabilities >= per_category,
    )

    difference = float(np.max(np.abs(
        serving_probabilities - expected_probabilities
    )))

    report["training_serving_check"] = {
        "papers_checked": len(papers),
        "maximum_probability_difference": difference,
        "relative_tolerance": 1e-7,
        "absolute_tolerance": 1e-9,
        "category_decisions_match": True,
    }

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print(f"Training-serving check passed on {len(papers)} papers")
    print(f"Maximum probability difference: {difference}")

if __name__ == "__main__":
    main()