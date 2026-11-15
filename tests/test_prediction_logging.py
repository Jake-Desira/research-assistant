import io
import json

import pytest

from research_assistant import predict


def test_batch_preserves_outputs_and_logs_every_prediction(monkeypatch):
    papers = [
        {"title": "Private title one", "abstract": "Private abstract one"},
        {"title": "Private title two", "abstract": "Private abstract two"},
    ]
    bundle = {"labels": ["cs.IR", "cs.LG"], "thresholds": [0.5, 0.5]}
    probabilities = [[0.8, 0.2], [0.1, 0.9]]
    calls = []

    def score(received_papers, received_bundle):
        calls.append((received_papers, received_bundle))
        return probabilities

    monkeypatch.setattr(predict, "predict_probabilities", score)
    stream = io.StringIO()
    predictions, metrics = predict.predict_batch(
        papers, bundle, "sha256:test-model", log_stream=stream
    )

    assert calls == [(papers, bundle)]
    assert predictions == [
        {"categories": [{"category": "cs.IR", "probability": 0.8}]},
        {"categories": [{"category": "cs.LG", "probability": 0.9}]},
    ]
    records = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert [record["event"] for record in records] == [
        "prediction", "prediction", "request_completed"
    ]
    assert all(record["model_version"] == "sha256:test-model" for record in records)
    assert all(record["request_id"] == metrics["request_id"] for record in records)
    assert [record["categories"] for record in records[:2]] == [
        prediction["categories"] for prediction in predictions
    ]
    assert metrics["paper_count"] == 2
    assert metrics["prediction_seconds"] >= 0
    assert metrics["total_input_characters"] == sum(
        len(paper["title"]) + len(paper["abstract"]) for paper in papers
    )
    assert metrics["predicted_category_count"] == 2
    for paper in papers:
        assert paper["title"] not in stream.getvalue()
        assert paper["abstract"] not in stream.getvalue()


def test_failed_request_is_logged_and_still_raises():
    stream = io.StringIO()
    with pytest.raises(ValueError, match="Provide at least one paper"):
        predict.predict_batch([], {}, "sha256:test-model", log_stream=stream)

    record = json.loads(stream.getvalue())
    assert record["event"] == "request_failed"
    assert record["model_version"] == "sha256:test-model"
    assert record["paper_count"] == 0
    assert record["error_type"] == "ValueError"
