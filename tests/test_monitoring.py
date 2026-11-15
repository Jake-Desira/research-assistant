import json
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from research_assistant.monitoring import LogMetrics, make_server


def record(event, request="r1", **extra):
    return {"event": event, "request_id": request,
            "model_version": "sha256:example", "timestamp_utc": "2026-11-15T17:00:00+00:00",
            **extra}


def append(path, *events):
    with path.open("a") as stream:
        for event in events:
            stream.write(json.dumps(event) + "\n")


def test_live_counts_histograms_partial_records_and_duplicate_scrapes(tmp_path):
    path = tmp_path / "predictions.jsonl"
    append(path,
           record("prediction", paper_index_in_request=0, input_characters=750),
           record("prediction", paper_index_in_request=1, input_characters=1750),
           record("request_completed", paper_count=2, prediction_seconds=0.02))
    metrics = LogMetrics(tmp_path)
    first = metrics.snapshot()
    assert first["completed_requests"] == 1
    assert first["predicted_papers"] == 2
    assert first["mean_input_characters"] == 1250
    assert first["mean_success_prediction_ms"] == 20
    text = metrics.prometheus()
    assert 'router_prediction_work_seconds_bucket{model_version="sha256:example",le="0.01"} 0\n' in text
    assert 'router_prediction_work_seconds_bucket{model_version="sha256:example",le="0.025"} 1\n' in text
    assert 'router_prediction_work_seconds_bucket{model_version="sha256:example",le="+Inf"} 1\n' in text
    assert 'router_input_characters_count{model_version="sha256:example"} 2\n' in text
    assert 'router_input_characters_sum{model_version="sha256:example"} 2500\n' in text
    assert metrics.snapshot()["predicted_papers"] == 2

    pending = json.dumps(record("request_failed", "r2", paper_count=0, prediction_seconds=0.001))
    with path.open("a") as stream:
        stream.write(pending[:-3])
    assert metrics.snapshot()["failed_requests"] == 0
    assert metrics.snapshot()["invalid_log_records"] == 0
    with path.open("a") as stream:
        stream.write(pending[-3:] + "\n")
    assert metrics.snapshot()["failed_requests"] == 1
    assert metrics.snapshot()["completed_requests"] == 1


def test_rotation_copied_events_and_restart_preserve_totals(tmp_path):
    path = tmp_path / "predictions.jsonl"
    events = [record("prediction", paper_index_in_request=0, input_characters=1000),
              record("request_completed", paper_count=1, prediction_seconds=0.01)]
    append(path, *events)
    metrics = LogMetrics(tmp_path)
    assert metrics.snapshot()["completed_requests"] == 1
    path.rename(tmp_path / "rotated.jsonl")
    append(path, *events)  # A copied log must not duplicate the same request.
    append(path, record("request_failed", "r2", paper_count=0, prediction_seconds=0.002))
    with path.open("a") as stream:
        stream.write('not-json\n')
    state = metrics.snapshot()
    assert (state["completed_requests"], state["failed_requests"], state["predicted_papers"]) == (1, 1, 1)
    assert state["invalid_log_records"] == 1
    assert metrics.snapshot()["invalid_log_records"] == 1
    recovered = LogMetrics(tmp_path).snapshot()
    for key in ["completed_requests", "failed_requests", "predicted_papers", "invalid_log_records"]:
        assert recovered[key] == state[key]


def test_bad_measurements_are_rejected_without_corrupting_totals(tmp_path):
    path = tmp_path / "predictions.jsonl"
    append(path,
           record("prediction", paper_index_in_request=0, input_characters=-1),
           record("request_completed", paper_count=1, prediction_seconds=float("nan")),
           record("request_completed", paper_count=1, prediction_seconds=0.1,
                  timestamp_utc="2026-11-15T17:00:00"))
    state = LogMetrics(tmp_path).snapshot()
    assert state["invalid_log_records"] == 3
    assert state["completed_requests"] == state["predicted_papers"] == 0


def test_http_metrics_and_dashboard_follow_new_completed_requests(tmp_path):
    metrics = LogMetrics(tmp_path)
    server = make_server(metrics, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base + "/") as response:
            assert b"Batch monitoring" in response.read()
        with urlopen(base + "/api/metrics") as response:
            assert json.load(response)["completed_requests"] == 0
        append(tmp_path / "live.jsonl",
               record("prediction", paper_index_in_request=0, input_characters=136),
               record("request_completed", paper_count=1, prediction_seconds=0.03))
        with urlopen(base + "/metrics") as response:
            assert "version=0.0.4" in response.headers["Content-Type"]
            text = response.read().decode()
            assert 'router_requests_total{model_version="sha256:example",outcome="success"} 1\n' in text
        with urlopen(base + "/api/metrics") as response:
            state = json.load(response)
            assert state["completed_requests"] == state["predicted_papers"] == 1
            assert state["mean_input_characters"] == 136
        with pytest.raises(HTTPError) as error:
            urlopen(base + "/missing")
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
