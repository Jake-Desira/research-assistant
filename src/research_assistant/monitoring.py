"""Expose persistent batch prediction logs as metrics and a live dashboard."""

import argparse
import bisect
import json
import math
import os
import threading
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import accumulate
from pathlib import Path
from urllib.parse import urlsplit


LATENCY_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, math.inf)
INPUT_BUCKETS = (500, 1000, 1500, 2000, 3000, 5000, 10000, math.inf)


class Histogram:
    def __init__(self, bounds):
        self.bounds = bounds
        self.bins = [0] * len(bounds)
        self.count = 0
        self.total = 0.0

    def observe(self, value):
        self.bins[bisect.bisect_left(self.bounds, value)] += 1
        self.count += 1
        self.total += value


def nonnegative(value, *, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected a nonnegative number.")
    if not math.isfinite(value) or value < 0 or (integer and int(value) != value):
        raise ValueError("Expected a finite nonnegative value.")
    return int(value) if integer else float(value)


def label(value):
    escaped = str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')
    return '"' + escaped + '"'


class LogMetrics:
    """Tail complete JSONL records; rebuild from retained logs after a restart.

    Repeated scrapes, copied records and file rotation must not count an event
    twice. Request IDs and prediction indices identify events. Retaining the
    append-only logs is necessary to reconstruct totals after an exporter restart.
    """

    def __init__(self, log_dir):
        self.log_dir = Path(log_dir)
        self.lock = threading.Lock()
        self.offsets = {}
        self.seen = set()
        self.models = {}
        self.recent = deque(maxlen=120)
        self.parse_errors = 0
        self.files = 0

    def _model(self, version):
        if version not in self.models:
            self.models[version] = {
                "success": Histogram(LATENCY_BUCKETS),
                "failure": Histogram(LATENCY_BUCKETS),
                "inputs": Histogram(INPUT_BUCKETS),
                "last_success": 0.0,
            }
        return self.models[version]

    def _observe(self, record):
        event = record["event"]
        if event == "batch_observed":
            return  # Outer benchmark timings are retained in its separate report.
        if event not in {"prediction", "request_completed", "request_failed"}:
            raise ValueError("Unsupported log event.")
        version, request = record["model_version"], record["request_id"]
        if not isinstance(version, str) or not version or not isinstance(request, str) or not request:
            raise ValueError("Missing model version or request ID.")
        if event == "prediction":
            index = nonnegative(record["paper_index_in_request"], integer=True)
            characters = nonnegative(record["input_characters"], integer=True)
            key = (version, request, event, index)
            if key not in self.seen:
                self._model(version)["inputs"].observe(characters)
                self.seen.add(key)
            return
        seconds = nonnegative(record["prediction_seconds"])
        nonnegative(record["paper_count"], integer=True)
        timestamp = datetime.fromisoformat(record["timestamp_utc"])
        if timestamp.tzinfo is None:
            raise ValueError("Log timestamps need an explicit time zone.")
        key = (version, request, "request_terminal")
        if key in self.seen:
            return
        outcome = "success" if event == "request_completed" else "failure"
        model = self._model(version)
        model[outcome].observe(seconds)
        if outcome == "success":
            model["last_success"] = max(model["last_success"], timestamp.timestamp())
        self.recent.append({"milliseconds": seconds * 1000, "outcome": outcome})
        self.seen.add(key)

    def _scan(self):
        if not self.log_dir.is_dir():
            raise FileNotFoundError("The prediction log directory is unavailable.")
        paths = sorted(path for path in self.log_dir.rglob("*.jsonl") if not path.is_symlink())
        self.files = len(paths)
        for path in paths:
            with path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                identity = (stat.st_dev, stat.st_ino)
                offset = self.offsets.get(identity, 0)
                if stat.st_size < offset:
                    offset = 0
                stream.seek(offset)
                while True:
                    line = stream.readline()
                    if not line or not line.endswith(b"\n"):
                        break  # A writer may still be finishing this record.
                    try:
                        self._observe(json.loads(line))
                    except (ValueError, TypeError, KeyError, OverflowError):
                        self.parse_errors += 1
                    offset = stream.tell()
                self.offsets[identity] = offset

    def _snapshot(self):
        successes = sum(m["success"].count for m in self.models.values())
        failures = sum(m["failure"].count for m in self.models.values())
        inputs = sum(m["inputs"].count for m in self.models.values())
        characters = sum(m["inputs"].total for m in self.models.values())
        duration = sum(m["success"].total for m in self.models.values())
        latest = max((m["last_success"] for m in self.models.values()), default=0)
        return {
            "refreshed_at_utc": datetime.now(timezone.utc).isoformat(),
            "completed_requests": successes,
            "failed_requests": failures,
            "predicted_papers": inputs,
            "mean_success_prediction_ms": duration / successes * 1000 if successes else None,
            "mean_input_characters": characters / inputs if inputs else None,
            "last_success_utc": datetime.fromtimestamp(latest, timezone.utc).isoformat() if latest else None,
            "model_versions": sorted(self.models),
            "log_files": self.files,
            "invalid_log_records": self.parse_errors,
            "recent_requests": list(self.recent),
            "input_histogram": [
                {"upper_bound": "+Inf" if math.isinf(bound) else bound,
                 "count": sum(m["inputs"].bins[i] for m in self.models.values())}
                for i, bound in enumerate(INPUT_BUCKETS)
            ],
            "timing_scope": "Prediction work includes preprocessing, scoring and threshold formatting. It excludes model loading, log writing and container startup. These are batch requests, not an online latency SLA.",
        }

    def snapshot(self):
        with self.lock:
            self._scan()
            return self._snapshot()

    def prometheus(self):
        with self.lock:
            self._scan()
            lines = []

            def heading(name, kind, help_text):
                lines.extend([f"# HELP {name} {help_text}", f"# TYPE {name} {kind}"])

            heading("router_requests_total", "counter", "Terminal batch requests by model and outcome.")
            for version, model in sorted(self.models.items()):
                for outcome in ("success", "failure"):
                    lines.append(f"router_requests_total{{model_version={label(version)},outcome={label(outcome)}}} {model[outcome].count}")
            heading("router_predictions_total", "counter", "Logged paper predictions by model.")
            for version, model in sorted(self.models.items()):
                lines.append(f"router_predictions_total{{model_version={label(version)}}} {model['inputs'].count}")
            for name, key, description in (
                ("router_prediction_work_seconds", "success", "Successful request preprocessing, scoring and formatting duration; excludes logging and startup."),
                ("router_input_characters", "inputs", "Title plus abstract length in characters per predicted paper."),
            ):
                heading(name, "histogram", description)
                for version, model in sorted(self.models.items()):
                    hist = model[key]
                    for bound, count in zip(hist.bounds, accumulate(hist.bins)):
                        upper = "+Inf" if math.isinf(bound) else f"{bound:g}"
                        lines.append(f"{name}_bucket{{model_version={label(version)},le={label(upper)}}} {count}")
                    lines.append(f"{name}_sum{{model_version={label(version)}}} {hist.total:.17g}")
                    lines.append(f"{name}_count{{model_version={label(version)}}} {hist.count}")
            heading("router_last_success_timestamp_seconds", "gauge", "Last completed batch request time as Unix seconds.")
            for version, model in sorted(self.models.items()):
                lines.append(f"router_last_success_timestamp_seconds{{model_version={label(version)}}} {model['last_success']:.6f}")
            heading("router_log_parse_errors_total", "counter", "Invalid complete JSONL records skipped by the collector.")
            lines.append(f"router_log_parse_errors_total {self.parse_errors}")
            heading("router_log_files", "gauge", "Number of JSONL source files currently present.")
            lines.append(f"router_log_files {self.files}")
            return "\n".join(lines) + "\n"


def make_server(metrics, host="127.0.0.1", port=9108):
    dashboard = Path(__file__).with_name("monitoring.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                route = urlsplit(self.path).path
                if route == "/":
                    body, content_type = dashboard, "text/html; charset=utf-8"
                elif route == "/metrics":
                    body = metrics.prometheus().encode()
                    content_type = "text/plain; version=0.0.4; charset=utf-8"
                elif route in {"/api/metrics", "/healthz"}:
                    body = json.dumps(metrics.snapshot(), allow_nan=False).encode()
                    content_type = "application/json; charset=utf-8"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (OSError, ValueError):
                self.send_error(503, "Prediction logs are unavailable")

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", default="artifacts/operational-logs")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9108)
    args = parser.parse_args()
    metrics = LogMetrics(args.log_dir)
    metrics.snapshot()  # Fail before listening if the log directory is unavailable.
    server = make_server(metrics, args.host, args.port)
    print(f"Batch dashboard: http://{args.host}:{server.server_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
