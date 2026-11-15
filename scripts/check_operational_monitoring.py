"""Deploy the local batch monitor and verify a container prediction appears live."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="research-assistant:0.2.0")
    parser.add_argument("--input", default="artifacts/container-check-input.json")
    parser.add_argument("--output", default="docs/results/router-prometheus-grafana-check.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / args.output
    if output.exists():
        parser.error(f"Preserving existing evidence: {output}; choose another --output path.")
    logs = root / "artifacts/operational-logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "container-checks").mkdir(exist_ok=True)
    run = root / "artifacts/operational-container-check" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run.mkdir(parents=True)
    subprocess.run(["sudo", "-v"], check=True)
    docker = ["sudo", "-n", "docker"]
    compose = docker + ["compose", "-f", "compose.monitoring.yaml"]
    print("Building and starting the exporter, Prometheus and Grafana…", flush=True)
    subprocess.run(compose + ["up", "-d", "--build"], cwd=root, check=True)
    base = "http://127.0.0.1:9108"
    prometheus = "http://127.0.0.1:9090"
    grafana = "http://127.0.0.1:3000"

    def get_json(url):
        with urlopen(url, timeout=5) as response:
            return json.load(response)

    def wait_for(check, description):
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                result = check()
                if result:
                    return result
            except (OSError, ValueError, KeyError):
                pass
            time.sleep(0.5)
        raise RuntimeError("Timed out waiting for " + description)

    def query(expression, origin=prometheus):
        result = get_json(origin + "/api/v1/query?" + urlencode({"query": expression}))
        assert result["status"] == "success", result
        return result["data"]["result"]

    def value(expression, origin=prometheus):
        result = query(expression, origin)
        return float(result[0]["value"][1]) if len(result) == 1 else None

    def target_up():
        targets = get_json(prometheus + "/api/v1/targets")["data"]["activeTargets"]
        return any(t["labels"].get("job") == "research-router" and t["health"] == "up"
                   and not t.get("lastError") for t in targets)

    def snapshot():
        with urlopen(base + "/api/metrics", timeout=5) as response:
            return json.load(response)

    def ready():
        for _ in range(80):
            try:
                return snapshot()
            except OSError:
                time.sleep(0.25)
        raise RuntimeError("The monitoring endpoint did not become ready.")

    before = ready()
    wait_for(target_up, "Prometheus to scrape the exporter")
    wait_for(lambda: get_json(grafana + "/api/health").get("database") == "ok", "Grafana")
    dashboard = wait_for(
        lambda: get_json(grafana + "/api/dashboards/uid/research-router"),
        "the provisioned research-router dashboard",
    )
    assert dashboard["dashboard"]["title"] == "Research assistant · Batch routing"
    wait_for(lambda: (value('count_over_time(up{job="research-router"}[1m])') or 0) >= 2,
             "two initial Prometheus scrapes")
    input_text = (root / args.input).read_text(encoding="utf-8")
    papers = json.loads(input_text)
    assert papers, "The workload must contain at least one paper."
    log_name = run.name + ".jsonl"
    prediction_image = json.loads(subprocess.run(
        docker + ["image", "inspect", args.image], capture_output=True, text=True, check=True,
    ).stdout)[0]
    container = subprocess.run(
        docker + ["run", "--rm", "-i", "--user", f"{os.getuid()}:{os.getgid()}",
                  "--mount", f"type=bind,src={logs},dst=/logs",
                  prediction_image["Id"], "--log-file", "/logs/container-checks/" + log_name],
        input=input_text, capture_output=True, text=True, check=True,
    )
    host = subprocess.run(
        [sys.executable, "-m", "research_assistant.predict"], cwd=root,
        input=input_text, capture_output=True, text=True, check=True,
    )
    assert json.loads(container.stdout) == json.loads(host.stdout), "Host/container predictions differ."
    records = [json.loads(line) for line in (logs / "container-checks" / log_name).read_text().splitlines()]
    model_version = "sha256:" + hashlib.sha256((root / "artifacts/router.joblib").read_bytes()).hexdigest()
    assert all(record["model_version"] == model_version for record in records)
    assert sum(record["event"] == "prediction" for record in records) == len(papers)
    assert sum(record["event"] == "request_completed" for record in records) == 1
    after = snapshot()
    assert after["completed_requests"] == before["completed_requests"] + 1
    assert after["predicted_papers"] == before["predicted_papers"] + len(papers)
    assert after["failed_requests"] == before["failed_requests"]
    assert after["invalid_log_records"] == 0
    with urlopen(base + "/metrics", timeout=5) as response:
        assert "version=0.0.4" in response.headers["Content-Type"]
        exposition = response.read().decode()
    assert "router_requests_total" in exposition
    assert "router_prediction_work_seconds_bucket" in exposition
    assert "router_input_characters_bucket" in exposition
    (run / "metrics.prom").write_text(exposition)
    (run / "host-predictions.json").write_text(host.stdout)
    (run / "container-predictions.json").write_text(container.stdout)
    print("Sending the real weekly batch load while Prometheus and Grafana are running…", flush=True)
    benchmark = subprocess.run(
        [sys.executable, "-m", "research_assistant.benchmark", "--batch-size", "128", "--repeats", "5",
         "--output-dir", str(logs)], cwd=root, capture_output=True, text=True, check=True,
    )
    (run / "benchmark.stdout").write_text(benchmark.stdout)
    batch_report = json.loads(benchmark.stdout)
    after_load = snapshot()
    assert after_load["completed_requests"] == after["completed_requests"] + batch_report["completed_requests"]
    assert after_load["predicted_papers"] == after["predicted_papers"] + batch_report["logged_predictions"]
    assert after_load["failed_requests"] == after["failed_requests"]
    assert batch_report["failed_requests"] == 0
    assert after_load["invalid_log_records"] == 0
    request_query = 'sum(router_requests_total{outcome="success"})'
    paper_query = 'sum(router_predictions_total)'
    wait_for(lambda: value(request_query) == after_load["completed_requests"], "scraped request totals")
    wait_for(lambda: value(paper_query) == after_load["predicted_papers"], "scraped paper totals")
    proxy = grafana + "/api/datasources/proxy/uid/prometheus"
    assert value(request_query, proxy) == value(request_query)
    panel_queries = []
    for panel in dashboard["dashboard"]["panels"]:
        for target in panel.get("targets", []):
            expression = target["expr"]
            result = query(expression, proxy)
            assert result, "Grafana panel has no data: " + panel["title"]
            assert all(math.isfinite(float(row["value"][1])) for row in result)
            panel_queries.append({"panel": panel["title"], "expression": expression, "series": len(result)})
    (run / "grafana-panel-queries.json").write_text(json.dumps(panel_queries, indent=2) + "\n")
    print("Checking recovery after restarting all three monitoring services…", flush=True)
    subprocess.run(compose + ["restart", "monitor", "prometheus", "grafana"], cwd=root, check=True)
    recovered = ready()
    for key in ["completed_requests", "predicted_papers", "failed_requests", "invalid_log_records"]:
        assert recovered[key] == after_load[key], "Recovered metrics differ: " + key
    wait_for(target_up, "the restarted Prometheus scrape target")
    wait_for(lambda: get_json(grafana + "/api/health").get("database") == "ok", "restarted Grafana")
    wait_for(lambda: value(request_query) == recovered["completed_requests"], "recovered Prometheus totals")
    wait_for(lambda: value(request_query, proxy) == recovered["completed_requests"], "the recovered Grafana data source")
    monitor_id = subprocess.run(compose + ["ps", "-q", "monitor"], cwd=root,
                                capture_output=True, text=True, check=True).stdout.strip()
    container_info = json.loads(subprocess.run(docker + ["inspect", monitor_id],
                                              capture_output=True, text=True, check=True).stdout)[0]
    monitor_image = json.loads(subprocess.run(docker + ["image", "inspect", container_info["Image"]],
                                             capture_output=True, text=True, check=True).stdout)[0]
    code = (
        "import hashlib,json,pathlib; "
        "print(json.dumps({n:hashlib.sha256(pathlib.Path('/app',n).read_bytes()).hexdigest() "
        "for n in ['monitoring.py','monitoring.html']}))"
    )
    actual_hashes = json.loads(subprocess.run(compose + ["exec", "-T", "monitor", "python", "-c", code],
                                            cwd=root, capture_output=True, text=True, check=True).stdout)
    for name, digest in actual_hashes.items():
        assert digest == hashlib.sha256((root / "src/research_assistant" / name).read_bytes()).hexdigest()
    stack_images = {}
    for service in ["prometheus", "grafana"]:
        service_id = subprocess.run(compose + ["ps", "-q", service], cwd=root,
                                    capture_output=True, text=True, check=True).stdout.strip()
        service_info = json.loads(subprocess.run(docker + ["inspect", service_id],
                                                 capture_output=True, text=True, check=True).stdout)[0]
        service_image = json.loads(subprocess.run(docker + ["image", "inspect", service_info["Image"]],
                                                  capture_output=True, text=True, check=True).stdout)[0]
        stack_images[service] = {"image_id": service_image["Id"], "size_bytes": service_image["Size"]}
    report = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "dashboard_url_wsl": grafana + "/d/research-router", "prometheus_url_wsl": prometheus,
        "metrics_url_wsl": base + "/metrics",
        "prediction_image": {"tag": args.image, "id": prediction_image["Id"]},
        "monitoring_image": {"id": monitor_image["Id"], "size_bytes": monitor_image["Size"],
                             "user": monitor_image["Config"]["User"]},
        "monitor_source_sha256": actual_hashes, "model_version": model_version,
        "stack_images": stack_images,
        "before": {k: before[k] for k in ["completed_requests", "predicted_papers", "failed_requests"]},
        "after": {k: after[k] for k in ["completed_requests", "predicted_papers", "failed_requests"]},
        "after_real_load": {k: after_load[k] for k in ["completed_requests", "predicted_papers", "failed_requests"]},
        "real_week_batch_summary": batch_report,
        "new_container_predictions": len(papers), "returned_predictions_match_host": True,
        "metrics_endpoint_checked": True, "input_and_duration_histograms_checked": True,
        "container_restart_preserved_totals": True, "invalid_log_records": 0,
        "prometheus_target_up": True, "prometheus_totals_match_exporter": True,
        "grafana_dashboard_provisioned": True, "grafana_datasource_query_verified": True,
        "grafana_panel_queries_checked": panel_queries,
        "raw_outputs": str(run),
        "timing_scope": "This is a live metrics/deployment check. Use the separate real-week batch report for measured throughput; request prediction time excludes model loading and log writing.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Saved: {output}\nGrafana dashboard: {grafana}/d/research-router")


if __name__ == "__main__":
    main()
