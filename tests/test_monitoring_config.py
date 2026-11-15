import json
from pathlib import Path
import re

import yaml

from research_assistant.monitoring import LogMetrics


ROOT = Path(__file__).resolve().parents[1]


def test_prometheus_and_grafana_provisioning_connect_the_compose_services():
    compose = yaml.safe_load((ROOT / "compose.monitoring.yaml").read_text())
    prometheus = yaml.safe_load((ROOT / "monitoring/prometheus.yml").read_text())
    target = prometheus["scrape_configs"][0]["static_configs"][0]["targets"][0]
    service, port = target.split(":")
    assert service in compose["services"]
    assert port == "9108"
    source = yaml.safe_load((ROOT / "monitoring/grafana/provisioning/datasources/prometheus.yaml").read_text())["datasources"][0]
    assert source["url"] == "http://prometheus:9090"
    assert "prometheus" in compose["services"]
    dashboard_path = compose["services"]["grafana"]["environment"]["GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH"]
    assert (ROOT / "monitoring/grafana/dashboards" / Path(dashboard_path).name).is_file()


def test_every_grafana_query_uses_metrics_that_the_exporter_produces(tmp_path):
    events = [
        {"event": "prediction", "model_version": "sha256:example", "request_id": "r1",
         "paper_index_in_request": 0, "input_characters": 136},
        {"event": "request_completed", "model_version": "sha256:example", "request_id": "r1",
         "paper_count": 1, "prediction_seconds": 0.03, "timestamp_utc": "2026-11-15T18:00:00+00:00"},
    ]
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    text = LogMetrics(tmp_path).prometheus()
    exposed = {line.split("{", 1)[0].split()[0] for line in text.splitlines() if not line.startswith("#")}
    dashboard = json.loads((ROOT / "monitoring/grafana/dashboards/research-router.json").read_text())
    source = yaml.safe_load((ROOT / "monitoring/grafana/provisioning/datasources/prometheus.yaml").read_text())["datasources"][0]
    queries = []
    for panel in dashboard["panels"]:
        for target in panel.get("targets", []):
            assert target["datasource"]["uid"] == source["uid"]
            references = set(re.findall(r"\brouter_[a-z0-9_]+\b", target["expr"]))
            assert references and references <= exposed, panel["title"]
            queries.append(target["expr"])
    assert len(queries) >= 7
