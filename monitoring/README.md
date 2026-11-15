# RD1 item 4 — Prometheus and Grafana monitoring

I use the Session 4 monitoring pattern: **prediction logs → metrics exporter → Prometheus → Grafana**. I adapted the lecturer's supplied Compose configuration, data-source provisioning and Model Service dashboard to the research router's metric names and input units. I use Grafana for the report dashboard.

The router is a short-lived batch process. I retain its prediction logs after it exits and run the exporter separately, so Prometheus can still scrape the observations between jobs. Prometheus scrapes every five seconds and stores its time series in a named volume. Grafana queries Prometheus; it does not read the JSONL logs directly.

## What I measure

| Signal | Exported metric | Grafana presentation |
|---|---|---|
| Successful/failed batch calls | `router_requests_total` | Completed and failed request counts; scraped request rate |
| Paper predictions | `router_predictions_total` | Total logged predictions |
| Prediction work | `router_prediction_work_seconds` histogram | Mean successful batch-call duration |
| Input feature | `router_input_characters` histogram | Mean and bucket-estimated median title-plus-abstract length; cumulative buckets |
| Most recent successful request | `router_last_success_timestamp_seconds` | Last completed request time |
| Malformed log records | `router_log_parse_errors_total` | Verification check and queryable collector metric |

I distinguish batch calls from papers: a single request can contain many papers. Replaying the same week counts as repeated prediction work, not additional unique papers. My cumulative input buckets overlap; each gives the count at or below its upper limit.

The prediction-work duration includes preprocessing, scoring and threshold formatting. It excludes model loading, input reading, log writing and container startup. I use the separate real-week replay timer for batch throughput, including prediction-log writing. I do not interpret Grafana's scraped request rate or batch-duration graph as online p95 or as full-pipeline ingestion/indexing performance.

## How I start and verify the stack

From `/home/jaked/ari3217/research-assistant`, I run:

```bash
.venv/bin/python scripts/check_operational_monitoring.py
```

The check requests my normal `sudo` authentication. It starts the exporter, Prometheus and Grafana, verifies Prometheus target health and Grafana's provisioned data source/dashboard, sends a container prediction, then runs the real weekly batch workload. I check the counter changes through both Prometheus and Grafana's data-source proxy, evaluate the dashboard panel queries, and restart all three monitoring services to check recovery. The report is written only after the checks pass, at `docs/results/router-prometheus-grafana-check.json`.

I open these URLs inside WSL:

- Grafana dashboard: `http://127.0.0.1:3000/d/research-router`
- Prometheus: `http://127.0.0.1:9090`
- Exporter metrics: `http://127.0.0.1:9108/metrics`

From my Mac, I forward port 3000 through VS Code's Ports panel before opening Grafana in the Mac browser. The Docker host ports are bound to loopback. I use a local read-only anonymous Grafana Viewer, rather than the lecturer example's anonymous Admin role. Prometheus and Grafana use the lecturer-supplied versions, pinned to verified Linux/AMD64 image digests for this WSL host.

## How I send more work

I retain logs from a CLI batch with:

```bash
mkdir -p artifacts/operational-logs
.venv/bin/python -m research_assistant.predict --log-file artifacts/operational-logs/router.jsonl < artifacts/container-check-input.json
```

I run another measured week with:

```bash
.venv/bin/python -m research_assistant.benchmark --batch-size 128 --repeats 5 --output-dir artifacts/operational-logs
```

The next scrape records the changed counters. Short jobs can finish between scrapes, so I use the benchmark's own wall timer for throughput. Grafana's rate is an average between scrape observations.

I stop the services without deleting their named volumes or the host logs with:

```bash
sudo docker compose -f compose.monitoring.yaml down
```

## Persistence and limits

I keep append-only prediction logs so the exporter can rebuild totals after a restart. It waits for incomplete lines, deduplicates events by model/request/index, and handles file rotation. Long-term retention/compaction remains a deployment concern because deduplication identities are kept in memory. Prometheus keeps its collected history in `prometheus-data`; Grafana uses `grafana-data`, with its data source and dashboard provisioned from files.

The exporter retains a small diagnostic preview and JSON endpoint used during development. Those are not the Grafana dashboard or the primary report evidence. I only mark the Prometheus/Grafana deployment check complete when its report has been generated successfully. This stack does not add a prediction database or an online prediction SLA.

Source provenance is recorded in `monitoring/source-provenance.json`. References: [Grafana provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/) and [Prometheus HTTP API](https://prometheus.io/docs/prometheus/latest/querying/api/).
