# Monitoring

Prometheus reads the metrics that Triton publishes on port 8002, and Grafana shows them on one page.

```bash
python mlops/pipeline.py monitor
```

Then open <http://localhost:3000>. No login is needed to look. Prometheus is at <http://localhost:9090>. Both ports are open to this machine only.

![The dashboard during runs over nuScenes-mini, with a few requests sent at the same time in each run](dashboard.png)

| Panel | Metric | Note |
| --- | --- | --- |
| Server, Uptime | `up` | Down is expected while the pipeline trains or evaluates a model, because the GPU holds one model at a time. |
| Model, By model version | label `model_version` | The MLflow version. Triton does not know it, so `pipeline.py` writes it to `work_dirs/monitoring/triton.json` at each deployment, and Prometheus adds it to every metric. |
| Requests, Failed requests, Requests per minute | `nv_inference_request_success`, `nv_inference_request_failure` | Totals are estimated from samples: 81 requests showed as 83. |
| Average request time | `nv_inference_request_duration_us` | Measured inside Triton. |
| Request time | the same, and `nv_inference_request_summary_us` | Average, p95 and p99. Triton computes the percentiles over the last minute, about 110 requests at most, so p99 is close to the slowest one. With few requests the slowest may not show: a slow first request after a start did not. |
| GPU and CPU use, Memory in use | `nv_gpu_*`, `nv_cpu_*` | Sampled every 10 s. |
| Waiting requests | `nv_inference_pending_request_count` | Requests queued before the model. |

## Alerts

The rules are in [prometheus/alerts.yml](prometheus/alerts.yml), with tests in `alerts.test.yml`:

- `TritonDown`: no answer for 2 minutes.
- `RequestsFailing`: at least one failed request in the last 5 minutes.
- `SlowRequests`: more than 1 s per request on average, for 5 minutes, with at least 20 requests in the last 5 minutes. Normal is about 0.55 s.

They only show on the dashboard. Nothing sends a message; that would need Alertmanager and a mail or Teams address.

## Good to know

- p95 and p99 need `--metrics-config summary_latencies=true`, which is in the `CMD` of `deploy/triton/Dockerfile`. With an older image only the average shows; rebuild it and deploy again.
- Data is kept for 30 days, up to 2 GB, in the Docker volume `bevfusion-monitoring_prometheus`.
- Triton must be started by `pipeline.py deploy` for the version to be known. Otherwise the dashboard shows `vunknown`.
- The dashboard is a file, [grafana/dashboards/triton.json](grafana/dashboards/triton.json). To change it, log in (admin / admin, or set `GRAFANA_ADMIN_PASSWORD` before the first start), edit, export the JSON and replace the file.
- Stop with `docker compose -f deploy/monitoring/docker-compose.yml down`. The data stays unless you add `-v`.
