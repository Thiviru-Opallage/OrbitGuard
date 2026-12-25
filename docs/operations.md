# OrbitGuard operations

## Local API

The API accepts an explicit checkpoint directory through the environment. In PowerShell:

```powershell
$env:ORBITGUARD_ARTIFACTS = "checkpoints"
python -m uvicorn orbitguard.api:app
```

| Endpoint | Behavior |
| --- | --- |
| `GET /health` | Process liveness and event storage configuration |
| `GET /v1/channels` | Available models with archived telemetry |
| `POST /v1/inference` | Scores a bounded, ordered multivariate batch with the selected model |
| `GET /v1/replay/{channel}` | Returns a page of historical observations and sequential scores |
| `POST /v1/replay/{channel}/events` | Runs the selected method over the complete archive and upserts its grouped events |
| `GET /v1/events` | Lists persisted events, with optional channel filter and pagination |

Inference expects a channel identifier, optional method (`forecast` or `autoencoder`), and `observations` in original Telemanom feature order. Supply more observations than the model window and at most 2,048 rows. Use JSON null for a missing value. Each request starts a new bounded sequence from the validation calibration. Replay pagination instead preserves detector history across pages. Sample indices are zero-based, and unavailable scores serialize as null.

For example, to persist and retrieve P-1 forecast events after Compose startup:

```bash
curl -X POST "http://localhost:8000/v1/replay/P-1/events?method=forecast"
curl "http://localhost:8000/v1/events?channel=P-1&limit=25"
```

PostgreSQL event identity consists of the channel, model version, detection method, and event start index. Replaying the same checkpoint and archive upserts the same records. For a separately provisioned database, set `ORBITGUARD_DB_DSN` and run `orbitguard init-db`.

## MLflow

Start the Compose stack and set `MLFLOW_TRACKING_URI` to `http://localhost:5000` in your training shell. Train as usual. Each channel run logs its configuration, model version, metrics, checkpoint, and benchmark report. MLflow registers the neural checkpoint artifact under `orbitguard-<channel>`. To deploy a selected model version, download its `detector.pt` artifact into the channel directory of the configured checkpoint root. The evaluation JSON is available from the run referenced by that version.

## Operational boundaries

This is a single-host research deployment. The Compose endpoints are local by default. An organization exposing them on a network should provide authenticated ingress, TLS, request size and rate limits, secrets management, backups, alert retention, and resource sizing. Work with trusted checkpoints and vetted Telemanom archives. Numeric severity expresses distance from the model threshold, with model error and telemetry gaps both possible during ordinary operations.

