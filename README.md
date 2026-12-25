# OrbitGuard

OrbitGuard is an experimental spacecraft telemetry monitor for NASA's Soil Moisture Active Passive satellite (SMAP) and the Mars Science Laboratory Curiosity rover (MSL). It uses PyTorch to forecast the next telemetry value and reconstruct recent multivariate observations, then groups sustained deviations into alerts.

**Research software. OrbitGuard is not flight-certified mission control software.**

![OrbitGuard dashboard displaying a historical SMAP telemetry trace with grouped alerts and feature-level evidence](docs/mission-monitor.webp)

## Run the mission monitor

Use Python 3.11–3.14 and run these commands from the repository root. The bundled models cover SMAP channel P-1 and MSL channel M-1.

```bash
python -m venv .venv
# Activate the environment (.venv/Scripts/Activate.ps1 on Windows, source .venv/bin/activate on Unix).
python -m pip install --upgrade pip
python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[dev]"
orbitguard fetch --channels P-1 M-1
python -m streamlit run dashboard/app.py
```

Open [the local dashboard](http://localhost:8501). Select a mission, channel, and alert model, then start playback or jump to a sample. Toggle expert annotations to compare detections with the benchmark intervals. The **Model evaluation** workspace shows the five-method comparison and offers the report as JSON.

## Train and evaluate

```bash
orbitguard train --channels P-1 M-1 --config configs/default.json
```

The command writes each neural checkpoint and its evaluation to `artifacts/<channel>/`. The dashboard prefers `artifacts/` when present. To pair generated checkpoints with FastAPI, start the API with `ORBITGUARD_ARTIFACTS=artifacts`. To use the bundled checkpoints, set it to `checkpoints`.

Use `orbitguard fetch` without a channel list to retrieve all annotated channels. For offline array import, pass `--archive PATH` to use the Telemanom-format archive documented by the upstream project. The labels CSV must already exist in `data/telemanom/` or it will be downloaded. Most users should start with the two bundled channels.

See the [benchmark methodology](docs/methodology.md) and the machine-readable reports in [checkpoints](checkpoints).

## Run the services with Docker

First download the telemetry arrays using the quick start above. Copy `.env.example` to `.env` and set a URL-safe local database password.

```bash
docker compose up --build -d
```

- [Streamlit monitor](http://localhost:8501)
- [FastAPI OpenAPI documentation](http://localhost:8000/docs)
- [MLflow experiments and model registry](http://localhost:5000)

Compose binds these services to the loopback interface, initializes PostgreSQL, and retains the database and MLflow artifacts in named volumes. The [operations guide](docs/operations.md) covers inference input, replay pagination, event persistence, experiment tracking, and deployment boundaries.

## Verify

```bash
ruff check .
ruff format --check .
python -m pytest -q
```

The automated suite includes synthetic leakage checks, alert grouping, interval scoring, checkpoint reload, causal replay, API requests, and Streamlit interactions. Synthetic fixtures keep the tests independent of telemetry download availability. The included NASA reports were generated separately from the original-format public arrays.

## Data and attribution

NASA Telemanom is based on Hundman et al., *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding*, KDD 2018. The project consumes the original-format arrays from a public mirror and the expert annotations from the upstream repository. The release excludes the telemetry arrays. Source data uses anonymized sample indices and was already scaled upstream using test-set extrema. [Telemanom repository](https://github.com/khundman/telemanom) · [Original paper](https://arxiv.org/abs/1802.04431) · [Array mirror](https://huggingface.co/datasets/appleparan/telemanom)

