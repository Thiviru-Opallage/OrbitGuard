import csv
from pathlib import Path

import numpy as np
import pytest

from orbitguard.alerts import AlertGrouper, DynamicThreshold
from orbitguard.checkpoint import Detector
from orbitguard.config import TrainingConfig
from orbitguard.data import catalog, load_split
from orbitguard.evaluation import evaluate
from orbitguard.preprocess import Normalizer, windows
from orbitguard.replay import Replay
from orbitguard.training import train_channel


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("telemetry")
    rng = np.random.default_rng(44)
    train = rng.normal(0, 0.2, (180, 3))
    test = rng.normal(0, 0.2, (80, 3))
    test[50:60, 0] += 4
    test[40, 2] = np.nan
    for split, array in (("train", train), ("test", test)):
        (root / split).mkdir()
        np.save(root / split / "X-1.npy", array)
    with (root / "labeled_anomalies.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["chan_id", "spacecraft", "anomaly_sequences", "num_values"])
        writer.writerow(["X-1", "SMAP", "[[50, 59]]", 80])
    output = root / "models"
    config = TrainingConfig(window=8, hidden=8, epochs=2, threads=1)
    report = train_channel(root, output, "X-1", config)
    return root, output, report


def test_missing_values_are_filled_causally():
    model = Normalizer.fit(np.array([[2.0, 0.0], [4.0, 0.0], [6.0, np.nan]]))
    data = np.array([[np.nan, np.nan], [8.0, 1.0], [np.nan, np.inf], [100.0, 4.0]])
    result = model.transform(data)
    np.testing.assert_array_equal(result[:3], model.transform(data[:3]))
    np.testing.assert_array_equal(result[0], [0.0, 0.0])
    np.testing.assert_array_equal(result[1], result[2])
    assert windows(result, 2).shape == (3, 2, 2)


def test_ingestion_and_path_validation(trained):
    root, _, _ = trained
    assert catalog(root)["X-1"].intervals == ((50, 59),)
    assert load_split(root, "X-1", "test").shape == (80, 3)
    with pytest.raises(ValueError, match="identifier"):
        load_split(root, "../outside", "test")


def test_threshold_never_uses_current_spike():
    threshold = DynamicThreshold(1.0, [0.5] * 8, 8)
    assert threshold.observe(100.0) == (1.0, 100.0)
    assert threshold.observe(0.3) == (1.0, 0.3)


def test_alert_confirmation_gap_and_latency():
    config = TrainingConfig(consecutive=2, merge_gap=1)
    ratios = np.array([0.5, 2.0, 3.0, 0.5, 2.0, 0.5, 0.5, 4.0])
    group = AlertGrouper(config)
    alerts = np.array([group.observe(index, ratio) for index, ratio in enumerate(ratios)])
    assert alerts.tolist() == [False, False, True, False, True, False, False, False]
    assert [(event.start, event.detected_at, event.end) for event in group.events] == [(1, 2, 4)]
    metrics = evaluate(ratios, alerts, group.events, ((1, 2), (4, 4)))
    assert metrics["matched_events"] == 1
    assert metrics["event_recall"] == 0.5
    assert metrics["point_precision"] == 1.0


def test_checkpoint_and_replay_are_prefix_invariant(trained):
    root, output, report = trained
    checkpoint = Detector.load(output / "X-1" / "detector.pt")
    assert checkpoint.version == report["model_version"]
    raw = load_split(root, "X-1", "test")
    for method in ("forecast", "autoencoder"):
        full = Replay(checkpoint, raw, method)
        prefix = Replay(checkpoint, raw[:43], method)
        for key in ("forecast", "reconstruction", "score", "threshold"):
            np.testing.assert_allclose(full.samples[key].iloc[:43], prefix.samples[key], atol=1e-6)
        assert full.samples.alert.iloc[:43].tolist() == prefix.samples.alert.tolist()
        assert list(full.release(0, 1))[0]["forecast"] is None
    contrib = full.contributions(40)
    assert contrib
    assert all(np.isfinite(item["share"]) for item in contrib)


def test_test_labels_do_not_change_checkpoint(trained, tmp_path: Path):
    root, output, report = trained
    original = Detector.load(output / "X-1" / "detector.pt")
    for split in ("train", "test"):
        (tmp_path / split).mkdir()
        raw = load_split(root, "X-1", split)
        np.save(tmp_path / split / "X-1.npy", raw + 40 if split == "test" else raw)
    (tmp_path / "labeled_anomalies.csv").write_text(
        "chan_id,spacecraft,anomaly_sequences,num_values\nX-1,SMAP,[],80\n",
        encoding="utf-8",
    )
    train_channel(tmp_path, tmp_path / "models", "X-1", TrainingConfig(**report["settings"]))
    changed = Detector.load(tmp_path / "models" / "X-1" / "detector.pt")
    assert changed.normalizer.state() == original.normalizer.state()
    assert changed.calibration == original.calibration


def test_api_inference_and_monitoring(trained):
    from fastapi.testclient import TestClient

    from orbitguard.api import create_app

    root, output, _ = trained
    client = TestClient(create_app(root, output))
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/v1/channels").json()[0]["channel"] == "X-1"
    page = client.get("/v1/replay/X-1", params={"offset": 7, "limit": 2}).json()
    assert page["next_offset"] == 9
    assert page["samples"][0]["score"] is None
    assert isinstance(page["samples"][1]["score"], float)
    assert client.get("/v1/events").status_code == 503
    inputs = [[0.0, None, 0.0]] * 12
    assert client.post("/v1/inference", json={"channel": "X-1", "observations": inputs}).is_success
    invalid = client.post("/v1/inference", json={"channel": "X-1", "observations": [[0.0]] * 12})
    assert invalid.status_code == 422


def test_streamlit_replay_and_model_evaluation(trained, monkeypatch):
    from streamlit.testing.v1 import AppTest

    root, output, _ = trained
    monkeypatch.setenv("ORBITGUARD_DATA", str(root))
    monkeypatch.setenv("ORBITGUARD_ARTIFACTS", str(output))
    dashboard_path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    app = AppTest.from_file(dashboard_path).run(timeout=25)
    assert not app.exception
    assert any(header.value == "Telemetry trace" for header in app.subheader)
    app.sidebar.radio[0].set_value("Model evaluation").run(timeout=25)
    assert not app.exception
    assert app.subheader[0].value == "Held-out benchmark"
