import os
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import psycopg
import torch
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, FiniteFloat

from orbitguard.checkpoint import Detector
from orbitguard.data import catalog, validate_channel
from orbitguard.replay import Replay
from orbitguard.storage import EventStore

Method = Literal["forecast", "autoencoder"]
ChannelName = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")]


class InferenceRequest(BaseModel):
    channel: ChannelName
    method: Method = "forecast"
    observations: list[list[FiniteFloat | None]] = Field(min_length=1, max_length=2048)


def create_app(data: Path, artifacts: Path, dsn: str | None = None) -> FastAPI:
    app = FastAPI(title="OrbitGuard", version="1.0.0")
    torch.set_num_threads(int(os.getenv("ORBITGUARD_TORCH_THREADS", "2")))
    store = EventStore(dsn) if dsn else None

    @lru_cache(maxsize=8)
    def read_detector(name: str, modified: int):
        return Detector.load(artifacts / name / "detector.pt")

    def detector_for(name: str):
        try:
            path = artifacts / validate_channel(name) / "detector.pt"
            detector = read_detector(name, path.stat().st_mtime_ns)
            if detector.channel != name:
                raise RuntimeError("Checkpoint channel metadata mismatch")
            return detector
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail="Channel checkpoint unavailable") from exc

    @lru_cache(maxsize=6)
    def read_replay(channel: str, method: Method, model_version: str, data_modified: int):
        return Replay.from_files(data, artifacts, channel, method)

    def replay_for(channel: str, method: Method):
        detector = detector_for(channel)
        try:
            modified = (data / "test" / f"{channel}.npy").stat().st_mtime_ns
            return read_replay(channel, method, detector.version, modified)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Replay telemetry unavailable") from exc

    def database():
        if store is None:
            raise HTTPException(status_code=503, detail="Event storage is unavailable")
        return store

    @app.get("/health")
    def health():
        return {"status": "ok", "event_storage_configured": store is not None}

    @app.get("/v1/channels")
    def channels():
        try:
            entries = catalog(data)
        except FileNotFoundError:
            return []
        return [
            {"channel": entry.name, "mission": entry.mission, "test_samples": entry.length}
            for entry in entries.values()
            if (artifacts / entry.name / "detector.pt").is_file()
            and (data / "test" / f"{entry.name}.npy").is_file()
        ]

    @app.post("/v1/inference")
    def inference(request: InferenceRequest):
        detector = detector_for(request.channel)
        width = len(detector.normalizer.center)
        if any(len(row) != width for row in request.observations):
            raise HTTPException(status_code=422, detail=f"Expected {width} features per sample")
        if len(request.observations) <= detector.config.window:
            raise HTTPException(
                status_code=422,
                detail=f"Supply more than {detector.config.window} observations",
            )
        try:
            replay = Replay(detector, np.asarray(request.observations, dtype=float), request.method)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "model_version": detector.version,
            "samples": list(replay.release(0, len(replay.samples))),
            "events": [asdict(event) for event in replay.events],
            "last_sample_contributors": replay.contributions(len(replay.samples) - 1),
        }

    @app.get("/v1/replay/{channel}")
    def replay_samples(
        channel: ChannelName,
        method: Method = "forecast",
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    ):
        replay = replay_for(channel, method)
        stop = min(offset + limit, len(replay.samples))
        if offset >= len(replay.samples):
            return {"model_version": replay.detector.version, "samples": [], "next_offset": None}
        return {
            "model_version": replay.detector.version,
            "samples": list(replay.release(offset, stop)),
            "next_offset": stop if stop < len(replay.samples) else None,
        }

    @app.post("/v1/replay/{channel}/events")
    def record_replay(channel: ChannelName, method: Method = "forecast"):
        db = database()
        replay = replay_for(channel, method)
        try:
            count = db.save(replay)
        except psycopg.Error as exc:
            raise HTTPException(status_code=503, detail="Event storage is unavailable") from exc
        return {"model_version": replay.detector.version, "persisted_events": count}

    @app.get("/v1/events")
    def events(
        channel: ChannelName | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        try:
            return database().list(channel, limit, offset)
        except psycopg.Error as exc:
            raise HTTPException(status_code=503, detail="Event storage is unavailable") from exc

    return app


app = create_app(
    Path(os.getenv("ORBITGUARD_DATA", "data/telemanom")),
    Path(os.getenv("ORBITGUARD_ARTIFACTS", "artifacts")),
    os.getenv("ORBITGUARD_DB_DSN"),
)
