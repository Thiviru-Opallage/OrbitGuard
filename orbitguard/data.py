import ast
import csv
import re
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

MIRROR = "https://huggingface.co/datasets/appleparan/telemanom/resolve/main"
LABELS = "https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv"
CHANNEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}")


@dataclass(frozen=True)
class Channel:
    name: str
    mission: str
    intervals: tuple[tuple[int, int], ...]
    length: int


def catalog(root: Path) -> dict[str, Channel]:
    with (root / "labeled_anomalies.csv").open(newline="", encoding="utf-8-sig") as handle:
        channels = {}
        for row in csv.DictReader(handle):
            name = row["chan_id"]
            length = int(row["num_values"])
            mission = row["spacecraft"]
            if not CHANNEL.fullmatch(name) or mission not in {"SMAP", "MSL"} or length < 1:
                raise ValueError(f"Invalid channel metadata: {name}")
            parsed = ast.literal_eval(row["anomaly_sequences"])
            intervals = tuple((start, end) for start, end in parsed)
            if any(
                type(start) is not int or type(end) is not int or not 0 <= start <= end < length
                for start, end in intervals
            ):
                raise ValueError(f"Invalid anomaly interval for {name}")
            if name in channels:
                previous = channels[name]
                if (previous.mission, previous.length) != (mission, length):
                    raise ValueError(f"Conflicting channel metadata: {name}")
                intervals = previous.intervals + intervals
            merged: list[tuple[int, int]] = []
            for start, end in sorted(intervals):
                if merged and start <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
                else:
                    merged.append((start, end))
            channels[name] = Channel(name, mission, tuple(merged), length)
        return channels


def validate_channel(name: str) -> str:
    if not CHANNEL.fullmatch(name):
        raise ValueError("Invalid channel identifier")
    return name


def load_split(root: Path, name: str, split: str) -> np.ndarray:
    if split not in {"train", "test"}:
        raise ValueError("Split must be train or test")
    path = root / split / f"{validate_channel(name)}.npy"
    values = np.load(path, allow_pickle=False)
    if values.ndim != 2 or min(values.shape) < 1 or values.dtype.kind not in "fiu":
        raise ValueError(f"Expected a numeric [samples, features] array at {path}")
    return values.astype(np.float64)


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "OrbitGuard/1.0"})
        with urllib.request.urlopen(request, timeout=60) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def fetch(root: Path, selected: list[str], archive: Path | None = None) -> None:
    labels = root / "labeled_anomalies.csv"
    if not labels.exists():
        download(LABELS, labels)
    channels = catalog(root)
    wanted = set(selected or channels)
    unknown = wanted - channels.keys()
    if unknown:
        raise ValueError(f"Unknown channels: {', '.join(sorted(unknown))}")
    if archive is None:
        for name in sorted(wanted):
            for split in ("train", "test"):
                target = root / split / f"{name}.npy"
                if not target.exists():
                    download(f"{MIRROR}/data/data/{split}/{name}.npy", target)
    else:
        # Map only expected arrays to controlled paths. Ignore archive member paths otherwise.
        with zipfile.ZipFile(archive) as bundle:
            members = {}
            for filename in bundle.namelist():
                parts = PurePosixPath(filename).parts
                if len(parts) >= 2 and parts[-2] in {"train", "test"}:
                    members[parts[-2:]] = filename
            for name in sorted(wanted):
                for split in ("train", "test"):
                    target = root / split / f"{name}.npy"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    member = members.get((split, target.name))
                    if member is None:
                        raise ValueError(f"Missing {split} array for {name} in archive")
                    temporary = target.with_suffix(".part")
                    try:
                        with bundle.open(member) as source, temporary.open("wb") as sink:
                            shutil.copyfileobj(source, sink)
                        temporary.replace(target)
                    finally:
                        temporary.unlink(missing_ok=True)
    for name in wanted:
        train = load_split(root, name, "train")
        test = load_split(root, name, "test")
        if train.shape[1] != test.shape[1] or len(test) != channels[name].length:
            raise ValueError(f"Array dimensions disagree with source metadata for {name}")
