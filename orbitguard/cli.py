import argparse
import json
import os
from pathlib import Path

from orbitguard.config import TrainingConfig
from orbitguard.data import catalog, fetch


def main():
    parser = argparse.ArgumentParser(prog="orbitguard")
    parser.add_argument("--data", type=Path, default=Path(os.getenv("ORBITGUARD_DATA", "data/telemanom")))
    parser.add_argument("--artifacts", type=Path, default=Path(os.getenv("ORBITGUARD_ARTIFACTS", "artifacts")))
    commands = parser.add_subparsers(dest="command", required=True)
    source = commands.add_parser("fetch", help="Download telemetry and public annotations")
    source.add_argument("--channels", nargs="+")
    source.add_argument("--archive", type=Path)
    train = commands.add_parser("train", help="Fit, calibrate and benchmark channel detectors")
    train.add_argument("--channels", nargs="+")
    train.add_argument("--config", type=Path)
    train.add_argument("--epochs", type=int)
    commands.add_parser("init-db", help="Create the PostgreSQL event schema")
    args = parser.parse_args()

    if args.command == "fetch":
        fetch(args.data, args.channels, args.archive)
    elif args.command == "train":
        from orbitguard.training import train_channel

        overrides = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
        if args.epochs is not None:
            overrides["epochs"] = args.epochs
        config = TrainingConfig(**overrides)
        channels = args.channels or sorted(path.stem for path in (args.data / "train").glob("*.npy"))
        if not channels:
            parser.error("No telemetry found. Use orbitguard fetch first.")
        known = catalog(args.data)
        for channel in channels:
            if channel not in known:
                parser.error(f"Unknown Telemanom channel {channel}")
            report = train_channel(args.data, args.artifacts, channel, config)
            for method, metrics in report["metrics"].items():
                print(
                    f"{channel:<6} {method:<18} "
                    f"point F1 {metrics['point_f1']:.3f}   event F1 {metrics['event_f1']:.3f}",
                    flush=True,
                )
    else:
        from orbitguard.storage import EventStore

        dsn = os.getenv("ORBITGUARD_DB_DSN")
        if not dsn:
            parser.error("Set ORBITGUARD_DB_DSN before initializing PostgreSQL")
        EventStore(dsn).migrate()


if __name__ == "__main__":
    main()

