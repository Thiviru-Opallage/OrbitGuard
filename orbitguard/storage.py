import psycopg
from psycopg.rows import dict_row

from orbitguard.replay import Replay

SCHEMA = """
CREATE TABLE IF NOT EXISTS detection_events (
    channel TEXT NOT NULL,
    model_version TEXT NOT NULL,
    method TEXT NOT NULL,
    start_sample INTEGER NOT NULL,
    detected_at INTEGER NOT NULL,
    end_sample INTEGER NOT NULL,
    peak_ratio DOUBLE PRECISION NOT NULL,
    severity TEXT NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (channel, model_version, method, start_sample),
    CHECK (start_sample <= detected_at AND detected_at <= end_sample)
)
"""


class EventStore:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def connect(self):
        return psycopg.connect(self.dsn, connect_timeout=5, row_factory=dict_row)

    def migrate(self):
        with self.connect() as conn:
            conn.execute(SCHEMA)

    def save(self, replay: Replay):
        rows = [
            (
                replay.detector.channel,
                replay.detector.version,
                replay.method,
                event.start,
                event.detected_at,
                event.end,
                event.peak_ratio,
                event.severity,
            )
            for event in replay.events
        ]
        with self.connect() as conn, conn.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO detection_events (
                    channel, model_version, method, start_sample, detected_at, end_sample,
                    peak_ratio, severity
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (channel, model_version, method, start_sample) DO UPDATE
                SET end_sample = EXCLUDED.end_sample, severity = EXCLUDED.severity,
                    peak_ratio = EXCLUDED.peak_ratio
            """,
                rows,
            )
        return len(rows)

    def list(self, channel: str | None, limit: int, offset: int):
        with self.connect() as conn:
            return conn.execute(
                """
                SELECT * FROM detection_events
                WHERE (%(channel)s::text IS NULL OR channel = %(channel)s)
                ORDER BY recorded_at DESC, channel, model_version, method, start_sample DESC
                LIMIT %(limit)s OFFSET %(offset)s
            """,
                {"channel": channel, "limit": limit, "offset": offset},
            ).fetchall()
