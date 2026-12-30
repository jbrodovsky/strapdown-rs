"""Writes small logs by hand, and reads back what was sent to the viewer."""

import json
from pathlib import Path

import numpy as np
import rerun as rr
from mcap.writer import CompressionType, Writer
from rerun.chunk import RrdReader

from strapdown_viewer.command import Dashboard, show

ORIGIN = np.array([6_378_137.0, 0.0, 0.0])
"""On the equator, where north is z, east is y and down is -x."""

NED_TO_ECEF = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
LEVEL_NORTH = [np.sqrt(0.5), 0.0, -np.sqrt(0.5), 0.0]
"""The attitude of a level vehicle there whose nose points north."""


def ecef(north: float, east: float, down: float) -> list[float]:
    return (ORIGIN + NED_TO_ECEF @ [north, east, down]).tolist()


def diagonal(sigma: float) -> list[list[float]]:
    return (np.eye(3) * sigma**2).tolist()


def start() -> tuple[str, dict]:
    return "/start", {"time_us": 0, "position_ecef_m": ecef(0, 0, 0)}


def truth(seconds: float, place: list[float]) -> tuple[str, dict]:
    motion = {"velocity_ecef_m_s": [0.0, 0.0, 2.0], "attitude_body_to_ecef_wxyz": LEVEL_NORTH}
    fields = {"time_us": round(seconds * 1e6), "position_ecef_m": place, "rate_rad_s": [0.0] * 3, "airspeed_m_s": 3.0}
    return "/truth", fields | motion


def solution(seconds: float, place: list[float], name: str = "ekf") -> tuple[str, dict]:
    fields = {
        "time_us": round(seconds * 1e6),
        "position_ecef_m": place,
        "velocity_ecef_m_s": [0.0, 0.0, 2.5],
        "attitude_body_to_ecef_wxyz": LEVEL_NORTH,
        "accel_bias_m_s2": [0.1, 0.2, 0.3],
        "gyro_bias_rad_s": [0.0] * 3,
        "position_covariance_ned_m2": diagonal(4.0),
        "velocity_covariance_ned_m2_s2": diagonal(0.5),
        "attitude_covariance_ned_rad2": diagonal(0.01),
    }
    return f"/solution/{name}", fields


def write_log(
    path: Path,
    messages: list[tuple[str, dict]],
    chunk_size: int = 1024,
    log_format: str = "2",
    use_chunking: bool = True,
    frame: str | None = None,
) -> Path:
    with path.open("wb") as file:
        writer = Writer(file, chunk_size=chunk_size, compression=CompressionType.NONE, use_chunking=use_chunking)
        writer.start()
        writer.add_metadata("strapdown", {"format": log_format} | ({"frame": frame} if frame else {}))
        channels = {}
        for channel, fields in messages:
            if channel not in channels:
                channels[channel] = writer.register_channel(channel, "json", 0)
            data = json.dumps({"vehicle": 0} | fields).encode()
            writer.add_message(channels[channel], 0, data, 0)
        writer.finish()
    return path


class Shown:
    """What a file for the viewer has, by the path in the viewer."""

    def __init__(self, path: Path) -> None:
        self._rows: dict[str, list] = {}
        for chunk in RrdReader(path).stream().to_chunks():
            if chunk.is_static:
                continue
            batch = chunk.to_record_batch()
            for name in ("Scalars:scalars", "StateChange:state"):
                if name in batch.schema.names and "time" in batch.schema.names:
                    times = batch.column("time").cast("int64").to_numpy() / 1e9
                    values = batch.column(name).to_pylist()
                    self._rows.setdefault(str(chunk.entity_path).lstrip("/"), []).extend(
                        zip(times, values, strict=True)
                    )

    @property
    def names(self) -> set[str]:
        return set(self._rows)

    def numbers(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """The times, and one row of values for each."""
        rows = sorted(self._rows[name], key=lambda row: row[0])
        return np.array([time for time, _ in rows]), np.array([values for _, values in rows])

    def states(self, name: str) -> list[tuple[float, str | None]]:
        rows = sorted(self._rows[name], key=lambda row: row[0])
        return [(round(time, 6), values[0] if values else None) for time, values in rows]


def show_log(log: Path, dashboard: Dashboard | None = None, *, follow: bool = False) -> Shown:
    output = log.with_suffix(".follow.rrd" if follow else ".rrd")
    recording = rr.RecordingStream("test")
    recording.save(output)
    try:
        with log.open("rb") as file:
            show(file, recording, dashboard or Dashboard(), follow=follow)
    finally:
        recording.disconnect()
    return Shown(output)
