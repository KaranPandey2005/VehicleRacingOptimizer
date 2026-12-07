"""
Shared sim setup for the CLI and the Phase 8 GUI.

No Qt imports here so tests can run headless.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from src.track.track import Track
from src.vehicle.vehicle import Vehicle
from src.vehicle.tires import TireModel
from src.simulation.simulator import Simulator
from src.weather.weather import Weather, Condition

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VEHICLE_DIR = os.path.join(ROOT, "data", "vehicles")
TRACKS_DIR = os.path.join(ROOT, "data", "tracks")
OUTPUT_DIR = os.path.join(ROOT, "output")

# GUI / CSV imports match the factory tracks (Spa, rectangle).
IMPORT_DS_M = 2.0

TRACK_FACTORIES = {
    "Rounded rectangle": lambda: Track.rounded_rectangle(ds=2.0),
    "Chicane circuit": lambda: Track.chicane_circuit(ds=2.0),
    "Spa-Francorchamps": lambda: Track.spa_francorchamps(),
}

MODES = ("attack", "race", "safe")
LINE_MODES = ("centerline", "shaped", "optimized")
WEATHER = ("dry", "damp", "wet")

_track_cache = {}


def vehicle_files():
    names = sorted(f for f in os.listdir(VEHICLE_DIR) if f.endswith(".json"))
    out = []
    for fname in names:
        path = os.path.join(VEHICLE_DIR, fname)
        vehicle = Vehicle.from_json(path)
        out.append((vehicle.name, path))
    return out


def load_centerline_csv(path: str, ds: float = IMPORT_DS_M) -> Track:
    """TUM-style meters CSV → Track. φ = 0. Not GPX / lat-lon."""
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No centerline CSV at {path}")
    name = os.path.splitext(os.path.basename(path))[0]
    return Track.from_centerline_csv(path, ds=float(ds), name=name)


def get_track(track_key: str, track_csv: str = "") -> Track:
    csv = (track_csv or "").strip()
    if csv:
        path = os.path.abspath(csv)
        cache_key = "csv:" + path
        if cache_key not in _track_cache:
            _track_cache[cache_key] = load_centerline_csv(path)
        return _track_cache[cache_key]
    if track_key not in TRACK_FACTORIES:
        raise ValueError(f"Unknown track '{track_key}'")
    if track_key not in _track_cache:
        _track_cache[track_key] = TRACK_FACTORIES[track_key]()
    return _track_cache[track_key]


def slow_run_warning(track_key: str, line_mode: str, track_csv: str = "") -> str:
    if line_mode != "optimized":
        return ""
    if (track_csv or "").strip():
        return (
            "Imported CSV + optimized is greedy QSS on that ribbon. "
            "Run centerline first to check the loop closed. "
            "Spa-sized files take minutes. φ = 0."
        )
    if track_key == "Spa-Francorchamps":
        return (
            "Spa + optimized is a greedy thermal QSS over ~27 corners "
            "(no IPOPT on this size). A stored spa_f3_offset.csv is one QSS. "
            "Centerline is still the fast path."
        )
    return "Optimized line is slower to compute than centerline."


@dataclass
class SessionSpec:
    vehicle_path: str
    track_key: str
    mode: str = "attack"
    line_mode: str = "centerline"
    weather: str = "dry"
    hot_tires: bool = False
    n_laps: int = 1
    out_lap: bool = False
    track_csv: str = ""


def run_session(spec: SessionSpec):
    track = get_track(spec.track_key, track_csv=spec.track_csv)
    vehicle = Vehicle.from_json(spec.vehicle_path)
    tire = TireModel.from_vehicle(vehicle)
    out_lap = bool(spec.out_lap)
    if out_lap:
        tire_start = "blankets"
        standing = False
    else:
        tire_start = "hot" if spec.hot_tires else "track"
        standing = not spec.hot_tires
    weather = Weather(
        condition=Condition(spec.weather),
        tire_start=tire_start,
    )
    result = Simulator(
        track, vehicle, tire,
        mode=spec.mode,
        line_mode=spec.line_mode,
        weather=weather,
        standing_start=standing,
        n_laps=max(int(spec.n_laps), 1),
        out_lap=out_lap,
    ).run()
    return track, result
