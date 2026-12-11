"""
Phase 9 correlation: overlay sim v(s) on a logged trace.

Reports RMSE and Δ vs a published pole. Does **not** retune tire_mu.
s is compared as a lap fraction so OSM length vs a 7 km GPS lap still overlays.
"""

from __future__ import annotations

import csv
import json
import os

import numpy as np

VALIDATION_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data", "validation")
)
TARGETS_PATH = os.path.join(VALIDATION_DIR, "targets.json")

_S_KEYS = ("s_m", "s", "distance_m", "distance", "dist", "station_m")
_V_MPS_KEYS = ("v_mps", "v", "speed_mps", "vel_mps", "velocity_mps")
_V_KMH_KEYS = ("v_kmh", "v_kph", "speed_kmh", "speed_kph", "speed")


def load_target(name: str = "spa_f3_pole", path: str = None) -> dict:
    path = path or TARGETS_PATH
    with open(path, "r", encoding="utf-8") as fh:
        blob = json.load(fh)
    if name not in blob:
        raise KeyError(f"Unknown published target '{name}' in {path}")
    return dict(blob[name])


def _sorted_sv(s, v):
    s = np.asarray(s, dtype=float).reshape(-1)
    v = np.asarray(v, dtype=float).reshape(-1)
    if s.size != v.size:
        raise ValueError("s and v must have the same length")
    order = np.argsort(s)
    return s[order], v[order]


def lap_fraction(s) -> np.ndarray:
    """Station along the samples, mapped to [0, 1]. s is sorted first."""
    s = np.asarray(s, dtype=float).reshape(-1)
    if s.size == 0:
        return s
    s = np.sort(s)
    s = s - s[0]
    length = float(s[-1]) if s.size else 0.0
    if length <= 1e-9:
        return np.zeros_like(s)
    return s / length


def _header_key(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_")


def _pick(row: dict, keys) -> str:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return ""


def load_speed_csv(path: str) -> dict:
    """
    Two-column speed trace.

    Header aliases: s_m / distance_m and v_mps, or v_kmh / speed_kmh.
    No-header files are read as s_m, v_mps.
    """
    path = os.path.abspath(path)
    with open(path, "r", newline="", encoding="utf-8") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        first = sample.splitlines()[0] if sample.strip() else ""
        try:
            [float(p) for p in first.replace(";", ",").split(",")[:2]]
            has_header = False
        except (ValueError, IndexError):
            has_header = True
        if has_header:
            reader = csv.DictReader(fh, dialect=dialect)
            rows = []
            for raw in reader:
                mapped = {_header_key(k): v for k, v in raw.items() if k}
                s_txt = _pick(mapped, _S_KEYS)
                v_txt = _pick(mapped, _V_MPS_KEYS)
                kmh_txt = _pick(mapped, _V_KMH_KEYS)
                if not s_txt:
                    continue
                s = float(s_txt)
                if v_txt:
                    v = float(v_txt)
                elif kmh_txt:
                    v = float(kmh_txt) / 3.6
                else:
                    continue
                rows.append((s, v))
        else:
            reader = csv.reader(fh, dialect=dialect)
            rows = []
            for parts in reader:
                if len(parts) < 2:
                    continue
                try:
                    rows.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    continue
    if len(rows) < 2:
        raise ValueError(f"{path} needs at least two (s, v) samples")
    arr = np.asarray(rows, dtype=float)
    order = np.argsort(arr[:, 0])
    return {"s": arr[order, 0], "v": arr[order, 1], "path": path}


def load_gpx_overlay(track, path: str) -> dict:
    """
    Flying-lap GPX → {s, v} on this track's centerline.

    Not a new map. Does not retune μ. Needs <time> or speed tags.
    """
    from src.track.gpx import flying_lap_xy

    path = os.path.abspath(path)
    origin = getattr(track, "geo_origin", None)
    x, y, v, meta = flying_lap_xy(
        path,
        geo_origin=origin,
        align_xy=None if origin is not None else (track.x, track.y),
    )
    s, dist = track.project_xy_to_s(x, y)
    median_n = float(np.median(dist))
    limit = max(25.0, 2.0 * float(track.width))
    if median_n > limit:
        raise ValueError(
            f"GPX does not lie on this map (median offset {median_n:.0f} m). "
            "Overlay is the flying lap, not a new track. Load the recon GPX "
            "as the map first."
        )
    return {
        "s": s,
        "v": v,
        "x": x,
        "y": y,
        "path": path,
        "n_m": dist,
        "mean_abs_n_m": float(np.mean(dist)),
        "aligned": meta["aligned"],
        "label": "logged GPX",
    }


def speed_rmse(s_sim, v_sim, s_ref, v_ref, n: int = 401) -> float:
    return float(compare_speed(s_sim, v_sim, s_ref, v_ref, n=n)["rmse_mps"])


def compare_speed(s_sim, v_sim, s_ref, v_ref, n: int = 401) -> dict:
    """RMSE / max |Δv| on a shared lap-fraction grid in [0, 1]."""
    s1, v1 = _sorted_sv(s_sim, v_sim)
    s2, v2 = _sorted_sv(s_ref, v_ref)
    grid = np.linspace(0.0, 1.0, int(n))
    vs = np.interp(grid, lap_fraction(s1), v1)
    vr = np.interp(grid, lap_fraction(s2), v2)
    err = vs - vr
    return {
        "s_frac": grid,
        "v_sim_mps": vs,
        "v_ref_mps": vr,
        "rmse_mps": float(np.sqrt(np.mean(err ** 2))),
        "max_abs_mps": float(np.max(np.abs(err))),
        "mean_bias_mps": float(np.mean(err)),
    }


def lap_time_residual(sim_lap_s: float, published_s: float) -> dict:
    sim = float(sim_lap_s)
    pub = float(published_s)
    return {
        "sim_s": sim,
        "published_s": pub,
        "delta_s": sim - pub,
        "frac_slower": (sim / pub - 1.0) if pub > 0.0 else float("nan"),
    }


def plot_speed_correlation(s_sim, v_sim, ref=None, ax=None, title=None, note=None,
                           label="sim", color="tab:blue", others=None):
    """v vs lap fraction. `ref` is {s, v} in m, m/s.

    `others` is an optional list of dicts with s, v, and optional label/color
    (e.g. shaped next to centerline).
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(10.0, 4.2))
    traces = [{"s": s_sim, "v": v_sim, "label": label, "color": color}]
    traces.extend(others or [])
    for i, tr in enumerate(traces):
        s1, v1 = _sorted_sv(tr["s"], tr["v"])
        ax.plot(
            lap_fraction(s1),
            v1 * 3.6,
            color=tr.get("color") or ("tab:blue" if i == 0 else "tab:orange"),
            linewidth=1.8,
            label=tr.get("label") or f"sim {i + 1}",
        )
    if ref is not None:
        s2, v2 = _sorted_sv(ref["s"], ref["v"])
        ax.plot(
            lap_fraction(s2),
            v2 * 3.6,
            color="black",
            linewidth=1.2,
            linestyle="--",
            label=(ref.get("label") if isinstance(ref, dict) else None) or "logged",
        )
    ax.set_xlabel("Lap fraction")
    ax.set_ylabel("Speed (km/h)")
    ax.set_xlim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    if title:
        ax.set_title(title)
    if note:
        ax.text(
            0.02, 0.04, note,
            transform=ax.transAxes, fontsize=8, color="#444",
            va="bottom",
        )
    return ax
