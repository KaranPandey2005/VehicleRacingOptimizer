"""
Lap replay: sector splits, node times, and playback interpolation.

Spa uses FIA-style S1/S2/S3 on this repo's chainage (Les Combes, Stavelot).
The rounded rectangle and chicane get four created sectors (S1–S4).

Playback follows the QSS v(s) — the dot slows in braking zones and
accelerates on straights. Wall-clock rate is a multiplier on that sim time.
"""

from __future__ import annotations

import numpy as np

# Chainage on the OSM/TUM line (same stations as track_plot._SPA_TURN_RANGES).
# S1: SF → Les Combes (end of Kemmel). S2: Les Combes → end of Stavelot.
# S3: Blanchimont / Bus Stop → SF.
_SPA_SPLIT_S = (2380.0, 5450.0)
_SPA_NAMES = (
    "S1  Les Combes",
    "S2  Stavelot",
    "S3  Finish",
)

_SECTOR_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")


def _is_spa(track) -> bool:
    return "spa" in str(getattr(track, "name", "")).lower()


def sector_layout(track, length=None):
    """
    List of dicts: name, s0, s1, color. s1 may be < s0 if the sector wraps
    through start/finish (last sector).
    """
    if length is None:
        length = float(track.length)
    length = float(length)
    if length <= 1.0:
        length = float(np.max(track.s)) + float(np.median(np.diff(track.s)))
    if _is_spa(track):
        splits = [0.0, *[s for s in _SPA_SPLIT_S if 0.0 < s < length], length]
        names = list(_SPA_NAMES)
        if len(splits) - 1 < len(names):
            names = names[: len(splits) - 1]
        elif len(splits) - 1 > len(names):
            names = names + [f"S{i + 1}" for i in range(len(names), len(splits) - 1)]
    else:
        n = 4
        splits = [i * length / n for i in range(n)] + [length]
        names = [f"S{i + 1}" for i in range(n)]
    out = []
    for i, name in enumerate(names):
        out.append({
            "name": name,
            "index": i + 1,
            "s0": float(splits[i]),
            "s1": float(splits[i + 1]),
            "color": _SECTOR_COLORS[i % len(_SECTOR_COLORS)],
        })
    return out


def node_times(profile):
    """Sim time (s) when the car is at each profile sample. t[0] = 0."""
    v = np.maximum(np.asarray(profile["v"], dtype=float), 0.1)
    ds = np.asarray(profile["ds"], dtype=float)
    inv = 1.0 / v
    dt = 0.5 * (inv + np.roll(inv, -1)) * ds
    t = np.empty(v.shape, dtype=float)
    t[0] = 0.0
    if v.size > 1:
        t[1:] = np.cumsum(dt[:-1])
    return t, float(np.sum(dt))


def sector_times(profile, sectors):
    """Elapsed time in each sector. Sum equals the closed-loop lap time."""
    s = np.asarray(profile["s"], dtype=float)
    v = np.maximum(np.asarray(profile["v"], dtype=float), 0.1)
    ds = np.asarray(profile["ds"], dtype=float)
    dt = 0.5 * (1.0 / v + 1.0 / np.roll(v, -1)) * ds
    length = float(np.sum(ds))
    times = np.zeros(len(sectors), dtype=float)
    for i, si in enumerate(s):
        k = sector_index_at_s(sectors, si, length)
        times[k] += dt[i]
    return [float(x) for x in times], float(np.sum(dt))


def interpolate_playback(profile, t_query):
    """
    Position, speed, and distance at sim time t_query (seconds from SF).
    Clips to [0, lap]. Does not wrap unless the caller passes t % lap.
    """
    s = np.asarray(profile["s"], dtype=float)
    x = np.asarray(profile["x"], dtype=float)
    y = np.asarray(profile["y"], dtype=float)
    v = np.asarray(profile["v"], dtype=float)
    t, lap = node_times(profile)
    tq = float(np.clip(t_query, 0.0, lap))
    dx = np.roll(x, -1) - x
    dy = np.roll(y, -1) - y
    heading = np.unwrap(np.arctan2(dy, dx))
    return {
        "t": tq,
        "lap_time": lap,
        "s": float(np.interp(tq, t, s)),
        "x": float(np.interp(tq, t, x)),
        "y": float(np.interp(tq, t, y)),
        "v": float(np.interp(tq, t, v)),
        "v_kmh": float(np.interp(tq, t, v) * 3.6),
        "heading": float(np.interp(tq, t, heading)),
    }


def sector_index_at_s(sectors, s_now, length):
    s_now = float(s_now) % max(float(length), 1e-6)
    for i, sec in enumerate(sectors):
        s0, s1 = sec["s0"], sec["s1"]
        if s1 > s0:
            if s0 <= s_now < s1:
                return i
        else:
            if s_now >= s0 or s_now < s1:
                return i
    return max(len(sectors) - 1, 0)


def playback_clock(sectors, sector_dt, t_query, lap_time):
    """
    HUD times at sim time t_query.

    Completed sectors show their full time. The active sector counts up.
    Later sectors stay None until reached.
    """
    tq = float(np.clip(t_query, 0.0, lap_time))
    shown = [None] * len(sectors)
    elapsed = 0.0
    for i, dt in enumerate(sector_dt):
        end = elapsed + dt
        if tq >= end - 1e-9:
            shown[i] = float(dt)
        elif tq > elapsed:
            shown[i] = float(tq - elapsed)
            break
        else:
            break
        elapsed = end
    return shown, tq


def draw_replay_static(track, result, ax, sectors=None):
    """Track bounds, sector-colored racing line, split labels. Returns line vmax km/h."""
    if sectors is None:
        sectors = sector_layout(track)
    ax.plot(track.left_x, track.left_y, color="black", linewidth=1.0)
    ax.plot(track.right_x, track.right_y, color="black", linewidth=1.0)
    profile = result.profile
    x = np.asarray(profile["x"], dtype=float)
    y = np.asarray(profile["y"], dtype=float)
    s = np.asarray(profile["s"], dtype=float)
    v = np.asarray(profile["v"], dtype=float)
    length = float(s[-1] + profile["ds"][-1]) if s.size else 1.0
    for sec in sectors:
        mask = _sector_mask(s, sec, length)
        ax.plot(x[mask], y[mask], color=sec["color"], linewidth=3.2,
                solid_capstyle="round", label=sec["name"])
        i = int(np.argmin(np.abs(s - sec["s0"])))
        ax.plot(x[i], y[i], marker="D", color=sec["color"], markersize=6, zorder=4)
        ax.annotate(
            sec["name"].split()[0],
            (x[i], y[i]),
            textcoords="offset points", xytext=(6, 6),
            fontsize=8, color=sec["color"], fontweight="bold",
        )
    ax.plot(x[0], y[0], marker="s", color="green", markersize=8, zorder=5, label="SF")
    ax.set_aspect("equal", adjustable="box")
    pad = 20.0
    ax.set_xlim(float(track.x.min()) - pad, float(track.x.max()) + pad)
    ax.set_ylim(float(track.y.min()) - pad, float(track.y.max()) + pad)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Lap replay  ·  dot follows QSS v(s)")
    ax.legend(loc="upper right", fontsize=7, framealpha=0.9)
    return float(np.max(v) * 3.6)


def _sector_mask(s, sec, length):
    s0, s1 = sec["s0"], sec["s1"]
    if s1 > s0:
        return (s >= s0) & (s < min(s1, length + 1.0))
    return (s >= s0) | (s < s1)


def draw_speedometer(ax, v_kmh, v_max_kmh):
    """Semicircle gauge 0 … v_max, needle at v_kmh."""
    ax.clear()
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-0.25, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    vmax = max(float(v_max_kmh), 50.0)
    v = float(np.clip(v_kmh, 0.0, vmax))
    theta = np.linspace(np.pi, 0.0, 64)
    ax.plot(np.cos(theta), np.sin(theta), color="#333", linewidth=2.5)
    ticks = np.linspace(0.0, vmax, 5)
    for t in ticks:
        ang = np.pi * (1.0 - t / vmax)
        c, s = np.cos(ang), np.sin(ang)
        ax.plot([0.82 * c, 1.0 * c], [0.82 * s, 1.0 * s], color="#333", linewidth=1.2)
        ax.text(1.18 * c, 1.12 * s, f"{t:.0f}", ha="center", va="center", fontsize=7)
    ang = np.pi * (1.0 - v / vmax)
    ax.plot([0.0, 0.78 * np.cos(ang)], [0.0, 0.78 * np.sin(ang)],
            color="#c0392b", linewidth=2.4, solid_capstyle="round")
    ax.plot(0.0, 0.0, "o", color="#c0392b", markersize=5)
    ax.text(0.0, -0.08, f"{v:.0f} km/h", ha="center", va="top",
            fontsize=11, fontweight="bold")
    ax.set_title("Speed", fontsize=9, pad=0)
