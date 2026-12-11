"""
GPX recon lap → local-meter polyline.

A GPX is the path of the logger, not walls and not a racing line. Convert
WGS84 lat/lon to a local east/north frame, take the first return-to-start
lap if several were recorded, then feed x,y[,z] into Track.from_xy.

Not NMEA, not LiDAR, not a live stream. Width is not in the file (type it).
Bank φ = 0.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import numpy as np

# WGS84 equatorial radius (m). Fine for a 1–5 km amateur loop.
R_EARTH_M = 6378137.0

# First time we pass this close to the start, after this much path, cut the lap.
_MIN_LAP_M = 150.0
_CLOSE_M = 30.0
_DEDUP_M = 0.05


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _child_text(elem, name: str):
    for child in elem:
        if _local_tag(child.tag) == name and child.text:
            return child.text.strip()
    return None


def _parse_gpx_time(text):
    if not text:
        return float("nan")
    raw = text.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return float("nan")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _elem_speed_mps(elem):
    """GPX <speed> or Garmin TrackPointExtension, m/s if present."""
    txt = _child_text(elem, "speed")
    if txt:
        try:
            return float(txt)
        except ValueError:
            pass
    for child in elem.iter():
        if _local_tag(child.tag) == "speed" and child.text:
            try:
                return float(child.text.strip())
            except ValueError:
                return float("nan")
    return float("nan")


def parse_gpx_arrays(path: str):
    """Return lat, lon, ele, time_unix, speed_mps from <trkpt> or <rtept>."""
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No GPX at {path}")
    try:
        tree = ET.parse(path)
        root = tree.getroot()
    except ET.ParseError as exc:
        raise ValueError(
            "Not a GPX file (need XML <gpx> with a track or route of lat/lon). "
            "Not NMEA."
        ) from exc
    if _local_tag(root.tag) != "gpx":
        raise ValueError(
            "Not a GPX file (root is not <gpx>). Not NMEA, not a meters CSV."
        )

    lats, lons, eles, times, speeds = [], [], [], [], []
    for kind in ("trkpt", "rtept"):
        for elem in root.iter():
            if _local_tag(elem.tag) != kind:
                continue
            try:
                lat = float(elem.attrib["lat"])
                lon = float(elem.attrib["lon"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("GPX point is missing lat/lon") from exc
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                raise ValueError("GPX lat/lon out of range")
            ele_txt = _child_text(elem, "ele")
            try:
                ele = float(ele_txt) if ele_txt is not None else float("nan")
            except ValueError:
                ele = float("nan")
            lats.append(lat)
            lons.append(lon)
            eles.append(ele)
            times.append(_parse_gpx_time(_child_text(elem, "time")))
            speeds.append(_elem_speed_mps(elem))
        if lats:
            break

    if len(lats) < 3:
        raise ValueError(
            "GPX needs a track or route with at least 3 points. "
            "Waypoints-only files are not a centerline. Drive a recon lap "
            "near the middle of the road (not a flying lap)."
        )
    return (
        np.asarray(lats, dtype=float),
        np.asarray(lons, dtype=float),
        np.asarray(eles, dtype=float),
        np.asarray(times, dtype=float),
        np.asarray(speeds, dtype=float),
    )


def parse_gpx_ll(path: str):
    """Return (lat, lon, ele_or_nan) arrays from <trkpt> or <rtept>."""
    lat, lon, ele, _t, _spd = parse_gpx_arrays(path)
    return lat, lon, ele


def ll_to_local_meters(lat, lon, lat0=None, lon0=None):
    """Equirectangular east (x), north (y) in meters about (lat0, lon0)."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    if lat0 is None:
        lat0 = float(np.mean(lat))
    if lon0 is None:
        lon0 = float(np.mean(lon))
    lat0_r = np.radians(lat0)
    x = R_EARTH_M * np.radians(lon - lon0) * np.cos(lat0_r)
    y = R_EARTH_M * np.radians(lat - lat0)
    return x, y


def _dedup_xy(x, y, z, *extras):
    if x.size < 2:
        return (x, y, z) + extras
    step = np.hypot(np.diff(x), np.diff(y))
    keep = np.concatenate([[True], step > _DEDUP_M])
    z_out = None if z is None else z[keep]
    extra_out = tuple(
        None if arr is None else np.asarray(arr)[keep] for arr in extras
    )
    return (x[keep], y[keep], z_out) + extra_out


def first_closed_lap(x, y, z=None, min_length=_MIN_LAP_M, close_m=_CLOSE_M):
    """
    Keep the first return to the start. Extra laps in the same file are dropped
    (no averaging in V1). If the path never comes back, return everything;
    Track.from_xy still force-closes.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z_in = None if z is None else np.asarray(z, dtype=float)
    if x.size < 3:
        return x, y, z_in
    seg = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < min_length:
        return x, y, z_in
    x0, y0 = float(x[0]), float(y[0])
    for i in range(1, x.size):
        if s[i] < min_length:
            continue
        if np.hypot(x[i] - x0, y[i] - y0) <= close_m:
            sl = slice(0, i + 1)
            return x[sl], y[sl], (None if z_in is None else z_in[sl])
    return x, y, z_in


def closed_lap_slices(x, y, min_length=_MIN_LAP_M, close_m=_CLOSE_M):
    """Index ranges [i0, i1) for each return-to-start loop."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    if n < 3:
        return [(0, n)]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    slices = []
    start = 0
    while start < n - 2:
        x0, y0 = float(x[start]), float(y[start])
        s0 = s[start]
        found = None
        for i in range(start + 1, n):
            if (s[i] - s0) < min_length:
                continue
            if np.hypot(x[i] - x0, y[i] - y0) <= close_m:
                found = i
                break
        if found is None:
            if not slices:
                return [(0, n)]
            break
        slices.append((start, found + 1))
        start = found
        if start >= n - 3:
            break
    return slices or [(0, n)]


def path_speed_mps(x, y, time_s, speed_ext=None):
    """Speed along the GPS polyline from timestamps and/or GPX speed tags."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    v = np.full(n, np.nan)
    if speed_ext is not None:
        ext = np.asarray(speed_ext, dtype=float)
        if ext.size == n:
            v = np.where(np.isfinite(ext), ext, v)
    t = None if time_s is None else np.asarray(time_s, dtype=float)
    if t is not None and t.size == n and np.sum(np.isfinite(t)) >= 2:
        ds = np.hypot(np.diff(x), np.diff(y))
        dt = np.diff(t)
        v_seg = np.full(ds.size, np.nan)
        good = np.isfinite(dt) & (dt > 0.05)
        v_seg[good] = ds[good] / dt[good]
        v_t = np.empty(n)
        v_t[0] = v_seg[0]
        v_t[-1] = v_seg[-1]
        if n > 2:
            a, b = v_seg[:-1], v_seg[1:]
            both = np.isfinite(a) & np.isfinite(b)
            v_t[1:-1] = np.where(both, 0.5 * (a + b), np.where(np.isfinite(a), a, b))
        v = np.where(np.isfinite(v), v, v_t)
    if np.sum(np.isfinite(v)) < 2:
        raise ValueError(
            "Flying-lap overlay needs GPX <time> stamps or speed on points "
            "to get v(s). Export the timed lap. This is not a map."
        )
    idx = np.arange(n)
    good = np.isfinite(v)
    v = np.interp(idx, idx[good], v[good])
    return np.clip(v, 0.0, 120.0)


def _pick_fastest_lap(x, y, t, speed_ext):
    slices = closed_lap_slices(x, y)
    if len(slices) == 1:
        i0, i1 = slices[0]
        return x[i0:i1], y[i0:i1], (
            None if t is None else t[i0:i1]
        ), (
            None if speed_ext is None else speed_ext[i0:i1]
        )
    best = slices[0]
    best_v = -1.0
    for i0, i1 in slices:
        if i1 - i0 < 3:
            continue
        try:
            v = path_speed_mps(
                x[i0:i1], y[i0:i1],
                None if t is None else t[i0:i1],
                None if speed_ext is None else speed_ext[i0:i1],
            )
            mean_v = float(np.mean(v))
        except ValueError:
            mean_v = -1.0
        if mean_v > best_v:
            best_v = mean_v
            best = (i0, i1)
    i0, i1 = best
    return x[i0:i1], y[i0:i1], (
        None if t is None else t[i0:i1]
    ), (
        None if speed_ext is None else speed_ext[i0:i1]
    )


def flying_lap_xy(path: str, geo_origin=None, align_xy=None):
    """
    Timed GPX flying lap → local x, y, v (m/s). Not a Track.

    Uses the map's lat/lon origin when given. Otherwise converts about the
    file mean and centroid-snaps to align_xy (approximate; meant for a
    GPX-imported map of the same loop).
    """
    lat, lon, _ele, t, spd = parse_gpx_arrays(path)
    aligned = "centroid"
    if geo_origin is not None:
        lat0, lon0 = float(geo_origin[0]), float(geo_origin[1])
        aligned = "geo"
    else:
        lat0, lon0 = float(np.mean(lat)), float(np.mean(lon))
    x, y = ll_to_local_meters(lat, lon, lat0=lat0, lon0=lon0)
    t_use = t if np.sum(np.isfinite(t)) >= 2 else None
    spd_use = spd if np.any(np.isfinite(spd)) else None
    x, y, _z, t_use, spd_use = _dedup_xy(x, y, None, t_use, spd_use)
    x, y, t_use, spd_use = _pick_fastest_lap(x, y, t_use, spd_use)
    if x.size < 3:
        raise ValueError("Flying-lap GPX is too short after de-duplicating.")
    if aligned == "centroid" and align_xy is not None:
        tx, ty = np.asarray(align_xy[0], dtype=float), np.asarray(align_xy[1], dtype=float)
        x = x - np.mean(x) + float(np.mean(tx))
        y = y - np.mean(y) + float(np.mean(ty))
    v = path_speed_mps(x, y, t_use, spd_use)
    return x, y, v, {"aligned": aligned, "origin": (lat0, lon0)}


def gpx_polyline(path: str):
    """lat/lon GPX → local x_m, y_m, optional z_m (ele), (lat0, lon0). φ is not in GPX."""
    lat, lon, ele = parse_gpx_ll(path)
    lat0, lon0 = float(np.mean(lat)), float(np.mean(lon))
    x, y = ll_to_local_meters(lat, lon, lat0=lat0, lon0=lon0)
    z = None if not np.any(np.isfinite(ele)) else np.where(np.isfinite(ele), ele, np.nan)
    if z is not None and not np.all(np.isfinite(z)):
        # Fill missing ele along the path; still not a survey.
        n = z.size
        idx = np.arange(n)
        good = np.isfinite(z)
        z = np.interp(idx, idx[good], z[good])
    x, y, z = _dedup_xy(x, y, z)
    x, y, z = first_closed_lap(x, y, z)
    if x.size < 3:
        raise ValueError("GPX polyline is too short after de-duplicating points.")
    span = float(np.hypot(np.ptp(x), np.ptp(y)))
    if span < 20.0:
        raise ValueError(
            "GPX path is smaller than 20 m across — check that the file is "
            "lat/lon, not already meters."
        )
    return x, y, z, (lat0, lon0)
