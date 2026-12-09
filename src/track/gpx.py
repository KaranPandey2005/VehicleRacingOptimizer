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


def parse_gpx_ll(path: str):
    """Return (lat, lon, ele_or_nan) arrays from <trkpt> or <rtept>."""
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

    lats, lons, eles = [], [], []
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
    )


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


def _dedup_xy(x, y, z):
    if x.size < 2:
        return x, y, z
    step = np.hypot(np.diff(x), np.diff(y))
    keep = np.concatenate([[True], step > _DEDUP_M])
    z_out = None if z is None else z[keep]
    return x[keep], y[keep], z_out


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


def gpx_polyline(path: str):
    """lat/lon GPX → local x_m, y_m, optional z_m (ele). φ is not in GPX."""
    lat, lon, ele = parse_gpx_ll(path)
    x, y = ll_to_local_meters(lat, lon)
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
    return x, y, z
