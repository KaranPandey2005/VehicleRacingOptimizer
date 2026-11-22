"""
Phase 9 overlay: compare sim v(s) to a published pole (and optional logged CSV).

Correlate does **not** retune tire_mu. It runs the same Simulator as the GUI,
then reports Δ vs 2:04.253 and RMSE vs a CSV if you drop one.

Default lines are centerline **and** shaped (both cheap). Optimized Spa is
hours — pass `--line optimized` only if you mean it.

    python3 -m app.correlate
    python3 -m app.correlate --line shaped
    python3 -m app.correlate --line centerline shaped
    python3 -m app.correlate --csv data/validation/f3_spa_speed.csv
    python3 -m app.correlate --track-temp   # T0 = 30 °C instead of T_opt
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from app.session import slow_run_warning
from src.simulation.results import save_run
from src.simulation.simulator import Simulator
from src.track.track import Track
from src.validation.correlate import (
    compare_speed,
    lap_time_residual,
    load_speed_csv,
    load_target,
    plot_speed_correlation,
)
from src.vehicle.tires import TireModel
from src.vehicle.vehicle import Vehicle
from src.weather.weather import Weather, Condition

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_DIR = os.path.join(ROOT, "output")
VEHICLE_PATH = os.path.join(ROOT, "data", "vehicles", "fia_f3.json")

LINE_MODES = ("centerline", "shaped", "optimized")
DEFAULT_LINES = ("centerline", "shaped")
LINE_COLORS = {
    "centerline": "tab:blue",
    "shaped": "tab:orange",
    "optimized": "tab:green",
}


def resolve_line_modes(lines) -> list:
    """Normalize `--line` values. Empty/None → centerline + shaped."""
    if not lines:
        return list(DEFAULT_LINES)
    out = []
    seen = set()
    for raw in lines:
        for part in str(raw).replace(",", " ").split():
            name = part.strip().lower()
            if name not in LINE_MODES:
                raise ValueError(
                    f"Unknown line '{part}'. Expected one of {list(LINE_MODES)}."
                )
            if name not in seen:
                seen.add(name)
                out.append(name)
    return out or list(DEFAULT_LINES)


def _run(hot: bool, line_mode: str):
    track = Track.spa_francorchamps()
    vehicle = Vehicle.from_json(VEHICLE_PATH)
    tire = TireModel.from_vehicle(vehicle)
    weather = Weather(
        condition=Condition.DRY,
        tire_start="hot" if hot else "track",
    )
    result = Simulator(
        track, vehicle, tire,
        mode="attack",
        line_mode=line_mode,
        weather=weather,
    ).run()
    save_run(result)
    return result


def _print_vs_pole(result, target):
    residual = lap_time_residual(result.lap_time, target["lap_time_s"])
    print(result.summary())
    print(
        f"Published pole:  {target['lap_time_label']}  "
        f"({target['lap_time_s']:.3f} s, {target['event']})"
    )
    print(
        f"Delta vs pole:   {residual['delta_s']:+7.2f} s  "
        f"({100.0 * residual['frac_slower']:+.1f}% vs published)  "
        f"[{result.line_mode}]"
    )
    return residual


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Overlay F3 Spa v(s) on a logged trace / published pole. "
            "Default: centerline and shaped. Not a μ fit."
        ),
    )
    parser.add_argument(
        "--line",
        nargs="+",
        default=list(DEFAULT_LINES),
        metavar="MODE",
        help="Racing line(s): centerline, shaped, optimized. Default: centerline shaped.",
    )
    parser.add_argument(
        "--csv",
        default="",
        help="Optional logged speed CSV (s_m,v_mps or s_m,v_kmh).",
    )
    parser.add_argument(
        "--track-temp",
        action="store_true",
        help="Start tires at track_temp_c (30 °C) instead of T_opt.",
    )
    args = parser.parse_args(argv)
    lines = resolve_line_modes(args.line)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    hot = not args.track_temp
    target = load_target("spa_f3_pole")

    for line in lines:
        warn = slow_run_warning("Spa-Francorchamps", line)
        if warn:
            print(f"Note: {warn}")

    results = []
    for line in lines:
        results.append(_run(hot=hot, line_mode=line))

    print("This is an overlay/report. Do not retune tire_mu to close the gap.")
    print(target["note"])
    residuals = []
    for result in results:
        residuals.append(_print_vs_pole(result, target))

    ref = None
    stats_by_line = {}
    if args.csv:
        ref = load_speed_csv(args.csv)
        for result in results:
            stats = compare_speed(
                result.profile["s"], result.profile["v"],
                ref["s"], ref["v"],
            )
            stats_by_line[result.line_mode] = stats
            print(
                f"v(s) RMSE [{result.line_mode}]: {stats['rmse_mps'] * 3.6:6.2f} km/h  "
                f"(max |Δv| {stats['max_abs_mps'] * 3.6:.1f} km/h, lap-fraction grid)"
            )

    first, rest = results[0], results[1:]
    bits = [
        f"{r.line_mode} {r.lap_time:.2f} s ({d['delta_s']:+.1f} s vs pole)"
        for r, d in zip(results, residuals)
    ]
    note = "  ·  ".join(bits)
    if stats_by_line:
        note += "   " + "  ".join(
            f"RMSE {name} {st['rmse_mps'] * 3.6:.1f} km/h"
            for name, st in stats_by_line.items()
        )
    fig, ax = plt.subplots(figsize=(10.0, 4.2))
    plot_speed_correlation(
        first.profile["s"], first.profile["v"],
        ref=ref, ax=ax,
        label=first.line_mode,
        color=LINE_COLORS.get(first.line_mode, "tab:blue"),
        others=[
            {
                "s": r.profile["s"],
                "v": r.profile["v"],
                "label": r.line_mode,
                "color": LINE_COLORS.get(r.line_mode, "tab:orange"),
            }
            for r in rest
        ],
        title="F3 Spa Attack — overlay, not a μ fit",
        note=note,
    )
    fig.tight_layout()
    out = os.path.join(OUTPUT_DIR, "f3_spa_correlation.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
