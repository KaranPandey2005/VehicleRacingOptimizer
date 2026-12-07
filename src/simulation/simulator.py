"""
Simulator: orchestrates track + vehicle + tire + weather into a single
run() that produces a speed profile, lap time, and summary telemetry.

Phase 7 driving modes use a Pacejka-ellipse cap u_max plus the weighted
objective J = w_time * lap_time + w_risk * wall_risk + w_tire * tire_stress.
Attack is still minimum-time. Race/Safe leave grip and wall margin.

Phase 6 weather: dry/damp scale tire grip uniformly; wet uses a spatial
μ(s,n) (rubber + puddles in wet_line.py) instead of the 0.65 tire scalar.
Air density comes from ambient temperature. Phase 10c is a 3-zone tire
(surface grip) on a flying lap; standing_start=True is a grid launch
(v=0 at s=0, no wrap). n_laps>1 marches a stint on that frozen line
(lap 1 standing if requested, later laps flying). out_lap=True is a
quali prep: blankets at T_opt, lap 1 at OUTLAP_U_MAX, then flying
timed laps — not a pit exit. Track z(s) is used by QSS (grade and
vertical curvature). Optional φ(s) is bank; Spa leaves it at 0.
"""

from dataclasses import dataclass, replace
import numpy as np
from src.optimization.racing_line import (
    geometric_racing_line, shaped_racing_line, load_offset_csv,
)
from src.optimization.trajectory import optimized_racing_line
from src.optimization.lap_time import compute_lap_time, compute_telemetry
from src.optimization.safety import DRIVING_MODES, safety_metrics, objective_cost
from src.vehicle.tires import TireModel
from src.vehicle.thermal import ThermalModel, qss_with_thermal
from src.weather.weather import Weather, Condition
from src.weather.wet_line import grip_along_line

# Back-compat alias: old code treated this as a uniform speed scale.
DRIVING_MODE_SAFETY_FACTOR = {name: m.u_max for name, m in DRIVING_MODES.items()}

# Placeholder quali prep on the frozen line. Not a measured out-lap pace.
OUTLAP_U_MAX = 0.65


def _reported_grip(tire, profile):
    """Mean surface scale along the driven line, times the tire's own modifier."""
    tire_scale = tire.effective_mu() / max(tire.mu, 1e-12)
    g = profile.get("grip_s")
    if g is None:
        return float(tire_scale)
    return float(np.mean(np.asarray(g, dtype=float))) * float(tire_scale)


@dataclass
class SimulationResult:
    profile: dict
    telemetry: dict
    lap_time: float
    mode: str
    vehicle_name: str
    track_name: str
    line_mode: str = "centerline"
    used_fallback: bool = False
    weather: str = "dry"
    grip_modifier: float = 1.0
    u_max: float = 1.0
    objective: float = 0.0
    n_laps: int = 1
    lap_times: tuple = ()

    def summary(self) -> str:
        t = self.telemetry
        line_note = self.line_mode
        if self.line_mode == "optimized" and self.used_fallback:
            line_note = "optimized → centerline fallback"
        return (
            f"--- {self.vehicle_name} on {self.track_name} "
            f"[{self.mode.upper()} / {line_note} / {self.weather.upper()}] ---\n"
            f"Lap time:        {self.lap_time:6.2f} s"
            + self._lap_time_note()
            + f"Objective J:     {self.objective:6.2f} s-eq\n"
            f"Max speed:       {t['max_speed_kmh']:6.1f} km/h\n"
            f"Min corner spd:  {t['min_speed']*3.6:6.1f} km/h\n"
            f"Peak accel:      {t['peak_lon_accel_g']:5.2f} g\n"
            f"Peak braking:    {t['peak_lon_decel_g']:5.2f} g\n"
            f"Peak lateral:    {t['peak_lat_accel_g']:5.2f} g\n"
            f"Util. mean/peak: {t['mean_utilization']:5.2f} / {t['peak_utilization']:5.2f}"
            f"  (cap {self.u_max:.2f})\n"
            f"Peak slip α:     f {t['peak_slip_front_deg']:4.1f}° / "
            f"r {t['peak_slip_rear_deg']:4.1f}°\n"
            f"Peak tire T:     f {t.get('peak_t_front_c', 0.0):5.1f}°C / "
            f"r {t.get('peak_t_rear_c', 0.0):5.1f}°C\n"
            f"Tire T0:         {t.get('t0_c', 0.0):5.1f}°C"
            f"  ({t.get('tire_start', 'track')}"
            f"{', standing start' if t.get('standing_start') else ''})\n"
            f"Wear index:      {t.get('wear_index', 0.0):6.4f}\n"
            f"Wall risk:       {t['wall_risk']:5.3f}   tire stress: {t['tire_stress']:5.3f}\n"
        )

    def _lap_time_note(self) -> str:
        t = self.telemetry
        bits = []
        if t.get("out_lap"):
            ot = t.get("out_lap_time")
            if ot is not None:
                bits.append(f"out-lap {ot:.2f} s")
            bits.append("timed/last" if self.n_laps == 2 else f"stint {self.n_laps} laps, last")
        elif self.n_laps > 1:
            bits.append(f"stint {self.n_laps} laps, last")
        if not bits:
            return "\n"
        return "  (" + "; ".join(bits) + ")\n"


class Simulator:
    def __init__(self, track, vehicle, tire: TireModel = None, mode: str = "attack",
                 line_mode: str = "centerline", weather: Weather = None,
                 n_laps: int = 1, line=None, line_path: str = None,
                 standing_start: bool = False, out_lap: bool = False):
        self.track = track
        self.vehicle = vehicle
        self.tire = tire or TireModel.from_vehicle(vehicle)
        self.thermal = ThermalModel.from_vehicle(vehicle)
        self.weather = weather or Weather()
        if mode not in DRIVING_MODES:
            raise ValueError(f"Unknown mode '{mode}', expected one of {list(DRIVING_MODES)}")
        if line_mode not in ("centerline", "shaped", "optimized", "stored"):
            raise ValueError(
                "line_mode must be 'centerline', 'shaped', 'optimized', or 'stored'"
            )
        self.mode = mode
        # Default stays centerline so existing V1/V3 numbers stay comparable.
        # Use line_mode="optimized" for the Phase 5 line (greedy; CasADi if n_z≤12).
        self.line_mode = line_mode
        self.out_lap = bool(out_lap)
        if self.out_lap:
            self.n_laps = max(int(n_laps), 2)
            self.standing_start = False
        else:
            self.n_laps = max(int(n_laps), 1)
            self.standing_start = bool(standing_start)
        self._line = line
        self._line_path = line_path

    def _effective_tire(self) -> TireModel:
        # Dry/damp: uniform weather scale on the tire. Wet: spatial map
        # (wet_line.py) — do not also multiply the tire by 0.65.
        if self.weather.condition == Condition.WET:
            return replace(self.tire, grip_modifier=self.tire.grip_modifier)
        return replace(
            self.tire,
            grip_modifier=self.tire.grip_modifier * self.weather.grip_modifier(),
        )

    def run(self) -> SimulationResult:
        tire = self._effective_tire()
        rho = self.weather.air_density()
        mode_cfg = DRIVING_MODES[self.mode]
        grip_s = grip_along_line(self.track, self.weather)
        t_amb = float(self.weather.ambient_temp_c)
        t0 = self.weather.start_temp_c(self.thermal.t_opt_c)
        if self._line is not None:
            line = self._line
        elif self.line_mode == "stored" or self._line_path:
            path = self._line_path
            if not path:
                raise ValueError("line_mode='stored' needs line_path")
            line = load_offset_csv(self.track, path, edge_margin=mode_cfg.edge_margin)
        elif self.line_mode == "shaped":
            line = shaped_racing_line(self.track, self.vehicle)
        elif self.line_mode == "optimized":
            line = optimized_racing_line(
                self.track, self.vehicle, tire,
                safety_factor=mode_cfg.u_max,
                edge_margin=mode_cfg.edge_margin,
                rho=rho,
                driving_mode=mode_cfg,
                thermal=self.thermal,
                t_amb_c=t_amb,
                t0_c=t0,
                grip_s=grip_s,
            )
        else:
            line = geometric_racing_line(self.track)
        wear = 0.0
        zone_f = zone_r = None
        lap_times = []
        profile = None
        thermal = None
        metrics = None
        for k in range(self.n_laps):
            # One wrap: T(s) starts at T0. A hidden extra wrap cooled F3 Spa
            # onto μ_floor for both hot and 30 °C, so lap time did not move.
            # Standing is lap 1 only; later stint laps are flying.
            # Out-lap is a slower flying prep on this same frozen line.
            u_cap = OUTLAP_U_MAX if (self.out_lap and k == 0) else mode_cfg.u_max
            profile, thermal = qss_with_thermal(
                self.track, self.vehicle, tire, self.thermal, line,
                u_cap, rho, t_amb, t0, grip_s=grip_s,
                wear=wear, t0_front=zone_f, t0_rear=zone_r, wraps=1,
                standing_start=self.standing_start and k == 0,
            )
            lap_times.append(compute_lap_time(profile))
            wear += float(thermal["wear_index"])
            zone_f = thermal["end_front"]
            zone_r = thermal["end_rear"]
        lap_time = lap_times[-1]
        telemetry = compute_telemetry(profile)
        metrics = safety_metrics(
            profile, self.track, self.vehicle, tire, rho=rho,
        )
        telemetry.update({
            "z": profile.get("z", np.zeros_like(profile["s"])),
            "sin_theta": profile.get("sin_theta", np.zeros_like(profile["s"])),
            "kappa_v": profile.get("kappa_v", np.zeros_like(profile["s"])),
            "sin_phi": profile.get("sin_phi", np.zeros_like(profile["s"])),
            "u": metrics["u"],
            "u_front": metrics["u_front"],
            "u_rear": metrics["u_rear"],
            "n_front": metrics["n_front"],
            "n_rear": metrics["n_rear"],
            "n_fl": metrics["n_fl"],
            "n_fr": metrics["n_fr"],
            "n_rl": metrics["n_rl"],
            "n_rr": metrics["n_rr"],
            "f_x": metrics["f_x"],
            "f_y": metrics["f_y"],
            "f_max": metrics["f_max"],
            "alpha_f": metrics["alpha_f"],
            "alpha_r": metrics["alpha_r"],
            "steer": metrics["steer"],
            "beta": metrics["beta"],
            "mean_utilization": metrics["mean_utilization"],
            "peak_utilization": metrics["peak_utilization"],
            "peak_slip_front_deg": metrics["peak_slip_front_deg"],
            "peak_slip_rear_deg": metrics["peak_slip_rear_deg"],
            "wall_risk": metrics["wall_risk"],
            "tire_stress": metrics["tire_stress"],
            "t_front": thermal["t_front"],
            "t_rear": thermal["t_rear"],
            "t_front_carcass": thermal.get("t_front_carcass"),
            "t_rear_carcass": thermal.get("t_rear_carcass"),
            "t_front_rim": thermal.get("t_front_rim"),
            "t_rear_rim": thermal.get("t_rear_rim"),
            "wear_index": wear,
            "peak_t_front_c": thermal["peak_t_front_c"],
            "peak_t_rear_c": thermal["peak_t_rear_c"],
            "mean_t_front_c": thermal["mean_t_front_c"],
            "mean_t_rear_c": thermal["mean_t_rear_c"],
            "peak_t_front_rim_c": thermal.get("peak_t_front_rim_c", 0.0),
            "peak_t_rear_rim_c": thermal.get("peak_t_rear_rim_c", 0.0),
            "n_laps": self.n_laps,
            "lap_times": list(lap_times),
            "t0_c": t0,
            "tire_start": str(self.weather.tire_start),
            "standing_start": bool(profile.get("standing_start", False)),
            "out_lap": self.out_lap,
            "out_lap_time": float(lap_times[0]) if self.out_lap else None,
            "out_lap_u_max": OUTLAP_U_MAX if self.out_lap else None,
        })
        objective = objective_cost(lap_time, metrics, mode_cfg)
        return SimulationResult(
            profile=profile,
            telemetry=telemetry,
            lap_time=lap_time,
            mode=self.mode,
            vehicle_name=self.vehicle.name,
            track_name=self.track.name,
            line_mode=self.line_mode,
            used_fallback=bool(line.get("used_fallback", False)),
            weather=self.weather.condition.value,
            grip_modifier=_reported_grip(tire, profile),
            u_max=mode_cfg.u_max,
            objective=objective,
            n_laps=self.n_laps,
            lap_times=tuple(lap_times),
        )
