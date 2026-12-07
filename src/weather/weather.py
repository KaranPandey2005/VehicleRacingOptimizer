"""
Weather / track-condition model (Phase 6).

Dry and damp are a uniform grip scale (and optional air density from
ambient temperature). Wet is a spatial μ(s,n) in wet_line.py — rubber
corridor plus geometry puddles — not a rain-intensity model.

Placeholders are physically motivated in *direction* only — not measured
for a real tire or circuit. Tire T0 is track_temp_c unless tire_start
is "hot" or "blankets" (both start every zone at T_opt). Blankets are
not a heater model; an out-lap is Simulator(out_lap=True).
"""

from dataclasses import dataclass
from enum import Enum

from src.vehicle.aero import RHO_AIR_SEA_LEVEL


class Condition(Enum):
    DRY = "dry"
    DAMP = "damp"
    WET = "wet"


# Illustrative uniform multipliers vs dry. Wet is *not* applied to the
# tire — spatial_grip_scale in wet_line.py is the wet cut. 0.65 remains
# the documented typical-wet ballpark for plots / labels.
GRIP_MODIFIER = {
    Condition.DRY: 1.00,
    Condition.DAMP: 0.85,
    Condition.WET: 0.65,
}

# ISA reference used by aero.py (sea level, 15 C → 1.225 kg/m^3).
_T_REF_K = 288.15


@dataclass
class Weather:
    condition: Condition = Condition.DRY
    ambient_temp_c: float = 15.0
    track_temp_c: float = 30.0
    # "track": start every tire zone at track_temp_c (default; pytest / CLI).
    # "hot" / "blankets": start at ThermalModel.t_opt_c. Not a μ retune.
    # Blankets are a T0, not a pit heater; out-lap is Simulator(out_lap).
    tire_start: str = "track"

    def grip_modifier(self) -> float:
        return GRIP_MODIFIER[self.condition]

    def start_temp_c(self, t_opt_c: float) -> float:
        """Surface/carcass/rim T0 for the 3-zone model."""
        kind = str(self.tire_start or "track").strip().lower()
        if kind in ("hot", "blankets"):
            return float(t_opt_c)
        return float(self.track_temp_c)

    def air_density(self) -> float:
        """
        Sea-level ideal-gas density vs the 15 C aero reference.

        Pressure and humidity are not modeled. Default 15 C returns exactly
        RHO_AIR_SEA_LEVEL so existing dry laps stay comparable.
        """
        t_k = 273.15 + float(self.ambient_temp_c)
        t_k = max(t_k, 200.0)
        return RHO_AIR_SEA_LEVEL * (_T_REF_K / t_k)
