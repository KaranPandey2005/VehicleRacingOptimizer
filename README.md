# Vehicle-Specific Racing Line & Lap-Time Optimization Simulator

A physics-based simulator that computes a vehicle-specific speed profile and
lap time for a given track, vehicle, tire grip, and driving mode. The central
engineering goal of this project is that the result should depend on **which
car** you simulate, not just the track shape.

> **Status:** Phases 1–8 plus Phase 10a–10c physics (torque/axle split,
> Pacejka bicycle tires, 3-zone thermal/wear + optional stint), centerline
> elevation z(s), optional bank φ(s) (default 0; Spa has none), and a spatial
> wet line μ(s,n).
> Nothing here is validated against a real vehicle or track unless explicitly
> stated — treat all numbers as illustrative engineering-simulation output,
> not ground truth.

## What it does

- Generates a closed-loop, mathematically exact 2D track (rounded rectangle
  with 4 independently-sized corners) from analytic geometry — no numerical
  drift, verified to close to ~1e-13 m — and can load Spa from a centerline CSV.
- Models a configurable vehicle (mass, powertrain, drivetrain, drag, downforce,
  brakes, tire grip) loaded from JSON. Drive force comes from a torque curve
  × gears; FWD/RWD/AWD and brake bias use front/rear load transfer.
- Computes speed-dependent tire grip (axle-equivalent Pacejka peaks on a
  bicycle, elliptical combined slip, load sensitivity, 3-zone μ(T_surface) and wear)
  and aerodynamic downforce/drag.
- Solves a vehicle-specific speed profile along a line using the standard
  **quasi-steady-state forward-backward pass**.
- Optimizes a vehicle-specific racing line (`line_mode="optimized"`).
- Driving modes (Attack / Race / Safe) cap friction-circle utilization and
  minimize `J = w_t*lap_time + w_r*wall_risk + w_s*tire_stress`.
- Integrates lap time and derives telemetry (speed, g's, friction utilization).
- Plots the track, a speed-colored racing line, and telemetry channels.
- Desktop GUI (`python3 -m app.gui`) to pick car / track / mode / weather / line
  and run the same Simulator without the CLI.
- Every completed lap (including unvalidated / fallback runs) appends one row
  to `data/results/runs.db` (tracked in git).

**Deferred:** a banked bowl / φ(n) (high-line) and validation against real
laps (Phase 9).

## Quick start

```bash
cd VehicleRacingOptimizer
pip install -r requirements.txt
python3 -m app.main                 # CLI demo, writes plots to ./output/
python3 -m app.gui                  # Phase 8 desktop GUI
pytest                              # test suite
```

`app/main.py` builds the default track, runs three production-car ballpark
vehicles (Subaru BRZ, Honda Fit, FIA F3) through Maximum Attack mode, prints a
summary, and also compares Attack/Race/Safe modes for the BRZ. All plots are
saved as PNGs in `output/`. Parameters are published-spec ballparks, not
validated Spa setups.

## Architecture

```
VehicleRacingOptimizer/
├── src/
│   ├── track/
│   │   ├── geometry.py      # analytic straight/arc segment builder (turtle graphics)
│   │   ├── elevation.py     # z(s), grade, κ_v, optional φ(s) bank
│   │   └── track.py         # Track class: centerline, z, boundaries, curvature queries
│   ├── vehicle/
│   │   ├── vehicle.py       # Vehicle config dataclass, JSON load/save
│   │   ├── powertrain.py    # torque curve × gears (Phase 10a)
│   │   ├── tires.py         # Pacejka MF peaks + ellipse (Phase 10b)
│   │   ├── bicycle.py       # two-axle yaw split + slip reconstruct
│   │   ├── thermal.py       # 3-zone T(s) + wear / stint μ(W) (Phase 10c)
│   │   └── aero.py          # drag / downforce (quadratic-in-speed)
│   ├── weather/
│   │   ├── weather.py       # dry/damp uniform grip + air density
│   │   └── wet_line.py      # wet μ(s,n): rubber corridor + puddles
│   ├── physics/
│   │   └── dynamics.py      # corner-speed limit, traction accel limit, braking decel limit
│   ├── optimization/
│   │   ├── racing_line.py   # geometric / shaped line + QSS speed solver
│   │   ├── trajectory.py    # Phase 5 CasADi / greedy optimized line
│   │   ├── safety.py        # Phase 7 driving modes, wall risk, tire stress
│   │   └── lap_time.py      # lap time integration + telemetry (g's)
│   ├── simulation/
│   │   ├── simulator.py     # Simulator: ties track+vehicle+tire+mode together
│   │   └── results.py       # append each completed lap to SQLite
│   └── visualization/
│       └── track_plot.py    # matplotlib: track layout, speed map, telemetry
├── data/
│   ├── tracks/               # (reserved for imported/saved track JSON)
│   ├── vehicles/              # subaru_brz.json, honda_fit.json, fia_f3.json
│   └── results/runs.db        # SQLite run log (one row per completed lap)
├── tests/                     # pytest suite (also runnable via tests/_run_all.py without pytest)
└── app/
    ├── main.py                # CLI demo entry point
    ├── gui.py                 # Phase 8 PySide6 GUI
    └── session.py             # shared car/track/run setup for CLI + GUI
```

### Why this structure

Each physical concern (track geometry, vehicle, tires, aero, weather,
dynamics limits, optimization, simulation orchestration, visualization) is
its own module with a single responsibility. `Simulator` wires a run;
`app/gui.py` is only a front end on that.

## The physics, briefly

**Track geometry** (`track/geometry.py`): tracks are built as a sequence of
`Straight(length)` and `Arc(radius, signed_angle)` segments, integrated
analytically from a starting pose. This is exact — no accumulated numerical
error — which is why a segment list designed to close (e.g. 4 arcs of +90°
= 360° total turning, consistent straight lengths) closes to floating-point
precision. The V1 default track is a **rounded rectangle with 4
independently-sized corner radii**, chosen specifically so different
vehicles will visibly prefer different speeds through each corner.

**Powertrain (Phase 10a)** (`vehicle/powertrain.py`, `physics/dynamics.py`):
drive force is `T(rpm) × gear × final × η / r` in the best legal gear, then
capped by the *driven* axle's leftover friction circle. Front/rear loads
include static split, aero at the center of pressure, and `m a_x h / L`
transfer. FWD/RWD/AWD and `brake_bias_front` now change the lap, not just
the JSON label.

**Grip & aero** (`vehicle/tires.py`, `vehicle/bicycle.py`, `vehicle/aero.py`):
```
F_drag       = 0.5 * rho * C_D * A * v^2
F_downforce  = 0.5 * rho * C_L * A * v^2
N_f, N_r     = static split + Cop*downforce ± m a_x h / L
D_y,i        = μ_y(N_i) * N_i     (Pacejka peak; μ load-sensitive)
D_x,i        = μ_x(N_i) * N_i
F_y,f        = (b/L) * m v^2 |κ|  (bicycle yaw balance, not load split)
F_y,r        = (a/L) * m v^2 |κ|
(Fx/Dx)^2 + (Fy/Dy)^2  <=  u_max^2
```
The first axle to hit `D_y` limits the corner (understeer if the front
saturates first). B, C, E reconstruct slip angle/ratio for telemetry; they
do not change the QSS speed limit. Coefficients in the vehicle JSON are
illustrative, not a fitted tire.

**Thermal / wear (Phase 10c)** (`vehicle/thermal.py`): each axle is three
lumps (surface / carcass / rim). Heat `k_heat u^2 N v` lands on the
**surface** only; conduction couples surface↔carcass↔rim, with convection
on the surface and the rim. Grip uses **surface** temperature in the same
quadratic window around `T_opt`. Greedy and CasADi still score **one flying
lap** with two-pass QSS (`μ(T0)` → T(s) → `μ(T_surface)`), including wet
`grip_s`. A stint is not inside the NLP: `Simulator(n_laps=N)` freezes that
line and marches N laps carrying zone temps and wear,
`μ_wear = clip(1 − W, μ_floor, 1)`. Default `N=1` is today’s flying lap.
Not a fitted tire and not a 3D carcass mesh. Coefficients are illustrative.

**Elevation** (`track/elevation.py`, `physics/dynamics.py`): the road has a
height `z(s)` defined on the centerline and used by **every** racing line
(centerline, shaped, and optimized). Path accel in QSS is
`a_tire_aero − g sin(θ)` along the 3D segment. Normal load is
`mg cos(θ)cos(φ) + aero + m v² κ_v + m v² κ sin(φ)`. Optional bank `φ(s)`
is roll about the centerline, default 0, constant across the width — not a
bowl, so `n(s)` cannot pick a high groove. Spa has **no** bank map (do not
invent Eau Rouge camber). Use `Track.with_bank` only for circuits that
have camber, or for tests. The rounded rectangle stays flat unless you
call `Track.with_hill`. Spa `z(s)` is the circuit’s published altitude vs
7004 m chainage (AMSL), scaled onto the TUM/OSM centerline — not a DEM or
laser survey.

**Cornering speed limit** (`physics/dynamics.py`): bicycle yaw balance
asks each axle for `Fy` in proportion to its lever arm. The slower of the
two axles to `D_y` sets `v`. With constant μ and no aero on a flat road
both axles saturate together at `v_max = sqrt(mu*g*r)` — verified by a
dedicated test. On a grade the cap is combined slip at `a_path = 0`
(`F_x = drag + m g sin θ`, load transfer `a_lon = g sin θ`), not pure
lateral. On a bank, `F_y = m v^2 κ − m g sin φ` (into-bank faster,
off-camber slower). With aero, load sensitivity, grade, or bank the
solver bisects on `v^2`.

**Speed profile solver** (`optimization/racing_line.py`): the standard
forward-backward quasi-steady-state pass. Start at the point with the lowest
corner-speed limit (guaranteed achievable), sweep forward applying
traction-limited acceleration clipped to each point's corner limit, then
sweep backward applying braking-limited deceleration so the car actually has
room to slow down before each corner. Repeated for a few passes so the
closed-loop seam converges. (Earlier in development this had a subtle bug
where the seam between the last point and the start point wasn't
braking-checked, producing a spurious multi-hundred-g "phantom braking"
spike — now fixed and covered by
`test_speed_profile_respects_corner_speed_limit_everywhere`.)

**Driving modes (Phase 7)**: each mode is a Pacejka-ellipse utilization cap
`u_max` plus weights on a scalar objective
`J = w_time*lap_time + w_risk*wall_risk + w_tire*tire_stress`.
Attack is minimum-time (`u_max = 1`, risk weights 0). Race and Safe leave
grip and wall margin, and the optimizer may refuse a wider line if J gets
worse. This is not a crash-probability model. Tire temperature is Phase 10c.

## Known limitations (intentional, tracked for later phases)

- Tire model is an axle-equivalent Pacejka sine MF on a bicycle, with an
  elliptical combined-slip envelope, lumped load sensitivity, and a 3-zone
  thermal/wear pass (surface grip). **Not yet:** a fitted tire, a 3D carcass
  mesh, compound, camber, inflation, or left/right load transfer. A stint
  is a frozen-line post-pass (`n_laps`), not part of the racing-line NLP.
- Elevation is centerline `z(s)` plus optional `φ(s)` (default 0). Not a
  3D bowl / `φ(n)`, so the optimizer cannot pick a high-line. Spa `φ = 0`.
  Heights are published circuit-plan altitudes interpolated between
  stations, not a measured DEM.
- Extra track layouts are factory functions on the existing
  `Straight`/`Arc` builder, not a redesign.
- Weather: dry/damp are a uniform grip scale; wet is combined slip on a
  deterministic μ(s,n) (rubber stripe + geometry puddles), not a rain
  intensity or standing-water CFD model. Air density still follows
  ambient temperature.
- No vehicle has been validated against real-world data — vehicle JSON
  files are clearly labeled "illustrative, unvalidated."

## Roadmap

| Phase | Content | Status |
|---|---|---|
| 1 | Track representation, geometry, visualization | ✅ Done |
| 2 | Vehicle, tires, aero, basic dynamics limits | ✅ Done |
| 3 | Geometric racing line + speed profile + lap time | ✅ Done |
| 4 | Vehicle-specific heuristic line (`shaped`) | ✅ Done (experimental; often slower) |
| 5 | Nonlinear / time-optimal line (`optimized`) | ✅ Done |
| 6 | Weather (wire up `weather.py`) | ✅ Done (damp scale + wet μ(s,n)) |
| 7 | Safety model + friction-circle / load-sensitive tires | ✅ Done |
| 8 | PySide6 GUI | ✅ Done |
| 9 | Validation against real data / other simulators | Planned (after more physics) |
| 10a | Torque curve + F/R split / load transfer | ✅ Done |
| 10b | Pacejka / bicycle tires | ✅ Done |
| 10c | Lumped thermal / wear | ✅ Done |
| — | Centerline elevation z(s) | ✅ Done |
| — | True wet line μ(s,n) | ✅ Done (not rain intensity) |
| — | Bank φ(s) | ✅ Done (default 0; Spa unbanked; not a bowl) |
| 11 | Measured track from 2D LiDAR | Future goal |

Later physics: a banked bowl so `n(s)` can pick a high groove.

### Phase 11: Measured track from 2D LiDAR

Future goal. Not started. Not implemented.

This phase is **measured track in, optimized line out**. It is not Phase 9
(validation against real laps), not Phase 10a (torque curve and axle split,
already done), and not Pacejka, thermal/wear, elevation, or a wet line.

**What the sensor gives.** A 2D spinning LiDAR (RPLidar or LD06 class; the
lab unit is only about 72 points per spin and is too coarse for a clean
wall) sits level in the middle of a physical loop, at wall height. One
revolution returns a ring of points. Those points are the **walls**, not
the racing line. A single flat scan does not see banking or curbs.

**How the scan becomes a track this repo already understands.** Tracks are
a closed sequence of `Straight(length)` and `Arc(radius, signed_angle)`
segments, integrated analytically, which is why formula tracks close to
about 1e-13 m. A raw scan will not close that tightly because of noise.
The future work is to turn the ring into a centerline, simplify it to a
few straights and arcs, and **force geometric closure** so `Track` can
load it the same way it loads a formula track or the Spa centerline CSV.

- If only one edge was taped, offset that edge by half the track width
  to get the centerline.
- If both walls were scanned, the centerline is the middle.

`data/tracks/` is the reserved place for an imported track later. There
is no LiDAR loader yet. When one exists, it should accept a closed
`Straight`/`Arc` list (or an equivalent closed centerline table in the
same spirit as `data/tracks/spa.csv`: `x_m`, `y_m`, and left/right
half-widths) after the scan has already been simplified and forced
closed — not a raw polar ring of noisy hits.

**How the optimizer runs on it.** Feed that closed centerline into the
existing `Simulator`. Cars stay the current JSON vehicles (Subaru BRZ,
Honda Fit, FIA F3). Modes stay Attack / Race / Safe (friction-circle
caps 1.00 / 0.92 / 0.75). The racing line uses the existing solver:
greedy outside-apex-outside, then a CasADi/IPOPT polish whenever CasADi
is available. IPOPT uses 25 iterations when the NLP has 12 or fewer
decision variables (`n_z = 2 × corners`), and 8 iterations otherwise
(Spa: 27 curvature peaks, 54 variables → 8). The output is a
simulated racing line and lap time, plotted like the current track plot
(centerline plus speed-colored line). It does not drive a physical car.
A printed figure is a top-down plot. A 3D-printed track would only be
those walls extruded, and that is out of scope for the software.

**What this phase is not.** It is not validation (Phase 9). Numbers stay
illustrative and unvalidated. It is not elevation, Pacejka, tire
thermal, or a wet line. It does not replace analytic tracks or Spa. It
does not claim the scan closes to 1e-13 m. Closure of the fitted
`Straight`/`Arc` list is the requirement. The raw points are noisy.

## Testing

```bash
pytest                    # preferred
python tests/_run_all.py  # fallback runner if pytest isn't installed
```

Coverage: track geometry closure and curvature correctness, tire/vehicle
JSON round-trip, physics limits (corner-speed formula matches the classical
closed form with zero downforce, downforce/grip/power monotonicity), and
full-pipeline integration tests (positive finite lap time, speed never
exceeds the corner limit, Safe mode is provably slower than Attack mode,
higher-power/higher-downforce/higher-grip vehicles are provably faster).

## Disclaimer

This is an educational/portfolio engineering simulation tool. Nothing in
this repository should be treated as validated real-world vehicle dynamics
data, and results should never be used as real-world driving guidance.
