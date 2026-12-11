# Vehicle-Specific Racing Line & Lap-Time Optimization Simulator

A physics-based simulator that computes a vehicle-specific speed profile and
lap time for a given track, vehicle, tire grip, and driving mode. The central
engineering goal of this project is that the result should depend on **which
car** you simulate, not just the track shape.

> **Status:** Phases 1–8 plus Phase 10a–10c physics (torque/axle split,
> Pacejka bicycle tires with 4-corner load transfer, 3-zone thermal/wear +
> optional stint), centerline elevation z(s), optional bank φ(s) (default 0;
> Spa has none), a spatial wet line μ(s,n), lap replay with sectors, a
> desktop driver HUD (Δ vs the previous sim lap on the same track), and
> Phase 9 overlay (hot flying-lap T₀ + v(s) CSV / published-pole residual).
> Nothing here is validated against a real vehicle or track unless explicitly
> stated — treat all numbers as illustrative engineering-simulation output,
> not ground truth. Do not retune `tire_mu` to fake a pole time.

## What it does

- Generates a closed-loop, mathematically exact 2D track (rounded rectangle
  with 4 independently-sized corners) from analytic geometry — no numerical
  drift, verified to close to ~1e-13 m — and can load Spa from a centerline CSV.
- Models a configurable vehicle (mass, powertrain, drivetrain, drag, downforce,
  brakes, tire grip) loaded from JSON. Drive force comes from a torque curve
  × gears; FWD/RWD/AWD and brake bias use front/rear load transfer.
- Computes speed-dependent tire grip (Pacejka peaks on a bicycle with
  4-corner left/right load transfer, elliptical combined slip, load
  sensitivity, optional camber/inflation scale on D, 3-zone μ(T_surface) and wear)
  and aerodynamic downforce/drag.
- Solves a vehicle-specific speed profile along a line using the standard
  **quasi-steady-state forward-backward pass**.
- Optimizes a vehicle-specific racing line (`line_mode="optimized"`).
- Driving modes (Attack / Race / Safe) cap friction-circle utilization and
  minimize `J = w_t*lap_time + w_r*wall_risk + w_s*tire_stress`.
- Integrates lap time and derives telemetry (speed, g's, friction utilization).
- Plots the track, a speed-colored racing line, and telemetry channels.
- Desktop GUI (`python3 -m app.gui`) to pick car / track / mode / weather / line
  and run the same Simulator without the CLI. **CSV…** loads a meters
  centerline; **GPX…** loads a lat/lon recon lap (drive the middle, then
  type Width). After a run, **Lap replay**
  plays a dot along the line at QSS \(v(s)\) (slows in braking, speeds up on
  straights) with a speedometer, sector times, and lap time. Spa uses
  FIA-style S1–S3 (Les Combes / Stavelot / finish); the rectangle and
  chicane get four created sectors. **Open HUD** is a sim-coach popup:
  a **driver-forward** view of the racing line on the road ahead,
  estimated 4-corner loads, and Δ vs the previous lap on this track.
  It is not a 3D game, not a live LiDAR gap, not TPMS, and not driving
  advice. GUI default is **hot tires** (T₀ = T_opt, flying lap). Uncheck
  to start at 30 °C track temperature. **Overlay v(s)…** is Phase 9
  (CSV or flying-lap GPX; not a μ fit).
- Every completed lap (including unvalidated / fallback runs) appends one row
  to `data/results/runs.db` (tracked in git).

**Deferred:** a banked bowl / φ(n) (high-line), a fitted combined-slip tire,
measured Spa φ, and a **measured track** (LiDAR walls or a driven GPS path)
fed into this same optimizer and HUD (Phase 11). Phase 9 is an overlay /
residual report, not a claim that the sim matches pole.

## Quick start

```bash
cd VehicleRacingOptimizer
pip install -r requirements.txt
python3 -m app.main                 # CLI demo, writes plots to ./output/
python3 -m app.gui                  # Phase 8 desktop GUI (hot tires default)
python3 -m app.correlate            # Phase 9: F3 Spa centerline+racing line vs pole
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
│   │   ├── gpx.py           # GPX recon lat/lon → local meters (not NMEA / LiDAR)
│   │   └── track.py         # Track class: centerline, z, boundaries, curvature queries
│   ├── vehicle/
│   │   ├── vehicle.py       # Vehicle config dataclass, JSON load/save
│   │   ├── powertrain.py    # torque curve × gears (Phase 10a)
│   │   ├── tires.py         # Pacejka MF peaks + ellipse; camber/inflation on D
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
│   ├── visualization/
│   │   ├── track_plot.py    # matplotlib: track layout, speed map, telemetry
│   │   ├── lap_replay.py    # sector splits + QSS playback interpolation
│   │   └── driver_hud.py    # ghost Δt, 4-corner sample, driver-forward view
│   └── validation/
│       └── correlate.py     # Phase 9 overlay v(s); not a μ fit
├── data/
│   ├── tracks/               # spa.csv today; reserved for lidar/GPS imports (Phase 11)
│   ├── vehicles/              # subaru_brz.json, honda_fit.json, fia_f3.json
│   ├── validation/            # optional logged v(s) CSV + published-pole scalar
│   └── results/runs.db        # SQLite run log (one row per completed lap)
├── tests/                     # pytest suite (also runnable via tests/_run_all.py without pytest)
└── app/
    ├── main.py                # CLI demo entry point
    ├── correlate.py           # Phase 9 F3 Spa overlay vs pole / CSV
    ├── gui.py                 # Phase 8 PySide6 GUI
    ├── hud.py                 # always-on-top driver HUD dialog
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
ΔN           = m a_y h / t        (ay > 0 loads the right; χ = roll stiffness)
D_y,corner   = μ_y(N) * N * peak_scale   (inner/outer; λ bites here)
F_y,f        = (b/L) * m v^2 |κ|  (bicycle yaw balance, not load split)
F_y,r        = (a/L) * m v^2 |κ|
(Fx/Dx)^2 + (Fy/Dy)^2  <=  u_max^2   (ellipse leftover summed per corner)
```
The first axle to hit `D_y` (sum of inner+outer) limits the corner
(understeer if the front saturates first). Default camber/inflation
`peak_scale` is 1. B, C, E reconstruct slip angle/ratio for telemetry; they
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

- Tire model is a Pacejka sine MF on a bicycle, with an elliptical
  combined-slip envelope, load sensitivity, 4-corner left/right transfer,
  optional camber/inflation scales on D, and a 3-zone thermal/wear pass
  (surface grip, still per axle). **Not yet:** a fitted tire, a 3D carcass
  mesh, compound, or roll-camber gain. Default camber/pressure are identity
  (JSON cars do not invent an F3 setup). A stint is a frozen-line post-pass
  (`n_laps`), not part of the racing-line NLP.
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
  files are clearly labeled "illustrative, unvalidated." Phase 9 reports
  Δ vs a published pole and RMSE vs a logged v(s) if you drop a CSV.
  It does **not** retune `tire_mu` to chase 2:04.
- The driver HUD is a **laptop sim coach**: Δ vs the previous completed
  run on the same track, estimated 4-corner loads, axle surface T. It is
  not in-car, not TPMS, not a LiDAR gap to the car ahead, and not driving
  advice. Sector times vs the previous lap are not on the HUD yet.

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
| — | Lap replay (QSS v(s), sectors, speedometer) | ✅ Done |
| — | Driver HUD (forward line, estimated tires, Δ vs last lap) | ✅ Done (sim; not in-car) |
| 9 | Overlay vs logged v(s) / published pole (not a μ fit) | Started |
| 10a | Torque curve + F/R split / load transfer | ✅ Done |
| 10b | Pacejka / bicycle tires | ✅ Done |
| 10c | Lumped thermal / wear | ✅ Done |
| — | Centerline elevation z(s) | ✅ Done |
| — | True wet line μ(s,n) | ✅ Done (not rain intensity) |
| — | Bank φ(s) | ✅ Done (default 0; Spa unbanked; not a bowl) |
| — | 4-corner L/R transfer + camber/inflation on D | ✅ Done (not a carcass mesh) |
| 11 | Measured track → this optimizer → HUD vs last lap | Future goal |

Later physics: a banked bowl so `n(s)` can pick a high groove.

### Phase 9: Overlay, not a μ fit

Started. This is **not** “we hit 2:04.”

The accuracy path is: correlate first, then add physics that a logged
trace actually needs. Ranked leftovers still out of this slice: GPS /
optimized line as the headline (hours on Spa), measured φ if a DEM
exists, fitted combined-slip later.

**What is in:**

1. **Hot flying-lap T₀.** `Weather.tire_start="hot"` starts the 3-zone
   heat march at `ThermalModel.t_opt_c`. CLI and pytest still default to
   `track_temp_c` (30 °C) so existing numbers stay comparable. The GUI
   checkbox **Hot tires** is on by default. Telemetry \(T(s)\) starts at
   T₀ (one wrap). An extra hidden wrap used to cool F3 Spa onto
   \(\mu_\text{floor}\) for both settings, so lap time did not move.
2. **v(s) overlay.** Drop a CSV at `data/validation/` (`s_m,v_mps` or
   `s_m,v_kmh`). `python3 -m app.correlate` runs F3 Spa Attack on the
   **OSM centerline and the Phase 5 racing line**, prints Δ vs the
   published 2025 pole (2:04.253), and writes
   `output/f3_spa_correlation.png`. The racing line is greedy thermal QSS
   (CasADi polish only when \(n_z \le 12\); Spa is 54 vars). A stored
   `data/validation/spa_f3_offset.csv` skips the rebuild. `--line shaped`
   is still the slow heuristic. RMSE is on lap fraction.
3. **Published pole is a scalar only.** `data/validation/targets.json`
   holds 124.253 s. There is no MoTeC file in this repo.

**What is not:** retuning `fia_f3.json` `tire_mu` to close the gap.
The OSM centerline plus an unvalidated JSON car is expected to miss
pole. Shaped is a cheap geometric heuristic (often slower than
centerline). The pole residual is meant to be read on the **optimized /
stored n(s) line**, not OSM centerline. Do not invent Spa φ.

### Phase 11: Measured track → optimizer → HUD

GPX recon import is in. LiDAR walls are not.

The product is **map a real loop, then use everything this repo already
does.** LiDAR (or a driven GPS path) is only the **mapper**. The racing
line still comes from the QSS optimizer given **this car, these tires,
this weather**. The HUD already compares a sim lap to the previous one
on the same track; Phase 11 is feeding it a *measured* circuit and
showing sector splits vs that previous lap.

```
scan or drive a closed loop
        ↓
  closed centerline Track   (data/tracks/, same table as spa.csv)
        ↓
  Simulator (JSON car + Pacejka/thermal + dry/damp/wet)
        ↓
  optimized line + v(s)     (changes when μ, wear, or weather change)
        ↓
  GUI HUD: line, estimated 4-corner loads, Δ(s) and sectors vs last lap
```

It is not Phase 9 (correlation). It does not range the kart ahead. It
does not pick the line from the sensor. It is not a live in-car
Catalyst clone.

**What the mapper gives.** Two equivalent inputs; LiDAR is still unfinished:

- **2D LiDAR (lab / small loop).** A spinning unit at wall height returns
  a ring of **walls**, not the racing line. One flat scan does not see
  banking or curbs. The lab unit (~72 points/spin) is too coarse for a
  clean wall; a denser 2D lidar can do a taped indoor loop. If only one
  edge is taped, offset by half the track width; if both walls are
  scanned, the centerline is the middle.
- **Driven path (GPS or logged x,y).** The path of a reconnaissance lap
  *is* the centerline (first closed lap if the file has several; no
  averaging in V1). This is the practical mapper for an amateur outdoor
  loop. The GUI **GPX…** button converts lat/lon to local meters, then
  the same `Track` as a meters CSV. Type ribbon width; it is not in the
  file. A flying lap is the wrong map — drive the middle. Famous circuits
  still use a meters CSV (Spa), not an in-traffic GPX.

Raw points will not close to 1e-13 m. Force geometric closure, then load
like Spa. `data/tracks/` is reserved for that file. There is a GPX recon
loader; there is no lidar or NMEA loader — do not dump a polar ring or a
raw NMEA stream into `Track`.

**What is already wired downstream (do not rebuild).** Feed that
`Track` into the existing `Simulator`. Cars stay the JSON vehicles
(Subaru BRZ, Honda Fit, FIA F3 — illustrative). Modes stay Attack /
Race / Safe. Weather still moves the line (`μ(s,n)` when wet). CasADi
polishes when available (25 IPOPT iters if `n_z ≤ 12`). Spa is 27 peaks /
54 vars — greedy only, no IPOPT finite-diff (that was another ~200 thermal
QSS evals). A stored `spa_f3_offset.csv` is one QSS. Lap replay already plays QSS \(v(s)\) with
FIA-style sectors on Spa and four created sectors on the rectangle.
The HUD already shows the line, estimated corner loads, sector times vs
the previous lap, and `Δ = t_live(s) − t_ghost(s)` vs the previous
completed run on the same track. GPX recon import is in. A flying-lap
GPX overlay projects onto the map's `s` (Correlation tab; not a μ fit).
Phase 11 still needs LiDAR walls.

**What this phase is not.** Not validation. Numbers stay unvalidated.
It does not replace analytic tracks or Spa. It does not claim the scan
closes to 1e-13 m. It is not bumper-range timing, not TPMS, and not
real-world driving guidance. A 3D-printed extrusion of the walls is
out of scope.

## Testing

```bash
pytest                    # preferred
python tests/_run_all.py  # fallback runner if pytest isn't installed
```

Coverage: track geometry closure and curvature correctness, tire/vehicle
JSON round-trip, physics limits (corner-speed formula matches the classical
closed form with zero downforce when λ = 0; 4-corner load sensitivity
slows a 1 g turn), HUD ghost Δ vs self / slower lap, and full-pipeline
integration tests (positive finite lap time, speed never exceeds the
corner limit, Safe mode is provably slower than Attack mode,
higher-power/higher-downforce/higher-grip vehicles are provably faster).

## Disclaimer

This is an educational/portfolio engineering simulation tool. Nothing in
this repository should be treated as validated real-world vehicle dynamics
data, and results should never be used as real-world driving guidance.
