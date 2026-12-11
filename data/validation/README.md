# Validation traces (Phase 9)

Drop a logged speed trace here. The sim **overlays** it; it does not fit `tire_mu`.

## CSV format

Header row, comma-separated:

```
s_m,v_mps
```

`s_m,v_kmh` or `distance_m,speed_kmh` also work. Compare on **lap fraction**, so OSM Spa vs a 7 km GPS lap still overlays.

Example filename: `f3_spa_speed.csv`

Then:

```bash
python3 -m app.correlate --csv data/validation/f3_spa_speed.csv
python3 -m app.correlate --line shaped
```

Or in the GUI: **Overlay v(s)…** (CSV, or a flying-lap GPX after you
have loaded the recon as the map). The GPX is projected onto that
centerline `s`; it is not a second track and it does not retune μ.

`targets.json` holds the published F3 Spa pole (2:04.253) as a **scalar** target only.

`spa_f3_offset.csv` is this sim's greedy racing line (`s_m,n_m`, left-positive Frenet offset), not a GPS log. Correlate uses it so the pole residual is not OSM-centerline-only. Rebuild with `python3 -m app.correlate --rebuild-line`.
