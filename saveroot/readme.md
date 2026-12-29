# saveroot

PyROOT utilities to filter events and DUs from GRAND/PMO ROOT files using a selection YAML (e.g. `*_SWM.yaml`).

## Scripts

- **`select_events.py`** — **Event-level selection + metadata embedding**
  - Updates `trun` `data_generator` (` + selection`) and `data_generator_version` (`; selection (X)`, via `--sel-version`).
  - Copies selected entries from `teventadc` and `teventvoltage` by `index` (cross-checked against `event_number`).
  - Adds `status_X`, `status_Y`, `status_Z` (`vector<string>`) to `teventadc`, aligned with `du_id` (defaults to `"UNKNOWN"`).
  - Adds `gps_offset_WYB` (`vector<double>`) to both `teventadc` and `teventvoltage` from YAML `toffset` (leaves original `gps_offset` and `du_nanoseconds` untouched; `null`/missing → `NaN`).
  - With `--fill-positions` (or `--position-yaml`), populates `teventvoltage` `pos_x`/`pos_y`/`pos_z` from `du_xyz`.
  - No DU filtering.
- **`select_and_calibrate.py`** — **Event + DU selection and calibration**
  - Selects events by `index` and filters DUs by `du_id`, **always removing bad DUs** where any of `status_X`/`status_Y`/`status_Z` is not `"OK"` (missing status is treated as bad). Preserves original DU order in the ROOT entry and applies no multiplicity cut.
  - Updates `trun` metadata, slices per-DU branches, overwrites calibrated times, and populates `pos_x`/`pos_y`/`pos_z`.
  - Does not add `status_X/Y/Z` or `gps_offset_WYB` branches.

### Usage
```bash
# Event-level only
python saveroot/select_events.py --yaml <selection.yaml> -o <events.root>

# Event + DU selection + calibration
python saveroot/select_and_calibrate.py --yaml <final_SWM.yaml> -o <calibrated.root>
```
*(Requires PyROOT; run in the server `pmo_scripts` env or locally in `grandlib`.)*

---

## Changed Trees, Branches & Fields

### `select_events.py`

| Tree | Branch / Field | Change |
|---|---|---|
| `trun` | `data_generator` | Appends ` + selection` |
| `trun` | `data_generator_version` | Appends `; selection (X)` (`--sel-version`) |
| `teventadc` | `status_X`, `status_Y`, `status_Z` | **New** `vector<string>` branches from YAML (defaults to `"UNKNOWN"`) |
| `teventadc`, `teventvoltage` | `gps_offset_WYB` | **New** `vector<double>` branch from YAML `toffset` (`null`/missing → `NaN`); original `gps_offset` and `du_nanoseconds` unchanged |
| `teventvoltage` | `pos_x`, `pos_y`, `pos_z` | Populated from YAML `du_xyz` when `--fill-positions` / `--position-yaml` is passed |

### `select_and_calibrate.py`

No branches are added or removed at the schema level; all edits happen within existing branches (and DUs with any non-`"OK"` channel in `status_X`/`status_Y`/`status_Z` are excluded from `keep_indices`):

| Tree | Branch / Field | Change |
|---|---|---|
| `trun` | `data_generator` | Appends ` + calibration + selection` (keeps `gtot`) |
| `trun` | `data_generator_version` | Appends `; calibration (X) and selection (X)` (`--cal-version` / `--sel-version`) |
| `teventadc`, `teventvoltage` | `du_count` | Set to `len(surviving_dus)` (was `0` in raw file) |
| `teventadc`, `teventvoltage` | 1D per-DU `vector<...>` branches (`du_id`, `event_id`, `trigger_*`, `atm_*`, `gps_long/lat/alt/...`, `ioff`, etc.) | Sliced to surviving DUs |
| `teventadc`, `teventvoltage` | `gps_time` | Sliced in 3-element chunks (`3 * n_du`); values unchanged |
| `teventadc`, `teventvoltage` | 2D `vector<vector<...>>` branches (`digi_*`, `channel_*`, `trace_0..3`, `trace_x/y/z`) | Sliced to surviving DUs |
| `teventadc`, `teventvoltage` | `du_nanoseconds` | Overwritten from YAML `time[du]` |
| `teventadc`, `teventvoltage` | `du_seconds` | Overwritten from YAML `seconds[du]` when present; otherwise kept unchanged |
| `teventvoltage` | `pos_x`, `pos_y`, `pos_z` | Populated from YAML `du_xyz[du]` (`{x, y, z}` or `[x, y, z]`) |
| `teventadc`, `teventvoltage` | Event scalars (`event_number`, `run_number`, `time_seconds`, `time_nanoseconds`, etc.) | Unchanged |

---

## What Is Still Missing

1. **`seconds` in `_SWM.yaml`**: Not yet present in the current YAML; `select_and_calibrate.py` currently warns and keeps the original `du_seconds` for surviving DUs.
2. **Final version numbers (`X`)**: `cal_version` and `sel_version` default to `"X"` placeholders (versioning scheme, e.g. git commit / tag, to be finalized).
3. **End-to-end validation**: `select_events.py` has been verified on `saveroot/test_data/` (`113` events); `select_and_calibrate.py` passed a synthetic 2-event PyROOT 6.34.10 smoke test on 2026-12-25 (status filtering, GPS offset, `pos_x/y/z`, `trun` version fields), but still needs a run on the updated real `_SWM.yaml` for full validation.
4. **Downstream validation**: Confirm `grandlib` / downstream consumers accept the updated `du_count`, `trun.data_generator_version`, and `teventvoltage` `pos_x/y/z` values.
