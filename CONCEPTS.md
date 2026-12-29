# Concepts

Shared domain vocabulary for this project — entities, named processes, and status concepts with project-specific meaning. Seeded with core domain vocabulary, then accretes as ce-compound captures and refreshes learnings; direct edits are fine. Glossary only, not a spec or catch-all.

## Data shapes

### Matching YAML
The per-event YAML a reader produces and `main.py` consumes (trigger calibration writes `<stem>_calibrated.yaml` for the same hand-off): one entry per `event_number`, each carrying that event's triggered DU ids, their arrival times, per-event `du_xyz` detector coordinates, and (for simulations) a `truth` block. It is the hand-off between reading ROOT files and every reconstruction stage.

Simulation files are distinguished by a `truth` block (and the reader/calibration context), not by whether the event carries a layout: all readers write `du_xyz`, and the trigger calibration pipeline adds it before `main.py` runs. The reader that produced the file decides the schema, not `main.py`.

### det_pos
Legacy/compatibility per-event detector coordinate map: detector id to `[x, y, z]` in metres. StarShape still embeds it alongside `du_xyz`; `main.py` can read it as a fallback/override, but `du_xyz` is the primary layout field. CoREAS writes `du_xyz` from the run tree, so it does not depend on an external static layout table at reconstruction time.

### du_xyz
Primary per-event detector layout map, detector id to `{x, y, z}` (or `[x, y, z]` in old caches) in metres. Trigger calibration, CoREAS and StarShape readers write it; `main.py` derives `<stem>_du_xyz.txt` from it and carries it through stage caches. Missing `du_xyz` is a hard error (exit code 2), not a cue to guess a layout.

Coordinates in this project have two possible z frames — height above local ground, or absolute altitude. Nothing in the data says which; see `docs/solutions/conventions/detector-z-frame-agl-vs-altitude.md`.

### Stage cache
A per-stage artifact next to the matching YAML (`_matched`, `_PWM`, `_SWM`, …) holding that stage's output rows so a later run can skip recomputation. Validity is a signature comparison over the inputs the stage consumed, so changing an input file invalidates the cache instead of silently reusing stale rows.

### 源点 (Source point)
The fitted emission-point position `(xs, ys, zs)` a wave-front model returns: the plane-wave model fits a direction, the spherical-wave model fits this point, and downstream code turns it into a shower core and an Xmax altitude.

Changes to the fit's parameterisation move this point even when the physics is equivalent; validate a change against the fit's own error bars and against known-truth events, and check that the result does not depend on an arbitrary time origin.

## Reading data

### Truth block
The simulation-only block of a matching YAML carrying shower metadata (energy, direction, Xmax, site altitude). Real trigger data has none; its presence is the way the pipeline tells a simulation file from a measured one.

### Detector layout
The mapping from detector id to a position. In the pipeline the primary form is the per-event `du_xyz` field carried in matching YAML and through stage caches; readers/tools also use static tables (`calibration/_gp65_rtksort.txt` for RTK, `du_coords_CoreasDC2.txt` for CoREAS, `calibration/GRAND_GP65_RTK_positions_with13.csv` for RTK positions). Both forms must describe the same frame as the values they are compared against.
