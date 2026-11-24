# Concepts

Shared domain vocabulary for this project — entities, named processes, and status concepts with project-specific meaning. Seeded with core domain vocabulary, then accretes as ce-compound captures and refreshes learnings; direct edits are fine. Glossary only, not a spec or catch-all.

## Data shapes

### Matching YAML
The per-event YAML a reader produces and `main.py` consumes: one entry per `event_number`, each carrying that event's triggered DU ids, their arrival times, and (for simulations) a `truth` block. It is the hand-off between reading ROOT files and every reconstruction stage.

Whether an event carries its own detector layout is what distinguishes a simulation file from trigger data; the reader that produced the file decides that, not `main.py`.

### det_pos
The per-event detector coordinate map a matching YAML may embed: detector id to `[x, y, z]` in metres. Present for StarShape; CoREAS carries none and takes coordinates from a static layout file instead.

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
The mapping from detector id to a position, sourced either from a static layout table or embedded per event. Both exist in this repo, and the two must describe the same frame as the values they are compared against.
