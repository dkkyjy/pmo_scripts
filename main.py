import os
import sys
import json
import yaml
import argparse
import numpy as np
from logger_config import logger

from find_event.io import load_data_from_file
from find_event import plotting as fe_plot
from find_event import matching_times_graph as fe_mt
from find_event import plane_wave_model_gradient as fe_pwm
from find_event import pwf_refine as fe_pwf_refine
from find_event import spherical_wave_model_nopenal as fe_swm
from find_event import time_difference_fingerprint as fe_tdf

_Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_Dumper = getattr(yaml, "CSafeDumper", yaml.SafeDumper)


def _load_event_metadata_map(source):
    """Project per-event metadata from a matching YAML (path or parsed payload)."""
    data = _read_yaml_dict(source)
    if not isinstance(data, dict):
        return {}

    metadata = {}
    for key, payload in data.items():
        if not isinstance(payload, dict):
            continue
        metadata[key] = {
            "du_id": payload.get("du_id", None),
            "time": payload.get("time", None),
            "signal": payload.get("signal", None),
            "run_number": payload.get("run_number", None),
            "event_number": payload.get("event_number", None),
            "datetime": payload.get("datetime", None),
            "gps_time": payload.get("gps_time", None),
            "file": payload.get("file", None),
            "index": payload.get("index", None),
            "truth": payload.get("truth", None),
            "det_pos": payload.get("det_pos", None),
            "du_gps": payload.get("du_gps", None),
            "du_xyz": payload.get("du_xyz", None),
        }
    return metadata


def _load_det_pos_by_event(matching_file):
    """Load per-event detector coordinates embedded in a matching YAML file.

    StarShape files carry no static detector-coordinate file: each event embeds
    its own ``det_pos`` mapping. Returns ``(by_event, is_simulation)``:

    * ``by_event`` — ``{event_key: {det_id(int): np.array}}`` when at least one
      event has an embedded ``det_pos``, else ``None`` (callers fall back to the
      static ``det_pos_file`` layout).
    * ``is_simulation`` — whether the YAML came from a simulation reader. Those
      events carry a ``truth`` block and a synthetic ``gps_time``; CoREAS embeds
      no ``det_pos`` and can only be told apart from trigger data by that block.
    """
    data = _read_yaml_dict(matching_file)
    if not isinstance(data, dict):
        return None, False

    by_event = {}
    is_simulation = False
    for key, payload in data.items():
        if not isinstance(payload, dict):
            continue
        if isinstance(payload.get("truth"), dict):
            is_simulation = True
        det_pos = payload.get("det_pos", None)
        if not isinstance(det_pos, dict) or not det_pos:
            continue
        by_event[key] = {
            int(det_id): np.asarray(position, dtype=float)
            for det_id, position in det_pos.items()
        }

    return (by_event or None), is_simulation


# =========================
# Command line argument parsing (modular entry)
# =========================
def parse_args(argv):
    """
    Parse command line arguments:
      positional:
        matching_file: Input matching file path
      optional:
        --fig_name: Image figure name and output prefix
        --with-signal: Whether to process signal amplitude related processes

    Detector positions are always taken from the input YAML's per-event ``du_xyz``.
    """
    parser = argparse.ArgumentParser(
        description="Find events and reconstruct directions"
    )
    parser.add_argument("matching_file", help="Path to matching file")
    parser.add_argument("--fig_name", help="Image figure name and output prefix")
    parser.add_argument(
        "--with-signal",
        dest="with_signal",
        action="store_true",
        help="Whether to process signal amplitude related processes (such as signal amplitude fitting, signal related plotting, etc.). Adding this parameter will enable signal-related reading and analysis logic, disabled by default.",
    )
    parser.add_argument(
        "--force-recompute",
        dest="force_recompute",
        action="store_true",
        help="Ignore existing _matched/_PWM/_SWM cache files and recompute.",
    )
    parser.add_argument(
        "--skip-matching",
        dest="skip_matching",
        default=False,
        action="store_true",
        help="Skip the matching stage, assuming precomputed _matched cache files exist.",
    )
    parser.add_argument(
        "--skip-fingerprint",
        dest="skip_fingerprint",
        default=False,
        action="store_true",
        help="Skip the fingerprint stage and load source YAML payload directly.",
    )
    parser.add_argument(
        "--min-detectors",
        dest="min_detectors",
        type=int,
        default=5,
        help="Minimum number of detectors required in matching stage (default: 5).",
    )
    parser.add_argument(
        "--skip-footprint",
        dest="skip_footprint",
        default=False,
        action="store_true",
        help="Skip the customized shower-footprint shape filter between PWM and SWM (enabled by default).",
    )
    parser.add_argument(
        "--skip-ringcut",
        dest="skip_ringcut",
        default=False,
        action="store_true",
        help="Skip the customized d_max ring cut between PWM and SWM (enabled by default).",
    )
    parser.add_argument(
        "--skip-pwf-refine",
        dest="skip_pwf_refine",
        default=False,
        action="store_true",
        help=(
            "Skip the PWF refinement of the PWM direction (enabled by default: "
            "re-minimises the pairwise plane-wave residual from the PWM direction "
            "after reflecting it into zenith<=90, which removes the mirrored "
            "solutions and the residual zenith bias of the PWM optimiser)."
        ),
    )
    return parser.parse_args(argv[1:])


MATCHING_STATE_FIELDS = (
    "times",
    "signals",
    "du_ids",
    "run_numbers",
    "event_numbers",
    "files",
    "index",
    "datetimes",
    "gps_times",
)

DIRECTION_STATE_FIELDS = ("azimuths", "zeniths", "directions", "chi_squares")

PWM_STATE_FIELDS = MATCHING_STATE_FIELDS + DIRECTION_STATE_FIELDS


def _new_stage_state():
    return {field: {} for field in PWM_STATE_FIELDS}


def _reset_state_fields(state, fields):
    for field in fields:
        state[field] = {}


def _canonicalize_state_keys(state, canonical_keys, fields, stage_name):
    ordered_keys = list(canonical_keys)
    key_set = set(ordered_keys)

    for field in fields:
        current = state.get(field, {})
        if not isinstance(current, dict):
            current = {}

        orphan_keys = sorted(set(current.keys()) - key_set)
        if orphan_keys:
            logger.debug(
                "Canonicalization dropped {} orphan keys in stage '{}' field '{}': {}",
                len(orphan_keys),
                stage_name,
                field,
                orphan_keys,
            )

        state[field] = {key: current.get(key, None) for key in ordered_keys}

    return state


def _det_pos_table_from_yaml(matching_file, payload=None) -> str | None:
    """落地 YAML 的 per-DU ``du_xyz`` 为 ``ID x y z`` 表, 返回路径(没有则 ``None``)。

    内容不变时不重写: mtime 是下游每个 stage 的缓存输入。
    """
    candidates = [
        (matching_file, payload),
        (os.path.splitext(matching_file)[0] + "_position.yaml", None),
    ]
    rows = {}
    for candidate, candidate_payload in candidates:
        if candidate_payload is None and not os.path.exists(candidate):
            continue
        data = candidate_payload if candidate_payload is not None else _read_yaml_dict(candidate)
        for item in data.values():
            if not isinstance(item, dict):
                continue
            for du, xyz in (item.get("du_xyz") or {}).items():
                try:
                    rows[int(du)] = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
                except (TypeError, ValueError, IndexError):
                    continue
        if rows:
            logger.info(f"du_xyz 来自 {candidate}")
            break
    if not rows:
        return None
    table_path = os.path.splitext(matching_file)[0] + "_du_xyz.txt"
    text = "".join(f"{du} {rows[du][0]:.4f} {rows[du][1]:.4f} {rows[du][2]:.4f}\n"
                   for du in sorted(rows))
    if os.path.exists(table_path):
        try:
            with open(table_path) as handle:
                unchanged = handle.read() == text
        except OSError:
            unchanged = False
        if unchanged:
            logger.debug(f"Layout table unchanged, keeping mtime: {table_path}")
            return table_path
    with open(table_path, "w") as handle:
        handle.write(text)
    logger.info(f"Derived {len(rows)}-DU layout table from YAML du_xyz: {table_path}")
    return table_path


def _read_yaml_dict(source):
    """Load a YAML mapping (path or already-parsed dict); null payloads become ``{}``."""
    if isinstance(source, dict):
        return source
    with open(source, "r") as file_obj:
        return yaml.load(file_obj, Loader=_Loader) or {}


def _write_yaml_dict(file_path, payload):
    with open(file_path, "w") as file_obj:
        yaml.dump(payload, file_obj, Dumper=_Dumper)


def _stage_path(base_file, tag):
    """``<stem>.yaml`` -> ``<stem><tag>.yaml`` (suffixes are the downstream API)."""
    return f"{os.path.splitext(base_file)[0]}{tag}.yaml"


def _meta_file_for(cache_file):
    """Return the sidecar meta file path for a cache file."""
    return f"{cache_file}.meta.json"


def _build_file_signature(file_path):
    """Cache-validation signature: ``{path, exists, size, mtime_ns}`` (``None`` allowed)."""
    if file_path is None:
        return {"path": None, "exists": False}
    absolute_path = os.path.abspath(file_path)
    try:
        file_stat = os.stat(absolute_path)
    except OSError:
        return {"path": absolute_path, "exists": False}
    return {
        "path": absolute_path,
        "exists": True,
        "size": file_stat.st_size,
        "mtime_ns": file_stat.st_mtime_ns,
    }


def _build_stage_cache_meta(stage, inputs):
    return {
        "schema_version": 1,
        "stage": stage,
        "inputs": inputs,
    }


def _read_cache_meta(meta_file):
    if not os.path.exists(meta_file):
        return None
    try:
        with open(meta_file, "r") as file_obj:
            payload = json.load(file_obj)
        if not isinstance(payload, dict):
            logger.warning(f"Invalid cache meta payload type in {meta_file}, expected object.")
            return None
        return payload
    except Exception as exc:
        logger.warning(f"Failed to read cache meta file {meta_file}: {exc}")
        return None


def _write_cache_meta(meta_file, payload):
    with open(meta_file, "w") as file_obj:
        json.dump(payload, file_obj, indent=2, sort_keys=True)


def _cache_meta_is_valid(meta_file, expected_meta):
    cached_meta = _read_cache_meta(meta_file)
    if cached_meta is None:
        return False, "missing-or-unreadable"
    if cached_meta != expected_meta:
        return False, "signature-mismatch"
    return True, "ok"


def _required_fields_for_stage(stage, with_signal):
    base_fields = {"run_number", "event_number", "datetime", "gps_time",
                   "du_id", "file", "index", "time"}
    if stage in ("matching", "fingerprint"):
        required = set(base_fields)
    elif stage in ("pwm", "swm"):
        required = base_fields | {"chi_square", "zenith", "azimuth", "x", "y", "z"}
    else:
        raise ValueError(f"Unsupported stage for cache validation: {stage}")

    if with_signal:
        required.add("signal")
    return required


def _det_pos_payload(event_key, du_ids, positions_by_event):
    if not positions_by_event:
        return None
    coords = positions_by_event.get(event_key)
    if not coords:
        return None
    out = {}
    for du_id in du_ids or ():
        position = coords.get(int(du_id))
        if position is None:
            continue
        out[str(du_id)] = [float(v) for v in position]
    return out or None


def _validate_stage_cache_payload(stage, payload, with_signal):
    if not isinstance(payload, dict):
        return False, "top-level payload is not a dict"

    required_fields = _required_fields_for_stage(stage, with_signal)
    for event_key, row in payload.items():
        if not isinstance(row, dict):
            return False, f"row is not a dict for event {event_key}"
        missing = sorted(required_fields - set(row.keys()))
        if missing:
            return False, f"missing fields {missing} for event {event_key}"

    return True, "ok"


#: state field -> YAML row key (``directions`` is the only non-1:1 field).
_ROW_MAP = {
    "times": "time",
    "signals": "signal",
    "du_ids": "du_id",
    "run_numbers": "run_number",
    "event_numbers": "event_number",
    "files": "file",
    "index": "index",
    "datetimes": "datetime",
    "gps_times": "gps_time",
    "azimuths": "azimuth",
    "zeniths": "zenith",
    "chi_squares": "chi_square",
}


def _ingest_rows(state, rows, fields, with_signal, stage_name, canonical=None,
                 strict_time=False):
    """Populate ``state`` from cache/source rows, then align every field to one key set."""
    _reset_state_fields(state, fields)
    for key, row in rows.items():
        if not isinstance(row, dict):
            continue
        for field in fields:
            if field == "signals":
                state[field][key] = row.get("signal") if with_signal else None
            elif field == "directions":
                state[field][key] = np.array([row.get("x"), row.get("y"), row.get("z")])
            elif field == "times" and strict_time:
                state[field][key] = row["time"]
            else:
                state[field][key] = row.get(_ROW_MAP[field])
    _canonicalize_state_keys(
        state, canonical if canonical is not None else state["times"].keys(),
        fields, stage_name,
    )
    return state


def _plot_fit_if_needed(state, fig_prefix, label, plot_positions, plot_parameters):
    """Plot one fit family; plotting failures must not block cache generation."""
    if len(state["times"]) < 2:
        logger.warning(f"No events after filtering, skipping {label} plotting.")
        return
    try:
        plot_positions(
            state["datetimes"],
            state["directions"],
            state["chi_squares"],
            f"{fig_prefix}_{label}",
        )
        plot_parameters(
            state["datetimes"],
            state["directions"],
            state["chi_squares"],
            label,
            f"{fig_prefix}_{label}",
        )
    except Exception as exc:
        logger.warning(f"{label} plotting failed: {exc}")


def load_matching_source_metadata(source, with_signal, state):
    """Fill the matching-state fields from a reader/metadata YAML (the matcher's input)."""
    metadata = _load_event_metadata_map(source)
    return _ingest_rows(
        state, metadata, MATCHING_STATE_FIELDS, with_signal, "load-matching",
        strict_time=True,
    )


def load_fingerprint_source_metadata(matching_file, with_signal, state):
    """Fill the matching-state fields from ``_matched.yaml`` (or the input YAML)."""
    matched_file = _stage_path(matching_file, "_matched")
    source = matched_file if os.path.exists(matched_file) else matching_file
    return load_matching_source_metadata(source, with_signal, state)


def run_matching_stage(
    matching_file,
    metadata,
    det_pos_file,
    with_signal,
    force_recompute,
    state,
    min_detectors=5,
):
    """Run (or reuse) the causality-matching stage; returns ``(state, computed)``."""
    matched_file = _stage_path(matching_file, "_matched")
    matched_meta_file = _meta_file_for(matched_file)
    matching_computed = False
    expected_meta = _build_stage_cache_meta(
        "matching",
        {
            "matching_file": _build_file_signature(matching_file),
            "det_pos_file": _build_file_signature(det_pos_file),
            "with_signal": bool(with_signal),
            "min_detectors": int(min_detectors),
        },
    )

    use_cache = os.path.exists(matched_file) and not force_recompute
    if use_cache:
        is_valid, reason = _cache_meta_is_valid(matched_meta_file, expected_meta)
        if not is_valid:
            logger.info(f"Ignoring matched cache due to {reason}: {matched_file}")
            use_cache = False

    if use_cache:
        logger.info(f"Found cached matched file: {matched_file}, loading directly.")
        try:
            results = _read_yaml_dict(matched_file)
            is_payload_valid, reason = _validate_stage_cache_payload(
                "matching", results, with_signal
            )
        except Exception as exc:
            is_payload_valid = False
            reason = f"unreadable-cache: {exc}"

        if is_payload_valid:
            _ingest_rows(
                state, results, MATCHING_STATE_FIELDS, with_signal,
                "run-matching-cache", strict_time=True,
            )
            matching_computed = True
        else:
            logger.warning(
                f"Invalid matching cache payload in {matched_file}: {reason}; falling back to recompute."
            )
            use_cache = False

    if not use_cache:
        if force_recompute and os.path.exists(matched_file):
            logger.info(f"Force recompute enabled, ignoring cache: {matched_file}")

        logger.info(
            'Running matching stage with matching_file={}, det_pos_file={}, with_signal={}',
            matching_file, det_pos_file, with_signal,
        )

        times, signals, du_ids = fe_mt.optimized_read_matching_times_graph(
            state["times"],
            state["signals"],
            det_pos_file,
            min_detectors=min_detectors,
            force_recompute=force_recompute,
        )

        if len(times) < 1:
            return state, False

        results = {}
        for key in times.keys():
            meta = metadata[key] if key in metadata else {}
            signal = signals[key] if signals is not None else None
            results[key] = {
                "run_number": meta.get("run_number", None),
                "event_number": meta.get("event_number", None),
                "datetime": meta.get("datetime", None),
                "gps_time": meta.get("gps_time", None),
                "file": meta.get("file", None),
                "index": meta.get("index", None),
                "du_id": du_ids[key],
                "time": times[key],
            }
            # 仿真标记与原始布局必须穿过 _matched.yaml: 前者决定重跑时的布局判定,
            # 后者让下游(含再次 main.py)仍能看到读者写出的 du_gps/du_xyz
            for carried in ("truth", "det_pos", "du_gps", "du_xyz"):
                if meta.get(carried) is not None:
                    results[key][carried] = meta[carried]
            if with_signal:
                results[key]["signal"] = signal

        _write_yaml_dict(matched_file, results)
        _write_cache_meta(matched_meta_file, expected_meta)

        _ingest_rows(
            state, results, MATCHING_STATE_FIELDS, with_signal,
            "run-matching-recompute", strict_time=True,
        )
        matching_computed = True

    logger.info(f"Number of events after reading and filtering: {len(results)}")
    logger.info(f"{matched_file} has been written with matched results.")
    return state, matching_computed


def run_fingerprint_stage(
    matching_file,
    with_signal,
    force_recompute,
    state,
):
    """Run the fingerprint filter on the matching payload; returns ``(state, computed)``.

    The stage always recomputes: nothing downstream gates on a fingerprint cache hit,
    so the cache is write-only (it documents the filter output for external readers).
    """
    fingerprint_file = _stage_path(matching_file, "_fingerprint")
    fingerprint_meta_file = _meta_file_for(fingerprint_file)
    expected_meta = _build_stage_cache_meta(
        "fingerprint",
        {
            "matching_file": _build_file_signature(matching_file),
            "with_signal": bool(with_signal),
        },
    )

    if force_recompute and os.path.exists(fingerprint_file):
        logger.info(f"Force recompute enabled, ignoring cache: {fingerprint_file}")

    source_payload = _read_yaml_dict(matching_file)
    if not isinstance(source_payload, dict):
        raise ValueError("Top-level matching payload must be a mapping")

    results = fe_tdf.filter_fixed_sources_from_payload(source_payload)

    _write_yaml_dict(fingerprint_file, results)
    _write_cache_meta(fingerprint_meta_file, expected_meta)

    _ingest_rows(
        state, results, MATCHING_STATE_FIELDS, with_signal, "run-fingerprint",
    )

    logger.info(f"Number of events after fingerprint filtering: {len(state['times'])}")
    logger.info(f"{fingerprint_file} has been written with fingerprint results.")
    return state, True


def run_pwm_stage(
    matching_file,
    detector_positions,
    det_pos_file,
    with_signal,
    force_recompute,
    state,
    fig_prefix,
    metadata=None,
    detector_positions_by_event=None,
    skip_pwf_refine=False,
):
    """Run the plane-wave fit (and PWF refine); returns ``(state, computed)``.

    The stage always recomputes: the fingerprint stage always reports "computed", so
    a PWM cache hit is never taken; the cache is write-only.
    """
    pwm_fitted_file = _stage_path(matching_file, "_PWM")
    pwm_meta_file = _meta_file_for(pwm_fitted_file)
    expected_meta = _build_stage_cache_meta(
        "pwm",
        {
            "matching_file": _build_file_signature(matching_file),
            "det_pos_file": _build_file_signature(det_pos_file),
            "with_signal": bool(with_signal),
            "pwf_refine": not skip_pwf_refine,
        },
    )

    if force_recompute and os.path.exists(pwm_fitted_file):
        logger.info(f"Force recompute enabled, ignoring cache: {pwm_fitted_file}")

    metadata = metadata or {}
    _reset_state_fields(state, ("azimuths", "zeniths", "directions", "chi_squares"))

    directions, zeniths, azimuths, chi_squares = fe_pwm.plane_wave_model(
        state["times"],
        detector_positions,
        detector_positions_by_event=detector_positions_by_event,
    )

    if not skip_pwf_refine:
        directions, azimuths, zeniths, chi_squares = fe_pwf_refine.refine_directions(
            state["times"],
            detector_positions,
            directions,
            azimuths,
            zeniths,
            chi_squares,
            detector_positions_by_event=detector_positions_by_event,
        )

    results = {}
    for key in directions.keys():
        direction = directions[key]
        results[key] = {
            "run_number": state["run_numbers"].get(key, None),
            "event_number": state["event_numbers"].get(key, None),
            "datetime": state["datetimes"].get(key, None),
            "gps_time": state["gps_times"].get(key, None),
            "du_id": state["du_ids"][key],
            "file": state["files"].get(key, None),
            "index": state["index"].get(key, None),
            "time": state["times"][key],
            "chi_square": chi_squares[key],
            "det_pos": _det_pos_payload(
                key, state["du_ids"][key], detector_positions_by_event
            ),
            "zenith": zeniths[key],
            "azimuth": azimuths[key],
            "x": float(direction[0]),
            "y": float(direction[1]),
            "z": float(direction[2]),
        }
        if results[key]["det_pos"] is None:
            del results[key]["det_pos"]
        if with_signal:
            results[key]["signal"] = state["signals"][key]
        for carried in ("du_gps", "du_xyz"):
            value = (metadata.get(key) or {}).get(carried)
            if value is not None:
                results[key][carried] = value

    logger.info(f"Plane wave fitting completed for {len(results)} events, writing cache to {pwm_fitted_file}")
    _write_yaml_dict(pwm_fitted_file, results)
    _write_cache_meta(pwm_meta_file, expected_meta)

    for key, result in results.items():
        for field in MATCHING_STATE_FIELDS + ("azimuths", "zeniths", "directions", "chi_squares"):
            if field == "directions":
                state[field][key] = np.array([result["x"], result["y"], result["z"]])
            elif field == "signals":
                state[field][key] = result.get("signal") if with_signal else None
            elif field == "times":
                state[field][key] = result["time"]
            else:
                state[field][key] = result.get(_ROW_MAP[field])

    _canonicalize_state_keys(
        state, state["directions"].keys(), PWM_STATE_FIELDS, "run-pwm",
    )

    _plot_fit_if_needed(
        state, fig_prefix, "PWM",
        fe_plot.plot_reconstructed_positions_PWM,
        fe_plot.plot_fitting_parameters_PWM,
    )
    return state, True


def run_swm_stage(
    matching_file,
    detector_positions,
    det_pos_file,
    with_signal,
    force_recompute,
    state,
    fig_prefix,
    metadata=None,
    detector_positions_by_event=None,
    extra_cache_inputs=None,
):
    """Run the spherical-wave fit; returns ``(state, computed)``.

    Like PWM, the stage always recomputes: the PWM stage always reports "computed",
    so the SWM cache hit is never taken; the cache is write-only.
    """
    swm_fitted_file = _stage_path(matching_file, "_SWM")
    swm_meta_file = _meta_file_for(swm_fitted_file)
    expected_meta = _build_stage_cache_meta(
        "swm",
        {
            "matching_file": _build_file_signature(matching_file),
            "det_pos_file": _build_file_signature(det_pos_file),
            "with_signal": bool(with_signal),
            **(extra_cache_inputs or {}),
        },
    )

    if force_recompute and os.path.exists(swm_fitted_file):
        logger.info(f"Force recompute enabled, ignoring cache: {swm_fitted_file}")

    metadata = metadata or {}
    seed_directions = dict(state["directions"])
    _reset_state_fields(state, ("directions", "chi_squares"))
    directions, chi_squares, new_matches = fe_swm.spherical_wave_model(
        state["times"],
        detector_positions,
        seed_directions,
        detector_positions_by_event=detector_positions_by_event,
        prune_du1=True,
        prune_du2=False,
    )

    results = {}
    for key, new_match in new_matches.items():
        results[key] = {
            "run_number": state["run_numbers"].get(key, None),
            "event_number": state["event_numbers"].get(key, None),
            "datetime": state["datetimes"].get(key, None),
            "gps_time": state["gps_times"].get(key, None),
            "du_id": state["du_ids"][key],
            "file": state["files"].get(key, None),
            "index": state["index"].get(key, None),
            "time": new_match,
            "azimuth": float(state["azimuths"][key]),
            "zenith": float(state["zeniths"][key]),
            "x": float(directions[key][0]),
            "y": float(directions[key][1]),
            "z": float(directions[key][2]),
            "chi_square": float(chi_squares[key]),
            "det_pos": _det_pos_payload(
                key, state["du_ids"][key], detector_positions_by_event
            ),
        }
        if results[key]["det_pos"] is None:
            del results[key]["det_pos"]
        if with_signal:
            results[key]["signal"] = state["signals"][key]
        for carried in ("du_gps", "du_xyz"):
            value = (metadata.get(key) or {}).get(carried)
            if value is not None:
                results[key][carried] = value

    logger.info(f"Spherical wave fitting completed for {len(results)} events, writing cache to {swm_fitted_file}")
    _write_yaml_dict(swm_fitted_file, results)
    _write_cache_meta(swm_meta_file, expected_meta)

    for key, result in results.items():
        state["chi_squares"][key] = result.get("chi_square", None)
        state["directions"][key] = np.array([result["x"], result["y"], result["z"]])

    _canonicalize_state_keys(
        state, state["directions"].keys(), PWM_STATE_FIELDS, "run-swm",
    )

    _plot_fit_if_needed(
        state, fig_prefix, "SWM",
        fe_plot.plot_reconstructed_positions_SWM,
        fe_plot.plot_fitting_parameters_SWM,
    )
    return state, True


def main(
    matching_file,
    fig_name,
    with_signal,
    force_recompute=False,
    skip_matching=False,
    skip_fingerprint=False,
    skip_footprint=False,
    skip_ringcut=False,
    min_detectors=5,
    skip_pwf_refine=False,
):
    logger.info(f"Start processing: {matching_file}")

    try:
        payload = _read_yaml_dict(matching_file)
    except OSError as exc:
        logger.error(f"{matching_file}: {exc}")
        return 2
    if not isinstance(payload, dict):
        logger.error("{}: top-level YAML is not a mapping", matching_file)
        return 2

    detector_positions_by_event, has_truth = _load_det_pos_by_event(payload)
    det_pos_file = _det_pos_table_from_yaml(matching_file, payload)
    if det_pos_file is None and detector_positions_by_event is None:
        logger.error(
            "{} 里没有 du_xyz, 也没有逐事例 det_pos; 位置信息必须随 YAML 提供 "
            "(trigger: 先跑 loop.py 的 rtk 位置步骤; CoREAS/StarShape: 用 read_coreas/"
            "read_starshape 重新生成 YAML)",
            matching_file,
        )
        return 2

    if detector_positions_by_event is None:
        logger.info("Static layout table {} (simulation YAML: {})", det_pos_file, has_truth)
    else:
        logger.info(
            "Loaded per-event detector coordinates from {} for {} events",
            matching_file,
            len(detector_positions_by_event),
        )

    if det_pos_file is not None:
        try:
            detector_positions = load_data_from_file(det_pos_file)
        except (FileNotFoundError, ValueError) as exc:
            logger.error(f"Failed to load detector position file {det_pos_file}: {exc}")
            return 2
    else:
        logger.info("No static layout table; using per-event coordinates only.")
        detector_positions = {}

    metadata = _load_event_metadata_map(payload)

    if has_truth and detector_positions_by_event is None and detector_positions:
        # CoREAS embeds no layout, so the static table must cover every DU of every
        # event; otherwise the fits silently drop antennas (or, worse, fit a foreign
        # array). Fail loudly instead of writing empty/incorrect stage caches.
        covered = {str(du) for du in detector_positions}
        uncovered = {}
        for key, meta in metadata.items():
            absent = [
                str(du) for du in (meta.get("du_id") or ()) if str(du) not in covered
            ]
            if absent:
                uncovered[key] = absent
        if uncovered:
            first_key, absent = next(iter(uncovered.items()))
            logger.error(
                "Simulation YAML {} has no per-event det_pos and its du_xyz table {} "
                "does not cover event {} (missing DU {}, {} events affected in total); "
                "regenerate the YAML with the reader for this simulation.",
                matching_file,
                det_pos_file,
                first_key,
                absent[:5],
                len(uncovered),
            )
            return 2

    output_dir = os.path.dirname(os.path.abspath(matching_file))
    if fig_name is None:
        fig_name = os.path.basename(matching_file).replace(".yaml", "")
    fig_prefix = os.path.join(output_dir, fig_name)
    state = _new_stage_state()
    stage_file = matching_file

    # run_matching_stage consumes this state; the skip branch keeps it as the result.
    state = load_matching_source_metadata(metadata, with_signal, state)
    if skip_matching:
        logger.info("Skipping matching stage")
    else:
        logger.info('Running matching stage with matching_file {}', stage_file)
        state, matching_computed = run_matching_stage(
            stage_file,
            metadata,
            det_pos_file,
            with_signal,
            force_recompute,
            state,
            min_detectors=min_detectors,
        )
        if not matching_computed:
            logger.warning("No events after matching stage, skipping subsequent stages.")
            return 0
        stage_file = _stage_path(stage_file, "_matched")
        logger.info('Finished matching stage')

    if skip_fingerprint:
        logger.info("Skipping fingerprint stage")
        state = load_fingerprint_source_metadata(stage_file, with_signal, state)
    else:
        logger.info('Running fingerprint stage with matching_file={}', stage_file)
        state, _ = run_fingerprint_stage(
            stage_file, with_signal, force_recompute, state
        )
        stage_file = _stage_path(stage_file, "_fingerprint")
        logger.info('Finished fingerprint stage')

    logger.info('Running PWM stage with matching_file={}', stage_file)
    state, _ = run_pwm_stage(
        stage_file,
        detector_positions,
        det_pos_file,
        with_signal,
        force_recompute,
        state,
        fig_prefix,
        metadata=metadata,
        detector_positions_by_event=detector_positions_by_event,
        skip_pwf_refine=skip_pwf_refine,
    )
    logger.info('Finished PWM stage')

    if skip_footprint and skip_ringcut:
        logger.info("Customized cuts skipped (both --skip-footprint and --skip-ringcut)")
        cut_meta = None
    else:
        from find_event.shower_footprint_filter import apply_customized_cuts
        state = apply_customized_cuts(
            state,
            detector_positions,
            fig_prefix,
            run_footprint=not skip_footprint,
            run_ring=not skip_ringcut,
        )
        cut_meta = {
            "customized_cuts": {
                "footprint": bool(not skip_footprint),
                "ring": bool(not skip_ringcut),
            }
        }
        if not state["directions"]:
            logger.warning("No events left after customized cuts; skipping subsequent stages.")
            return 0

    logger.info('Running SWM stage with matching_file={}', stage_file)
    state, _ = run_swm_stage(
        stage_file,
        detector_positions,
        det_pos_file,
        with_signal,
        force_recompute,
        state,
        fig_prefix,
        metadata=metadata,
        detector_positions_by_event=detector_positions_by_event,
        extra_cache_inputs=cut_meta,
    )
    logger.info('Finished SWM stage')

    logger.info('Running PWM stage with matching_file={}', stage_file)
    state, _ = run_pwm_stage(
        stage_file,
        detector_positions,
        det_pos_file,
        with_signal,
        force_recompute,
        state,
        fig_prefix,
        metadata=metadata,
        detector_positions_by_event=detector_positions_by_event,
        skip_pwf_refine=skip_pwf_refine,
    )
    logger.info('Finished PWM stage')
    return 0


if __name__ == "__main__":
    args = parse_args(sys.argv)
    raise SystemExit(
        main(
            args.matching_file,
            args.fig_name,
            args.with_signal,
            force_recompute=args.force_recompute,
            skip_matching=args.skip_matching,
            skip_fingerprint=args.skip_fingerprint,
            skip_footprint=args.skip_footprint,
            skip_ringcut=args.skip_ringcut,
            min_detectors=args.min_detectors,
            skip_pwf_refine=args.skip_pwf_refine,
        )
    )
