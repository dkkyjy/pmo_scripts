#!/usr/bin/env python3
"""Select events and surviving DUs from a SWM-style YAML and write a filtered ROOT file.

Reads a single selection YAML (e.g. ``*_SWM.yaml``) containing per-event:
- ``file``: source ROOT filename
- ``index``: 0-based TTree entry index in the source ROOT file
- ``event_number``: event number (cross-checked against the ROOT entry)
- ``du_id``: surviving DU IDs
- ``status_X``, ``status_Y``, ``status_Z``: per-channel DU status maps (DUs with
  any non-``OK`` channel, or missing status, are removed)
- ``time``: mapping ``{du_id: modified_nanoseconds}``
- ``du_xyz``: mapping ``{du_id: [x, y, z]}`` (optional ``--position-yaml`` fallback)
- ``seconds``: mapping ``{du_id: modified_seconds}`` (optional until finalized in YAML)

Updates ``trun`` metadata and filters both ``teventadc`` and ``teventvoltage``:
- Keeps only selected events (by ``index``)
- Keeps only surviving DUs whose ``status_X``, ``status_Y``, and ``status_Z`` are all
  ``"OK"`` (preserving original DU order in the ROOT entry)
- Slices all per-DU 1D/2D vector branches and 3-strided ``gps_time``
- Overwrites ``du_nanoseconds`` (and ``du_seconds`` when provided)
- Populates ``pos_x``, ``pos_y``, ``pos_z`` in ``teventvoltage``
- Sets ``du_count`` to the number of surviving DUs
"""

from __future__ import annotations

import argparse
from array import array
import os
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

import ROOT
import yaml


EVENT_TREES = ("teventadc", "teventvoltage")
POS_BRANCHES = ("pos_x", "pos_y", "pos_z")
STATUS_BRANCHES = ("status_X", "status_Y", "status_Z")
GOOD_STATE = "OK"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter events and DUs from a ROOT file using a selection YAML."
    )
    parser.add_argument(
        "--yaml",
        required=True,
        help="Path to selection YAML (e.g. *_SWM.yaml).",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output ROOT file path. Defaults to <root_stem>_selected.root next to --yaml.",
    )
    parser.add_argument(
        "--root-file",
        default=None,
        help="Explicit path to input ROOT file (overrides YAML 'file' field).",
    )
    parser.add_argument(
        "--root-dir",
        default=None,
        help="Directory containing the input ROOT file (defaults to directory of --yaml).",
    )
    parser.add_argument(
        "--position-yaml",
        default=None,
        help="Optional fallback *_position.yaml if du_xyz is not yet in --yaml.",
    )
    parser.add_argument(
        "--cal-version",
        default="X",
        help="Calibration version placeholder/value recorded in trun.data_generator_version.",
    )
    parser.add_argument(
        "--sel-version",
        default="X",
        help="Selection version placeholder/value recorded in trun.data_generator_version.",
    )
    return parser.parse_args()


def _normalize_du_map(mapping: Optional[Dict[Any, Any]]) -> Dict[int, Any]:
    if not mapping:
        return {}
    return {int(k): v for k, v in mapping.items()}


def load_selection_events(
    yaml_path: str,
    position_yaml_path: Optional[str] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Load and sort selected events by TTree entry ``index``."""
    with open(yaml_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    pos_data: Dict[str, Any] = {}
    if position_yaml_path:
        with open(position_yaml_path, "r", encoding="utf-8") as fh:
            pos_data = yaml.safe_load(fh) or {}

    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Selection YAML is empty or not a mapping: {yaml_path}")

    source_files: Set[str] = set()
    events: List[Dict[str, Any]] = []
    warned_no_seconds = False

    for key, payload in raw.items():
        if not isinstance(payload, dict):
            continue
        file_name = payload.get("file")
        if file_name:
            source_files.add(str(file_name))

        if "index" not in payload:
            raise KeyError(f"Event {key!r} is missing 'index' field in {yaml_path}")
        if "event_number" not in payload:
            raise KeyError(f"Event {key!r} is missing 'event_number' field in {yaml_path}")

        du_ids = [int(d) for d in (payload.get("du_id") or [])]
        status_maps = {
            branch: _normalize_du_map(payload.get(branch))
            for branch in STATUS_BRANCHES
        }
        good_du_ids = [
            du for du in du_ids
            if all(str(status_maps[b].get(du, "")).upper() == GOOD_STATE for b in STATUS_BRANCHES)
        ]
        time_map = _normalize_du_map(payload.get("time"))
        seconds_map = _normalize_du_map(payload.get("seconds"))
        if not seconds_map and not warned_no_seconds:
            print(
                "[WARN] 'seconds' not found in YAML; keeping original du_seconds for surviving DUs.",
                file=sys.stderr,
            )
            warned_no_seconds = True

        du_xyz_raw = payload.get("du_xyz")
        if du_xyz_raw is None and pos_data:
            pos_ev = pos_data.get(str(key)) or pos_data.get(str(payload["event_number"]))
            if isinstance(pos_ev, dict):
                du_xyz_raw = pos_ev.get("du_xyz")
        du_xyz_map = _normalize_du_map(du_xyz_raw)

        events.append(
            {
                "key": str(key),
                "index": int(payload["index"]),
                "event_number": int(payload["event_number"]),
                "du_set": set(good_du_ids),
                "time_map": time_map,
                "seconds_map": seconds_map,
                "du_xyz_map": du_xyz_map,
            }
        )

    if len(source_files) > 1:
        raise ValueError(f"Expected single source ROOT file in YAML, found: {sorted(source_files)}")
    if not source_files:
        raise ValueError(f"No 'file' field found in {yaml_path}")

    events.sort(key=lambda ev: ev["index"])
    return next(iter(source_files)), events


def resolve_input_root(
    yaml_file_field: str,
    yaml_path: str,
    explicit_root: Optional[str],
    root_dir: Optional[str],
) -> str:
    if explicit_root:
        return explicit_root
    base_dir = root_dir if root_dir else os.path.dirname(os.path.abspath(yaml_path))
    candidate = os.path.join(base_dir, os.path.basename(yaml_file_field))
    if os.path.exists(candidate):
        return candidate
    if os.path.exists(yaml_file_field):
        return yaml_file_field
    raise FileNotFoundError(f"Input ROOT file not found: {candidate}")


def classify_vector_branches(tree: ROOT.TTree) -> List[Tuple[str, bool]]:
    """Return ``[(branch_name, is_nested_vector), ...]`` for all vector branches."""
    vec_branches: List[Tuple[str, bool]] = []
    for branch in tree.GetListOfBranches():
        cname = str(branch.GetClassName() or "")
        if "vector<" not in cname:
            continue
        is_nested = cname.count("vector<") >= 2
        vec_branches.append((str(branch.GetName()), is_nested))
    return vec_branches


def _slice_vector_in_place(vec: Any, indices: List[int], is_nested: bool) -> None:
    if is_nested:
        kept = [type(vec[i])(vec[i]) for i in indices]
    else:
        kept = [vec[i] for i in indices]
    vec.clear()
    for val in kept:
        vec.push_back(val)


def _slice_gps_time_in_place(vec: Any, indices: List[int]) -> None:
    kept = [vec[3 * i + k] for i in indices for k in range(3)]
    vec.clear()
    for val in kept:
        vec.push_back(val)


def filter_event_tree(
    in_tree: ROOT.TTree,
    out_file: ROOT.TFile,
    events: List[Dict[str, Any]],
    is_voltage_tree: bool,
) -> int:
    """Filter ``in_tree`` into ``out_file`` and return the number of written entries."""
    vec_branches = classify_vector_branches(in_tree)
    du_count_buf = array("I", [0])
    if in_tree.GetBranch("du_count"):
        in_tree.SetBranchAddress("du_count", du_count_buf)

    out_file.cd()
    out_tree = in_tree.CloneTree(0)
    if out_tree.GetBranch("du_count"):
        out_tree.SetBranchAddress("du_count", du_count_buf)

    n_entries = int(in_tree.GetEntries())
    written = 0

    for ev in events:
        idx = ev["index"]
        if idx < 0 or idx >= n_entries:
            raise IndexError(
                f"Event {ev['key']} index {idx} out of range [0, {n_entries}) in {in_tree.GetName()}"
            )

        in_tree.GetEntry(idx)
        root_ev_num = int(in_tree.event_number)
        if root_ev_num != ev["event_number"]:
            raise ValueError(
                f"Mismatch at {in_tree.GetName()} entry {idx}: "
                f"ROOT event_number={root_ev_num} != YAML event_number={ev['event_number']}"
            )

        raw_du_ids = [int(d) for d in in_tree.du_id]
        n_raw = len(raw_du_ids)
        keep_indices = [i for i, du in enumerate(raw_du_ids) if du in ev["du_set"]]
        surviving_dus = [raw_du_ids[i] for i in keep_indices]

        for bname, is_nested in vec_branches:
            vec = getattr(in_tree, bname)
            if bname == "gps_time":
                if len(vec) == 3 * n_raw:
                    _slice_gps_time_in_place(vec, keep_indices)
                elif len(vec) == n_raw:
                    _slice_vector_in_place(vec, keep_indices, is_nested=False)
                continue

            if is_voltage_tree and bname in POS_BRANCHES:
                continue

            if len(vec) == n_raw:
                _slice_vector_in_place(vec, keep_indices, is_nested=is_nested)

        # Overwrite du_nanoseconds (and du_seconds if provided in YAML)
        ns_vec = in_tree.du_nanoseconds
        sec_vec = in_tree.du_seconds
        time_map = ev["time_map"]
        seconds_map = ev["seconds_map"]
        for pos_i, du in enumerate(surviving_dus):
            if du in time_map:
                ns_vec[pos_i] = int(time_map[du])
            if du in seconds_map:
                sec_vec[pos_i] = int(seconds_map[du])

        # Populate pos_x / pos_y / pos_z in teventvoltage
        if is_voltage_tree:
            du_xyz_map = ev["du_xyz_map"]
            px = in_tree.pos_x
            py = in_tree.pos_y
            pz = in_tree.pos_z
            px.clear()
            py.clear()
            pz.clear()
            for du in surviving_dus:
                if du not in du_xyz_map:
                    raise KeyError(
                        f"Missing du_xyz for DU {du} in event {ev['key']} (pass du_xyz in YAML or --position-yaml)"
                    )
                xyz_entry = du_xyz_map[du]
                if isinstance(xyz_entry, dict):
                    x, y, z = xyz_entry["x"], xyz_entry["y"], xyz_entry["z"]
                else:
                    x, y, z = xyz_entry
                px.push_back(float(x))
                py.push_back(float(y))
                pz.push_back(float(z))

        du_count_buf[0] = len(surviving_dus)
        out_tree.Fill()
        written += 1

    out_file.cd()
    out_tree.Write("", ROOT.TObject.kOverwrite)
    return written


def copy_trun_with_version(
    in_file: ROOT.TFile,
    out_file: ROOT.TFile,
    cal_version: str,
    sel_version: str,
) -> None:
    """Copy ``trun`` and append calibration/selection info to generator metadata."""
    trun = in_file.Get("trun")
    if not trun:
        return

    trun.GetEntry(0)
    orig_gen = str(trun.data_generator) if trun.GetBranch("data_generator") else ""
    orig_ver = str(trun.data_generator_version) if trun.GetBranch("data_generator_version") else ""

    new_gen = f"{orig_gen} + calibration + selection" if orig_gen else "calibration + selection"
    ver_note = f"calibration ({cal_version}) and selection ({sel_version})"
    new_ver = f"{orig_ver}; {ver_note}" if orig_ver else ver_note

    if trun.GetBranch("data_generator"):
        trun.SetBranchStatus("data_generator", 0)
    if trun.GetBranch("data_generator_version"):
        trun.SetBranchStatus("data_generator_version", 0)

    out_file.cd()
    trun_out = trun.CloneTree(0)
    gen_buf = ROOT.std.string(new_gen)
    ver_buf = ROOT.std.string(new_ver)
    trun_out.Branch("data_generator", gen_buf)
    trun_out.Branch("data_generator_version", ver_buf)

    for i in range(int(trun.GetEntries())):
        trun.GetEntry(i)
        trun_out.Fill()

    trun_out.Write("", ROOT.TObject.kOverwrite)


def main() -> None:
    args = parse_args()
    yaml_file_field, events = load_selection_events(args.yaml, args.position_yaml)
    in_root_path = resolve_input_root(yaml_file_field, args.yaml, args.root_file, args.root_dir)

    if args.output:
        out_root_path = args.output
    else:
        stem = os.path.splitext(os.path.basename(in_root_path))[0]
        out_root_path = os.path.join(os.path.dirname(os.path.abspath(args.yaml)), f"{stem}_selected.root")

    in_file = ROOT.TFile.Open(in_root_path, "READ")
    if not in_file or in_file.IsZombie():
        raise OSError(f"Failed to open input ROOT file: {in_root_path}")

    out_file = ROOT.TFile.Open(out_root_path, "RECREATE")
    if not out_file or out_file.IsZombie():
        in_file.Close()
        raise OSError(f"Failed to create output ROOT file: {out_root_path}")

    try:
        copy_trun_with_version(
            in_file=in_file,
            out_file=out_file,
            cal_version=args.cal_version,
            sel_version=args.sel_version,
        )

        for tree_name in EVENT_TREES:
            in_tree = in_file.Get(tree_name)
            if not in_tree:
                print(f"[WARN] Tree {tree_name!r} not found in {in_root_path}; skipping.", file=sys.stderr)
                continue
            written = filter_event_tree(
                in_tree=in_tree,
                out_file=out_file,
                events=events,
                is_voltage_tree=(tree_name == "teventvoltage"),
            )
            print(f"[INFO] {tree_name}: wrote {written} selected events -> {out_root_path}")
            # Drop the tree proxy before the next Get(): holding the previous tree
            # (whose vectors were mutated in place) across the next Get() segfaults
            # in PyROOT/cppyy when the second tree's du_id is read.
            del in_tree
    finally:
        out_file.Close()
        in_file.Close()


if __name__ == "__main__":
    main()
