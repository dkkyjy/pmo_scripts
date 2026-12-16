#!/usr/bin/env python3
"""Select events by YAML index/event_number and copy them to a new ROOT file.

Performs event-level selection only:
- Copies ``trun`` untouched.
- Copies selected entries from ``teventadc`` and ``teventvoltage`` as-is
  (no DU filtering, no branch overwriting).
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

import ROOT
import yaml


EVENT_TREES = ("teventadc", "teventvoltage")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select events from a ROOT file using a YAML index list (event-level only)."
    )
    parser.add_argument(
        "--yaml",
        required=True,
        help="Path to selection YAML.",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output ROOT file path. Defaults to <root_stem>_events.root next to --yaml.",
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
    return parser.parse_args()


def load_event_targets(yaml_path: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Load and sort ``(index, event_number)`` targets by TTree entry ``index``."""
    with open(yaml_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Selection YAML is empty or not a mapping: {yaml_path}")

    source_files: Set[str] = set()
    events: List[Dict[str, Any]] = []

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

        events.append(
            {
                "key": str(key),
                "index": int(payload["index"]),
                "event_number": int(payload["event_number"]),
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


def copy_selected_events(
    in_tree: ROOT.TTree,
    out_file: ROOT.TFile,
    events: List[Dict[str, Any]],
) -> int:
    """Copy selected entries from ``in_tree`` into ``out_file`` without modification."""
    out_file.cd()
    out_tree = in_tree.CloneTree(0)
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
        out_tree.Fill()
        written += 1

    out_file.cd()
    out_tree.Write("", ROOT.TObject.kOverwrite)
    return written


def main() -> None:
    args = parse_args()
    yaml_file_field, events = load_event_targets(args.yaml)
    in_root_path = resolve_input_root(yaml_file_field, args.yaml, args.root_file, args.root_dir)

    if args.output:
        out_root_path = args.output
    else:
        stem = os.path.splitext(os.path.basename(in_root_path))[0]
        out_root_path = os.path.join(os.path.dirname(os.path.abspath(args.yaml)), f"{stem}_events.root")

    in_file = ROOT.TFile.Open(in_root_path, "READ")
    if not in_file or in_file.IsZombie():
        raise OSError(f"Failed to open input ROOT file: {in_root_path}")

    out_file = ROOT.TFile.Open(out_root_path, "RECREATE")
    if not out_file or out_file.IsZombie():
        in_file.Close()
        raise OSError(f"Failed to create output ROOT file: {out_root_path}")

    try:
        trun = in_file.Get("trun")
        if trun:
            out_file.cd()
            trun_out = trun.CloneTree(-1)
            trun_out.Write("", ROOT.TObject.kOverwrite)

        for tree_name in EVENT_TREES:
            in_tree = in_file.Get(tree_name)
            if not in_tree:
                print(f"[WARN] Tree {tree_name!r} not found in {in_root_path}; skipping.", file=sys.stderr)
                continue
            written = copy_selected_events(in_tree=in_tree, out_file=out_file, events=events)
            print(f"[INFO] {tree_name}: wrote {written} selected events -> {out_root_path}")
    finally:
        out_file.Close()
        in_file.Close()


if __name__ == "__main__":
    main()
