"""
ROOT file data reading and processing module.

This module reads a single ROOT file (teventadc) containing "Trigger",
extracts du_id, gps_time, and du_nanoseconds.

Main functions:
1. Parse command line arguments
2. Read and process ROOT file data
3. Generate matching file

Usage: python read_header.py <file_path> <base_path> <out_dir_base>
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import uproot

from logger_config import logger
from readroot.common import (
    DATETIME_FORMAT,
    GPS_EVENT_BRANCHES,
    EventPayload,
    YamlData,
    build_synthetic_gps_times,
    build_time_map_and_du_ids,
    du_gps_from_event_arrays,
    du_gps_from_run_tree,
    find_coreas_companion,
    find_event_tree_key,
    format_event_datetime,
    mkdir as shared_mkdir,
    parse_sim_base_time,
    write_yaml,
)

RunNumberList = List[int]
EventNumberList = List[int]
DuIdList = List[List[int]]
GpsTimeList = List[List[int]]
DuNanosecondList = List[List[int]]
DuGpsList = List[Optional[Dict[str, List[float]]]]
ReadHeaderResult = Tuple[
    RunNumberList,
    EventNumberList,
    DuIdList,
    GpsTimeList,
    DuNanosecondList,
    DuGpsList,
]
EventPayload = Dict[str, Any]
YamlData = Dict[str, EventPayload]

def parse_args(argv: List[str]) -> argparse.Namespace:
    """Parse command line arguments and perform basic validation."""
    parser = argparse.ArgumentParser(
        description="Read ROOT file and generate du_ns matching file"
    )
    parser.add_argument("file_path", help="Path to the ROOT file to process")
    parser.add_argument(
        "--date",
        default="",
        help="ROOT file base directory (default out_dir_base path)",
    )
    parser.add_argument(
        "--out_dir_base",
        "--out-dir-base",
        "-o",
        dest="out_dir_base",
        default="../Reco_Dir",
        help="Output directory base path (default: ../Reco_Dir)",
    )
    return parser.parse_args(argv[1:])

def read_file_du_time_ns(file_name: str) -> ReadHeaderResult:
    """Read event fields from the event TTree and return lists.

    Supports both the real ``teventadc`` tree (populated ``gps_time`` vector)
    and the CoREAS/Dunhuang ``tadc`` tree (no ``gps_time``; a monotonic time
    axis is synthesised from the run's reference time instead).
    """
    root_file = uproot.open(file_name)
    key_name, tree_kind = find_event_tree_key(list(root_file.keys()), file_name)
    events = root_file[key_name]

    if tree_kind == "teventadc":
        branches = [
            "run_number",
            "event_number",
            "du_id",
            "gps_time",
            "du_nanoseconds",
        ]
        has_du_gps = all(branch in events.keys() for branch in GPS_EVENT_BRANCHES)
        if has_du_gps:
            branches.extend(GPS_EVENT_BRANCHES)
        data = events.arrays(branches, library="np")
        gps_time_list = data["gps_time"].tolist()
    else:  # tadc (CoREAS/Dunhuang simulation): synthesise a GPS time axis.
        data = events.arrays(
            ["run_number", "event_number", "du_id", "du_nanoseconds"],
            library="np",
        )
        base_time = parse_sim_base_time(file_name)
        if base_time is None:
            raise ValueError(
                f"cannot derive a reference time for simulation file: {file_name}"
            )
        gps_time_list = build_synthetic_gps_times(
            base_time, data["event_number"].tolist()
        )
        du_gps_run = None
        run_path = find_coreas_companion(file_name, "run_")
        if run_path is not None:
            with uproot.open(run_path) as run_file:
                du_gps_run = du_gps_from_run_tree(run_file)

    run_number_list = data["run_number"].tolist()
    event_number_list = data["event_number"].tolist()
    du_id_list = data["du_id"].tolist()
    du_nanosecond_list = data["du_nanoseconds"].tolist()

    if tree_kind == "teventadc":
        du_gps_list = (
            du_gps_from_event_arrays(data, du_id_list) if has_du_gps
            else [None] * len(du_id_list)
        )
    else:
        # run 表覆盖整次运行, 只保留本事件出现的天线 (键集合与 du_id/time 一致)
        du_gps_list = [
            {str(int(du)): du_gps_run[str(int(du))] for du in ids if str(int(du)) in du_gps_run}
            or None
            for ids in du_id_list
        ] if du_gps_run else [None] * len(du_id_list) if du_gps_run else [None] * len(du_id_list)

    return (
        run_number_list,
        event_number_list,
        du_id_list,
        gps_time_list,
        du_nanosecond_list,
        du_gps_list,
    )


def build_event_payload(
    run_number: int,
    event_number: int,
    du_ids: List[int],
    gps_times: List[int],
    du_nanoseconds: List[int],
    index: int,
    file_path: str,
    du_gps: Optional[Dict[str, List[float]]] = None,
) -> EventPayload:
    """Build one event payload in the YAML output schema.

    ``du_gps`` (``{du_id: {lat, lon, alt}}``) is written as an extra key only
    when the input carries it, so older consumers see an unchanged schema.
    """
    time, list_du_id = build_time_map_and_du_ids(du_ids, du_nanoseconds)
    gps_time = gps_times[2]
    datetime_str = format_event_datetime(gps_times)

    payload = {
        "run_number": run_number,
        "event_number": event_number,
        "datetime": datetime_str,
        "gps_time": int(gps_time),
        "time": time,
        "du_id": list_du_id,
        "file": file_path,
        "index": index,
    }
    if du_gps:
        payload["du_gps"] = du_gps
    return payload


def cal_dict_du_ns(
    run_number_list: RunNumberList,
    event_number_list: EventNumberList,
    du_id_list: DuIdList,
    gps_time_list: GpsTimeList,
    du_nanosecond_list: DuNanosecondList,
    data_dict: YamlData,
    file_path: str = "",
    du_gps_list: Optional[DuGpsList] = None,
) -> None:
    """Build output payloads for each event and write to ``data_dict``."""
    for index, du_ids in enumerate(du_id_list):
        if len(du_ids) == 0:
            continue

        payload = build_event_payload(
            run_number=int(run_number_list[index]),
            event_number=int(event_number_list[index]),
            du_ids=du_ids,
            gps_times=gps_time_list[index],
            du_nanoseconds=du_nanosecond_list[index],
            index=index,
            file_path=file_path,
            du_gps=du_gps_list[index] if du_gps_list else None,
        )
        data_dict[str(payload["event_number"])] = payload


def process_single_file(file_path: str, result_dict: YamlData) -> None:
    """Process one ROOT file and append parsed events into ``result_dict``."""
    try:
        run_number, event_number, du_ids, gps_times, du_ns, du_gps = (
            read_file_du_time_ns(file_path)
        )
        file_name = os.path.basename(file_path)
        cal_dict_du_ns(
            run_number,
            event_number,
            du_ids,
            gps_times,
            du_ns,
            result_dict,
            file_name,
            du_gps,
        )
    except Exception as exc:
        logger.warning(f"Error processing file {file_path}: {exc}, skipping")


def mkdir(path: str) -> None:
    """Create directory if it does not exist."""
    already_exists = os.path.exists(path)
    shared_mkdir(path)
    if already_exists:
        logger.debug(f"Directory already exists: {path}")


def write_output(data_dict: YamlData, out_dir: str, file_name: str) -> str:
    """Write YAML results to ``out_dir/file_name`` and return file path."""
    file_path = os.path.join(out_dir, file_name)
    write_yaml(file_path, data_dict)
    return file_path


def process_root_file(file_path: str, date: str, out_dir_base: str) -> bool:
    """Process one ROOT file and write one YAML output file."""
    try:
        out_dir = os.path.join(out_dir_base, date)
        mkdir(out_dir)

        logger.info(f"Processing file: {file_path}")

        result: YamlData = {}
        process_single_file(file_path, result)
        logger.info(f"Processed events: {len(result)}")

        output_filename = f"{os.path.basename(file_path).replace('.root', '.yaml')}"
        out_path = write_output(result, out_dir, output_filename)
        logger.info(f"Written to: {out_path}")
        return True
    except Exception as exc:
        logger.error(f"Processing failed: {exc}")
        return False


def main(argv: List[str]) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    success = process_root_file(args.file_path, args.date, args.out_dir_base)
    return 0 if success else 2


if __name__ == "__main__":
    main(sys.argv)
