"""
ROOT file data reading and processing module.

This module reads a single ROOT file, extracts du_id, gps_time, du_nanoseconds,
and trace data, calculates the maximum ADC values (or XY combined amplitude for
channel XY) within the interval [left:right] for the specified channel, and
outputs a matching file.

Two input schemas are supported (auto-detected via :func:`find_event_tree_key`):

* real trigger data uses the ``teventadc`` tree with per-antenna
  ``trace_0``/``trace_1``/``trace_2``/``trace_3`` branches (F/X/Y/Z) and a
  populated ``gps_time`` vector;
* CoREAS/Dunhuang simulation uses the ``tadc`` tree with a single nested
  ``trace_ch`` branch of shape ``(n_du, 3, n_time)`` holding the X/Y/Z antenna
  ports (there is no dedicated F port, so the F channel falls back to X) and an
  empty ``gps_time`` vector, so a monotonic time axis is synthesised from the
  run-directory reference time.

Main functions:
1. Parse command line arguments
2. Read and process ROOT file data
3. Generate matching files

Usage: python read_trace.py <file_path> --left <L> --right <R> --channel <F|X|Y|Z|XY>
left/right are optional, default 0,512; channel defaults to XY
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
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
TraceMaxValueList = List[List[int]]
DuGpsList = List[Optional[Dict[str, List[float]]]]
ReadTraceResult = Tuple[
    RunNumberList,
    EventNumberList,
    DuIdList,
    GpsTimeList,
    DuNanosecondList,
    TraceMaxValueList,
    TraceMaxValueList,
    TraceMaxValueList,
    TraceMaxValueList,
    TraceMaxValueList,
    DuGpsList,
]
EventPayload = Dict[str, Any]
YamlData = Dict[str, EventPayload]


def parse_args(argv: List[str]) -> argparse.Namespace:
    """Parse command line arguments and perform basic validation."""
    parser = argparse.ArgumentParser(
        description="Read ROOT trace and generate matching files (F/X/Y/Z/XY)"
    )
    parser.add_argument("file_path", help="Path to the ROOT file to process")
    parser.add_argument(
        "--left",
        nargs="?",
        default=0,
        type=int,
        help="Left boundary of clipping interval (default 0)",
    )
    parser.add_argument(
        "--right",
        nargs="?",
        default=None,
        type=int,
        help="Right boundary of clipping interval (default None)",
    )
    parser.add_argument(
        "--channel",
        choices=["F", "X", "Y", "Z", "XY"],
        default="XY",
        help="Channel to read from trace data (default: XY)",
    )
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


def calculate_trace_max_values(
    trace_list: List[List[Any]], left: int, right: int
) -> List[List[int]]:
    """Calculate max absolute trace values for each channel in [left:right]."""
    max_values_list: List[List[int]] = []
    for trace in trace_list:
        max_values: List[int] = []
        for channel in trace:
            if len(channel) == 0:
                max_values.append(10)
            else:
                channel_array = np.array(list(channel))
                max_values.append(int(np.max(np.abs(channel_array[left:right]))))
        max_values_list.append(max_values)
    return max_values_list


def calculate_xy_combined_max_values(
    trace_x_list: List[List[Any]],
    trace_y_list: List[List[Any]],
    left: int,
    right: int,
) -> List[List[int]]:
    """Calculate max combined XY amplitude values for each channel."""
    combined_max_list: List[List[int]] = []
    for trace_x, trace_y in zip(trace_x_list, trace_y_list):
        channel_max = [
            int(
                np.max(
                    np.hypot(
                        np.array(list(x_channel)[left:right]),
                        np.array(list(y_channel)[left:right]),
                    )
                )
            )
            if len(x_channel) > 0 and len(y_channel) > 0
            else 10
            for x_channel, y_channel in zip(trace_x, trace_y)
        ]
        combined_max_list.append(channel_max)
    return combined_max_list

def _read_teventadc_traces(data):
    """Return per-channel trace lists from a real ``teventadc`` payload.

    Returns ``(trace_f, trace_x, trace_y, trace_z)`` where each is a list of
    events, each event a list of DUs, each DU a waveform list (F/X/Y/Z ports).
    """
    return (
        data["trace_0"].tolist(),
        data["trace_1"].tolist(),
        data["trace_2"].tolist(),
        data["trace_3"].tolist(),
    )


def _read_tadc_traces(data):
    """Return per-channel trace lists from a CoREAS ``tadc`` payload.

    ``trace_ch`` has shape ``(n_du, 3, n_time)`` per event holding the X/Y/Z
    antenna ports. CoREAS has no dedicated F port, so the F channel reuses X.
    """
    trace_ch = data["trace_ch"].tolist()  # per event: list of (3, n_time)
    trace_x = [[du[0] for du in event] for event in trace_ch]
    trace_y = [[du[1] for du in event] for event in trace_ch]
    trace_z = [[du[2] for du in event] for event in trace_ch]
    trace_f = trace_x
    return trace_f, trace_x, trace_y, trace_z


def read_file_du_time_ns(file_name: str, left: int, right: int) -> ReadTraceResult:
    """Read fields from the event tree and compute per-channel max value lists.

    Supports both the real ``teventadc`` tree and the CoREAS/Dunhuang ``tadc``
    tree (see the module docstring for the schema differences).
    """
    root_file = uproot.open(file_name)
    key_name, tree_kind = find_event_tree_key(list(root_file.keys()), file_name)
    events = root_file[key_name]

    has_du_gps = all(branch in events.keys() for branch in GPS_EVENT_BRANCHES)
    if tree_kind == "teventadc":
        branches = [
            "run_number",
            "event_number",
            "du_id",
            "gps_time",
            "du_nanoseconds",
            "trace_0",
            "trace_1",
            "trace_2",
            "trace_3",
        ]
        if has_du_gps:
            branches.extend(GPS_EVENT_BRANCHES)
        data = events.arrays(branches, library="np")
        gps_time_list = data["gps_time"].tolist()
        trace_f_list, trace_x_list, trace_y_list, trace_z_list = _read_teventadc_traces(
            data
        )
    else:  # tadc (CoREAS/Dunhuang simulation): synthesise a GPS time axis.
        data = events.arrays(
            [
                "run_number",
                "event_number",
                "du_id",
                "du_nanoseconds",
                "trace_ch",
            ],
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
        trace_f_list, trace_x_list, trace_y_list, trace_z_list = _read_tadc_traces(data)

    run_number_list = data["run_number"].tolist()
    event_number_list = data["event_number"].tolist()
    du_id_list = data["du_id"].tolist()
    du_nanosecond_list = data["du_nanoseconds"].tolist()

    ftrace_adc_maxvalue_list = calculate_trace_max_values(trace_f_list, left, right)
    xtrace_adc_maxvalue_list = calculate_trace_max_values(trace_x_list, left, right)
    ytrace_adc_maxvalue_list = calculate_trace_max_values(trace_y_list, left, right)
    ztrace_adc_maxvalue_list = calculate_trace_max_values(trace_z_list, left, right)
    squared_sum_max_list = calculate_xy_combined_max_values(
        trace_x_list,
        trace_y_list,
        left,
        right,
    )

    if tree_kind == "teventadc":
        du_gps_list = (
            du_gps_from_event_arrays(data, du_id_list) if has_du_gps
            else [None] * len(du_id_list)
        )
    else:
        du_gps_run = None
        run_path = find_coreas_companion(file_name, "run_")
        if run_path is not None:
            with uproot.open(run_path) as run_file:
                du_gps_run = du_gps_from_run_tree(run_file)
        # run 表覆盖整次运行, 只保留本事件出现的天线 (键集合与 du_id/time 一致)
        du_gps_list = [
            {str(int(du)): du_gps_run[str(int(du))] for du in ids if str(int(du)) in du_gps_run}
            or None
            for ids in du_id_list
        ] if du_gps_run else [None] * len(du_id_list)

    return (
        run_number_list,
        event_number_list,
        du_id_list,
        gps_time_list,
        du_nanosecond_list,
        ftrace_adc_maxvalue_list,
        xtrace_adc_maxvalue_list,
        ytrace_adc_maxvalue_list,
        ztrace_adc_maxvalue_list,
        squared_sum_max_list,
        du_gps_list,
    )


def build_event_payload(
    run_number: int,
    event_number: int,
    du_ids: List[int],
    gps_times: List[int],
    du_nanoseconds: List[int],
    trace_adc_maxvalue: List[int],
    index: int,
    file_path: str,
    du_gps: Optional[Dict[str, List[float]]] = None,
) -> EventPayload:
    """Build one event payload with per-DU amplitude values.

    Both ``time`` and ``signal`` are one-to-one maps keyed by DU id, i.e.
    ``{du: value}``: a DU fires at most once per event, so ``signal`` mirrors
    the scalar shape of ``time``.
    """
    time_map, list_du_id = build_time_map_and_du_ids(du_ids, du_nanoseconds)
    signal_map: Dict[str, int] = {}

    for item_index, du_id_str in enumerate(list_du_id):
        max_value = trace_adc_maxvalue[item_index] if item_index < len(trace_adc_maxvalue) else 10
        signal_map[du_id_str] = int(max_value)

    gps_time = gps_times[2]
    datetime_str = format_event_datetime(gps_times)

    payload = {
        "run_number": run_number,
        "event_number": event_number,
        "datetime": datetime_str,
        "gps_time": int(gps_time),
        "time": time_map,
        "signal": signal_map,
        "du_id": list_du_id,
        "file": file_path,
        "index": int(index),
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
    trace_adc_maxvalue_list: TraceMaxValueList,
    file_path: str = "",
    du_gps_list: Optional[DuGpsList] = None,
) -> None:
    """Pack DU nanoseconds and amplitudes for each event into ``data_dict``."""
    for index, du_ids in enumerate(du_id_list):
        du_nanoseconds = du_nanosecond_list[index]
        if len(du_nanoseconds) > 0 and du_nanoseconds[0] > 0:
            payload = build_event_payload(
                run_number=int(run_number_list[index]),
                event_number=int(event_number_list[index]),
                du_ids=du_ids,
                gps_times=gps_time_list[index],
                du_nanoseconds=du_nanoseconds,
                trace_adc_maxvalue=trace_adc_maxvalue_list[index],
                index=index,
                file_path=file_path,
                du_gps=du_gps_list[index] if du_gps_list else None,
            )
            data_dict[str(payload["event_number"])] = payload


def process_single_file(
    file_path: str,
    left: int,
    right: int,
    data_dict: YamlData,
    channel: str,
) -> None:
    """Process one ROOT file and fill the result dictionary for the specified channel."""
    logger.info(f"Processing file: {file_path} channel={channel}")
    try:
        (
            run_number_list,
            event_number_list,
            du_id_list,
            gps_time_list,
            du_nanosecond_list,
            ftrace_adc_maxvalue_list,
            xtrace_adc_maxvalue_list,
            ytrace_adc_maxvalue_list,
            ztrace_adc_maxvalue_list,
            xytrace_adc_maxvalue_list,
            du_gps_list,
        ) = read_file_du_time_ns(file_path, left, right)

        channel_map = {
            "F": ftrace_adc_maxvalue_list,
            "X": xtrace_adc_maxvalue_list,
            "Y": ytrace_adc_maxvalue_list,
            "Z": ztrace_adc_maxvalue_list,
            "XY": xytrace_adc_maxvalue_list,
        }
        maxvalue_list = channel_map[channel]

        file_name = os.path.basename(file_path)
        cal_dict_du_ns(
            run_number_list,
            event_number_list,
            du_id_list,
            gps_time_list,
            du_nanosecond_list,
            data_dict,
            maxvalue_list,
            file_name,
            du_gps_list,
        )
    except Exception as exc:
        logger.warning(f"Error processing file {file_path}, skipping: {exc}")


def mkdir(path: str) -> None:
    """Create directory if it does not exist."""
    already_exists = os.path.exists(path)
    shared_mkdir(path)
    if already_exists:
        logger.debug(f"Directory already exists, no need to create: {path}")


def write_single_output(data_dict: YamlData, file_path: str) -> None:
    """Write one dictionary payload to YAML file."""
    write_yaml(file_path, data_dict)


def write_outputs(
    data_dict: YamlData,
    out_dir: str,
    file_name: str,
    channel: str,
) -> None:
    """Write channel dictionary to the corresponding output file."""
    output_filename = f"{file_name}_{channel}.yaml"
    file_path = os.path.join(out_dir, output_filename)
    write_single_output(data_dict, file_path)
    logger.info(f"Results written to directory: {out_dir}")


def process_root_file(
    file_path: str,
    left: int,
    right: int,
    date: str,
    out_dir_base: str,
    channel: str,
) -> bool:
    """Main function to process one ROOT file into the specified channel YAML output."""
    try:
        out_dir = os.path.join(out_dir_base, date)
        mkdir(out_dir)

        data_dict: YamlData = {}

        process_single_file(
            file_path,
            left,
            right,
            data_dict,
            channel,
        )
        logger.info(f"Processed file events: {len(data_dict)}")

        output_filename = os.path.splitext(os.path.basename(file_path))[0]
        write_outputs(data_dict, out_dir, output_filename, channel)
        return True
    except Exception as exc:
        logger.error(f"Processing failed: {exc}")
        return False


def main(argv: List[str]) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    success = process_root_file(
        args.file_path,
        args.left,
        args.right,
        args.date,
        args.out_dir_base,
        args.channel,
    )
    return 0 if success else 2


if __name__ == "__main__":
    main(sys.argv)
