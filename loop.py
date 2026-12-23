#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime
import glob
import multiprocessing
import os
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple

from calibration.run_calibration import calibrated_yaml_path  # noqa: E402
from logger_config import logger

try:
    from PIL import Image

    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False


READERS = {
    "trigger": dict(script="readroot/read_header.py", out_date=None, pattern=None,
                    trace_window=False, max_radius=False, header_options=False,
                    signal_reader="trace", uses_calibration=True,
                    default_skip_stages=False, forced_skip=(), single_file=False),
    "coreas": dict(script="readroot/read_coreas.py", out_date="coreas",
                   pattern="adc_*.root", trace_window=True, max_radius=True,
                   header_options=True, signal_reader="header", uses_calibration=False,
                   default_skip_stages=True, forced_skip=("footprint", "ringcut"),
                   single_file=False),
    "starshape": dict(script="readroot/read_starshape.py", out_date="starshape",
                      pattern="*[sS]tshp*.root", trace_window=False, max_radius=False,
                      header_options=True, signal_reader="header", uses_calibration=False,
                      default_skip_stages=True, forced_skip=("footprint", "ringcut"),
                      single_file=True),
}

DEFAULT_CHANNEL = "XY"
DEFAULT_LEFT = 0
DEFAULT_RIGHT = 512
CHANNELS = ("F", "X", "Y", "Z", "XY")


@dataclass(frozen=True)
class TaskSpec:
    file_path: str
    date: str
    out_dir_base: str
    do_run: bool
    skip_read: bool
    only_read: bool
    with_signal: bool
    left: int
    right: int
    channel: str
    skip_matching: bool
    skip_fingerprint: bool
    force_recompute: bool
    reader: str
    min_detectors: int
    max_events: int = 0
    max_radius: float = 0.0
    skip_footprint: bool = False
    skip_ringcut: bool = False
    offset_csv: str | None = None
    skip_position: bool = False
    skip_time_calibration: bool = False


TaskResult = Tuple[str, int]


def parse_datetime(s):
    formats = [
        "%Y-%m-%dT%H:%M:%S",
        "%Y%m%d%H%M%S",
        "%Y-%m-%d%H%M",
        "%Y/%m/%d%H%M",
    ]
    if len(s) < 14:
        s = f"{s:0<14}"
    for fmt in formats:
        try:
            return datetime.datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unable to parse datetime string: '{s}'")


def times_between(
    start: datetime.datetime, end: datetime.datetime
) -> Iterable[datetime.datetime]:
    cur = start.replace(hour=0, minute=0, second=0)
    one = datetime.timedelta(days=1)
    while cur < end:
        yield cur
        cur += one


def _real_file_date(name: str) -> int | None:
    parts = name.split("_")
    if len(parts) < 2:
        return None
    try:
        return int(parts[1])
    except ValueError:
        return None


def _glob_under(base_path: str, pattern: str) -> list[str]:
    return sorted(glob.glob(os.path.join(base_path, "**", pattern), recursive=True))


def _find_trigger_files(path: str, file_start: int, file_end: int) -> list[str]:
    logger.info(f"Searching directory: {path}")
    logger.info(f"File from {file_start} to {file_end}")
    try:
        entries = os.listdir(path)
    except OSError:
        logger.warning(f"Directory does not exist: {path}")
        return []
    selected = []
    for name in sorted(n for n in entries if n.endswith(".root") and "Trigger" in n):
        file_date = _real_file_date(name)
        if file_date is not None and file_start <= file_date <= file_end:
            selected.append(os.path.join(path, name))
    logger.info(f"Found {len(selected)} matching files in {path}")
    return selected


def find_input_files(reader: str, base_path: str) -> list[str]:
    spec = READERS[reader]
    try:
        mode = os.stat(base_path).st_mode
    except OSError:
        mode = None
    if spec["single_file"] and mode is not None and stat.S_ISREG(mode):
        return [base_path]
    if mode is None or not stat.S_ISDIR(mode):
        logger.error(f"{reader} --base-path must be a ROOT file or directory: {base_path}")
        return []
    files = _glob_under(base_path, spec["pattern"])
    if files:
        logger.info(f"Found {len(files)} {reader} files in {base_path}")
    else:
        logger.warning(f"No {spec['pattern']} files found under: {base_path}")
    return files


def _ensure_out_dir(path: Path, do_run: bool) -> None:
    if not do_run:
        return
    try:
        path.mkdir(parents=True)
    except FileExistsError:
        return
    logger.info(f"Created output directory: {path}")


def get_file_bounds_for_date(
    start: datetime.datetime,
    end: datetime.datetime,
    current_date: datetime.datetime,
    file_start: int | None = None,
    file_end: int | None = None,
) -> tuple[int, int]:
    if file_start is None:
        file_start = int(start.strftime("%Y%m%d%H%M%S"))
    if file_end is None:
        file_end = int(end.strftime("%Y%m%d%H%M%S"))

    tmp_start = file_start
    tmp_end = file_end
    if end - current_date > datetime.timedelta(days=1):
        tmp_end = int(current_date.strftime("%Y%m%d") + "240000")
    if current_date > start:
        tmp_start = int(current_date.strftime("%Y%m%d") + "000000")
    return tmp_start, tmp_end


def make_tasks_for_file_paths(
    file_path_list: list[str],
    date: str,
    args: argparse.Namespace,
) -> list[TaskSpec]:
    return [
        TaskSpec(
            file_path=file_path,
            date=date,
            out_dir_base=args.out_dir_base,
            do_run=args.run,
            skip_read=args.skip_read,
            only_read=args.only_read,
            with_signal=args.with_signal,
            left=args.left,
            right=args.right,
            channel=args.channel,
            skip_matching=args.skip_matching,
            skip_fingerprint=args.skip_fingerprint,
            force_recompute=args.force_recompute,
            reader=args.reader,
            min_detectors=args.min_detectors,
            max_events=args.max_events,
            max_radius=args.max_radius,
            skip_position=args.skip_position,
            skip_time_calibration=args.skip_time_calibration,
            skip_footprint=args.skip_footprint,
            skip_ringcut=args.skip_ringcut,
            offset_csv=args.offset_csv,
        )
        for file_path in file_path_list
    ]


def build_tasks(
    start: datetime.datetime | None,
    end: datetime.datetime | None,
    args: argparse.Namespace,
    limit: int = 0,
) -> list[TaskSpec]:
    spec = READERS[args.reader]
    if spec["out_date"] is not None:
        file_path_list = find_input_files(args.reader, args.base_path)
        if not file_path_list:
            return []
        if limit > 0:
            file_path_list = file_path_list[:limit]
        _ensure_out_dir(Path(args.out_dir_base) / spec["out_date"], args.run)
        return make_tasks_for_file_paths(file_path_list, spec["out_date"], args)

    file_start = int(start.strftime("%Y%m%d%H%M%S"))
    file_end = int(end.strftime("%Y%m%d%H%M%S"))
    tasks: list[TaskSpec] = []
    for date in times_between(start, end):
        date_str = date.strftime("%Y/%m/%d")
        logger.info(f"Processing date: {date_str}")
        _ensure_out_dir(Path(args.out_dir_base) / date_str, args.run)
        tmp_start, tmp_end = get_file_bounds_for_date(
            start, end, date, file_start=file_start, file_end=file_end
        )
        file_path_list = _find_trigger_files(
            os.path.join(args.base_path, date_str), tmp_start, tmp_end
        )
        if limit > 0:
            remaining = limit - len(tasks)
            file_path_list = file_path_list[:remaining]
        tasks.extend(make_tasks_for_file_paths(file_path_list, date_str, args))
        if limit > 0 and len(tasks) >= limit:
            break
    return tasks


def execute_tasks(tasks: list[TaskSpec], jobs: int) -> list[TaskResult]:
    if not tasks:
        return []
    workers = min(jobs, len(tasks))
    if workers <= 1:
        return [process_date(task) for task in tasks]

    with multiprocessing.Pool(processes=workers) as pool:
        return pool.map(process_date, tasks, chunksize=1)


def _file_stem(file_path: str) -> str:
    return os.path.basename(file_path).removesuffix(".root")


def make_readheader_command(
    file_path: str,
    date: str,
    out_dir_base: str,
    reader: str = "trigger",
    max_events: int = 0,
    with_signal: bool = False,
    left: int = DEFAULT_LEFT,
    right: int = DEFAULT_RIGHT,
    channel: str = DEFAULT_CHANNEL,
    max_radius: float = 0.0,
) -> list[str]:
    spec = READERS[reader]
    cmd = [
        sys.executable,
        spec["script"],
        file_path,
        "--date",
        date,
        "--out_dir_base",
        out_dir_base,
    ]
    if not spec["header_options"]:
        return cmd
    if max_events > 0:
        cmd += ["--max-events", str(max_events)]
    if spec["max_radius"] and max_radius > 0:
        cmd += ["--max-radius", str(max_radius)]
    if with_signal:
        cmd.append("--with-signal")
        if spec["trace_window"]:
            cmd += ["--left", str(left), "--right", str(right)]
        cmd += ["--channel", channel]
    return cmd


def make_readtrace_command(
    file_path: str, date: str, out_dir_base: str, left: int = DEFAULT_LEFT,
    right: int = DEFAULT_RIGHT, channel: str = DEFAULT_CHANNEL,
) -> list[str]:
    return [
        sys.executable,
        "readroot/read_trace.py",
        file_path,
        "--left",
        str(left),
        "--right",
        str(right),
        "--channel",
        channel,
        "--date",
        date,
        "--out_dir_base",
        out_dir_base,
    ]


def matching_yaml_path(
    file_path: str,
    date: str,
    out_dir_base: str,
    with_signal: bool = False,
    channel: str = DEFAULT_CHANNEL,
) -> str:
    suffix = f"_{channel}.yaml" if with_signal else ".yaml"
    return str(Path(out_dir_base) / date / f"{_file_stem(file_path)}{suffix}")


def make_calibration_command(
    source_yaml: str,
    skip_position: bool = False,
    skip_time_calibration: bool = False,
    offset_csv: str | None = None,
) -> list[str]:
    cmd = [
        sys.executable,
        "calibration/run_calibration.py",
        source_yaml,
        "--output",
        calibrated_yaml_path(source_yaml),
    ]
    if skip_position:
        cmd.append("--skip-position")
    if skip_time_calibration:
        cmd.append("--skip-time-calibration")
    if offset_csv:
        cmd += ["--offset-csv", offset_csv]
    return cmd


def make_main_command(
    matching_file: str,
    fig_name: str,
    with_signal: bool = False,
    skip_matching: bool = False,
    skip_fingerprint: bool = False,
    force_recompute: bool = False,
    min_detectors: int = 5,
    skip_footprint: bool = False,
    skip_ringcut: bool = False,
) -> list[str]:
    cmd = [sys.executable, "main.py", str(matching_file), "--fig_name", str(fig_name)]
    if with_signal:
        cmd.append("--with-signal")
    if skip_matching:
        cmd.append("--skip-matching")
    if skip_fingerprint:
        cmd.append("--skip-fingerprint")
    if force_recompute:
        cmd.append("--force-recompute")
    if skip_footprint:
        cmd.append("--skip-footprint")
    if skip_ringcut:
        cmd.append("--skip-ringcut")
    cmd.extend(["--min-detectors", str(min_detectors)])
    return cmd


def merge_images_to_pdf(pdf_basename: str, with_signal: bool) -> bool:
    if not PIL_AVAILABLE:
        logger.warning(
            "Pillow not available: skipping PDF creation. Install pillow to enable this feature."
        )
        return False

    pattern_suffix = "*_with_signal.png" if with_signal else "*.png"
    pdf_path = pdf_basename + ".pdf"
    png_files = sorted(glob.glob(f"{pdf_basename}{pattern_suffix}"))
    if not png_files:
        logger.warning(f"No PNG images found for {pdf_path}, skipping PDF creation")
        return False

    logger.info(f"Found {len(png_files)} images to merge into PDF: {pdf_path}")
    images = []
    for f in png_files:
        try:
            with Image.open(f) as img:
                images.append(img.convert("RGB"))
        except Exception as e:
            logger.warning(f"Warning: failed to open image {f}: {e}")

    if not images:
        logger.info(f"No valid images to write for {pdf_path}")
        return False

    first, rest = images[0], images[1:]
    try:
        Path(pdf_path).parent.mkdir(parents=True, exist_ok=True)
        first.save(pdf_path, "PDF", save_all=True, append_images=rest)
        logger.info(f"Wrote PDF: {pdf_path} (from images: {len(images)})")
        return True
    except Exception as e:
        logger.error(f"Failed to write PDF {pdf_path}: {e}")
        return False


def _run_stage(cmd: list[str], file_path: str, *, do_run: bool, fatal: bool,
               level: str = "error", note: str = "") -> int | None:
    logger.info(" ".join(cmd))
    if not do_run:
        return None
    try:
        returncode = subprocess.run(cmd, check=False).returncode
    except FileNotFoundError:
        getattr(logger, level)(f"Executable not found when running: {cmd[0]}{note}")
        return 2 if fatal else None
    if returncode != 0:
        getattr(logger, level)(f"Command failed for {file_path} with exit {returncode}{note}")
        return returncode if fatal else None
    return None


def _would_exist(path: str, do_run: bool) -> bool:
    return not do_run or os.path.exists(path)


def process_date(task: TaskSpec) -> TaskResult:
    file_path = task.file_path
    spec = READERS[task.reader]
    if not task.skip_read:
        if task.with_signal and spec["signal_reader"] == "trace":
            read_cmd = make_readtrace_command(
                file_path,
                task.date,
                task.out_dir_base,
                left=task.left,
                right=task.right,
                channel=task.channel,
            )
        else:
            read_cmd = make_readheader_command(
                file_path,
                task.date,
                task.out_dir_base,
                reader=task.reader,
                max_events=task.max_events,
                with_signal=task.with_signal,
                left=task.left,
                right=task.right,
                channel=task.channel,
                max_radius=task.max_radius,
            )
        code = _run_stage(read_cmd, file_path, do_run=task.do_run, fatal=True)
        if code is not None:
            logger.info(f"Aborting task before main.py due to read stage failure: {file_path}")
            return (file_path, code)

    matching_yaml = matching_yaml_path(
        file_path, task.date, task.out_dir_base, task.with_signal, task.channel
    )
    calibrated_yaml = calibrated_yaml_path(matching_yaml)
    main_input_yaml = matching_yaml

    if not spec["uses_calibration"]:
        logger.info(
            f"{task.reader} YAML already carries du_xyz and a synthetic gps_time; "
            f"skipping calibration pipeline for {file_path}"
        )
    else:
        _run_stage(
            make_calibration_command(
                matching_yaml,
                skip_position=task.skip_position,
                skip_time_calibration=task.skip_time_calibration,
                offset_csv=task.offset_csv,
            ),
            file_path, do_run=task.do_run, fatal=False, level="warning",
            note="; main.py will use the uncalibrated matching YAML",
        )
        if _would_exist(calibrated_yaml, task.do_run):
            main_input_yaml = calibrated_yaml
            logger.info(f"main.py will consume the calibrated YAML: {calibrated_yaml}")

    if task.only_read:
        logger.info(f"Skipping main.py for {file_path} (only-read)")
        return (file_path, 0)

    code = _run_stage(
        make_main_command(
            main_input_yaml,
            _file_stem(file_path),
            with_signal=task.with_signal,
            skip_matching=task.skip_matching,
            skip_fingerprint=task.skip_fingerprint,
            force_recompute=task.force_recompute,
            min_detectors=task.min_detectors,
            skip_footprint=task.skip_footprint,
            skip_ringcut=task.skip_ringcut,
        ),
        file_path,
        do_run=task.do_run,
        fatal=True,
    )
    if code is not None:
        return (file_path, code)

    if task.do_run:
        try:
            pdf_basename = f"{task.out_dir_base}/{task.date}/{_file_stem(file_path)}"
            logger.info("Attempting to merge images to PDF...")
            merge_images_to_pdf(pdf_basename, task.with_signal)
        except Exception as e:
            logger.error(f"Error merging images to PDF for {file_path}: {e}")
    return (file_path, 0)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run read_header and find_events over dates"
    )
    ap.add_argument(
        "start",
        nargs="?",
        default=None,
        help=(
            "start time YYYY-MM-DDThh:mm:ss (required for --reader trigger; "
            "ignored for coreas/starshape, which select files from --base-path alone)"
        ),
    )
    ap.add_argument(
        "end",
        nargs="?",
        default=None,
        help=(
            "end time YYYY-MM-DDThh:mm:ss (required for --reader trigger; "
            "ignored for coreas/starshape)"
        ),
    )
    ap.add_argument(
        "--base-path",
        default="/sharegp/project/Grand/DunhuangData/ROOTFile/TD",
        help=(
            "input path passed to the reader. trigger: base directory holding "
            "base-path/<date>/Trigger*.root; coreas: directory scanned "
            "recursively for CoREAS adc_*.root files; starshape: a directory "
            "scanned recursively for *stshp*.root files, or a single such ROOT file"
        ),
    )
    ap.add_argument(
        "--reader",
        choices=sorted(READERS),
        default="trigger",
        help=(
            "input layout: 'trigger' scans base-path/date for real Trigger*.root "
            "files (default, requires start/end); 'coreas' scans base-path "
            "recursively for CoREAS simulation adc_*.root files; 'starshape' "
            "scans a directory for *stshp*.root or processes a single such ROOT "
            "file. coreas/starshape ignore the date arguments and select files "
            "from --base-path alone"
        ),
    )
    ap.add_argument(
        "--out-dir-base",
        dest="out_dir_base",
        default="../Reco_Dir",
        help="value for --out-dir-base passed to script",
    )
    ap.add_argument(
        "--run",
        action="store_true",
        help="actually run the commands instead of printing them",
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="number of worker processes to use (1 = no parallelism)",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="limit number of files to show/run (0 = all)",
    )
    ap.add_argument(
        "--skip-read", action="store_true", help="skip the read_header stage"
    )
    ap.add_argument(
        "--skip-position",
        action="store_true",
        help="skip the RTK position step of the calibration pipeline (du_gps -> du_xyz)",
    )
    ap.add_argument(
        "--offset-csv",
        default=None,
        help="fixed time-calibration CSV for the calibration pipeline "
             "(default: for each event pick the closest daily CSV under "
             "calibration/time_offset_by_day)",
    )
    ap.add_argument(
        "--skip-time-calibration",
        action="store_true",
        help="skip the time-calibration step in the calibration pipeline; "
             "main.py no longer applies time offsets, so events then keep their raw times",
    )
    ap.add_argument(
        "--only-read",
        action="store_true",
        help="run the reader and (for trigger) the calibration pipeline, "
             "then skip main.py and image merging",
    )
    ap.add_argument(
        "--with-signal",
        dest="with_signal",
        action="store_true",
        help="Whether to process signal amplitude related processes (such as signal amplitude fitting, signal related plotting, etc.). Adding this parameter will enable signal-related reading and analysis logic, disabled by default.",
    )
    ap.add_argument(
        "--left",
        type=int,
        default=DEFAULT_LEFT,
        help=f"left parameter for read_trace.py (default {DEFAULT_LEFT})",
    )
    ap.add_argument(
        "--right",
        type=int,
        default=DEFAULT_RIGHT,
        help=f"right parameter for read_trace.py (default {DEFAULT_RIGHT})",
    )
    ap.add_argument(
        "--channel",
        choices=list(CHANNELS),
        default=DEFAULT_CHANNEL,
        help=f"Channel suffix for matching files when --with-signal is set (default {DEFAULT_CHANNEL})",
    )
    ap.add_argument(
        "--skip-matching",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "pass --skip-matching through to main.py (skips the causality "
            "matching stage). Default: on for --reader coreas, off for "
            "--reader trigger. Override with --skip-matching/--no-skip-matching."
        ),
    )
    ap.add_argument(
        "--skip-fingerprint",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "pass --skip-fingerprint through to main.py (skips the "
            "time-difference fingerprint stage). Default: on for --reader "
            "coreas, off for --reader trigger. Override with "
            "--skip-fingerprint/--no-skip-fingerprint."
        ),
    )
    ap.add_argument(
        "--force-recompute",
        action="store_true",
        help="pass --force-recompute through to main.py",
    )
    ap.add_argument(
        "--max-events",
        dest="max_events",
        type=int,
        default=0,
        help=(
            "forward --max-events to the simulation readers (--reader "
            "coreas/starshape) to only read the first N events (0 = all)"
        ),
    )
    ap.add_argument(
        "--max-radius",
        dest="max_radius",
        type=float,
        default=0.0,
        help=(
            "only honoured by --reader coreas: keep only DUs within the "
            "horizontal radius sqrt(x^2+y^2) <= R metres of the array "
            "geometric origin, dropping events left empty (0 = no cut)"
        ),
    )
    ap.add_argument(
        "--min-detectors",
        type=int,
        default=5,
        help="Minimum number of detectors for matching stage, passed to main.py (default: 5).",
    )
    ap.add_argument(
        "--skip-footprint",
        action="store_true",
        help="pass --skip-footprint through to main.py. Forced on for "
             "--reader coreas/starshape (no CLI override)",
    )
    ap.add_argument(
        "--skip-ringcut",
        action="store_true",
        help="pass --skip-ringcut through to main.py. Forced on for "
             "--reader coreas/starshape (no CLI override)",
    )
    return ap


def parse_cli_args() -> tuple[argparse.Namespace, datetime.datetime | None,
                              datetime.datetime | None]:
    ap = build_arg_parser()
    args = ap.parse_args()

    if args.jobs < 1:
        ap.error("--jobs must be >= 1")

    if args.reader == "trigger":
        if args.start is None or args.end is None:
            ap.error("start and end are required for --reader trigger")
        start = parse_datetime(args.start)
        end = parse_datetime(args.end)
        if start > end:
            ap.error("start must be <= end")
        logger.info(
            f"Processing from {start.strftime('%Y-%m-%dT%H:%M:%S')} to "
            f"{end.strftime('%Y-%m-%dT%H:%M:%S')}"
        )
    else:
        start = parse_datetime(args.start) if args.start else None
        end = parse_datetime(args.end) if args.end else None
        logger.info(
            f"reader={args.reader}: selecting files from --base-path alone "
            "(date arguments ignored)"
        )

    spec = READERS[args.reader]
    if args.skip_matching is None:
        args.skip_matching = spec["default_skip_stages"]
    if args.skip_fingerprint is None:
        args.skip_fingerprint = spec["default_skip_stages"]
    forced = set(spec["forced_skip"])
    if "footprint" in forced:
        args.skip_footprint = True
    if "ringcut" in forced:
        args.skip_ringcut = True
    return args, start, end


def summarize_results(
    results: list[TaskResult],
    start: datetime.datetime | None = None,
    end: datetime.datetime | None = None,
) -> int:
    count = len(results)
    exit_code = 0
    for file_path, code in results:
        if code != 0:
            logger.error(f"Task for {file_path} returned non-zero exit {code}")
            exit_code = 2

    if start is not None and end is not None:
        logger.info(
            f"Processed {count} files from {start.strftime('%Y-%m-%dT%H:%M:%S')} to {end.strftime('%Y-%m-%dT%H:%M:%S')}"
        )
    else:
        logger.info(f"Processed {count} files")
    return exit_code


def main() -> int:
    args, start, end = parse_cli_args()

    if not os.path.exists(args.base_path):
        logger.error(f"Base path does not exist: {args.base_path}")
        return 1
    tasks = build_tasks(start, end, args, args.limit)
    if args.limit > 0:
        logger.info(f"Limited to {len(tasks)} tasks due to --limit flag")
    return summarize_results(execute_tasks(tasks, args.jobs), start, end)


if __name__ == "__main__":
    raise SystemExit(main())
