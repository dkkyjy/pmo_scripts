#!/usr/bin/env python3
"""
loop.py

Generate and invoke:
    python read_header/read_header.py file_path base_path out_dir_base
    python main.py Reco_Dir/yyyy/mm/dd/Trigger_xxx.yaml
    
Usage examples:
    # Print commands only, do not execute
    ./loop.py 2025-01-01T00:00:00 2025-01-01T23:59:59

    # Actually execute (be careful)
    ./loop.py 2025-01-01T00:00:00 2025-01-01T23:59:59 --run

Parameters:
    start Required positional datetime, format YYYY-MM-DDThh:mm:ss
    end Required positional datetime, format YYYY-MM-DDThh:mm:ss
    --out-dir-base Optional, passed to subcommands as --out-dir-base (default ../Reco_Dir)
"""
from __future__ import annotations

import argparse
import datetime
import glob
import multiprocessing
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple

from logger_config import logger

try:
    from PIL import Image

    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False


# StarShape files embed no wall-clock date and are processed one file at a time,
# so their outputs all land under this fixed date sub-directory.
STARSHAPE_OUT_DATE = "starshape"

# CoREAS simulation files are likewise selected from ``--base-path`` alone (no
# date filtering) and grouped under this fixed output sub-directory.
COREAS_OUT_DATE = "coreas"


@dataclass(frozen=True)
class TaskSpec:
    """Named task model for one ROOT file processing unit."""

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
    det_pos: str
    reader: str
    min_detectors: int
    max_events: int = 0
    max_radius: float = 0.0
    skip_footprint: bool = False
    skip_ringcut: bool = False
    skip_offset: bool = False
    offset_csv: str | None = None
    skip_position: bool = False
    skip_time_calibration: bool = False


TaskResult = Tuple[str, int]


def parse_datetime(s):
    """Parse datetime string in various formats."""
    formats = [
        "%Y-%m-%dT%H:%M:%S",  # ISO
        "%Y%m%d%H%M%S",  # 20251127153000
        "%Y-%m-%d%H%M",  # 2025-11-271530
        "%Y/%m/%d%H%M",  # 2025/11/271530
    ]
    for fmt in formats:
        if len(s) < 14:
            s = f"{s:0<14}"
        try:
            return datetime.datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unable to parse datetime string: '{s}'")


def times_between(
    start: datetime.datetime, end: datetime.datetime
) -> Iterable[datetime.datetime]:
    """Yield times from start to end inclusive, one per day at midnight."""
    cur = start.replace(hour=0, minute=0, second=0)
    one = datetime.timedelta(days=1)
    while cur < end:
        yield cur
        cur += one


def _real_file_date(full_path: str) -> int | None:
    """Return the date embedded in a real ``Trigger_<YYYYMMDD...>`` file name."""
    parts = os.path.basename(full_path).split("_")
    if len(parts) < 2:
        return None
    try:
        return int(parts[1])
    except ValueError:
        return None


def get_file_list(
    file_start: int, file_end: int, date: str, base_path: str, reader: str = "trigger"
) -> list[str]:
    """Find ``.root`` event files that match the criteria and return full paths.

    ``reader="trigger"`` (default) scans ``base_path/date`` for ``Trigger*.root``
    files, matching the historical behaviour. ``reader="coreas"`` scans
    ``base_path`` recursively for ``adc_*.root`` simulation files, deriving each
    file's date from its run directory.
    """
    if reader == "coreas":
        return _get_simulation_file_list(base_path)

    path = os.path.join(base_path, date)
    logger.info(f"Searching directory: {path}")
    logger.info(f"File from {file_start} to {file_end}")
    if not os.path.isdir(path):
        logger.warning(f"Directory does not exist: {path}")
        return []  # Return empty list instead of raising exception
    files = [
        os.path.join(path, f)
        for f in os.listdir(path)
        if (f.endswith(".root") and "Trigger" in f)
    ]
    files.sort()
    selected: list[str] = []
    seen_files = set()  # Prevent duplicate entries
    # logger.info(f"Found ROOT Trigger files: {len(files)}")
    for f in files:
        file_date = _real_file_date(f)
        if file_date is None:
            continue
        if file_start <= file_date <= file_end and f not in seen_files:
            selected.append(f)
            seen_files.add(f)
    logger.info(f"Found {len(selected)} matching files in {path}")
    return selected


def _get_simulation_file_list(base_path: str) -> list[str]:
    """Recursively find all CoREAS ``adc_*.root`` files under ``base_path``.

    File selection is driven solely by ``--base-path`` (no date filtering):
    every ``adc_*.root`` found beneath it is processed.
    """
    logger.info(f"Searching simulation files under: {base_path}")
    if not os.path.isdir(base_path):
        logger.warning(f"Base path does not exist: {base_path}")
        return []

    candidates: list[str] = []
    for full in glob.glob(os.path.join(base_path, "**", "adc_*.root"), recursive=True):
        candidates.append(full)
    candidates.sort()

    selected: list[str] = []
    seen_files: set[str] = set()
    for f in candidates:
        if f not in seen_files:
            selected.append(f)
            seen_files.add(f)
    logger.info(f"Found {len(selected)} simulation files in {base_path}")
    return selected


def get_file_bounds_for_date(
    start: datetime.datetime,
    end: datetime.datetime,
    current_date: datetime.datetime,
) -> tuple[int, int]:
    """Get file datetime bounds for one processing date."""
    file_start = int(start.strftime("%Y%m%d%H%M%S"))
    file_end = int(end.strftime("%Y%m%d%H%M%S"))

    tmp_start = file_start
    tmp_end = file_end
    if end - current_date > datetime.timedelta(days=1):
        tmp_end = int(current_date.strftime("%Y%m%d") + "240000")
    if current_date - start > datetime.timedelta(days=0):
        tmp_start = int(current_date.strftime("%Y%m%d") + "000000")
    return tmp_start, tmp_end


def make_tasks_for_file_paths(
    file_path_list: list[str],
    date: str,
    args: argparse.Namespace,
) -> list[TaskSpec]:
    """Build worker task tuples for one date and file list."""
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
            det_pos=args.det_pos,
            reader=args.reader,
            min_detectors=args.min_detectors,
            max_events=args.max_events,
            max_radius=args.max_radius,
            skip_position=args.skip_position,
            skip_time_calibration=args.skip_time_calibration,
            skip_footprint=args.skip_footprint,
            skip_ringcut=args.skip_ringcut,
            skip_offset=args.skip_offset,
            offset_csv=args.offset_csv,
        )
        for file_path in file_path_list
    ]


def build_tasks(
    start: datetime.datetime | None,
    end: datetime.datetime | None,
    args: argparse.Namespace,
) -> list[TaskSpec]:
    """Build all worker tasks.

    ``start``/``end`` are only used by the trigger reader; coreas/starshape
    select files from ``--base-path`` and ignore them (may be ``None``).
    """
    if args.reader == "coreas":
        return _build_simulation_tasks(args)
    if args.reader == "starshape":
        return _build_starshape_tasks(args)

    tasks: list[TaskSpec] = []
    for date in times_between(start, end):
        date_str = date.strftime("%Y/%m/%d")
        logger.info(f"Processing date: {date_str}")

        out_date_dir = Path(args.out_dir_base) / date_str
        if not out_date_dir.exists():
            out_date_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created output directory: {out_date_dir}")

        tmp_start, tmp_end = get_file_bounds_for_date(start, end, date)
        file_path_list = get_file_list(
            tmp_start, tmp_end, date_str, args.base_path, args.reader
        )
        tasks.extend(make_tasks_for_file_paths(file_path_list, date_str, args))
    return tasks


def _build_simulation_tasks(args: argparse.Namespace) -> list[TaskSpec]:
    """Build tasks for CoREAS simulation files selected from ``--base-path``.

    CoREAS files are selected from ``--base-path`` alone (no date filtering), so
    the positional start/end datetimes are ignored. All outputs land under the
    fixed :data:`COREAS_OUT_DATE` sub-directory, mirroring StarShape.
    """
    file_path_list = get_file_list(0, 0, "", args.base_path, args.reader)
    if not file_path_list:
        return []

    out_date_dir = Path(args.out_dir_base) / COREAS_OUT_DATE
    if not out_date_dir.exists():
        out_date_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created output directory: {out_date_dir}")

    # CoREAS YAML carries no per-event det_pos (its layout is the static table),
    # so main.py must be told which file to use; an explicit --det-pos wins.
    if not args.det_pos:
        args.det_pos = str(
            Path(__file__).resolve().parent / "position" / "du_coords_CoreasDC2.txt"
        )
        logger.info(f"coreas reader: using static det_pos {args.det_pos}")

    return make_tasks_for_file_paths(file_path_list, COREAS_OUT_DATE, args)


def _get_starshape_file_list(base_path: str) -> list[str]:
    """Resolve StarShape input files from ``--base-path``.

    ``base_path`` may be either:

    * a single StarShape ROOT file, processed as-is; or
    * a directory, scanned recursively for ``*[sS]tshp*.root`` files (the
      match is case-insensitive on the ``tshp`` stem, so both the common
      ``Stshp_...`` and ``..._stshp_...`` namings are picked up).

    StarShape simulations embed no wall-clock date, so no date filtering is
    applied; the selected files fully define the analysis set.
    """
    if os.path.isfile(base_path):
        return [base_path]

    if os.path.isdir(base_path):
        candidates = glob.glob(
            os.path.join(base_path, "**", "*[sS]tshp*.root"), recursive=True
        )
        candidates.sort()
        if not candidates:
            logger.warning(f"No *[sS]tshp*.root files found under: {base_path}")
        else:
            logger.info(f"Found {len(candidates)} StarShape files in {base_path}")
        return candidates

    logger.error(
        f"StarShape --base-path must be a ROOT file or directory: {base_path}"
    )
    return []


def _build_starshape_tasks(args: argparse.Namespace) -> list[TaskSpec]:
    """Build tasks for StarShape files selected from ``--base-path``.

    StarShape simulations embed no wall-clock date, so the positional start/end
    datetimes are ignored. ``--base-path`` may point at a single ROOT file or a
    directory (scanned recursively for ``*[sS]tshp*.root``). All outputs land under
    the fixed :data:`STARSHAPE_OUT_DATE` sub-directory.
    """
    file_path_list = _get_starshape_file_list(args.base_path)
    if not file_path_list:
        return []

    out_date_dir = Path(args.out_dir_base) / STARSHAPE_OUT_DATE
    if not out_date_dir.exists():
        out_date_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created output directory: {out_date_dir}")

    return make_tasks_for_file_paths(file_path_list, STARSHAPE_OUT_DATE, args)


def execute_tasks(tasks: list[TaskSpec], jobs: int) -> list[TaskResult]:
    """Execute tasks sequentially or in multiprocessing mode."""
    if jobs <= 1:
        return [process_date(task) for task in tasks]

    with multiprocessing.Pool(processes=jobs) as pool:
        return pool.map(process_date, tasks)


def make_readheader_command(
    file_path: str,
    date: str,
    out_dir_base: str,
    reader: str = "trigger",
    max_events: int = 0,
    with_signal: bool = False,
    left: int = 0,
    right: int = 512,
    channel: str = "XY",
    max_radius: float = 0.0,
) -> list[str]:
    """Construct the read command with file_path, date, out_dir_base parameters.

    ``reader`` dispatches to the matching reader: ``"starshape"`` ->
    ``readroot/read_starshape.py``, ``"coreas"`` -> ``readroot/read_coreas.py``,
    otherwise ``readroot/read_header.py``. The simulation readers both accept
    ``--max-events`` / ``--with-signal``; only the CoREAS reader windows traces
    with ``--left``/``--right`` (StarShape reads peak-to-peak amplitudes, which
    have no trace window), while the trigger reader ignores all of these.
    """
    if reader == "starshape":
        script = "readroot/read_starshape.py"
    elif reader == "coreas":
        script = "readroot/read_coreas.py"
    else:
        script = "readroot/read_header.py"
    cmd = [
        sys.executable,  # use current python interpreter
        script,
        file_path,
        "--date",
        date,
        "--out_dir_base",
        out_dir_base,
    ]
    if reader in ("starshape", "coreas"):
        if max_events > 0:
            cmd += ["--max-events", str(max_events)]
        # --max-radius only applies to the CoREAS reader (central dense array);
        # other readers silently ignore it (see README).
        if reader == "coreas" and max_radius > 0:
            cmd += ["--max-radius", str(max_radius)]
        if with_signal:
            cmd.append("--with-signal")
            # CoREAS traces are windowed with --left/--right; StarShape reads
            # peak-to-peak amplitudes and its reader defines no such options.
            if reader == "coreas":
                cmd += ["--left", str(left), "--right", str(right)]
            cmd += ["--channel", channel]
    return cmd


def make_readtrace_command(
    file_path: str, date: str, out_dir_base: str, left: int = 0, right: int = 512, channel: str = "XY"
) -> list[str]:
    """Construct the command for read_trace with file_path, left, right, channel, date, out_dir_base parameters."""
    cmd = [
        sys.executable,  # use current python interpreter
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
    return cmd


def matching_yaml_path(
    file_path: str,
    date: str,
    out_dir_base: str,
    with_signal: bool = False,
    channel: str = "X",
    reader: str = "trigger",
) -> str:
    """The YAML a reader writes for one ROOT file (= the file main.py consumes)."""
    out_dir = Path(out_dir_base) / date
    file_name = os.path.basename(file_path).replace(".root", "")
    if with_signal and reader == "trigger":
        return str(out_dir / (file_name + f"_{channel}.yaml"))
    return str(out_dir / (file_name + ".yaml"))


def default_position_anchor() -> str:
    """The precise layout table used to associate DU ids with RTK points."""
    return str(Path(__file__).resolve().parent / "position" / "_gp65_rtksort_DU7_1029.txt")


def position_yaml_path(source_yaml: str) -> str:
    """``<stem>.yaml`` -> ``<stem>_position.yaml``."""
    return source_yaml.replace(".yaml", "_position.yaml")


def make_position_command(
    file_path: str,
    date: str,
    out_dir_base: str,
    with_signal: bool = False,
    channel: str = "X",
    reader: str = "trigger",
    csv_path: str | None = None,
    frame: str = "new_cs",
    anchor: str | None = None,
) -> list[str]:
    """Construct the command that turns du_gps into du_xyz (``<stem>_position.yaml``).

    Only the YAML is written; ``main.py --det-pos-from-yaml`` derives the layout from
    its ``du_xyz``. ``anchor`` is the precise table used to pick the RTK point per DU
    (the board GPS alone is too coarse to tell neighbouring antennas apart).
    """
    source = matching_yaml_path(file_path, date, out_dir_base, with_signal, channel, reader)
    cmd = [
        sys.executable,
        "calibration/rtk_positions.py",
        source,
        "--frame",
        frame,
        "--output",
        source.replace(".yaml", "_position.yaml"),
    ]
    if anchor:
        cmd += ["--anchor", anchor]
    if csv_path:
        cmd += ["--csv", csv_path]
    return cmd


def time_calibrated_path(source_yaml: str) -> str:
    """``<stem>_position.yaml`` (或 ``<stem>.yaml``) -> ``<stem>_toffset.yaml``."""
    for suffix in ("_position.yaml", ".yaml"):
        if source_yaml.endswith(suffix):
            return source_yaml[: -len(suffix)] + "_toffset.yaml"
    return source_yaml + "_toffset.yaml"


def make_time_calibration_command(
    file_path: str,
    date: str,
    out_dir_base: str,
    with_signal: bool = False,
    channel: str = "X",
    reader: str = "trigger",
    csv_path: str | None = None,
) -> list[str]:
    """Construct the command that time-calibrates ``<stem>_position.yaml``.

    Output is ``<stem>_toffset.yaml`` (same event payloads, ``time`` replaced); main.py
    then runs on it with ``--skip-offset`` so the offsets are not applied twice.
    """
    position_yaml = position_yaml_path(
        matching_yaml_path(file_path, date, out_dir_base, with_signal, channel, reader)
    )
    cmd = [
        sys.executable,
        "calibration/time_calibration.py",
        position_yaml,
        "--output",
        time_calibrated_path(position_yaml),
    ]
    if csv_path:
        cmd += ["--csv", csv_path]
    return cmd


def make_main_command(
    file_path: str,
    date: str,
    out_dir_base: str,
    with_signal: bool = False,
    channel: str = "X",
    skip_matching: bool = False,
    skip_fingerprint: bool = False,
    force_recompute: bool = False,
    det_pos: str | None = None,
    min_detectors: int = 5,
    skip_footprint: bool = False,
    skip_ringcut: bool = False,
    skip_offset: bool = False,
    offset_csv: str | None = None,
    det_pos_from_yaml: bool = False,
    matching_file: str | None = None,
) -> list[str]:
    """Construct the command for: python main.py Reco_Dir/yyyy/mm/dd/Trigger_xxx.yaml yyyy-mm-dd --out-dir-base"""

    if matching_file is None:
        matching_file = matching_yaml_path(file_path, date, out_dir_base, with_signal, channel)
    file_name = os.path.basename(file_path).replace(".root", "")

    cmd = [
        sys.executable,
        "main.py",
        str(matching_file),
        "--fig_name",
        str(file_name),
    ]
    if det_pos:
        cmd += ["--det-pos", det_pos]
    if det_pos_from_yaml:
        cmd.append("--det-pos-from-yaml")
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
    if skip_offset:
        cmd.append("--skip-offset")
    if offset_csv:
        cmd.extend(["--offset-csv", str(offset_csv)])
    cmd.extend(["--min-detectors", str(min_detectors)])
    return cmd


def merge_images_to_pdf(
    pdf_basename: str, with_signal: bool, search_dir: str | Path
) -> bool:
    """Find images for the date (png) and merge into a single PDF at pdf_path.

    If `search_dir` is provided, look for PNGs under that directory (non-recursive) using
    patterns that include the date. If no files are found there, fall back to searching the
    current working directory as before.

    Returns True on success, False if nothing was done or PIL not available.
    """
    if not PIL_AVAILABLE:
        logger.warning(
            f"Pillow not available: skipping PDF creation. Install pillow to enable this feature."
        )
        return False

    pattern_suffix = "*_with_signal.png" if with_signal else "*.png"
    cwd_pattern = str(Path(f"{pdf_basename}{pattern_suffix}"))

    pdf_path = pdf_basename + ".pdf"
    png_files: list[str] = []
    if search_dir is not None:
        search_root = Path(search_dir)
        base_path = Path(pdf_basename)
        try:
            relative_base = base_path.relative_to(search_root)
        except ValueError:
            relative_base = base_path

        search_pattern = str(search_root / f"{relative_base}{pattern_suffix}")
        png_files.extend(glob.glob(search_pattern))
        if not png_files:
            logger.info(
                f"No PNG images found under search_dir={search_root}, falling back to cwd pattern"
            )
            png_files.extend(glob.glob(cwd_pattern))
    else:
        png_files.extend(glob.glob(cwd_pattern))

    if not png_files:
        logger.warning(f"No PNG images found for {pdf_path}, skipping PDF creation")
        return False

    # remove duplicates and ensure sorted order
    png_files = sorted(set(png_files))
    logger.info(f"Found {len(png_files)} images to merge into PDF: {pdf_path}")

    images = []
    for f in png_files:
        try:
            if PIL_AVAILABLE:
                im = Image.open(f).convert("RGB")
                images.append(im)
        except Exception as e:
            logger.warning(f"Warning: failed to open image {f}: {e}")

    if not images:
        logger.info(f"No valid images to write for {pdf_path}")
        return False

    first, rest = images[0], images[1:]
    try:
        Path(pdf_path).parent.mkdir(parents=True, exist_ok=True)
        if PIL_AVAILABLE:
            first.save(pdf_path, "PDF", save_all=True, append_images=rest)
        logger.info(f"Wrote PDF: {pdf_path} (from images: {len(images)})")
        return True
    except Exception as e:
        logger.error(f"Failed to write PDF {pdf_path}: {e}")
        return False


def process_date(task: TaskSpec) -> TaskResult:
    """Worker function for a single date.

    task: TaskSpec(file_path, date, out_dir_base, do_run, skip_read, only_read, with_signal, left, right, channel)
    Returns (date_iso_str, exit_code)
    """
    file_path = task.file_path
    date = task.date
    out_dir_base = task.out_dir_base
    do_run = task.do_run
    skip_read = task.skip_read
    only_read = task.only_read
    with_signal = task.with_signal
    left = task.left
    right = task.right
    channel = task.channel
    skip_matching = task.skip_matching
    skip_fingerprint = task.skip_fingerprint
    force_recompute = task.force_recompute
    det_pos = task.det_pos
    reader = task.reader
    min_detectors = task.min_detectors
    skip_footprint = task.skip_footprint
    skip_ringcut = task.skip_ringcut
    skip_offset = task.skip_offset
    offset_csv = task.offset_csv

    # Log/read command
    if skip_read:
        logger.info(f"Skipping read_header for {file_path}")
    else:
        # Trigger data with --with-signal reads traces through read_trace.py and
        # then main.py; the simulation readers (coreas/starshape) fold the signal
        # block into their own single command instead.
        if with_signal and reader == "trigger":
            readtrace_cmd = make_readtrace_command(
                file_path, date, out_dir_base, left, right, channel
            )
            logger.info(f"{' '.join(readtrace_cmd)}")

            if do_run:
                try:
                    p = subprocess.run(readtrace_cmd, check=False)
                    if p.returncode != 0:
                        logger.error(
                            f"Command failed for {file_path} with exit {p.returncode}"
                        )
                        logger.info(
                            f"Aborting task before main.py due to read stage failure: {file_path}"
                        )
                        return (file_path, p.returncode)
                except FileNotFoundError:
                    logger.error(
                        f"Executable not found when running: {readtrace_cmd[0]}"
                    )
                    logger.info(
                        f"Aborting task before main.py due to read stage executable error: {file_path}"
                    )
                    return (file_path, 2)
        else:
            readheader_cmd = make_readheader_command(
                file_path,
                date,
                out_dir_base,
                reader,
                task.max_events,
                with_signal,
                left,
                right,
                channel,
                task.max_radius,
            )
            logger.info(f"{' '.join(readheader_cmd)}")

            if do_run:
                try:
                    p = subprocess.run(readheader_cmd, check=False)
                    if p.returncode != 0:
                        logger.error(
                            f"Command failed for {file_path} with exit {p.returncode}"
                        )
                        logger.info(
                            f"Aborting task before main.py due to read stage failure: {file_path}"
                        )
                        return (file_path, p.returncode)
                except FileNotFoundError:
                    logger.error(
                        f"Executable not found when running: {readheader_cmd[0]}"
                    )
                    logger.info(
                        f"Aborting task before main.py due to read stage executable error: {file_path}"
                    )
                    return (file_path, 2)

    # ── readroot 之后: du_gps -> du_xyz, 写出 <stem>_position.yaml ──────────
    # 主链的坐标来源: 显式 --det-pos 优先, 否则让 main.py 从 YAML 的 du_xyz 取 RTK 坐标
    position_yaml = position_yaml_path(
        matching_yaml_path(file_path, date, out_dir_base, with_signal, channel, reader)
    )
    use_yaml_xyz = False
    det_pos_for_main = det_pos
    if task.skip_position:
        logger.info(f"Skipping rtk_positions for {file_path} (--skip-position)")
    else:
        position_cmd = make_position_command(
            file_path, date, out_dir_base, with_signal, channel, reader,
            anchor=det_pos or default_position_anchor(),
        )
        logger.info(f"{' '.join(position_cmd)}")
        if do_run:
            try:
                p = subprocess.run(position_cmd, check=False)
                if p.returncode != 0:
                    # 坐标表是主链输入: 失败时回落到 main.py 自己的默认表
                    logger.warning(
                        f"rtk_positions failed for {file_path} with exit {p.returncode}; "
                        "falling back to main.py's default --det-pos"
                    )
            except FileNotFoundError:
                logger.warning(
                    f"Executable not found when running: {position_cmd[0]}; "
                    "falling back to main.py's default --det-pos"
                )
        # 预览(do_run=False)时也按"会生成"来打印, 保证 dry-run 与真实执行一致
        if det_pos_for_main is None and (not do_run or os.path.exists(position_yaml)):
            use_yaml_xyz = True
            logger.info(f"main.py will use RTK coordinates from {position_yaml}")

    # ── rtk 之后、main 之前: 时间标定 _position.yaml -> _toffset.yaml ──────
    calibrated_yaml = time_calibrated_path(position_yaml)
    main_input_yaml = None          # None => main.py 用 <stem>.yaml(自己标定)
    if task.skip_time_calibration:
        logger.info(f"Skipping time calibration for {file_path} (--skip-time-calibration)")
    else:
        time_cal_cmd = make_time_calibration_command(
            file_path, date, out_dir_base, with_signal, channel, reader,
            csv_path=offset_csv,
        )
        logger.info(f"{' '.join(time_cal_cmd)}")
        if do_run:
            try:
                p = subprocess.run(time_cal_cmd, check=False)
                if p.returncode != 0:
                    logger.warning(
                        f"time_calibration failed for {file_path} with exit {p.returncode}; "
                        "falling back to main.py's own offset calibration"
                    )
            except FileNotFoundError:
                logger.warning(
                    f"Executable not found when running: {time_cal_cmd[0]}; "
                    "falling back to main.py's own offset calibration"
                )
        if not do_run or os.path.exists(calibrated_yaml):
            main_input_yaml = calibrated_yaml
            # 时间偏移已在上面施加过; main.py 不能再标一次(位置偏移一并跳过, 坐标来自 RTK)
            skip_offset = True
            logger.info(f"main.py will consume the time-calibrated YAML: {calibrated_yaml}")

    if only_read:
        logger.info(f"Skipping main.py for {file_path} (only-read)")
    else:
        main_cmd = make_main_command(
            file_path,
            date,
            out_dir_base,
            with_signal,
            channel,
            skip_matching,
            skip_fingerprint,
            force_recompute,
            det_pos_for_main,
            det_pos_from_yaml=use_yaml_xyz,
            matching_file=main_input_yaml,
            min_detectors=min_detectors,
            skip_footprint=skip_footprint,
            skip_ringcut=skip_ringcut,
            skip_offset=skip_offset,
            offset_csv=offset_csv,
        )
        logger.info(f"{' '.join(main_cmd)}")

        if do_run:
            try:
                p = subprocess.run(main_cmd, check=False)
                if p.returncode != 0:
                    logger.error(
                        f"Command failed for {file_path} with exit {p.returncode}"
                    )
                    return (file_path, p.returncode)
            except FileNotFoundError:
                logger.error(f"Executable not found when running: {main_cmd[0]}")
                return (file_path, 2)
            try:
                basename = os.path.basename(file_path)
                pdf_basename = f"{out_dir_base}/{date}/{basename.replace('.root', '')}"
                logger.info("Attempting to merge images to PDF...")
                merge_images_to_pdf(pdf_basename, with_signal, out_dir_base)
            except Exception as e:
                logger.error(f"Error merging images to PDF for {basename}: {e}")
    return (file_path, 0)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for loop orchestration."""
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
        default="/mnt/sdb2/users/m/mapx/DunhuangData/ROOTFile/TD",
        help=(
            "input path passed to the reader. trigger: base directory holding "
            "base-path/<date>/Trigger*.root; coreas: directory scanned "
            "recursively for CoREAS adc_*.root files; starshape: a directory "
            "scanned recursively for *stshp*.root files, or a single such ROOT file"
        ),
    )
    ap.add_argument(
        "--reader",
        choices=["trigger", "coreas", "starshape"],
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
        "--det-pos",
        dest="det_pos",
        default=None,
        help=(
            "detector position file passed through to main.py. When omitted, "
            "main.py falls back to its own default "
            "(position/_gp65_rtksort_DU7_1029.txt); for --reader coreas it "
            "defaults to position/du_coords_CoreasDC2.txt (coreas YAML embeds no "
            "det_pos); --reader starshape ignores it because its per-event "
            "det_pos is embedded in the matching YAML"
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
        help="skip the rtk_positions step (du_gps -> du_xyz, <stem>_position.yaml)",
    )
    ap.add_argument(
        "--skip-time-calibration",
        action="store_true",
        help="skip the time_calibration step (_position.yaml -> _toffset.yaml); "
             "main.py then applies the offsets itself",
    )
    ap.add_argument(
        "--only-read",
        action="store_true",
        help="Execute only the read_header + rtk_positions stages "
             "(skip main.py and image merging)",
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
        default=0,
        help="left parameter for read_trace.py (default 0)",
    )
    ap.add_argument(
        "--right",
        type=int,
        default=512,
        help="right parameter for read_trace.py (default 512)",
    )
    ap.add_argument(
        "--channel",
        choices=["F", "X", "Y", "Z", "XY"],
        default="XY",
        help="Channel suffix for matching files when --with-signal is set (default XY)",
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
        help="pass --skip-footprint through to main.py (customized footprint filter, enabled by default; coreas/starshape skip it by default)",
    )
    ap.add_argument(
        "--skip-ringcut",
        action="store_true",
        help="pass --skip-ringcut through to main.py (customized d_max ring cut, enabled by default; coreas/starshape skip it by default)",
    )
    ap.add_argument(
        "--skip-offset",
        action="store_true",
        help="pass --skip-offset through to main.py (time/position offset calibration, enabled by default)",
    )
    ap.add_argument(
        "--offset-csv",
        default=None,
        help="pass --offset-csv through to main.py (offset calibration CSV path)",
    )
    return ap


def parse_cli_args() -> argparse.Namespace:
    """Parse and validate command-line arguments."""
    ap = build_arg_parser()
    args = ap.parse_args()

    if args.jobs < 1:
        ap.error("--jobs must be >= 1")

    # Default the causality-matching and fingerprint stages from the reader
    # layout: CoREAS/StarShape simulation events are all signal, so both stages
    # are skipped by default; real trigger data keeps them enabled. An explicit
    # --skip-matching/--no-skip-matching (or the fingerprint equivalent)
    # always wins.
    simulation_reader = args.reader in ("coreas", "starshape")
    if args.skip_matching is None:
        args.skip_matching = simulation_reader
    if args.skip_fingerprint is None:
        args.skip_fingerprint = simulation_reader

    # StarShape embeds per-event ``det_pos`` in its matching YAML and ``main.py``
    # prefers those coordinates; CoREAS embeds none, so ``_build_simulation_tasks``
    # fills ``--det-pos`` with the static CoREAS layout. An explicit --det-pos
    # always wins.
    #
    # However, the customized footprint/ring cuts in ``main.py`` only consult
    # the *static* ``--det-pos`` file, never the per-event coordinates. With
    # ``--det-pos`` unset those cuts would compare against main.py's default
    # array layout and drop every simulation event. Default both cuts OFF for
    # sims; trigger data keeps them enabled. Note ``--skip-footprint`` and
    # ``--skip-ringcut`` are ``store_true`` only, so there is currently no CLI
    # switch to re-enable the cuts for sims (an explicit --det-pos still does
    # not re-enable them).
    if simulation_reader:
        args.skip_footprint = True
        args.skip_ringcut = True
    return args


def apply_task_limit(tasks: list[TaskSpec], limit: int) -> list[TaskSpec]:
    """Apply optional task list cap from CLI."""
    if limit > 0:
        tasks = tasks[:limit]
        logger.info(f"Limited to {len(tasks)} tasks due to --limit flag")
    return tasks


def summarize_results(
    results: list[TaskResult],
    start: datetime.datetime | None = None,
    end: datetime.datetime | None = None,
) -> int:
    """Aggregate worker results and compute final process exit code."""
    count = len(results)
    exit_code = 0
    for ds, code in results:
        if code != 0:
            logger.error(f"Task for {ds} returned non-zero exit {code}")
            exit_code = 2

    if start is not None and end is not None:
        logger.info(
            f"Processed {count} files from {start.strftime('%Y-%m-%dT%H:%M:%S')} to {end.strftime('%Y-%m-%dT%H:%M:%S')}"
        )
    else:
        logger.info(f"Processed {count} files")
    return exit_code


def main() -> int:
    """Run the loop CLI workflow and return a process exit code."""
    args = parse_cli_args()

    # trigger selects files by date range, so start/end are required there;
    # coreas/starshape select files from --base-path alone and ignore the dates.
    if args.reader == "trigger":
        if args.start is None or args.end is None:
            build_arg_parser().error(
                "start and end are required for --reader trigger"
            )
        start = parse_datetime(args.start)
        end = parse_datetime(args.end)
        if start > end:
            build_arg_parser().error("start must be <= end")
        logger.info(
            f"Processing from {start.strftime('%Y-%m-%dT%H:%M:%S')} to {end.strftime('%Y-%m-%dT%H:%M:%S')}"
        )
        file_start = int(start.strftime("%Y%m%d%H%M%S"))
        file_end = int(end.strftime("%Y%m%d%H%M%S"))
        logger.info(f"File range: {file_start} to {file_end}")
    else:
        # Dates are optional/ignored for simulation readers; parse them only if
        # the user supplied them (kept for logging when present).
        start = parse_datetime(args.start) if args.start else None
        end = parse_datetime(args.end) if args.end else None
        logger.info(
            f"reader={args.reader}: selecting files from --base-path alone "
            "(date arguments ignored)"
        )

    # Validate that base path exists
    if not os.path.exists(args.base_path):
        logger.error(f"Base path does not exist: {args.base_path}")
        return 1
    tasks = build_tasks(start, end, args)
    tasks = apply_task_limit(tasks, args.limit)

    # When jobs==1 run sequentially; otherwise use multiprocessing.
    results = execute_tasks(tasks, args.jobs)

    return summarize_results(results, start, end)


if __name__ == "__main__":
    raise SystemExit(main())
