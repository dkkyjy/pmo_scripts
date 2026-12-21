"""Calibrate per-DU trigger times from the calibration CSVs, using each event's ``datetime`` (UTC).

默认从 ``calibration/time_offset_by_day/time_offset_YYYYMMDD_*.csv`` 里, 按事例
``datetime`` 挑选时间上最接近的一份日表作为标定文件 (见 :func:`select_offset_csv`),
再在该文件的窗口里取最近窗口; 也可以显式传单个 CSV (旧行为 / 测试用)。

``calibrate_time_with_offset`` 同时返回标定后的 ``time`` 与逐 DU 实际施加的
``toffset`` (float ns, 窗口表里没有的 DU 为 ``None``); ``calibrate_payload`` 把两者
都写进事例字典 (``time`` 与 ``toffset`` 键集一致; ``time`` 缺失/为空时不写 toffset)。
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import yaml

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from logger_config import logger  # noqa: E402
from calibration.time_position_offset import (  # noqa: E402
    DEFAULT_OFFSET_DIR,
    EPOCH,
    load_offset_windows,
    load_window_intervals,
    select_window,
)

_Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_Dumper = getattr(yaml, "CSafeDumper", yaml.SafeDumper)

_DATETIME_FORMATS = ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S",
                     "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S")

_OFFSET_CSV_GLOB = "time_offset_*.csv"

# 每个文件的区间直接存成 select_window 能吃的 (start, end, None) 三元组
_INTERVAL_CACHE: Dict[Tuple[str, int], List[Tuple[float, float, None]]] = {}
_WINDOW_CACHE: Dict[Tuple[str, int], List[Tuple[float, float, Dict[int, Tuple[float, float, float, float]]]]] = {}


def _stat_key(path: str) -> Tuple[str, int]:
    path = os.path.abspath(path)
    try:
        mtime = os.stat(path).st_mtime_ns
    except OSError:
        mtime = -1
    return path, mtime


def _offset_intervals(path: str) -> List[Tuple[float, float, None]]:
    key = _stat_key(path)
    if key not in _INTERVAL_CACHE:
        _INTERVAL_CACHE[key] = [(float(s), float(e), None) for s, e in load_window_intervals(path)]
    return _INTERVAL_CACHE[key]


def _offset_windows(path: str):
    key = _stat_key(path)
    if key not in _WINDOW_CACHE:
        _WINDOW_CACHE[key] = load_offset_windows(path)
    return _WINDOW_CACHE[key]


def select_offset_csv(datetime_value: Union[str, datetime, float, int],
                      offset_dir: str = DEFAULT_OFFSET_DIR) -> Tuple[str, List]:
    """按事例时刻在 ``offset_dir`` 里挑时间上最接近的标定 CSV。

    对目录下每份 ``time_offset_*.csv`` (忽略 ``DAILY_INDEX.csv`` 等) 取其所有
    时间窗, 用 :func:`select_window` 的同一距离度量 (落在窗内=0, 否则到最近
    窗起点/终点/中点) 求该文件到事例时刻的距离, 取距离最小的文件 (并列取文件名
    靠前者)。返回 ``(csv_path, windows)``。目录为空或所有文件都没有时间窗时抛
    ``ValueError``。
    """
    event_utc = _datetime_utc(datetime_value)
    if not os.path.isdir(offset_dir):
        raise ValueError(f"标定目录不存在: {offset_dir}")
    paths = sorted(glob.glob(os.path.join(offset_dir, _OFFSET_CSV_GLOB)))
    best_path: Optional[str] = None
    best_dist = float("inf")
    for path in paths:
        intervals = _offset_intervals(path)
        if not intervals:
            continue
        _, dist = select_window(event_utc, intervals)
        if dist < best_dist:
            best_dist, best_path = dist, path
    if best_path is None:
        raise ValueError(f"标定目录没有可用时间窗: {offset_dir}")
    logger.debug(
        f"时间标定选文件: {os.path.basename(best_path)} (距 {best_dist:.0f} s)"
    )
    return best_path, _offset_windows(best_path)


def _datetime_utc(value: Union[str, datetime, float, int]) -> float:
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        return (value - EPOCH).total_seconds()
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    for fmt in _DATETIME_FORMATS:
        try:
            return (datetime.strptime(text, fmt) - EPOCH).total_seconds()
        except ValueError:
            continue
    raise ValueError(f"无法解析 datetime: {text!r}")


def _utc_iso(ts: float) -> str:
    dt = datetime.fromtimestamp(float(ts), tz=timezone.utc)
    text = dt.strftime("%Y-%m-%d %H:%M:%S")
    if dt.microsecond:
        text += f".{dt.microsecond:06d}".rstrip("0")
    return text


def calibrate_time_with_offset(
    datetime_value: Union[str, datetime, float, int],
    time_map: dict,
    windows: Optional[Sequence] = None,
    offset_dir: str = DEFAULT_OFFSET_DIR,
    source_csv: Optional[str] = None,
) -> Tuple[Dict[str, int], Dict[str, Optional[float]], Dict[str, Any]]:
    """标定一个事例的 ``time = {du_id: ns}``, 返回 ``(新 time, toffset, calibration)``。

    ``time`` 键顺序保持、键为 str、值为整数 ns; ``toffset`` 与 ``time`` 键集一致,
    值是窗口表里该 DU 的 ``time_offset_add_ns`` (float), 窗口里没有该 DU 时为 ``None``。
    ``calibration`` 描述本次使用的标定表与窗口:
    ``{file, window_start_utc, window_end_utc, distance_s}``。
    ``windows`` 为 ``None`` 时按 ``datetime_value`` 从 ``offset_dir`` 选最近日表;
    显式传 ``windows`` 时 ``file`` 取 ``source_csv``（未给则为 ``None``）。
    """
    if not isinstance(time_map, dict) or not time_map:
        return {}, {}, {}
    ids = list(time_map.keys())
    ns_in = []
    for du, raw in time_map.items():
        if isinstance(raw, (list, tuple)):
            if len(raw) != 1:
                raise ValueError(f"time[{du}] 有 {len(raw)} 个元素, 期望标量 ns 或单元素列表")
            raw = raw[0]
        try:
            ns_in.append(float(raw))
        except (TypeError, ValueError):
            raise ValueError(f"time[{du}] 不是数值: {raw!r}") from None

    selected_file = source_csv
    if windows is None:
        selected_file, windows = select_offset_csv(datetime_value, offset_dir)
    if not windows:
        raise ValueError("标定表没有可用时间窗")

    index, distance_s = select_window(_datetime_utc(datetime_value), windows)
    if index < 0:
        logger.warning("事例时间无法选窗(NaN?), 时间偏移未施加")
        out = {str(du): int(round(v)) for du, v in zip(ids, ns_in)}
        info = {
            "file": selected_file,
            "window_start_utc": None,
            "window_end_utc": None,
            "distance_s": None,
        }
        return out, {key: None for key in out}, info
    window_start, window_end = windows[index][0], windows[index][1]
    info = {
        "file": selected_file,
        "window_start_utc": _utc_iso(window_start),
        "window_end_utc": _utc_iso(window_end),
        "distance_s": float(distance_s),
    }

    offsets = windows[index][2]
    out: Dict[str, int] = {}
    toffset: Dict[str, Optional[float]] = {}
    missing = 0
    for raw_id, value in zip(ids, ns_in):
        key = str(raw_id)
        if key in out:
            logger.warning(f"time 里同时出现 {raw_id!r} 与 {key!r}, 只保留先出现的一个")
            continue
        try:
            offset = offsets.get(int(raw_id))
        except (TypeError, ValueError):
            offset = None
        if offset is None:
            missing += 1
            out[key] = int(round(value))
            toffset[key] = None
            continue
        out[key] = int(round(value + offset[0]))
        toffset[key] = float(offset[0])

    if distance_s > 0.0:
        logger.warning(f"事例时间不在任何标定窗口内, 取最近窗口(距 {distance_s:.0f} s)")
    if missing:
        logger.debug(f"{missing} 个 DU 不在标定窗口里, 时间未修正")
    return out, toffset, info


def calibrate_time(datetime_value: Union[str, datetime, float, int], time_map: dict,
                   windows: Optional[Sequence] = None,
                   offset_dir: str = DEFAULT_OFFSET_DIR) -> Dict[str, int]:
    """标定一个事例的 ``time = {du_id: ns}``, 返回新字典(键顺序保持, 键为 str、值为整数 ns)。

    兼容接口: 只返回标定后 time; 需要同时拿到施加的偏移时用
    :func:`calibrate_time_with_offset`。
    """
    out, _, _ = calibrate_time_with_offset(datetime_value, time_map, windows, offset_dir=offset_dir)
    return out


def calibrate_payload(payload: dict, windows: Optional[Sequence] = None,
                      offset_dir: str = DEFAULT_OFFSET_DIR,
                      source_csv: Optional[str] = None) -> dict:
    """输入一个事例的完整 payload, 返回**标定后的新 payload**(入参不被修改)。

    ``windows`` 为 ``None`` 时按该事例 ``datetime`` 从 ``offset_dir`` 挑最近的日表。
    同时写入 ``time`` (标定后 ns)、``toffset`` (施加的偏移 ns, 逐 DU) 与
    ``calibration`` (使用的标定文件与窗口信息);
    ``time`` 不存在或为空时只做浅拷贝, 不写这些字段; 非 dict 的 ``time`` 原样保留。
    """
    if not isinstance(payload, dict):
        raise ValueError("payload 必须是事例 dict")
    datetime_value = payload.get("datetime")
    if datetime_value is None:
        raise ValueError("payload 里没有 datetime (readroot 应写出该字段)")

    result = dict(payload)
    time_map = payload.get("time")
    if isinstance(time_map, dict) and time_map:
        new_time, toffset, calibration = calibrate_time_with_offset(
            datetime_value, time_map, windows, offset_dir=offset_dir, source_csv=source_csv
        )
        result["time"] = new_time
        result["toffset"] = toffset
        result["calibration"] = calibration
    return result


def calibrate_yaml_times(source, output: Optional[str] = None,
                         offset_csv: Optional[str] = None,
                         offset_dir: str = DEFAULT_OFFSET_DIR) -> Tuple[dict, str | None]:
    """对整份 matching YAML 逐事例调 :func:`calibrate_payload`。

    ``offset_csv`` 给了就用这一份固定表 (旧行为); 否则每个事例按 ``datetime``
    从 ``offset_dir`` 里选时间上最接近的日表。
    ``source`` 是 YAML 路径或已加载 dict; ``output`` 给了就写文件。
    返回 ``(data, output_path)``; 原文件其它字段原样保留, 每个带 ``time`` 的事例
    同时写入 ``toffset`` 与 ``calibration`` (使用的标定文件与窗口信息)。
    """
    if isinstance(source, (str, os.PathLike)):
        with open(os.fspath(source)) as handle:
            data = yaml.load(handle, Loader=_Loader)
    else:
        data = dict(source)
    if not isinstance(data, dict):
        raise ValueError("YAML 顶层不是事件字典")
    fixed_windows = _offset_windows(offset_csv) if offset_csv else None
    for key, payload in data.items():
        if isinstance(payload, dict):
            data[key] = calibrate_payload(
                payload, fixed_windows, offset_dir=offset_dir, source_csv=offset_csv
            )
    if output is not None:
        with open(os.fspath(output), "w") as handle:
            yaml.dump(data, handle, Dumper=_Dumper)
        logger.info(f"时间标定结果写出: {output}")
        return data, output
    return data, None


def time_calibrated_path(source_yaml: str) -> str:
    """``<stem>_position.yaml`` (或 ``<stem>.yaml``) -> ``<stem>_toffset.yaml``。"""
    for suffix in ("_position.yaml", ".yaml"):
        if source_yaml.endswith(suffix):
            return source_yaml[: -len(suffix)] + "_toffset.yaml"
    return source_yaml + "_toffset.yaml"


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="按事例 datetime 标定逐天线触发时间")
    parser.add_argument("yaml", help="matching YAML (每个事例需带 datetime)")
    parser.add_argument("--output", default=None, help="写出标定后的 YAML(不给则只校验)")
    parser.add_argument("--csv", default=None,
                        help="固定用这一份标定 CSV(不给则按事例从 --offset-dir 选最近的日表)")
    parser.add_argument("--offset-dir", default=DEFAULT_OFFSET_DIR,
                        help="按日标定表目录 (默认 calibration/time_offset_by_day)")
    args = parser.parse_args(argv)

    try:
        _, path = calibrate_yaml_times(args.yaml, args.output, args.csv, args.offset_dir)
    except (ValueError, OSError) as exc:
        logger.error(f"{args.yaml}: {exc}")
        return 2
    print(path or "(未写文件; 需要 --output)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
