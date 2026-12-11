"""Calibrate per-DU trigger times from the calibration CSV, using each event's ``datetime`` (UTC)."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple, Union

import yaml

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from logger_config import logger  # noqa: E402
from time_position_offset import (  # noqa: E402
    DEFAULT_OFFSET_CSV,
    EPOCH,
    load_offset_windows,
    select_window,
)

_Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_Dumper = getattr(yaml, "CSafeDumper", yaml.SafeDumper)

_DATETIME_FORMATS = ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S",
                     "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S")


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


def calibrate_time(datetime_value: Union[str, datetime, float, int], time_map: dict,
                   windows: Sequence) -> Dict[str, int]:
    """标定一个事例的 ``time = {du_id: ns}``, 返回新字典(键顺序保持, 键为 str、值为整数 ns)。

    ``windows`` 是 :func:`time_position_offset.load_offset_windows` 的结果, 空表抛
    ``ValueError``; 窗口里没有的 DU 原样透传, 事例时间不在任何窗口内时取最近窗口并告警。
    """
    if not isinstance(time_map, dict) or not time_map:
        return {}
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

    if not windows:
        raise ValueError("标定表没有可用时间窗")

    index, distance_s = select_window(_datetime_utc(datetime_value), windows)
    if index < 0:
        logger.warning("事例时间无法选窗(NaN?), 时间偏移未施加")
        return {str(du): int(round(v)) for du, v in zip(ids, ns_in)}

    offsets = windows[index][2]
    out: Dict[str, int] = {}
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
            continue
        out[key] = int(round(value + offset[0]))

    if distance_s > 0.0:
        logger.warning(f"事例时间不在任何标定窗口内, 取最近窗口(距 {distance_s:.0f} s)")
    if missing:
        logger.debug(f"{missing} 个 DU 不在标定窗口里, 时间未修正")
    return out


def calibrate_payload(payload: dict, windows: Sequence) -> dict:
    """输入一个事例的完整 payload, 返回**标定后的新 payload**(入参不被修改)。

    ``time`` 不存在时只做浅拷贝; 非 dict 的 ``time`` 原样保留, 不替换成空字典。
    """
    if not isinstance(payload, dict):
        raise ValueError("payload 必须是事例 dict")
    datetime_value = payload.get("datetime")
    if datetime_value is None:
        raise ValueError("payload 里没有 datetime (readroot 应写出该字段)")

    result = dict(payload)
    time_map = payload.get("time")
    if isinstance(time_map, dict) and time_map:
        result["time"] = calibrate_time(datetime_value, time_map, windows)
    return result


def calibrate_yaml_times(source, output: Optional[str] = None,
                         offset_csv: str = DEFAULT_OFFSET_CSV) -> Tuple[dict, str | None]:
    """对整份 matching YAML 逐事例调 :func:`calibrate_payload`。

    ``source`` 是 YAML 路径或已加载 dict; ``output`` 给了就写文件。
    返回 ``(data, output_path)``; 原文件其它字段原样保留。
    """
    if isinstance(source, (str, os.PathLike)):
        with open(os.fspath(source)) as handle:
            data = yaml.load(handle, Loader=_Loader)
    else:
        data = dict(source)
    if not isinstance(data, dict):
        raise ValueError("YAML 顶层不是事件字典")
    windows = load_offset_windows(offset_csv)
    for key, payload in data.items():
        if isinstance(payload, dict):
            data[key] = calibrate_payload(payload, windows)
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
    parser.add_argument("--csv", default=DEFAULT_OFFSET_CSV, help="标定 CSV")
    args = parser.parse_args(argv)

    try:
        _, path = calibrate_yaml_times(args.yaml, args.output, args.csv)
    except (ValueError, OSError) as exc:
        logger.error(f"{args.yaml}: {exc}")
        return 2
    print(path or "(未写文件; 需要 --output)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
