"""按事例的 ``datetime`` 做 DU 触发时间标定 (只动 du_nanosecond, 不动坐标)。

两层结构:

* :func:`calibrate_payload` —— 输入/输出都是一个事例的 payload(含 ``datetime`` 与
  ``time = {du: ns}``); 内部把两者解包出来。
* :func:`calibrate_time` —— 只做标定: 输入 ``datetime`` 与 ``time`` 字典, 返回标定后的
  ``time`` 字典。

标定表是 ``calibration/jul24_locked_xyz_additive_utc.csv``(列:
``window_start_utc, window_end_utc, DU_ID, time_offset_add_ns, x_offset_m, y_offset_m,
z_offset_m``)。窗口算法与 ``time_position_offset.apply_calibration`` 同一个
(:func:`time_position_offset.select_window`), 但**时间基准差 18 s**: 这里按事例
``datetime``(UTC) 选窗, 而 ``apply_calibration`` 用 ``gps_time - GPS_UTC_OFFSET``。
实测 trigger 文件里 ``gps_time`` 就是 UTC epoch(与 ``datetime`` 逐秒相同), 所以两条路径
在窗口边界 18 s 内可能选到不同窗口。CSV 列名是 ``window_start_utc``, 本模块按真 UTC 选窗;
两者的统一需要另行确认 CSV 的时间基准。

用法::

    from calibration.time_calibration import calibrate_payload, calibrate_time
    payload_new = calibrate_payload(payload)                       # 整个 payload
    time_new = calibrate_time(payload["datetime"], payload["time"])  # 只要 time 字典
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Tuple, Union

import yaml

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:      # 让 time_position_offset / logger_config 可导入
    sys.path.insert(0, _REPO_ROOT)

from logger_config import logger  # noqa: E402
from time_position_offset import (  # noqa: E402
    DEFAULT_OFFSET_CSV,
    EPOCH,
    load_offset_windows,
    select_window,
)

_DATETIME_FORMATS = ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S",
                     "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S")


def _datetime_utc(value: Union[str, datetime, float, int]) -> float:
    """把事例时间统一成 Unix 秒(UTC)。字符串按 :data:`_DATETIME_FORMATS` 解析。"""
    if isinstance(value, datetime):
        if value.tzinfo is not None:          # 带时区的一律换成 UTC, 不能直接丢 tzinfo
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
                   offset_csv: str = DEFAULT_OFFSET_CSV,
                   windows: Iterable | None = None) -> Dict[str, int]:
    """标定一个事例的 ``time = {du_id: ns}``, 返回新字典(键与顺序保持, 值取整)。

    ``datetime_value`` 是该事例的 ``datetime``(UTC 字符串/``datetime``/Unix 秒);
    ``time_map`` 是 ``{du_id: 触发时间 ns}``。窗口里没有的 DU 原样透传; 事例时间不在
    任何窗口内时取最近窗口并告警。
    """
    if not isinstance(time_map, dict) or not time_map:
        return {}
    ids = list(time_map.keys())
    ns_in = []
    for du, raw in time_map.items():
        # 旧版 readroot 写 [ns] 单元素列表; apply_calibration 两种形状都接受, 这里保持一致
        if isinstance(raw, (list, tuple)):
            if len(raw) != 1:
                raise ValueError(f"time[{du}] 有 {len(raw)} 个元素, 期望标量 ns 或单元素列表")
            raw = raw[0]
        try:
            ns_in.append(float(raw))
        except (TypeError, ValueError):
            raise ValueError(f"time[{du}] 不是数值: {raw!r}") from None

    window_list = list(windows) if windows is not None else load_offset_windows(offset_csv)
    if not window_list:
        return {str(du): int(round(v)) for du, v in zip(ids, ns_in)}

    index, distance_s = select_window(_datetime_utc(datetime_value), window_list)
    if index < 0:
        logger.warning("标定表没有可用时间窗, 时间偏移未施加")
        return {str(du): int(round(v)) for du, v in zip(ids, ns_in)}

    offsets = window_list[index][2]
    out: Dict[str, int] = {}
    missing = 0
    for raw_id, value in zip(ids, ns_in):
        key = str(raw_id)
        if key in out:                        # 同一 DU 以 int 与 str 两种键出现: 不静默丢值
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


def calibrate_payload(payload: dict, offset_csv: str = DEFAULT_OFFSET_CSV,
                      windows: Iterable | None = None) -> dict:
    """输入一个事例的完整 payload, 返回**标定后的新 payload**。

    内部解包出 ``datetime`` 与 ``time`` 交给 :func:`calibrate_time`; 其它字段原样带过去,
    入参不被修改。payload 没有 ``time`` 时只做浅拷贝。
    """
    if not isinstance(payload, dict):
        raise ValueError("payload 必须是事例 dict")
    datetime_value = payload.get("datetime")
    if not datetime_value:
        raise ValueError("payload 里没有 datetime（readroot 应写出该字段）")

    result = dict(payload)
    time_map = payload.get("time")
    if isinstance(time_map, dict) and time_map:
        result["time"] = calibrate_time(datetime_value, time_map, offset_csv, windows)
    return result


def calibrate_yaml_times(source, output: Optional[str] = None,
                         offset_csv: str = DEFAULT_OFFSET_CSV) -> Tuple[dict, str | None]:
    """对整份 matching YAML 逐事例调 :func:`calibrate_payload`。

    ``source`` 是 YAML 路径或已加载 dict; ``output`` 给了就写文件(通常 ``<stem>_tc.yaml``)。
    返回 ``(data, output_path)``; 原文件其它字段原样保留。
    """
    if isinstance(source, (str, os.PathLike)):
        with open(os.fspath(source)) as handle:
            data = yaml.safe_load(handle)
    else:
        data = dict(source)
    if not isinstance(data, dict):
        raise ValueError("YAML 顶层不是事件字典")
    window_list = load_offset_windows(offset_csv)
    for key, payload in list(data.items()):
        if isinstance(payload, dict):
            data[key] = calibrate_payload(payload, offset_csv, window_list)
    if output is not None:
        with open(os.fspath(output), "w") as handle:
            yaml.dump(data, handle)
        logger.info(f"时间标定结果写出: {output}")
        return data, output
    return data, None


def main(argv: List[str] | None = None) -> int:
    """CLI: ``python calibration/time_calibration.py <matching.yaml> [--output <out>]``"""
    import argparse

    parser = argparse.ArgumentParser(description="按事例 datetime 标定逐天线触发时间")
    parser.add_argument("yaml", help="matching YAML (每个事例需带 datetime)")
    parser.add_argument("--output", default=None, help="写出标定后的 YAML(不给则只校验)")
    parser.add_argument("--csv", default=DEFAULT_OFFSET_CSV, help="标定 CSV")
    args = parser.parse_args(argv)

    _data, path = calibrate_yaml_times(args.yaml, args.output, args.csv)
    print(path or "(未写文件; 需要 --output)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
