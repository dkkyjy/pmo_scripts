"""
标定表的时间窗查询（不再参与 main.py 的任何标定）。

读取 calibration/jul24_locked_xyz_additive_utc.csv 或 calibration/time_offset_by_day/
下的按日标定表（时间窗 + 每 DU 的加性时间偏移 ns 与位置偏移 m），提供
``load_offset_windows`` / ``load_window_intervals`` / ``select_window``。

使用方：
  1) calibration/time_calibration.py —— loop.py 的时间标定步骤（按事例 datetime 选窗）；
  2) reconstruction_candidate.efield_recons_from_efield_PWF —— 单事件直接加偏移。

标定参数一律取"最接近的时段"：事例时刻落在某窗口内则取该窗口，
否则取与窗口区间（含中点）距离最近的窗口。
"""

import os
import csv
import numpy as np
from datetime import datetime

GPS_UTC_OFFSET = 18  # 与 find_event.utils 一致：GPS -> Unix(UTC) 秒
EPOCH = datetime(1970, 1, 1)

DEFAULT_OFFSET_CSV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "calibration", "jul24_locked_xyz_additive_utc.csv",
)

#: 按日标定表目录 (time_offset_YYYYMMDD_*.csv); 时间标定按事例时刻挑最近的一份。
DEFAULT_OFFSET_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "calibration", "time_offset_by_day",
)


def _parse_utc(s):
    """'YYYY-MM-DD HH:MM:SS[.fff]'（UTC）→ Unix 秒。"""
    s = s.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return (datetime.strptime(s, fmt) - EPOCH).total_seconds()
        except ValueError:
            continue
    raise ValueError(f"无法解析标定 CSV 时间: {s!r}")


def load_offset_windows(csv_path=DEFAULT_OFFSET_CSV):
    """
    读取标定 CSV，返回按窗口开始时间排序的列表：
      [(start_unix, end_unix, {du_id: (dt_ns, dx, dy, dz)}), ...]
    """
    windows = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            key = (_parse_utc(row["window_start_utc"]), _parse_utc(row["window_end_utc"]))
            windows.setdefault(key, {})[int(row["DU_ID"])] = (
                float(row["time_offset_add_ns"]),
                float(row["x_offset_m"]),
                float(row["y_offset_m"]),
                float(row["z_offset_m"]),
            )
    return sorted(((s, e, d) for (s, e), d in windows.items()), key=lambda w: w[0])


def load_window_intervals(csv_path):
    """只读 CSV 的 (window_start_utc, window_end_utc) 去重排序列表, 不建逐 DU 字典。

    供按日标定表选"时间上最近的文件"用: 比 ``load_offset_windows`` 轻得多。
    """
    pairs = set()
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            pairs.add((row["window_start_utc"].strip(), row["window_end_utc"].strip()))
    # 每 DU 一行, 同一窗口重复几十次: 先去重再解析时间, 快一个量级。
    return sorted({(_parse_utc(s), _parse_utc(e)) for s, e in pairs})


def select_window(event_utc_unix, windows):
    """
    为事例选择最接近的时间窗：落在某窗口内则取该窗口（距离 0）；
    否则取与窗口区间（含中点）距离最近的窗口。返回 (index, distance_s)。
    """
    best_i, best_d = -1, np.inf
    for i, (s, e, _) in enumerate(windows):
        if s <= event_utc_unix <= e:
            return i, 0.0
        mid = 0.5 * (s + e)
        d = min(abs(event_utc_unix - s), abs(event_utc_unix - e),
                abs(event_utc_unix - mid))
        if d < best_d:
            best_i, best_d = i, d
    return best_i, best_d
