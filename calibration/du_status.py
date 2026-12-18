"""把 ``calibration/du_status_hourly/YYYY/MM/DD/du_status_hourly.csv`` 的 DU 小时级状态
记录进 reader 写出的 matching YAML。

状态表每个 DU 每小时一行::

    date,du,hour,state_X,state_Y,state_Z,state_xy,state_xyz
    20260303,103,0,OK,LOW,HIGH,LOW,HIGH

``state_X`` / ``state_Y`` / ``state_Z`` 是 X/Y/Z 三个通道各自的状态; 取值
``OK`` / ``LOW`` / ``HIGH`` / ``DEAD`` / ``NO_DATA``。``hour`` 是 UTC 小时
(上游 ``tools/MD/scripts/add_hour_tags.py`` 以 00:00 UTC 为基准分桶)。

本模块只记录三个通道各自的状态 (不写聚合列): 对 YAML 里每个事例 (按
``datetime`` 的 UTC 日期+小时查表) 增加逐 DU 字典::

    status_X: {du_id: state_X}
    status_Y: {du_id: state_Y}
    status_Z: {du_id: state_Z}

只记录状态, 不改 ``du_id`` / ``time`` 等已有字段; 表里没有该 DU/该小时
(或当天文件不存在) 记 ``UNKNOWN``。默认根目录 ``DEFAULT_STATUS_ROOT``,
可用 ``DU_STATUS_ROOT`` 环境变量或 ``--status-root`` 覆盖。

用法::

    python calibration/du_status.py <matching.yaml> [-o out.yaml]
    python calibration/du_status.py <matching.yaml> --status-root /path/to/du_status_hourly
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import datetime, timezone
from typing import Dict, Optional, Sequence, Tuple

import yaml

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from logger_config import logger  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))

STATUS_ENV = "DU_STATUS_ROOT"
DEFAULT_STATUS_ROOT = os.path.join(_HERE, "du_status_hourly")
STATUS_FILENAME = "du_status_hourly.csv"

UNKNOWN_STATE = "UNKNOWN"
STATES = ("OK", "LOW", "HIGH", "DEAD", "NO_DATA")

#: 表列名 -> 写入 YAML 的字段名 (只记录 X/Y/Z 三通道各自的状态)
STATUS_FIELDS = {
    "state_X": "status_X",
    "state_Y": "status_Y",
    "state_Z": "status_Z",
}

_DATETIME_FORMATS = ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S",
                     "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S")

_Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_Dumper = getattr(yaml, "CSafeDumper", yaml.SafeDumper)

_STATE_CACHE: Dict[Tuple[str, int], Dict[Tuple[int, int], Dict[str, str]]] = {}


def parse_datetime(value) -> datetime:
    """Accept a datetime, an epoch number or the reader's ISO-ish string."""
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, (int, float)):
        moment = datetime.fromtimestamp(float(value), tz=timezone.utc)
    else:
        text = str(value).strip()
        for fmt in _DATETIME_FORMATS:
            try:
                moment = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
        else:
            raise ValueError(f"unrecognized datetime: {value!r}")
    if moment.tzinfo is not None:
        moment = moment.astimezone(timezone.utc).replace(tzinfo=None)
    return moment


def status_csv_path(moment: datetime, status_root: Optional[str] = None) -> str:
    """``<root>/YYYY/MM/DD/du_status_hourly.csv`` for one event instant."""
    root = status_root or os.environ.get(STATUS_ENV) or DEFAULT_STATUS_ROOT
    return os.path.join(root, moment.strftime("%Y"), moment.strftime("%m"),
                        moment.strftime("%d"), STATUS_FILENAME)


def load_hour_states(status_csv: str) -> Dict[Tuple[int, int], Dict[str, str]]:
    """``{(du, hour): {表列名: state}}`` from one hourly table (cached)."""
    path = os.path.abspath(status_csv)
    try:
        mtime = os.stat(path).st_mtime_ns
    except OSError:
        mtime = -1
    key = (path, mtime)
    if key in _STATE_CACHE:
        return _STATE_CACHE[key]
    states: Dict[Tuple[int, int], Dict[str, str]] = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            states[(int(row["du"]), int(row["hour"]))] = {
                column: (row.get(column) or "").strip().upper()
                for column in STATUS_FIELDS
            }
    _STATE_CACHE[key] = states
    return states


def record_payload(payload: dict, status_root: Optional[str] = None) -> dict:
    """返回一个事例的新 payload, 增加 ``status_X`` / ``status_Y`` / ``status_Z`` 逐 DU 字典。

    已有字段原样保留 (不修改 ``du_id`` / ``time`` 等), 入参不被修改。
    表里没有该 DU/该小时, 或当天状态表不存在, 记 ``UNKNOWN``。
    """
    if not isinstance(payload, dict):
        raise ValueError("payload 必须是事例 dict")
    datetime_value = payload.get("datetime")
    if datetime_value is None:
        raise ValueError("payload 里没有 datetime (readroot 应写出该字段)")

    moment = parse_datetime(datetime_value)
    csv_path = status_csv_path(moment, status_root)
    if os.path.exists(csv_path):
        states = load_hour_states(csv_path)
    else:
        states = {}
        logger.warning(f"DU 状态表不存在, 该事例状态记为 {UNKNOWN_STATE}: {csv_path}")

    fields = {column: {} for column in STATUS_FIELDS}
    for du in payload.get("du_id") or []:
        key = str(du)
        try:
            state = states.get((int(du), moment.hour))
        except (TypeError, ValueError):
            state = None
        for column, field in STATUS_FIELDS.items():
            fields[column][key] = (state or {}).get(column) or UNKNOWN_STATE

    result = dict(payload)
    for column, field in STATUS_FIELDS.items():
        result[field] = fields[column]
    return result


def du_status_path(source_yaml: str) -> str:
    """Sibling ``<stem>_dustatus.yaml`` for a reader YAML."""
    stem = source_yaml[:-5] if source_yaml.endswith(".yaml") else source_yaml
    return f"{stem}_dustatus.yaml"


def annotate_yaml(
    source,
    output: Optional[str] = None,
    status_root: Optional[str] = None,
) -> str:
    """Record DU status fields into a reader YAML and write the result.

    ``source`` is a YAML path (or already loaded dict). Default output is
    ``<stem>_dustatus.yaml`` next to the source; returns the output path.
    """
    if isinstance(source, (str, os.PathLike)):
        source = os.fspath(source)
        with open(source, newline="") as handle:
            payload = yaml.load(handle, Loader=_Loader) or {}
    else:
        payload = source
    if not isinstance(payload, dict):
        raise ValueError("YAML 顶层不是事件字典")

    result = {
        key: record_payload(row, status_root) if isinstance(row, dict) else row
        for key, row in payload.items()
    }
    out_path = output or (du_status_path(source) if isinstance(source, str) else None)
    if out_path is not None:
        with open(out_path, "w") as handle:
            yaml.dump(result, handle, Dumper=_Dumper, sort_keys=False, allow_unicode=True)
        logger.info(f"Written to: {out_path}")
    return out_path


def parse_args(argv: Sequence[str]):
    parser = argparse.ArgumentParser(
        description="Record hourly DU channel status (status_X/Y/Z) into a matching YAML"
    )
    parser.add_argument("source", help="matching YAML written by readroot")
    parser.add_argument("-o", "--output", help="output YAML (default: <stem>_dustatus.yaml)")
    parser.add_argument("--status-root", default=None,
                        help=f"root of YYYY/MM/DD/du_status_hourly.csv "
                             f"(default: {DEFAULT_STATUS_ROOT}; env {STATUS_ENV})")
    return parser.parse_args(argv[1:])


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(list(argv if argv is not None else sys.argv))
    annotate_yaml(args.source, output=args.output, status_root=args.status_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
