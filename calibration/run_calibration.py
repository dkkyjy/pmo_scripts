"""标定流程编排: 一次读入 matching YAML, 依次做 RTK 位置/DU 状态/时间标定, 写出 calibrated YAML。

单次运行产出 ``<stem>_calibrated.yaml``, 每个事例同时带有:
- ``du_xyz``: 由 ``calibration/rtk_positions.py`` 的 ``du_gps`` 最近邻结果补上
- ``status_X`` / ``status_Y`` / ``status_Z``: 由 ``calibration/du_status.py`` 按小时状态表记录
- 标定后的 ``time`` 与逐 DU 施加的 ``toffset``: 由 ``calibration/time_calibration.py`` 计算

三个标定脚本仍各自独立可运行; 本脚本只组合它们的 payload 级入口, 不做实现复制。

用法::

    python calibration/run_calibration.py <matching.yaml> [-o <out.yaml>]
    python calibration/run_calibration.py <matching.yaml> --skip-position --skip-time-calibration
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional, Tuple

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from logger_config import logger  # noqa: E402
from calibration.du_status import DEFAULT_STATUS_ROOT, record_payload  # noqa: E402
from calibration.rtk_positions import (  # noqa: E402
    DEFAULT_DU_LAYOUT,
    DEFAULT_FRAME,
    DEFAULT_RTK_CSV,
    FRAME_COLUMNS,
    position_yaml,
)
from calibration.time_calibration import DEFAULT_OFFSET_DIR, calibrate_payload  # noqa: E402
from calibration.time_position_offset import load_offset_windows  # noqa: E402

_Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_Dumper = getattr(yaml, "CSafeDumper", yaml.SafeDumper)


def calibrated_yaml_path(source_yaml: str) -> str:
    """``<stem>.yaml`` -> ``<stem>_calibrated.yaml`` (同目录)。"""
    if source_yaml.endswith(".yaml"):
        return source_yaml[: -len(".yaml")] + "_calibrated.yaml"
    return source_yaml + "_calibrated.yaml"


def run_calibration(
    source,
    output: Optional[str] = None,
    *,
    skip_position: bool = False,
    skip_time_calibration: bool = False,
    rtk_csv: str = DEFAULT_RTK_CSV,
    frame: str = DEFAULT_FRAME,
    du_layout: str = DEFAULT_DU_LAYOUT,
    status_root: Optional[str] = None,
    offset_csv: Optional[str] = None,
    offset_dir: str = DEFAULT_OFFSET_DIR,
) -> Tuple[dict, Optional[str]]:
    """对整份 YAML 依次应用三个标定阶段, 返回 ``(data, output_path)``。

    ``source`` 是 YAML 路径或已加载 dict; ``output`` 给了就写文件。
    跳过某阶段时该阶段字段保持原样 (不写 ``toffset``/不更新 ``du_xyz``)。
    """
    if isinstance(source, (str, os.PathLike)):
        source_path = os.fspath(source)
        with open(source_path) as handle:
            data = yaml.load(handle, Loader=_Loader)
    else:
        source_path = None
        data = dict(source)
    if not isinstance(data, dict):
        raise ValueError("YAML 顶层不是事件字典")

    if not skip_position:
        data, _ = position_yaml(
            data, None, csv_path=rtk_csv, frame=frame, du_layout=du_layout
        )

    fixed_windows = None
    if not skip_time_calibration and offset_csv:
        fixed_windows = load_offset_windows(offset_csv)

    for key, payload in list(data.items()):
        if not isinstance(payload, dict):
            continue
        row = record_payload(payload, status_root=status_root)
        if not skip_time_calibration:
            row = calibrate_payload(
                row, windows=fixed_windows, offset_dir=offset_dir, source_csv=offset_csv
            )
        data[key] = row

    if output is not None:
        out_path = os.fspath(output)
        with open(out_path, "w") as handle:
            yaml.dump(data, handle, Dumper=_Dumper, sort_keys=False, allow_unicode=True)
        logger.info(f"calibrated YAML 写出: {out_path} ({len(data)} 个事例)")
        return data, out_path
    return data, None


def parse_args(argv: List[str]):
    parser = argparse.ArgumentParser(
        description="一次完成 RTK 位置 / DU 状态 / 时间标定并写出 calibrated YAML"
    )
    parser.add_argument("yaml", help="readroot 写出的 matching YAML")
    parser.add_argument("-o", "--output", default=None,
                        help="输出 YAML (默认: <stem>_calibrated.yaml)")
    parser.add_argument("--skip-position", action="store_true",
                        help="跳过 RTK 位置步骤 (不更新 du_xyz)")
    parser.add_argument("--skip-time-calibration", action="store_true",
                        help="跳过时间标定步骤 (time 保持原值, 不写 toffset)")
    parser.add_argument("--csv", default=DEFAULT_RTK_CSV, help="RTK 位置表")
    parser.add_argument("--frame", default=DEFAULT_FRAME, choices=sorted(FRAME_COLUMNS))
    parser.add_argument("--layout", default=DEFAULT_DU_LAYOUT, help="du_id -> xyz 布局表")
    parser.add_argument("--status-root", default=None,
                        help=f"DU 状态表根目录 (默认: {DEFAULT_STATUS_ROOT})")
    parser.add_argument("--offset-csv", default=None,
                        help="固定时间标定 CSV (不给则按事例从 --offset-dir 选最近日表)")
    parser.add_argument("--offset-dir", default=DEFAULT_OFFSET_DIR,
                        help="按日时间标定表目录 (默认 calibration/time_offset_by_day)")
    return parser.parse_args(argv[1:])


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(list(argv if argv is not None else sys.argv))
    out_path = args.output or calibrated_yaml_path(args.yaml)
    try:
        run_calibration(
            args.yaml,
            out_path,
            skip_position=args.skip_position,
            skip_time_calibration=args.skip_time_calibration,
            rtk_csv=args.csv,
            frame=args.frame,
            du_layout=args.layout,
            status_root=args.status_root,
            offset_csv=args.offset_csv,
            offset_dir=args.offset_dir,
        )
    except (ValueError, OSError) as exc:
        logger.error(f"{args.yaml}: {exc}")
        return 2
    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
