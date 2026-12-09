"""用 YAML 里的逐天线 GPS 坐标, 就近取 RTK 表里该天线的 X/Y/Z。

YAML 由 ``readroot`` 写出 (``du_gps = {du_id: [lat_deg, lon_deg, alt_m]}``, 见
``readroot/common.py``); RTK 表是本目录的 ``GRAND_GP65_RTK_positions_with13.csv``
(前两行是"参考系分组标签 + 列名"), 每个点给三套坐标
``X_North_m, Y_East_m, Z_Height_m``: ``new_cs`` / ``unit_one`` / ``gps_center``。

匹配只做**最近邻**: 按水平 GPS 距离取最接近的 RTK 点, 不要求一一对应(不同 DU 可以落到
同一个点, 也不必每个 RTK 点都被用到)。

用法::

    python calibration/rtk_positions.py <matching.yaml> [--frame new_cs]
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
if _REPO_ROOT not in sys.path:      # 让 logger_config 可导入
    sys.path.insert(0, _REPO_ROOT)

from logger_config import logger  # noqa: E402

DEFAULT_RTK_CSV = os.path.join(_HERE, "GRAND_GP65_RTK_positions_with13.csv")

#: 三套参考系在 CSV 里的列号 (PointName, ID, lat, lon, alt 之后的第 5..13 列)
#:
#: 与 ``position/_gp65_rtksort.txt`` 同一框架的是 ``new_cs``: 用该表 48 个 <150 m 的
#: 固定配对量, 残差中位 59 m / p90 88 m, 整体偏移 (-0.2, +51) m; ``unit_one`` 与
#: ``gps_center`` 相对它整体偏 ~613 m, 不是该表的框架。
FRAME_COLUMNS = {
    "new_cs": (5, 6, 7),
    "unit_one": (8, 9, 10),
    "gps_center": (11, 12, 13),
}

_M_PER_DEG_LAT = 111320.0


def load_rtk_table(csv_path: str = DEFAULT_RTK_CSV) -> List[dict]:
    """读 RTK 表, 返回 ``[{point, id, lat, lon, alt, frames: {name: (x, y, z)}}]``。

    表头是两行 (第一行参考系分组标签, 第二行列名); 只有一行标准表头时也能读。
    """
    with open(csv_path, newline="") as handle:
        rows = [row for row in csv.reader(handle)]

    header_index = next(
        (i for i, row in enumerate(rows[:3]) if row and row[0].strip() == "PointName"),
        None,
    )
    if header_index is None:
        raise ValueError(f"{csv_path}: 找不到 'PointName' 表头行")

    table: List[dict] = []
    for row in rows[header_index + 1:]:
        if len(row) < 5 or not row[1].strip():
            continue
        try:
            lat, lon, alt = float(row[2]), float(row[3]), float(row[4])
        except ValueError:
            continue
        frames = {}
        for name, (cx, cy, cz) in FRAME_COLUMNS.items():
            try:
                frames[name] = (float(row[cx]), float(row[cy]), float(row[cz]))
            except (IndexError, ValueError):
                continue
        table.append(dict(point=row[0].strip(), id=row[1].strip(),
                          lat=lat, lon=lon, alt=alt, frames=frames))
    if not table:
        raise ValueError(f"{csv_path}: 没有可用的数据行")
    return table


def read_yaml_du_gps(source) -> Dict[int, Tuple[float, float, float]]:
    """从一个 matching YAML (路径或已加载的 dict) 收集 ``{du_id: (lat, lon, alt)}``。"""
    if isinstance(source, (str, os.PathLike)):
        with open(os.fspath(source)) as handle:
            data = yaml.safe_load(handle)
    else:
        data = source
    if not isinstance(data, dict):
        raise ValueError("YAML 顶层不是事件字典")

    gps: Dict[int, Tuple[float, float, float]] = {}
    inconsistent = set()
    for payload in data.values():
        if not isinstance(payload, dict):
            continue
        for du, value in (payload.get("du_gps") or {}).items():
            try:
                current = (float(value[0]), float(value[1]), float(value[2]))
            except (TypeError, ValueError, IndexError):
                continue
            du_id = int(du)
            if du_id in gps and gps[du_id] != current:
                inconsistent.add(du_id)
            else:
                gps.setdefault(du_id, current)
    if inconsistent:
        logger.warning(f"{len(inconsistent)} 个 DU 的 GPS 在不同事件里不一致, 取首见值: "
                       f"{sorted(inconsistent)[:10]}")
    if not gps:
        raise ValueError("YAML 里没有 du_gps（readroot 未写出，或输入本身不带 GPS）")
    return gps


def nearest_rtk_point(lat: float, lon: float, table: List[dict]) -> dict:
    """返回表里水平距离最近的点 (只用于选点, 不做误差报告)。"""
    cos_lat = math.cos(math.radians(lat))
    best, best_d2 = None, float("inf")
    for row in table:
        dn = (row["lat"] - lat) * _M_PER_DEG_LAT
        de = (row["lon"] - lon) * _M_PER_DEG_LAT * cos_lat
        d2 = dn * dn + de * de
        if d2 < best_d2:
            best, best_d2 = row, d2
    return best


def du_xyz_from_rtk(source, csv_path: str = DEFAULT_RTK_CSV,
                    frame: str = "new_cs") -> Dict[int, Tuple[float, float, float]]:
    """把每个 DU 对到最近的 RTK 点, 返回 ``{du_id: (x, y, z)}``。

    ``source`` 是 matching YAML 路径或已加载 dict; ``frame`` 取自 :data:`FRAME_COLUMNS`。
    关联依据只有 YAML 的 ``du_gps``(板载 GPS, 精度 ~330 m): 在 500 m 阵元间距下,
    neighbouring 天线会选到同一个 RTK 点, 输出坐标只到"最近点"这一级。

    shortcut: 只用板载 GPS, 邻近阵元无法唯一区分; 需要逐天线精确配对时改用带 du_xyz 的输入
    """
    if frame not in FRAME_COLUMNS:
        raise ValueError(f"frame 必须是 {sorted(FRAME_COLUMNS)} 之一, 收到 {frame!r}")

    table = [row for row in load_rtk_table(csv_path) if frame in row["frames"]]
    if not table:
        raise ValueError(f"{csv_path}: 没有 {frame} 参考系的数据")

    gps = read_yaml_du_gps(source)
    xyz = {}
    for du_id, (lat, lon, _alt) in gps.items():
        xyz[du_id] = nearest_rtk_point(lat, lon, table)["frames"][frame]
    distinct = len({tuple(xyz[k]) for k in xyz})
    if distinct < len(xyz):
        logger.warning(
            f"{len(xyz)} 个 DU 只对到 {distinct} 个不同 RTK 点 "
            f"({len(xyz) - distinct} 个 DU 拿到的是邻居的坐标): 板载 GPS 精度不足以区分邻近阵元"
        )
    logger.info(f"{len(xyz)} 个 DU 按最近邻对到 RTK ({frame})")
    return xyz


def position_yaml_path(yaml_path: str) -> str:
    """``<stem>.yaml`` -> ``<stem>_position.yaml`` (同目录)。"""
    return yaml_path.replace(".yaml", "_position.yaml")


#: 主链(main.py)默认表 ``position/_gp65_rtksort_DU7_1029.txt`` 的坐标约定:
#: RTK ``new_cs`` 绕原点旋转 (-y, x)。实测 46 个重合点: 旋转后中位 59.7 m,
#: 不旋转 2155 m —— 差 90°, 不是同一个阵列。
DU7_ROTATION = lambda x, y: (-y, x)


def write_position_yaml(source, output: Optional[str] = None,
                        csv_path: str = DEFAULT_RTK_CSV, frame: str = "new_cs",
                        convention: str = "du7") -> str:
    """把最近邻得到的 XYZ 写进 YAML, 每个事件加 ``du_xyz = {du_id: [x, y, z]}``。

    ``du_xyz`` 只保留该事件 ``du_id`` 里出现过的天线(键集合与 ``time``/``du_gps`` 一致),
    坐标按 ``convention`` 转到主链约定(默认 ``du7`` = :data:`DU7_ROTATION`), ``main.py
    --det-pos-from-yaml`` 直接用它。``convention="new_cs"`` 保持 RTK 原始 frame。
    默认约定只对 GP65 表成立: 传了自定义 ``csv_path`` 又用默认约定会告警。
    输出默认写到 ``<source>_position.yaml``; 原文件不动。
    """
    if isinstance(source, (str, os.PathLike)):
        with open(os.fspath(source)) as handle:
            data = yaml.safe_load(handle)
    else:
        data = dict(source)
    if not isinstance(data, dict):
        raise ValueError("YAML 顶层不是事件字典")
    if output is None:
        if not isinstance(source, (str, os.PathLike)):
            raise ValueError("source 是 dict 时必须显式给 output")
        output = position_yaml_path(os.fspath(source))

    if convention not in ("du7", "new_cs"):
        raise ValueError(f"convention 必须是 'du7' 或 'new_cs', 收到 {convention!r}")
    if convention == "du7" and os.path.abspath(os.fspath(csv_path)) != os.path.abspath(DEFAULT_RTK_CSV):
        logger.warning(
            f"write_position_yaml: 自定义 RTK 表 {csv_path} 仍按 GP65 的 (-y, x) 约定输出; "
            "如果该表不是 GP65 布局, 请传 convention='new_cs'"
        )

    xyz = du_xyz_from_rtk(data, csv_path=csv_path, frame=frame)
    if convention == "du7":
        for du_id, (x, y, z) in list(xyz.items()):
            xyz[du_id] = (*DU7_ROTATION(x, y), z)
    for payload in data.values():
        if not isinstance(payload, dict):
            continue
        kept = {}
        for du in payload.get("du_id") or []:
            value = xyz.get(int(du))
            if value is not None:
                kept[str(int(du))] = [float(value[0]), float(value[1]), float(value[2])]
        if kept:
            payload["du_xyz"] = kept

    with open(os.fspath(output), "w") as handle:
        yaml.dump(data, handle)
    logger.info(f"position YAML 写出: {output} ({len(xyz)} 个 DU, frame={frame})")
    return output


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="YAML 的 du_gps 最近邻 → RTK 的 X/Y/Z")
    parser.add_argument("yaml", help="readroot 写出的 matching YAML")
    parser.add_argument("--csv", default=DEFAULT_RTK_CSV, help="RTK 表 (默认: 本目录的 GP65/GP13 表)")
    parser.add_argument("--frame", default="new_cs", choices=sorted(FRAME_COLUMNS))
    parser.add_argument("--output", default=None,
                        help="写成 YAML (通常给 <stem>_position.yaml); 不给则只打印表格")
    args = parser.parse_args(argv)

    if args.output is not None:
        try:
            print(write_position_yaml(args.yaml, args.output, args.csv, args.frame))
        except (ValueError, OSError) as exc:
            logger.error(f"写 {args.output} 失败: {exc}")
            return 2
        return 0

    table = [row for row in load_rtk_table(args.csv) if args.frame in row["frames"]]
    gps = read_yaml_du_gps(args.yaml)
    print(f"{'DU':>6}  {'RTK点':>8}  {'x_North':>10}  {'y_East':>10}  {'z_Height':>9}")
    for du_id, (lat, lon, _alt) in sorted(gps.items()):
        row = nearest_rtk_point(lat, lon, table)
        x, y, z = row["frames"][args.frame]
        print(f"{du_id:>6}  {row['point']:>8}  {x:>10.3f}  {y:>10.3f}  {z:>9.3f}")
    print(f"\n{len(gps)} 个 DU, frame={args.frame}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
