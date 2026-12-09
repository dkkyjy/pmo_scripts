"""用 YAML 里的逐天线 GPS 坐标选 RTK 记录, 坐标原样取该记录里的 X/Y/Z。

YAML 由 ``readroot`` 写出 (``du_gps = {du_id: [lat_deg, lon_deg, alt_m]}``, 见
``readroot/common.py``); RTK 表是本目录的 ``GRAND_GP65_RTK_positions_with13.csv``
(前两行是"参考系分组标签 + 列名"), 每个点给三套坐标
``X_North_m, Y_East_m, Z_Height_m``: ``new_cs`` / ``unit_one`` / ``gps_center``。

匹配只做**最近邻**: 按水平 GPS 距离取最接近的 RTK 记录, 不要求一一对应(不同 DU 可以落到
同一条记录, 也不必每条记录都被用到)。写进 ``du_xyz`` 的数值就是该记录的列值, 不做旋转。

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

#: ``du_id -> xyz`` 的唯一来源(``ID x y z``, ``#`` 为注释)。它的 y 与 CSV 的
#: ``Y_East`` 反号: 68 个点里 66 个按 ``(x, -y)`` 与 CSV 记录的残差 <1 m (中位 0.24 m)。
DEFAULT_DU_LAYOUT = os.path.join(_REPO_ROOT, "position", "_gp65_rtksort.txt")

#: 布局表坐标与 CSV 记录的最大可接受残差; 超过则视为不是同一个阵列, 回落 GPS 选点
_CROSSWALK_TOL_M = 5.0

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


def load_xyz_table(path: str) -> Dict[int, Tuple[float, float, float]]:
    """读 ``ID x y z`` 布局表 (``position/_gp65_rtksort*.txt``; ``#`` 为注释)。"""
    out: Dict[int, Tuple[float, float, float]] = {}
    with open(path) as handle:
        for line in handle:
            parts = line.strip().replace(",", " ").split()
            if len(parts) < 4 or parts[0].startswith("#"):
                continue
            try:
                out[int(parts[0])] = (float(parts[1]), float(parts[2]), float(parts[3]))
            except ValueError:
                continue
    return out


def du_crosswalk(du_layout: str, table: List[dict]) -> Dict[int, dict]:
    """``du_id -> CSV 记录``: 用布局表的 ``(x, -y)`` 找同一条 RTK 记录。

    残差超过 :data:`_CROSSWALK_TOL_M` 的 DU 不写入(调用方回落 GPS 选点)。
    """
    rows = [row for row in table if "new_cs" in row["frames"]]
    crosswalk: Dict[int, dict] = {}
    for du_id, (x, y, _z) in load_xyz_table(du_layout).items():
        best = min(
            rows,
            key=lambda row: (row["frames"]["new_cs"][0] - x) ** 2
            + (row["frames"]["new_cs"][1] + y) ** 2,
            default=None,
        )
        if best is None:
            continue
        rx, ry = best["frames"]["new_cs"][:2]
        if math.hypot(rx - x, ry + y) <= _CROSSWALK_TOL_M:
            crosswalk[du_id] = best
    return crosswalk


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


def du_xyz_from_rtk(source, csv_path: str = DEFAULT_RTK_CSV, frame: str = "new_cs",
                    du_layout: str = DEFAULT_DU_LAYOUT) -> Dict[int, Tuple[float, float, float]]:
    """返回 ``{du_id: (x, y, z)}``, 数值取自 CSV 记录。

    ``source`` 是 matching YAML 路径或已加载 dict; ``frame`` 取自 :data:`FRAME_COLUMNS`,
    数值就是该记录 ``frame`` 三列的原值。

    选记录的顺序: ``du_layout`` 的 ``du_id -> xyz`` 做跨接(残差 <5 m 才算命中, 见
    :func:`du_crosswalk`); 布局表里没有的 DU 才回落到 YAML 的 ``du_gps`` 最近邻。
    GPS 精度 ~330 m, 500 m 间距下邻近阵元分不开, 所以那一路会复用记录并告警。
    """
    if frame not in FRAME_COLUMNS:
        raise ValueError(f"frame 必须是 {sorted(FRAME_COLUMNS)} 之一, 收到 {frame!r}")

    table = [row for row in load_rtk_table(csv_path) if frame in row["frames"]]
    if not table:
        raise ValueError(f"{csv_path}: 没有 {frame} 参考系的数据")

    gps = read_yaml_du_gps(source)
    crosswalk = du_crosswalk(du_layout, table) if du_layout else {}
    xyz = {}
    fallback = []
    for du_id, (lat, lon, _alt) in gps.items():
        row = crosswalk.get(du_id)
        if row is None:
            fallback.append(du_id)
            row = nearest_rtk_point(lat, lon, table)
        xyz[du_id] = row["frames"][frame]
    if fallback:
        logger.warning(
            f"{len(fallback)} 个 DU 不在布局表 {du_layout} 里(或残差 >{_CROSSWALK_TOL_M:.0f} m), "
            f"按 du_gps 最近邻选记录: {sorted(fallback)[:10]}"
        )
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


def write_position_yaml(source, output: Optional[str] = None,
                        csv_path: str = DEFAULT_RTK_CSV, frame: str = "new_cs",
                        du_layout: str = DEFAULT_DU_LAYOUT) -> str:
    """把每个 DU 的 XYZ 写进 YAML, 每个事件加 ``du_xyz = {du_id: [x, y, z]}``。

    ``du_xyz`` 只保留该事件 ``du_id`` 里出现过的天线(键集合与 ``time``/``du_gps`` 一致),
    数值**原样取自 CSV 记录**的 ``frame`` 列(默认 ``new_cs``), 不做旋转或平移;
    ``main.py --det-pos-from-yaml`` 直接用它。输出默认写到 ``<source>_position.yaml``。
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

    xyz = du_xyz_from_rtk(data, csv_path=csv_path, frame=frame, du_layout=du_layout)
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
    parser.add_argument("--layout", default=DEFAULT_DU_LAYOUT,
                        help="du_id -> xyz 布局表 (默认: position/_gp65_rtksort.txt)")
    parser.add_argument("--output", default=None,
                        help="写成 YAML (通常给 <stem>_position.yaml); 不给则只打印表格")
    args = parser.parse_args(argv)

    if args.output is not None:
        try:
            print(write_position_yaml(args.yaml, args.output, args.csv, args.frame,
                                      args.layout))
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
