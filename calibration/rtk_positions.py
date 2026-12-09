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
    data = yaml.safe_load(open(source)) if isinstance(source, str) else source
    if not isinstance(data, dict):
        raise ValueError("YAML 顶层不是事件字典")

    gps: Dict[int, Tuple[float, float, float]] = {}
    for payload in data.values():
        if not isinstance(payload, dict):
            continue
        for du, value in (payload.get("du_gps") or {}).items():
            try:
                gps.setdefault(int(du), (float(value[0]), float(value[1]), float(value[2])))
            except (TypeError, ValueError, IndexError):
                continue
    if not gps:
        raise ValueError("YAML 里没有 du_gps（readroot 未写出，或输入本身不带 GPS）")
    return gps


def load_xyz_table(path: str) -> Dict[int, Tuple[float, float, float]]:
    """读 ``ID x y z`` 坐标表 (position/_gp65_rtksort*.txt 的格式; ``#`` 为注释)。"""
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
    if not out:
        raise ValueError(f"{path}: 没有可用的坐标行")
    return out


#: 两个已知约定之间只差一个 90° 旋转; 用两份点集的最近邻中位距离自动判定属于哪一套。
_ROTATIONS = {
    "identity": lambda x, y: (x, y),
    "rot90": lambda x, y: (-y, x),
    "rot-90": lambda x, y: (y, -x),
}


def _pick_rotation(anchor_xyz, table: List[dict], frame: str) -> str:
    """挑出让 anchor 坐标与 RTK 点集最贴合的那个旋转 (只看公共 DU)。"""
    rtk_xy = [(row["frames"][frame][0], row["frames"][frame][1]) for row in table]
    best_name, best_median = "identity", float("inf")
    for name, fn in _ROTATIONS.items():
        distances = []
        for x, y, _z in anchor_xyz.values():
            rx, ry = fn(x, y)
            distances.append(min((rx - px) ** 2 + (ry - py) ** 2 for px, py in rtk_xy) ** 0.5)
        median = sorted(distances)[len(distances) // 2]
        if median < best_median:
            best_name, best_median = name, median
    logger.info(f"anchor 约定判定: {best_name} (最近邻中位 {best_median:.0f} m)")
    return best_name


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
                    anchor: Optional[str] = None) -> Dict[int, Tuple[float, float, float]]:
    """把每个 DU 对到最近的 RTK 点, 返回 ``{du_id: (x, y, z)}``。

    ``source`` 是 matching YAML 路径或已加载 dict; ``frame`` 取自 :data:`FRAME_COLUMNS`。

    关联依据:
      * 缺省: YAML 的 ``du_gps``(板载 GPS, 精度 ~330 m, 在 500 m 阵元间距下经常落到隔壁点);
      * ``anchor``: 给一份 ``ID x y z`` 精确坐标表(如 ``position/_gp65_rtksort_DU7_1029.txt``),
        则用该表的坐标去选最近 RTK 点 —— 与 RTK 测绘本身只差 ~60 m, 关联可靠得多。
        anchor 的轴向约定(是否 90° 旋转)会自动判定; anchor 里没有的 DU 回落到 GPS。
    """
    if frame not in FRAME_COLUMNS:
        raise ValueError(f"frame 必须是 {sorted(FRAME_COLUMNS)} 之一, 收到 {frame!r}")

    table = [row for row in load_rtk_table(csv_path) if frame in row["frames"]]
    if not table:
        raise ValueError(f"{csv_path}: 没有 {frame} 参考系的数据")

    gps = read_yaml_du_gps(source)
    anchor_xyz: Dict[int, Tuple[float, float, float]] = {}
    rotate = _ROTATIONS["identity"]
    if anchor is not None:
        anchor_all = load_xyz_table(anchor)
        anchor_xyz = {du: v for du, v in anchor_all.items() if du in gps}
        if anchor_xyz:
            rotate = _ROTATIONS[_pick_rotation(anchor_xyz, table, frame)]

    def _nearest_xy(x: float, y: float) -> dict:
        best, best_d2 = table[0], float("inf")
        for row in table:
            px, py = row["frames"][frame][0], row["frames"][frame][1]
            d2 = (px - x) ** 2 + (py - y) ** 2
            if d2 < best_d2:
                best, best_d2 = row, d2
        return best

    xyz = {}
    for du_id, (lat, lon, _alt) in gps.items():
        if du_id in anchor_xyz:
            ax, ay, _az = anchor_xyz[du_id]
            rx, ry = rotate(ax, ay)
            xyz[du_id] = _nearest_xy(rx, ry)["frames"][frame]
        else:
            xyz[du_id] = nearest_rtk_point(lat, lon, table)["frames"][frame]
    logger.info(f"{len(xyz)} 个 DU 按最近邻对到 RTK ({frame})")
    return xyz


def position_yaml_path(yaml_path: str) -> str:
    """``<stem>.yaml`` -> ``<stem>_position.yaml`` (同目录)。"""
    return yaml_path.replace(".yaml", "_position.yaml")


#: 主链(main.py)默认表 ``position/_gp65_rtksort_DU7_1029.txt`` 的坐标约定:
#: 由 RTK ``new_cs`` 绕原点旋转 (-y, x) 得到。实测 46 个重合点: 旋转后与默认表
#: 中位 59.7 m / p90 88.3 m, 不旋转则是 2155 m —— 差 90°, 不是同一个阵列。
POS_CONVENTIONS = {
    "du7": lambda x, y: (-y, x),
    "new_cs": lambda x, y: (x, y),
}


def write_position_table(source, output, csv_path: str = DEFAULT_RTK_CSV,
                         frame: str = "new_cs", convention: str = "du7",
                         anchor: Optional[str] = None) -> str:
    """把最近邻得到的 XYZ 写成主链可用的坐标表: 每行 ``ID x y z``。

    ``convention`` 默认 ``du7``(= main.py 默认表的约定, 见 :data:`POS_CONVENTIONS`),
    这样可以直接当 ``--det-pos`` 用; ``new_cs`` 则输出 RTK 原始 frame。
    """
    if convention not in POS_CONVENTIONS:
        raise ValueError(f"convention 必须是 {sorted(POS_CONVENTIONS)} 之一, 收到 {convention!r}")
    rotate = POS_CONVENTIONS[convention]

    xyz = du_xyz_from_rtk(source, csv_path=csv_path, frame=frame, anchor=anchor)
    lines = []
    for du_id in sorted(xyz):
        x, y, z = xyz[du_id]
        rx, ry = rotate(x, y)
        lines.append(f"{du_id} {rx:.4f} {ry:.4f} {z:.4f}")
    with open(output, "w") as handle:
        handle.write("\n".join(lines) + "\n")
    logger.info(f"坐标表写出: {output} ({len(lines)} 个 DU, convention={convention})")
    return output


def write_position_yaml(source, output: Optional[str] = None,
                        csv_path: str = DEFAULT_RTK_CSV, frame: str = "new_cs",
                        anchor: Optional[str] = None) -> str:
    """把最近邻得到的 XYZ 写进 YAML, 每个事件加 ``du_xyz = {du_id: [x, y, z]}``。

    ``du_xyz`` 只保留该事件 ``du_id`` 里出现过的天线(键集合与 ``time``/``du_gps`` 一致)。
    输出默认写到 ``<source>_position.yaml``; 原文件不动。
    """
    data = yaml.safe_load(open(source)) if isinstance(source, str) else dict(source)
    if not isinstance(data, dict):
        raise ValueError("YAML 顶层不是事件字典")
    if output is None:
        if not isinstance(source, str):
            raise ValueError("source 是 dict 时必须显式给 output")
        output = position_yaml_path(source)

    xyz = du_xyz_from_rtk(data, csv_path=csv_path, frame=frame, anchor=anchor)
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

    with open(output, "w") as handle:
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
    parser.add_argument("--pos-table", default=None,
                        help="另写一份主链用的坐标表 (ID x y z, 可当 --det-pos)")
    parser.add_argument("--anchor", default=None,
                        help="精确坐标表 (ID x y z), 用它的坐标而非 YAML 的 GPS 去选最近 RTK 点")
    parser.add_argument("--pos-convention", default="du7", choices=sorted(POS_CONVENTIONS),
                        help="坐标表约定: du7=与 position/_gp65_rtksort_DU7_1029.txt 同帧(默认)")
    args = parser.parse_args(argv)

    if args.pos_table is not None:
        try:
            write_position_table(args.yaml, args.pos_table, args.csv, args.frame,
                                 args.pos_convention, args.anchor)
        except (ValueError, OSError) as exc:
            logger.error(f"写坐标表 {args.pos_table} 失败: {exc}")
            return 2
        if args.output is None:
            return 0

    if args.output is not None:
        try:
            print(write_position_yaml(args.yaml, args.output, args.csv, args.frame,
                                      args.anchor))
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
