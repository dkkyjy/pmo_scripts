"""``calibration/rtk_positions.py``：RTK 表解析 + YAML du_gps 最近邻取 X/Y/Z。

用合成表（两行表头 + 三套参考系）钉住：表头解析（两行/单行）、参考系选择、
最近邻选点（不要求一一对应）、以及没有 du_gps 时报错。
"""

from __future__ import annotations

import os

import pytest
import yaml

from calibration import rtk_positions as rp

# 两行表头：第 1 行是参考系分组标签（点位那几格留空），第 2 行列名
_HEADER_GROUPS = ",,,,,new CS-ref,,,Unit one,,,phase center,,"
_HEADER_NAMES = ("PointName,ID,Latitude_deg,Longitude_deg,Elevation_m,"
                 "X_North_m,Y_East_m,Z_Height_m,"
                 "X_North_m,Y_East_m,Z_Height_m,"
                 "X_North_m,Y_East_m,Z_Height_m")


def _row(point, ident, lat, lon, alt, base):
    """同一物理点的三套坐标：new_cs=base，unit_one=base+100，phase=base+200。"""
    nums = [base + 0, base + 1, base + 2,
            base + 100, base + 101, base + 102,
            base + 200, base + 201, base + 202]
    return f"{point},{ident},{lat},{lon},{alt}," + ",".join(str(v) for v in nums)


def _write_csv(path):
    rows = [_HEADER_GROUPS, _HEADER_NAMES,
            _row("NCS", 0, 40.0, 94.0, 1200.0, 0.0),
            _row("p1", 1, 40.001, 94.0, 1205.0, 10.0),
            _row("p2", 2, 40.002, 94.0, 1210.0, 20.0)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return str(path)


def _yaml_dict(du_gps):
    return {"1": {"event_number": 1, "du_gps": {str(k): list(v) for k, v in du_gps.items()}}}


def test_load_rtk_table_reads_two_row_header_and_frames(tmp_path):
    table = rp.load_rtk_table(_write_csv(tmp_path / "rtk.csv"))

    assert [row["id"] for row in table] == ["0", "1", "2"]
    assert table[1]["frames"]["new_cs"] == (10.0, 11.0, 12.0)
    assert table[1]["frames"]["unit_one"] == (110.0, 111.0, 112.0)
    assert table[1]["frames"]["gps_center"] == (210.0, 211.0, 212.0)


def test_load_rtk_table_accepts_single_header_row(tmp_path):
    path = tmp_path / "rtk1.csv"
    path.write_text(_HEADER_NAMES + "\n" + _row("p1", 1, 40.001, 94.0, 1205.0, 10.0) + "\n",
                    encoding="utf-8")
    table = rp.load_rtk_table(str(path))
    assert len(table) == 1 and table[0]["id"] == "1"


def test_du_xyz_takes_nearest_point(tmp_path):
    csv_path = _write_csv(tmp_path / "rtk.csv")
    gps = {1: (40.001, 94.0, 1205.0),          # 正落在 p1
           2: (40.002 + 0.0002, 94.0, 1212.0)}  # 略过 p2，仍应选 p2（最近）

    xyz = rp.du_xyz_from_rtk(_yaml_dict(gps), csv_path)

    assert xyz[1] == (10.0, 11.0, 12.0)
    assert xyz[2] == (20.0, 21.0, 22.0)


def test_du_xyz_allows_many_dus_on_one_point(tmp_path):
    """不要求一一对应：两根天线可以落到同一个 RTK 点。"""
    csv_path = _write_csv(tmp_path / "rtk.csv")
    gps = {7: (40.001, 94.0, 1205.0), 8: (40.00101, 94.00001, 1205.0)}

    xyz = rp.du_xyz_from_rtk(_yaml_dict(gps), csv_path)

    assert xyz[7] == xyz[8] == (10.0, 11.0, 12.0)


def test_du_xyz_far_away_still_uses_nearest(tmp_path):
    csv_path = _write_csv(tmp_path / "rtk.csv")
    xyz = rp.du_xyz_from_rtk(_yaml_dict({9: (41.0, 95.0, 1000.0)}), csv_path)
    assert set(xyz) == {9}                       # 不剔除远距离匹配


def test_du_xyz_frame_selection_changes_coordinates(tmp_path):
    csv_path = _write_csv(tmp_path / "rtk.csv")
    xyz = rp.du_xyz_from_rtk(_yaml_dict({1: (40.001, 94.0, 1205.0)}), csv_path,
                             frame="unit_one")
    assert xyz[1] == (110.0, 111.0, 112.0)

    with pytest.raises(ValueError, match="frame"):
        rp.du_xyz_from_rtk(_yaml_dict({1: (40.001, 94.0, 1205.0)}), csv_path, frame="bogus")


def test_yaml_without_du_gps_raises(tmp_path):
    with pytest.raises(ValueError, match="du_gps"):
        rp.du_xyz_from_rtk({"1": {"event_number": 1}}, _write_csv(tmp_path / "rtk.csv"))


def test_write_position_yaml_adds_du_xyz_per_event(tmp_path):
    """写出的 YAML 保留原字段, 每个事件加 du_xyz (键集合与 du_id 一致)。"""
    csv_path = _write_csv(tmp_path / "rtk.csv")
    src = tmp_path / "x.yaml"
    src.write_text(
        "'1':\n"
        "  du_id: ['1', '2']\n"
        "  du_gps: {'1': [40.001, 94.0, 1205.0], '2': [40.002, 94.0, 1210.0]}\n"
        "  time: {'1': 10, '2': 20}\n"
        "'2':\n"
        "  du_id: ['2']\n"
        "  du_gps: {'2': [40.002, 94.0, 1210.0]}\n"
        "  time: {'2': 30}\n",
        encoding="utf-8",
    )

    out = rp.write_position_yaml(str(src), str(tmp_path / "x_position.yaml"), csv_path)
    data = yaml.safe_load(open(out))

    # 已按 DU7_ROTATION (-y, x) 转到主链约定: (10,11,12) -> (-11, 10, 12)
    assert data["1"]["du_xyz"] == {"1": [-11.0, 10.0, 12.0], "2": [-21.0, 20.0, 22.0]}
    assert data["2"]["du_xyz"] == {"2": [-21.0, 20.0, 22.0]}     # 只保留该事件的 DU
    assert data["1"]["time"] == {"1": 10, "2": 20}               # 原字段不动


def test_position_yaml_path_suffix():
    assert rp.position_yaml_path("a/Trigger_x.yaml") == "a/Trigger_x_position.yaml"


def test_calibration_preserves_scalar_time_values(tmp_path):
    """apply_calibration 必须保持 {du: t} 的标量形状（写成 [t] 会让匹配阶段 TypeError）。"""
    from datetime import datetime, timezone

    import time_position_offset as tpo

    gps = int(datetime(2026, 7, 24, 13, 10, tzinfo=timezone.utc).timestamp())
    src = tmp_path / "ev.yaml"
    yaml.dump({"1": {"gps_time": gps, "du_id": ["103"],
                     "time": {"103": 1000}}}, open(src, "w"))
    det_pos = tmp_path / "pos.txt"
    det_pos.write_text("103 0.0 0.0 0.0\n")

    out_yaml, _out_pos, _stats = tpo.apply_calibration(
        str(src), str(det_pos), tpo.DEFAULT_OFFSET_CSV)
    payload = yaml.safe_load(open(out_yaml))

    value = payload["1"]["time"]["103"]
    assert isinstance(value, int), f"标量被写成 {type(value).__name__}"
    assert value != 1000          # 该窗口对 DU 103 有 -11.3 ns 偏移


def test_main_derives_layout_table_from_position_yaml(tmp_path):
    """main.py 的 --det-pos-from-yaml: 从 _position.yaml 的 du_xyz 落表; 内容不变不重写。"""
    import main as M

    src = tmp_path / "x.yaml"
    yaml.dump({"1": {"du_id": ["103"], "time": {"103": 1}}}, open(src, "w"))
    yaml.dump({"1": {"du_id": ["103"], "du_xyz": {"103": [-11.0, 10.0, 12.0]}}},
              open(tmp_path / "x_position.yaml", "w"))

    table = M._det_pos_table_from_yaml(str(src))
    assert table is not None
    rows = [line.split() for line in open(table) if line.strip()]
    assert rows == [["103", "-11.0000", "10.0000", "12.0000"]]

    first_mtime = os.stat(table).st_mtime_ns
    M._det_pos_table_from_yaml(str(src))
    assert os.stat(table).st_mtime_ns == first_mtime      # 内容未变 -> 不刷新 mtime

    # 没有 du_xyz 时返回 None (调用方据此回落默认表)
    plain = tmp_path / "plain.yaml"
    yaml.dump({"1": {"du_id": ["103"]}}, open(plain, "w"))
    assert M._det_pos_table_from_yaml(str(plain)) is None


def test_readers_accept_path_objects(tmp_path):
    csv_path = _write_csv(tmp_path / "rtk.csv")
    src = tmp_path / "x.yaml"
    yaml.dump({"1": {"du_id": ["1"], "du_gps": {"1": [40.001, 94.0, 1205.0]}}}, open(src, "w"))

    gps = rp.read_yaml_du_gps(src)                       # Path, 不是 str
    assert gps == {1: (40.001, 94.0, 1205.0)}
    out = rp.write_position_yaml(src, tmp_path / "x_position.yaml", csv_path)   # Path 输出
    assert yaml.safe_load(open(out))["1"]["du_xyz"] == {"1": [-11.0, 10.0, 12.0]}


def test_convention_new_cs_skips_the_du7_rotation(tmp_path):
    """convention='new_cs' 说明自定义表不是 GP65 布局, 不能再套 (-y, x)。"""
    csv_path = _write_csv(tmp_path / "rtk.csv")
    src = tmp_path / "x.yaml"
    yaml.dump({"1": {"du_id": ["1"], "du_gps": {"1": [40.001, 94.0, 1205.0]}}}, open(src, "w"))

    out = rp.write_position_yaml(src, tmp_path / "x_new.yaml", csv_path, convention="new_cs")
    assert yaml.safe_load(open(out))["1"]["du_xyz"] == {"1": [10.0, 11.0, 12.0]}

    with pytest.raises(ValueError, match="convention"):
        rp.write_position_yaml(src, tmp_path / "x_bad.yaml", csv_path, convention="du8")


def test_small_anchor_falls_back_to_identity(tmp_path):
    """anchor 与 YAML 公共 DU <3 时无法判定轴向, 按 identity 处理并告警。"""
    csv_path = _write_csv(tmp_path / "rtk.csv")
    src = tmp_path / "x.yaml"
    yaml.dump({"1": {"du_gps": {"1": [40.001, 94.0, 1205.0], "2": [40.002, 94.0, 1210.0]}}},
              open(src, "w"))
    anchor = tmp_path / "anchor.txt"
    anchor.write_text("1 -11.0 10.0 12.0\n")             # 只有 1 个公共 DU

    with_anchor = rp.du_xyz_from_rtk(src, csv_path=csv_path, anchor=str(anchor))
    without = rp.du_xyz_from_rtk(src, csv_path=csv_path)      # 纯 GPS 选点
    # 公共 DU 太少 -> anchor 被忽略, 结果与"没有 anchor"完全一致(不打乱坐标约定)
    assert with_anchor == without
