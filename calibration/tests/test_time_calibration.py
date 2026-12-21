"""``calibration/time_calibration.py``：两层结构（payload ↔ time 字典）。

``calibrate_time(datetime, time_dict) -> time_dict`` 是标定层；
``calibrate_payload(payload) -> payload`` 是解包/装回层。用合成 CSV 钉住契约
（窗口内/外/未知 DU/空映射/缺 datetime），并用仓库里的真实标定表与
``time_position_offset.load_offset_windows`` / ``select_window`` 互相校验。
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
import yaml

from calibration import time_calibration as tc
from calibration.time_position_offset import load_offset_windows

_CSV_HEADER = ("window_start_utc,window_end_utc,DU_ID,time_offset_add_ns,"
               "x_offset_m,y_offset_m,z_offset_m")


def _write_csv(path):
    rows = [
        "2026-07-24 10:00:00,2026-07-24 10:10:00,7,5.2,0,0,0",
        "2026-07-24 10:00:00,2026-07-24 10:10:00,8,-3.6,0,0,0",
        "2026-07-24 12:00:00,2026-07-24 12:05:00,7,99.0,0,0,0",
    ]
    path.write_text(_CSV_HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return str(path)


def _windows(csv_path):
    return load_offset_windows(csv_path)


def _payload(datetime_str, time=None):
    return {"datetime": datetime_str, "time": time or {}}


# ── calibrate_time: 只吃 datetime + time 字典 ────────────────────────────────


def test_calibrate_time_returns_time_dict(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    out = tc.calibrate_time("2026-07-24 10:05:00", {"7": 1000, "8": 1000}, _windows(csv_path))
    assert out == {"7": 1005, "8": round(1000 - 3.6)}


def test_calibrate_time_keeps_key_order_and_types(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    out = tc.calibrate_time("2026-07-24T10:05:00", {8: 2000, 7: 1000}, _windows(csv_path))
    assert list(out) == ["8", "7"]                     # 顺序保持
    assert all(isinstance(v, int) for v in out.values())


def test_unknown_du_passes_through(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    out = tc.calibrate_time("2026-07-24 10:05:00", {"7": 1000, "99": 2000}, _windows(csv_path))
    assert out == {"7": 1005, "99": 2000}


def test_event_outside_all_windows_uses_nearest(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    # 09:00 UTC 距第一个窗口 1 h、距第二个 3 h -> 取第一个窗口 (7:+5.2)
    out = tc.calibrate_time("2026-07-24 09:00:00", {"7": 1000}, _windows(csv_path))
    assert out == {"7": 1005}


def test_empty_time_map_returns_empty(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    assert tc.calibrate_time("2026-07-24 10:05:00", {}, _windows(csv_path)) == {}
    assert tc.calibrate_time("2026-07-24 10:05:00", None, _windows(csv_path)) == {}


def test_datetime_formats_agree(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    results = [
        tc.calibrate_time(item, {"7": 1000}, _windows(csv_path))
        for item in ("2026-07-24 10:05:00", "2026-07-24 10:05:00.000",
                     "2026-07-24T10:05:00", "2026-07-24T10:05:00.000",
                     datetime(2026, 7, 24, 10, 5))
    ]
    assert all(item == {"7": 1005} for item in results), results


def test_bad_datetime_raises(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    with pytest.raises(ValueError, match="datetime"):
        tc.calibrate_time("24/07/2026", {"7": 1000}, _windows(csv_path))


# ── calibrate_payload: 解包 → calibrate_time → 装回 ──────────────────────────


def test_calibrate_payload_returns_new_payload(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    payload = {"datetime": "2026-07-24T10:05:00", "event_number": 42,
               "du_id": ["7", "8"], "time": {"7": 1000, "8": 2000},
               "du_gps": {"7": [40.0, 94.0, 1200.0]}}

    out = tc.calibrate_payload(payload, _windows(csv_path))

    assert out["time"] == {"7": 1005, "8": round(2000 - 3.6)}
    assert out["toffset"] == {"7": 5.2, "8": -3.6}
    assert out["event_number"] == 42 and out["du_id"] == ["7", "8"]
    assert out["du_gps"] == {"7": [40.0, 94.0, 1200.0]}
    assert out is not payload
    assert payload["time"] == {"7": 1000, "8": 2000}      # 入参未被改


def test_calibrate_payload_equals_calibrate_time_on_unpacked_fields(tmp_path):
    """两层的契约：payload 层 == 解包后调 time 层再装回 (time + toffset)。"""
    csv_path = _write_csv(tmp_path / "offsets.csv")
    payload = {"datetime": "2026-07-24 10:05:00", "time": {"7": 1000, "8": 2000}}

    expected = dict(payload)
    expected["time"], expected["toffset"], expected["calibration"] = tc.calibrate_time_with_offset(
        payload["datetime"], payload["time"], _windows(csv_path)
    )

    assert tc.calibrate_payload(payload, _windows(csv_path)) == expected


def test_calibrate_payload_without_time_is_copy(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    payload = {"datetime": "2026-07-24T10:05:00", "du_id": ["7"]}
    out = tc.calibrate_payload(payload, _windows(csv_path))
    assert out == payload and out is not payload


def test_calibrate_payload_without_datetime_raises(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    with pytest.raises(ValueError, match="datetime"):
        tc.calibrate_payload({"time": {"7": 1000}}, _windows(csv_path))


def test_calibrate_yaml_times_writes_file_and_keeps_fields(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    src = tmp_path / "ev.yaml"
    yaml.dump({"1": {"datetime": "2026-07-24T10:05:00", "gps_time": 1,
                     "du_id": ["7"], "time": {"7": 1000}, "note": "keep"}},
              open(src, "w"))
    out = tmp_path / "ev_tc.yaml"

    data, path = tc.calibrate_yaml_times(str(src), str(out), csv_path)

    assert path == str(out)
    written = yaml.safe_load(open(out))
    assert written["1"]["time"] == {"7": 1005}
    assert written["1"]["toffset"] == {"7": 5.2}
    assert written["1"]["note"] == "keep" and written["1"]["gps_time"] == 1
    assert data["1"]["time"] == {"7": 1005}


def test_matches_the_offset_table_on_real_csv():
    """用真实标定表: 窗口与偏移必须与 load_offset_windows/select_window 一致。"""
    from calibration import time_position_offset as tpo

    moment = datetime(2026, 7, 24, 13, 10, tzinfo=timezone.utc)
    windows = tpo.load_offset_windows(tpo.DEFAULT_OFFSET_CSV)
    index, distance = tpo.select_window(moment.timestamp(), windows)
    assert distance == 0.0                      # 13:10 UTC 落在某个窗口内
    dus = windows[index][2]

    raw = {"103": 1000, "109": 2000}
    out = tc.calibrate_time("2026-07-24T13:10:00", raw, windows)
    assert out == {du: round(raw[du] + dus[int(du)][0]) for du in raw}


def test_empty_window_table_raises(tmp_path):
    """标定表只有表头时不能静默产出未标定的 time: 抛错让 CLI 退出码非零。"""
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text(_CSV_HEADER + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="时间窗"):
        tc.calibrate_time("2026-07-24 10:05:00", {"7": 1000}, _windows(str(csv_path)))
    src = tmp_path / "ev.yaml"
    src.write_text(
        "'1':\n  datetime: '2026-07-24 10:05:00'\n  time: {'7': 1000}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="时间窗"):
        tc.calibrate_yaml_times(str(src), None, str(csv_path))


def test_window_selection_uses_event_datetime_utc(tmp_path):
    """选窗按 datetime(UTC)，不去减 GPS_UTC_OFFSET（ADF 路径用的是后者，差 18 s）。

    两个窗口相隔 10 s、偏移不同; 事件时间落在"datetime 选 A 窗口、gps-18 选 B 窗口"的
    区间里, 断言本模块选 A(文档声明的语义), 同时钉住这 18 s 差异不是意外。
    """
    csv_path = tmp_path / "two_windows.csv"
    csv_path.write_text(
        _CSV_HEADER + "\n"
        "2026-07-24 10:00:00,2026-07-24 10:00:05,7,5.0,0,0,0\n"
        "2026-07-24 10:00:05,2026-07-24 10:00:20,7,50.0,0,0,0\n",
        encoding="utf-8",
    )
    # 10:00:02 UTC 在窗口 A(10:00:00-05); 减 18 s 会落到窗口 B 之外 -> 最近窗口仍是 A,
    # 所以这里直接对两个候选时刻做断言: 02 s 选 A(5 ns), 12 s 选 B(50 ns)。
    assert tc.calibrate_time("2026-07-24 10:00:02", {"7": 1000}, _windows(str(csv_path))) == {"7": 1005}
    assert tc.calibrate_time("2026-07-24 10:00:12", {"7": 1000}, _windows(str(csv_path))) == {"7": 1050}


def test_legacy_list_time_values_are_accepted(tmp_path):
    """旧版 YAML 的 {du: [ns]} 单元素列表要能标定; 多元素或非数值要明确报错。"""
    csv_path = _write_csv(tmp_path / "offsets.csv")
    assert tc.calibrate_time("2026-07-24 10:05:00", {"7": [1000], "8": (2000,)}, _windows(csv_path)) == {
        "7": 1005, "8": round(2000 - 3.6)}
    with pytest.raises(ValueError, match="单元素"):
        tc.calibrate_time("2026-07-24 10:05:00", {"7": [1000, 1001]}, _windows(csv_path))
    with pytest.raises(ValueError, match="不是数值"):
        tc.calibrate_time("2026-07-24 10:05:00", {"7": "abc"}, _windows(csv_path))


def test_timezone_aware_datetime_is_converted_to_utc(tmp_path):
    """+08:00 的 21:10 == 13:10 UTC: 归一化后必须选同一个窗口、给同一个偏移。"""
    from datetime import timedelta

    csv_path = _write_csv(tmp_path / "offsets.csv")
    aware = datetime(2026, 7, 24, 18, 5, tzinfo=timezone(timedelta(hours=8)))   # 10:05 UTC
    naive_utc = datetime(2026, 7, 24, 10, 5)
    assert tc.calibrate_time(aware, {"7": 1000}, _windows(csv_path)) == tc.calibrate_time(
        naive_utc, {"7": 1000}, _windows(csv_path)) == {"7": 1005}


def test_yaml_times_accepts_path_object(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    src = tmp_path / "ev.yaml"
    yaml.dump({"1": {"datetime": "2026-07-24T10:05:00", "time": {"7": 1000}}}, open(src, "w"))
    out = tmp_path / "ev_tc.yaml"

    _data, path = tc.calibrate_yaml_times(src, out, csv_path)     # Path 而非 str

    assert path == out and yaml.safe_load(open(out))["1"]["time"] == {"7": 1005}


def test_duplicate_int_and_str_keys_keep_first(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    out = tc.calibrate_time("2026-07-24 10:05:00", {7: 1000, "7": 2000}, _windows(csv_path))
    assert out == {"7": 1005}          # 先出现者保留, 不静默覆盖


# ── 按日标定表目录: 按事例日期+时间挑时间上最接近的文件 ─────────────────────────


def _write_daily(dir_path, date, rows):
    """写一份按日标定表 (含真实表的 gps_s 列), 返回其路径。"""
    header = ("window_start_utc,window_end_utc,window_start_gps_s,window_end_gps_s,"
              "DU_ID,time_offset_add_ns,x_offset_m,y_offset_m,z_offset_m")
    path = dir_path / f"time_offset_{date}_per-window_lock-external_minAnt5_add.csv"
    lines = []
    for start, end, du, off in rows:
        lines.append(f"{start},{end},0,0,{du},{off},0,0,0")
    path.write_text(header + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_select_offset_csv_picks_nearest_day(tmp_path):
    _write_daily(tmp_path, "20260905",
                 [("2026-09-05 08:33:13", "2026-09-05 09:03:09", 7, 5.0)])
    _write_daily(tmp_path, "20260906",
                 [("2026-09-06 08:00:00", "2026-09-06 08:30:00", 7, -9.0)])

    path, _ = tc.select_offset_csv("2026-09-05 08:40:00", str(tmp_path))
    assert "20260905" in path
    path, _ = tc.select_offset_csv("2026-09-06 08:10:00", str(tmp_path))
    assert "20260906" in path


def test_select_offset_csv_uses_time_not_only_date(tmp_path):
    """跨日: 事件 09-06 00:05 离 09-05 的 23:55 窗 (10 min) 比离 09-06 的 08:00 窗近。"""
    _write_daily(tmp_path, "20260905",
                 [("2026-09-05 23:50:00", "2026-09-05 23:59:00", 7, 7.0)])
    _write_daily(tmp_path, "20260906",
                 [("2026-09-06 08:00:00", "2026-09-06 08:10:00", 7, -7.0)])

    path, windows = tc.select_offset_csv("2026-09-06 00:05:00", str(tmp_path))
    assert "20260905" in path
    assert tc.calibrate_time("2026-09-06 00:05:00", {"7": 1000}, windows) == {"7": 1007}


def test_select_offset_csv_ignores_index_and_empty_tables(tmp_path):
    (tmp_path / "DAILY_INDEX.csv").write_text("date,rating\n2026-09-05,GREEN\n", encoding="utf-8")
    empty = tmp_path / "time_offset_20260904_per-window_lock-external_minAnt5_add.csv"
    empty.write_text(_CSV_HEADER + "\n", encoding="utf-8")
    _write_daily(tmp_path, "20260905",
                 [("2026-09-05 08:33:13", "2026-09-05 09:03:09", 7, 5.0)])

    path, windows = tc.select_offset_csv("2026-09-05 08:40:00", str(tmp_path))
    assert path.endswith("time_offset_20260905_per-window_lock-external_minAnt5_add.csv")
    assert tc.calibrate_time("2026-09-05 08:40:00", {"7": 1000}, windows) == {"7": 1005}


def test_select_offset_csv_empty_dir_raises(tmp_path):
    with pytest.raises(ValueError, match="时间窗|目录"):
        tc.select_offset_csv("2026-09-05 08:40:00", str(tmp_path))
    with pytest.raises(ValueError, match="目录"):
        tc.select_offset_csv("2026-09-05 08:40:00", str(tmp_path / "missing"))


def test_calibrate_yaml_times_auto_selects_per_event(tmp_path):
    cal_dir = tmp_path / "daily"
    cal_dir.mkdir()
    _write_daily(cal_dir, "20260905",
                 [("2026-09-05 08:33:13", "2026-09-05 09:03:09", 7, 5.0)])
    _write_daily(cal_dir, "20260906",
                 [("2026-09-06 08:00:00", "2026-09-06 08:30:00", 7, -9.0)])
    src = tmp_path / "ev.yaml"
    yaml.dump({
        "1": {"datetime": "2026-09-05T08:40:00", "time": {"7": 1000}},
        "2": {"datetime": "2026-09-06T08:10:00", "time": {"7": 1000}},
    }, open(src, "w"))

    data, _ = tc.calibrate_yaml_times(str(src), None, offset_dir=str(cal_dir))

    assert data["1"]["time"] == {"7": 1005}
    assert data["2"]["time"] == {"7": 991}


def test_calibrate_yaml_times_explicit_csv_overrides_dir(tmp_path):
    cal_dir = tmp_path / "daily"
    cal_dir.mkdir()
    _write_daily(cal_dir, "20260905",
                 [("2026-09-05 23:59:00", "2026-09-05 23:59:59", 7, 5.0)])
    fixed = _write_daily(cal_dir, "20260906",
                         [("2026-09-06 08:00:00", "2026-09-06 08:30:00", 7, -9.0)])
    src = tmp_path / "ev.yaml"
    yaml.dump({"1": {"datetime": "2026-09-05T08:40:00", "time": {"7": 1000}}}, open(src, "w"))

    data, _ = tc.calibrate_yaml_times(str(src), None, str(fixed), offset_dir=str(cal_dir))

    assert data["1"]["time"] == {"7": 991}          # 显式 CSV 优先, 不按目录选


def test_cli_offset_dir(tmp_path):
    cal_dir = tmp_path / "daily"
    cal_dir.mkdir()
    _write_daily(cal_dir, "20260905",
                 [("2026-09-05 08:33:13", "2026-09-05 09:03:09", 7, 5.0)])
    src = tmp_path / "ev.yaml"
    yaml.dump({"1": {"datetime": "2026-09-05T08:40:00", "time": {"7": 1000}}}, open(src, "w"))
    out = tmp_path / "ev_toffset.yaml"

    assert tc.main([str(src), "--output", str(out), "--offset-dir", str(cal_dir)]) == 0
    assert yaml.safe_load(open(out))["1"]["time"] == {"7": 1005}


# ── toffset: 与 time 一同回传并写入 YAML ────────────────────────────────────────


def test_calibrate_time_with_offset_returns_offsets_and_time(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    windows = _windows(csv_path)
    time_out, toffset, info = tc.calibrate_time_with_offset(
        "2026-07-24 10:05:00", {"7": 1000, "8": 2000}, windows
    )
    assert time_out == {"7": 1005, "8": round(2000 - 3.6)}
    assert toffset == {"7": 5.2, "8": -3.6}
    assert list(toffset) == list(time_out)                  # 键顺序一致
    assert info["file"] is None                             # 显式 windows, 未给 source_csv
    assert info["window_start_utc"] == "2026-07-24 10:00:00"
    assert info["window_end_utc"] == "2026-07-24 10:10:00"
    assert info["distance_s"] == 0.0
    assert tc.calibrate_time("2026-07-24 10:05:00", {"7": 1000, "8": 2000}, windows) == time_out


def test_toffset_null_for_du_missing_from_window(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    time_out, toffset, _info = tc.calibrate_time_with_offset(
        "2026-07-24 10:05:00", {"7": 1000, "99": 2000}, _windows(csv_path)
    )
    assert time_out == {"7": 1005, "99": 2000}
    assert toffset == {"7": 5.2, "99": None}


def test_toffset_uses_nearest_window_when_event_outside(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    time_out, toffset, info = tc.calibrate_time_with_offset(
        "2026-07-24 09:00:00", {"7": 1000}, _windows(csv_path)
    )
    assert info["window_start_utc"] == "2026-07-24 10:00:00"
    assert info["distance_s"] == 3600.0
    assert time_out == {"7": 1005}
    assert toffset == {"7": 5.2}


def test_no_toffset_when_time_missing_or_empty(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    windows = _windows(csv_path)
    for payload in (
        {"datetime": "2026-07-24T10:05:00", "du_id": ["7"]},
        {"datetime": "2026-07-24T10:05:00", "du_id": ["7"], "time": {}},
        {"datetime": "2026-07-24T10:05:00", "du_id": ["7"], "time": None},
    ):
        out = tc.calibrate_payload(payload, windows)
        assert "toffset" not in out
        assert "time" not in out or out["time"] in ({}, None)


def test_yaml_auto_daily_selection_records_toffset(tmp_path):
    cal_dir = tmp_path / "daily"
    cal_dir.mkdir()
    _write_daily(cal_dir, "20260905",
                 [("2026-09-05 08:33:13", "2026-09-05 09:03:09", 7, 5.0)])
    _write_daily(cal_dir, "20260906",
                 [("2026-09-06 08:00:00", "2026-09-06 08:30:00", 7, -9.0)])
    src = tmp_path / "ev.yaml"
    yaml.dump({
        "1": {"datetime": "2026-09-05T08:40:00", "time": {"7": 1000}},
        "2": {"datetime": "2026-09-06T08:10:00", "time": {"7": 1000}},
    }, open(src, "w"))

    data, _ = tc.calibrate_yaml_times(str(src), None, offset_dir=str(cal_dir))

    assert data["1"]["time"] == {"7": 1005} and data["1"]["toffset"] == {"7": 5.0}
    assert data["2"]["time"] == {"7": 991} and data["2"]["toffset"] == {"7": -9.0}


def test_calibration_info_records_selected_daily_file(tmp_path):
    cal_dir = tmp_path / "daily"
    cal_dir.mkdir()
    _write_daily(cal_dir, "20260905",
                 [("2026-09-05 08:33:13", "2026-09-05 09:03:09", 7, 5.0)])
    src = tmp_path / "ev.yaml"
    yaml.dump({"1": {"datetime": "2026-09-05T08:40:00", "time": {"7": 1000}}}, open(src, "w"))

    data, _ = tc.calibrate_yaml_times(str(src), None, offset_dir=str(cal_dir))

    cal = data["1"]["calibration"]
    assert cal["file"].endswith("time_offset_20260905_per-window_lock-external_minAnt5_add.csv")
    assert cal["window_start_utc"] == "2026-09-05 08:33:13"
    assert cal["window_end_utc"] == "2026-09-05 09:03:09"
    assert cal["distance_s"] == 0.0


def test_calibration_info_with_explicit_csv_records_fixed_file(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    src = tmp_path / "ev.yaml"
    yaml.dump({"1": {"datetime": "2026-07-24T10:05:00", "time": {"7": 1000}}}, open(src, "w"))

    data, _ = tc.calibrate_yaml_times(str(src), None, csv_path)

    assert data["1"]["calibration"]["file"] == csv_path
