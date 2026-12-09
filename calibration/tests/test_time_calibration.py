"""``calibration/time_calibration.py``：两层结构（payload ↔ time 字典）。

``calibrate_time(datetime, time_dict) -> time_dict`` 是标定层；
``calibrate_payload(payload) -> payload`` 是解包/装回层。用合成 CSV 钉住契约
（窗口内/外/未知 DU/空映射/缺 datetime），并用仓库里的真实标定表与
``time_position_offset.apply_calibration`` 互相校验。
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
import yaml

from calibration import time_calibration as tc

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


def _payload(datetime_str, time=None):
    return {"datetime": datetime_str, "time": time or {}}


# ── calibrate_time: 只吃 datetime + time 字典 ────────────────────────────────


def test_calibrate_time_returns_time_dict(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    out = tc.calibrate_time("2026-07-24 10:05:00", {"7": 1000, "8": 1000}, csv_path)
    assert out == {"7": 1005, "8": round(1000 - 3.6)}


def test_calibrate_time_keeps_key_order_and_types(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    out = tc.calibrate_time("2026-07-24T10:05:00", {8: 2000, 7: 1000}, csv_path)
    assert list(out) == ["8", "7"]                     # 顺序保持
    assert all(isinstance(v, int) for v in out.values())


def test_unknown_du_passes_through(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    out = tc.calibrate_time("2026-07-24 10:05:00", {"7": 1000, "99": 2000}, csv_path)
    assert out == {"7": 1005, "99": 2000}


def test_event_outside_all_windows_uses_nearest(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    # 09:00 UTC 距第一个窗口 1 h、距第二个 3 h -> 取第一个窗口 (7:+5.2)
    out = tc.calibrate_time("2026-07-24 09:00:00", {"7": 1000}, csv_path)
    assert out == {"7": 1005}


def test_empty_time_map_returns_empty(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    assert tc.calibrate_time("2026-07-24 10:05:00", {}, csv_path) == {}
    assert tc.calibrate_time("2026-07-24 10:05:00", None, csv_path) == {}


def test_datetime_formats_agree(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    results = [
        tc.calibrate_time(item, {"7": 1000}, csv_path)
        for item in ("2026-07-24 10:05:00", "2026-07-24 10:05:00.000",
                     "2026-07-24T10:05:00", "2026-07-24T10:05:00.000",
                     datetime(2026, 7, 24, 10, 5))
    ]
    assert all(item == {"7": 1005} for item in results), results


def test_bad_datetime_raises(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    with pytest.raises(ValueError, match="datetime"):
        tc.calibrate_time("24/07/2026", {"7": 1000}, csv_path)


# ── calibrate_payload: 解包 → calibrate_time → 装回 ──────────────────────────


def test_calibrate_payload_returns_new_payload(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    payload = {"datetime": "2026-07-24T10:05:00", "event_number": 42,
               "du_id": ["7", "8"], "time": {"7": 1000, "8": 2000},
               "du_gps": {"7": [40.0, 94.0, 1200.0]}}

    out = tc.calibrate_payload(payload, csv_path)

    assert out["time"] == {"7": 1005, "8": round(2000 - 3.6)}
    assert out["event_number"] == 42 and out["du_id"] == ["7", "8"]
    assert out["du_gps"] == {"7": [40.0, 94.0, 1200.0]}
    assert out is not payload
    assert payload["time"] == {"7": 1000, "8": 2000}      # 入参未被改


def test_calibrate_payload_equals_calibrate_time_on_unpacked_fields(tmp_path):
    """两层的契约：payload 层 == 解包后调 time 层再装回。"""
    csv_path = _write_csv(tmp_path / "offsets.csv")
    payload = {"datetime": "2026-07-24 10:05:00", "time": {"7": 1000, "8": 2000}}

    expected = dict(payload)
    expected["time"] = tc.calibrate_time(payload["datetime"], payload["time"], csv_path)

    assert tc.calibrate_payload(payload, csv_path) == expected


def test_calibrate_payload_without_time_is_copy(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    payload = {"datetime": "2026-07-24T10:05:00", "du_id": ["7"]}
    out = tc.calibrate_payload(payload, csv_path)
    assert out == payload and out is not payload


def test_calibrate_payload_without_datetime_raises(tmp_path):
    csv_path = _write_csv(tmp_path / "offsets.csv")
    with pytest.raises(ValueError, match="datetime"):
        tc.calibrate_payload({"time": {"7": 1000}}, csv_path)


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
    assert written["1"]["note"] == "keep" and written["1"]["gps_time"] == 1
    assert data["1"]["time"] == {"7": 1005}


def test_matches_apply_calibration_on_real_table(tmp_path):
    """与 pipeline 的 apply_calibration 用同一窗口/同一偏移（真实标定表）。"""
    import time_position_offset as tpo

    moment = datetime(2026, 7, 24, 13, 10, tzinfo=timezone.utc)
    gps = int(moment.timestamp()) + tpo.GPS_UTC_OFFSET
    src = tmp_path / "ev.yaml"
    yaml.dump({"1": {"datetime": "2026-07-24T13:10:00", "gps_time": gps,
                     "du_id": ["103", "109"], "time": {"103": 1000, "109": 2000}}},
              open(src, "w"))
    det_pos = tmp_path / "pos.txt"
    det_pos.write_text("103 0 0 0\n109 0 0 0\n")

    out_yaml, _out_pos, _stats = tpo.apply_calibration(str(src), str(det_pos),
                                                       tpo.DEFAULT_OFFSET_CSV)
    pipeline = yaml.safe_load(open(out_yaml))["1"]["time"]

    out = tc.calibrate_time("2026-07-24T13:10:00", {"103": 1000, "109": 2000})
    assert out == {"103": pipeline["103"], "109": pipeline["109"]}
