"""``calibration/run_calibration.py``: 单入口编排 rtk / du_status / time_calibration。

用合成 RTK 表 + 合成 DU 状态日表 + 合成时间标定日表钉住一次遍历的输出:
``du_xyz``、``status_X/Y/Z``、标定后 ``time`` 与 ``toffset`` 同时存在, 三个 skip 选项
各自生效, 默认输出 ``<stem>_calibrated.yaml``, 以及固定 ``--offset-csv`` 优先。
"""

from __future__ import annotations

import yaml

from calibration import run_calibration as rc

# ── 合成 RTK 表 (与 test_rtk_positions.py 同格式) ─────────────────────────────

_RTK_HEADER_GROUPS = ",,,,,new CS-ref,,,Unit one,,,phase center,,"
_RTK_HEADER_NAMES = ("PointName,ID,Latitude_deg,Longitude_deg,Elevation_m,"
                     "X_North_m,Y_East_m,Z_Height_m,"
                     "X_North_m,Y_East_m,Z_Height_m,"
                     "X_North_m,Y_East_m,Z_Height_m")


def _rtk_row(point, ident, lat, lon, alt, base):
    nums = [base + 0, base + 1, base + 2,
            base + 100, base + 101, base + 102,
            base + 200, base + 201, base + 202]
    return f"{point},{ident},{lat},{lon},{alt}," + ",".join(str(v) for v in nums)


def _write_rtk(tmp_path):
    path = tmp_path / "rtk.csv"
    path.write_text("\n".join([
        _RTK_HEADER_GROUPS, _RTK_HEADER_NAMES,
        _rtk_row("p1", 1, 40.001, 94.0, 1205.0, 10.0),
    ]) + "\n", encoding="utf-8")
    return str(path)


# ── 合成 DU 状态日表 ──────────────────────────────────────────────────────────


def _write_status_day(root, day="20260905"):
    directory = root / day[:4] / day[4:6] / day[6:8]
    directory.mkdir(parents=True, exist_ok=True)
    header = "date,du,hour,state_X,state_Y,state_Z,state_xy,state_xyz\n"
    rows = [f"{day},7,{hour},OK,LOW,HIGH,LOW,HIGH\n" for hour in range(24)]
    (directory / "du_status_hourly.csv").write_text(header + "".join(rows))
    return str(root)


# ── 合成时间标定日表 ──────────────────────────────────────────────────────────


def _write_offset_csv(path, start, end, du, offset):
    path.write_text(
        "window_start_utc,window_end_utc,DU_ID,time_offset_add_ns,"
        "x_offset_m,y_offset_m,z_offset_m\n"
        f"{start},{end},{du},{offset},0,0,0\n",
        encoding="utf-8",
    )
    return str(path)


def _offset_dir(tmp_path):
    directory = tmp_path / "daily"
    directory.mkdir(exist_ok=True)
    _write_offset_csv(
        directory / "time_offset_20260905_per-window_lock-external_minAnt5_add.csv",
        "2026-09-05 08:33:13", "2026-09-05 09:03:09", 7, 5.0,
    )
    return str(directory)


def _source(tmp_path, path=None):
    payload = {
        "1": {
            "datetime": "2026-09-05T08:40:00",
            "event_number": 1,
            "du_id": ["7"],
            "du_gps": {"7": {"lat": 40.001, "lon": 94.0, "alt": 1205.0}},
            "time": {"7": 1000},
            "truth": {"energy_primary": 1e17},
        }
    }
    target = path or (tmp_path / "Trigger_x.yaml")
    yaml.safe_dump(payload, open(target, "w"), sort_keys=False)
    return str(target), payload


def test_run_calibration_full_pipeline(tmp_path):
    rtk_csv = _write_rtk(tmp_path)
    status_root = _write_status_day(tmp_path / "status")
    offset_dir = _offset_dir(tmp_path)
    source, original = _source(tmp_path)

    data, out_path = rc.run_calibration(
        source, rtk_csv=rtk_csv, du_layout=None,
        status_root=status_root, offset_dir=offset_dir,
    )

    assert out_path is None
    row = data["1"]
    assert row["du_xyz"]["7"] == {"x": 10.0, "y": 11.0, "z": 12.0}
    assert row["status_X"] == {"7": "OK"}
    assert row["status_Y"] == {"7": "LOW"}
    assert row["status_Z"] == {"7": "HIGH"}
    assert "status_xy" not in row and "status_xyz" not in row
    assert row["time"] == {"7": 1005}
    assert row["toffset"] == {"7": 5.0}
    assert row["truth"] == {"energy_primary": 1e17}
    assert yaml.safe_load(open(source)) == original        # 输入文件未被修改


def test_default_output_is_stem_calibrated(tmp_path):
    rtk_csv = _write_rtk(tmp_path)
    status_root = _write_status_day(tmp_path / "status")
    offset_dir = _offset_dir(tmp_path)
    source, _ = _source(tmp_path)

    data, out_path = rc.run_calibration(
        source, output=rc.calibrated_yaml_path(source), rtk_csv=rtk_csv, du_layout=None,
        status_root=status_root, offset_dir=offset_dir,
    )

    assert out_path == str(tmp_path / "Trigger_x_calibrated.yaml")
    written = yaml.safe_load(open(out_path))
    assert written["1"]["toffset"] == {"7": 5.0}


def test_skip_flags_keep_their_stage_untouched(tmp_path):
    rtk_csv = _write_rtk(tmp_path)
    status_root = _write_status_day(tmp_path / "status")
    offset_dir = _offset_dir(tmp_path)
    source, _ = _source(tmp_path)

    skipped_pos, _ = rc.run_calibration(
        source, skip_position=True, rtk_csv=rtk_csv, du_layout=None,
        status_root=status_root, offset_dir=offset_dir,
    )
    assert "du_xyz" not in skipped_pos["1"]
    assert skipped_pos["1"]["time"] == {"7": 1005}
    assert skipped_pos["1"]["status_X"] == {"7": "OK"}

    skipped_time, _ = rc.run_calibration(
        source, skip_time_calibration=True, rtk_csv=rtk_csv, du_layout=None,
        status_root=status_root, offset_dir=offset_dir,
    )
    assert "toffset" not in skipped_time["1"]
    assert skipped_time["1"]["time"] == {"7": 1000}
    assert "du_xyz" in skipped_time["1"]

    status_only, _ = rc.run_calibration(
        source, skip_position=True, skip_time_calibration=True, rtk_csv=rtk_csv,
        du_layout=None, status_root=status_root, offset_dir=offset_dir,
    )
    assert "du_xyz" not in status_only["1"] and "toffset" not in status_only["1"]
    assert set(status_only["1"]["status_X"]) == {"7"}


def test_fixed_offset_csv_overrides_daily_dir(tmp_path):
    rtk_csv = _write_rtk(tmp_path)
    status_root = _write_status_day(tmp_path / "status")
    offset_dir = _offset_dir(tmp_path)
    fixed = _write_offset_csv(
        tmp_path / "fixed.csv", "2026-09-05 08:33:13", "2026-09-05 09:03:09", 7, -9.0,
    )
    source, _ = _source(tmp_path)

    data, _ = rc.run_calibration(
        source, rtk_csv=rtk_csv, du_layout=None, status_root=status_root,
        offset_dir=offset_dir, offset_csv=fixed,
    )

    assert data["1"]["time"] == {"7": 991}
    assert data["1"]["toffset"] == {"7": -9.0}


def test_missing_status_day_records_unknown(tmp_path):
    source, _ = _source(tmp_path)
    data, _ = rc.run_calibration(
        source, skip_position=True, skip_time_calibration=True,
        status_root=str(tmp_path / "missing_root"),
    )
    assert data["1"]["status_X"] == {"7": "UNKNOWN"}
    assert data["1"]["status_Y"] == {"7": "UNKNOWN"}
    assert data["1"]["status_Z"] == {"7": "UNKNOWN"}


def test_missing_du_gps_raises_without_skip_position(tmp_path):
    source = tmp_path / "no_gps.yaml"
    yaml.safe_dump({"1": {"datetime": "2026-09-05T08:40:00", "du_id": ["7"],
                          "time": {"7": 1000}}}, open(source, "w"))
    import pytest

    with pytest.raises(ValueError, match="du_gps"):
        rc.run_calibration(str(source), du_layout=None)


def test_cli_writes_default_calibrated_yaml(tmp_path):
    rtk_csv = _write_rtk(tmp_path)
    status_root = _write_status_day(tmp_path / "status")
    offset_dir = _offset_dir(tmp_path)
    source, _ = _source(tmp_path)

    code = rc.main([
        "run_calibration.py", source, "--csv", rtk_csv, "--status-root", status_root,
        "--offset-dir", offset_dir,
    ])

    assert code == 0
    out_path = rc.calibrated_yaml_path(source)
    row = yaml.safe_load(open(out_path))["1"]
    assert row["status_Z"] == {"7": "HIGH"} and row["toffset"] == {"7": 5.0}
