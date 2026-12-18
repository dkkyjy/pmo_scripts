"""``calibration/du_status.py``: 按日表把 X/Y/Z 三通道状态记录进 YAML。

用合成日表钉住: UTC 小时定位、只记 X/Y/Z 三通道 (不输出聚合列)、缺 DU/缺小时记
UNKNOWN、缺当天文件记 UNKNOWN、原有字段不被改动、YAML 往返与 CLI。
"""

from __future__ import annotations

import datetime

import pytest
import yaml

from calibration import du_status as ds

_HEADER = "date,du,hour,state_X,state_Y,state_Z,state_xy,state_xyz\n"


def _write_day(root, day, rows):
    """``day`` = '20260303'; rows = [(du, hour, x, y, z, xy, xyz), ...]."""
    directory = root / day[:4] / day[4:6] / day[6:8]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "du_status_hourly.csv"
    path.write_text(_HEADER + "".join(
        f"{day},{du},{hour},{x},{y},{z},{xy},{xyz}\n"
        for du, hour, x, y, z, xy, xyz in rows
    ))
    return str(path)


def _day_rows():
    """101 全 OK; 102 在 hour 5: X=OK, Y=OK, Z=DEAD, xy=OK, xyz=DEAD;
    103: X=LOW, Y=OK, Z=HIGH, xy=LOW, xyz=HIGH; 104 hour 23 全 NO_DATA。"""
    rows = []
    for hour in range(24):
        rows.append((101, hour, "OK", "OK", "OK", "OK", "OK"))
        if hour == 5:
            rows.append((102, hour, "OK", "OK", "DEAD", "OK", "DEAD"))
        else:
            rows.append((102, hour, "OK", "OK", "OK", "OK", "OK"))
        rows.append((103, hour, "LOW", "OK", "HIGH", "LOW", "HIGH"))
        if hour == 23:
            rows.append((104, hour, "NO_DATA", "NO_DATA", "NO_DATA", "NO_DATA", "NO_DATA"))
        else:
            rows.append((104, hour, "OK", "OK", "OK", "OK", "OK"))
    return rows


@pytest.fixture()
def status_root(tmp_path):
    _write_day(tmp_path, "20260303", _day_rows())
    return str(tmp_path)


def _payload(moment="2026-03-03T05:20:00", du_ids=("101", "102", "103", "999")):
    return {
        "datetime": moment,
        "event_number": 7,
        "du_id": list(du_ids),
        "time": {du: 1000 for du in du_ids},
        "du_xyz": {du: [1.0, 2.0, 3.0] for du in du_ids},
        "truth": {"energy_primary": 1e17},
    }


def test_records_each_channel_only(status_root):
    out = ds.record_payload(_payload(), status_root=status_root)
    assert out["status_X"] == {"101": "OK", "102": "OK", "103": "LOW", "999": "UNKNOWN"}
    assert out["status_Y"] == {"101": "OK", "102": "OK", "103": "OK", "999": "UNKNOWN"}
    assert out["status_Z"] == {"101": "OK", "102": "DEAD", "103": "HIGH", "999": "UNKNOWN"}
    assert "status_xy" not in out and "status_xyz" not in out
    assert sorted(f for f in out if f.startswith("status_")) == [
        "status_X", "status_Y", "status_Z"
    ]


def test_keeps_existing_fields_and_does_not_mutate_input(status_root):
    payload = _payload()
    out = ds.record_payload(payload, status_root=status_root)
    assert out is not payload
    assert not any(f.startswith("status_") for f in payload)
    for field in ("datetime", "event_number", "du_id", "time", "du_xyz", "truth"):
        assert out[field] == payload[field]
    for field in ("status_X", "status_Y", "status_Z"):
        assert list(out[field]) == payload["du_id"]        # 键顺序跟 du_id


def test_hour_and_day_boundaries(status_root):
    # 102 只在 20260303 hour 5 是 DEAD(xyz)
    assert ds.record_payload(_payload("2026-03-03T04:59:59", ["102"]),
                             status_root=status_root)["status_Z"] == {"102": "OK"}
    out = ds.record_payload(_payload("2026-03-03T05:59:59", ["102"]), status_root=status_root)
    assert out["status_Z"] == {"102": "DEAD"}
    assert out["status_X"] == {"102": "OK"} and out["status_Y"] == {"102": "OK"}
    assert ds.record_payload(_payload("2026-03-03T23:00:00", ["104"]),
                             status_root=status_root)["status_Z"] == {"104": "NO_DATA"}


def test_missing_day_file_records_unknown(status_root):
    out = ds.record_payload(_payload("2026-03-04T05:20:00", ["101", "102"]),
                            status_root=status_root)
    for field in ("status_X", "status_Y", "status_Z"):
        assert out[field] == {"101": "UNKNOWN", "102": "UNKNOWN"}


def test_missing_datetime_raises(status_root):
    with pytest.raises(ValueError, match="datetime"):
        ds.record_payload({"du_id": ["101"]}, status_root=status_root)


def test_parse_datetime_forms():
    assert ds.parse_datetime("2026-03-03T05:00:00").hour == 5
    assert ds.parse_datetime("2026-03-03 05:00:00").hour == 5
    assert ds.parse_datetime(datetime.datetime(2026, 3, 3, 5)).hour == 5


def test_annotate_yaml_roundtrip(tmp_path, status_root):
    source = tmp_path / "evt.yaml"
    yaml.safe_dump({"0": _payload()}, open(source, "w"), sort_keys=False)

    out = ds.annotate_yaml(str(source), status_root=status_root)

    assert out == str(tmp_path / "evt_dustatus.yaml")
    row = yaml.safe_load(open(out))["0"]
    assert row["status_X"]["103"] == "LOW" and row["status_Y"]["103"] == "OK"
    assert row["status_Z"]["103"] == "HIGH" and row["status_Z"]["102"] == "DEAD"
    assert row["status_Z"]["999"] == "UNKNOWN"
    assert "status_xy" not in row and "status_xyz" not in row
    assert row["du_id"] == ["101", "102", "103", "999"]
    assert row["time"] == {"101": 1000, "102": 1000, "103": 1000, "999": 1000}


def test_cli_status_root(tmp_path, status_root):
    source = tmp_path / "evt.yaml"
    yaml.safe_dump({"0": _payload()}, open(source, "w"), sort_keys=False)
    out = tmp_path / "out.yaml"

    assert ds.main(["du_status.py", str(source), "-o", str(out), "--status-root", status_root]) == 0

    row = yaml.safe_load(open(out))["0"]
    assert row["status_Z"]["102"] == "DEAD"
    assert row["status_Y"]["102"] == "OK"
    assert "status_xyz" not in row


def test_default_root_is_local_du_status_hourly():
    assert ds.DEFAULT_STATUS_ROOT.endswith("calibration/du_status_hourly")
