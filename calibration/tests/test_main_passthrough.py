"""``main.py`` 透传额外字段: ``status_X/Y/Z`` 与 ``toffset`` 进入 ``_PWM.yaml``/``_SWM.yaml``。"""

from __future__ import annotations

import numpy as np
import yaml

import main


def _synthetic_payload():
    pos = {
        str(i + 1): {"x": float(10 * (i % 2)), "y": float(10 * (i // 2)), "z": 30.0}
        for i in range(5)
    }
    u = np.array([0.1, 0.2, -0.97])
    u /= np.linalg.norm(u)
    c = 0.299792458
    time = {
        du: int(round(1000.0 + np.dot([p["x"], p["y"], p["z"]], u) / c))
        for du, p in pos.items()
    }
    du_ids = list(pos)
    return {
        "datetime": "2026-09-05T08:40:00",
        "event_number": 1,
        "run_number": 1,
        "index": 0,
        "gps_time": 1788590000.0,
        "file": "Trigger_x.root",
        "du_id": du_ids,
        "time": time,
        "du_xyz": pos,
        "status_X": {d: "OK" for d in du_ids},
        "status_Y": {d: "LOW" for d in du_ids},
        "status_Z": {d: "HIGH" for d in du_ids},
        "toffset": {d: 5.0 for d in du_ids},
    }


def test_main_carries_status_and_toffset_to_pwm_and_swm(tmp_path):
    source = tmp_path / "Trigger_x.yaml"
    yaml.safe_dump({"1": _synthetic_payload()}, open(source, "w"), sort_keys=False)

    code = main.main(
        str(source), "t", False,
        skip_matching=True, skip_fingerprint=True, skip_footprint=True, skip_ringcut=True,
    )

    assert code == 0
    for stage in ("PWM", "SWM"):
        out = yaml.safe_load(open(tmp_path / f"Trigger_x_{stage}.yaml"))["1"]
        assert out["status_X"] == {d: "OK" for d in out["du_id"]}
        assert out["status_Y"] == {d: "LOW" for d in out["du_id"]}
        assert out["status_Z"] == {d: "HIGH" for d in out["du_id"]}
        assert out["toffset"] == {d: 5.0 for d in out["du_id"]}
        assert "status_xy" not in out and "status_xyz" not in out
