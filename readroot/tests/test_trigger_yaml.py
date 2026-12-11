"""Trigger (`teventadc`) → ``read_header`` → YAML: field-by-field check against ROOT.

The reader is exercised as a subprocess (its real CLI) and the produced YAML is
compared with the same tree the reader selects (`find_event_tree_key`), so a
schema drift in either direction fails here.

Needs a real trigger file. Point ``PYTEST_TRIGGER_ROOT`` at one, or leave it unset
to use the workspace sample under ``../tools/20250711/Trigger_*.root``; the test
skips when neither exists.

Documented limitation pinned below: ``time`` is ``{du_id: ns}``, so an event whose
``teventadc`` rows repeat a ``du_id`` (retriggers) collapses to the last row's
value. 52/230 events of the sample file do this.
"""

from __future__ import annotations

import collections
import glob
import os
import subprocess
import sys

import numpy as np
import pytest
import uproot
import yaml

from readroot.common import find_event_tree_key

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_FIELDS = ("run_number", "event_number", "du_id", "gps_time", "du_nanoseconds",
           "gps_lat", "gps_long", "gps_alt")


def _trigger_root() -> str | None:
    explicit = os.environ.get("PYTEST_TRIGGER_ROOT")
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    hits = sorted(glob.glob(os.path.join(_REPO_ROOT, "..", "tools", "20250711", "Trigger_*.root")))
    return hits[0] if hits else None


ROOT_PATH = _trigger_root()
pytestmark = pytest.mark.skipif(ROOT_PATH is None, reason="no trigger ROOT sample (set PYTEST_TRIGGER_ROOT)")


def _date_from_name(path: str) -> str:
    """``Trigger_20260828034708_RUN…`` -> ``2026/08/28``; 与 loop.py 的命名约定一致。"""
    parts = os.path.basename(path).split("_")
    stamp = parts[1] if len(parts) > 1 else ""
    if len(stamp) >= 8 and stamp[:8].isdigit():
        return f"{stamp[:4]}/{stamp[4:6]}/{stamp[6:8]}"
    return "1970/01/01"


def _read_yaml(tmp_path) -> tuple[dict, str]:
    out_dir = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, "-m", "readroot.read_header", ROOT_PATH,
         "--date", _date_from_name(ROOT_PATH), "--out_dir_base", str(out_dir)],
        cwd=_REPO_ROOT, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    files = sorted(out_dir.rglob("*.yaml"))
    assert len(files) == 1, files
    return yaml.safe_load(files[0].read_text()), os.path.basename(ROOT_PATH)


def _root_arrays():
    root_file = uproot.open(ROOT_PATH)
    key, kind = find_event_tree_key(list(root_file.keys()), ROOT_PATH)
    assert kind == "teventadc", kind
    return root_file[key].arrays(_FIELDS, library="np")


def test_yaml_matches_root_event_by_event(tmp_path):
    data, file_base = _read_yaml(tmp_path)
    arrays = _root_arrays()
    n_entries = len(arrays["event_number"])

    assert len(data) == n_entries, (len(data), n_entries)

    for index in range(n_entries):
        event = int(arrays["event_number"][index])
        payload = data[str(event)]
        root_ids = [int(v) for v in np.atleast_1d(arrays["du_id"][index])]

        assert payload["run_number"] == int(arrays["run_number"][index])
        assert payload["gps_time"] == int(np.atleast_1d(arrays["gps_time"][index])[2])
        assert payload["index"] == index
        assert payload["file"] == file_base
        assert payload["datetime"].count("T") == 1
        # du_id 列表保留原始行序（含重复行），只要求逐项相同、无丢失
        assert [int(v) for v in payload["du_id"]] == root_ids


def test_time_map_is_last_row_per_du(tmp_path):
    """``time`` = ``{du: ns}``，逐事件等于该 DU 在本事件里的最后一次出现值。"""
    data, _ = _read_yaml(tmp_path)
    arrays = _root_arrays()

    for index in range(len(arrays["event_number"])):
        event = int(arrays["event_number"][index])
        payload = data[str(event)]
        root_ids = [int(v) for v in np.atleast_1d(arrays["du_id"][index])]
        root_ns = [int(v) for v in np.atleast_1d(arrays["du_nanoseconds"][index])]
        last = {du: ns for du, ns in zip(root_ids, root_ns)}
        assert len(payload["time"]) == len(last)
        for du, ns in last.items():
            assert int(payload["time"][str(du)]) == ns, (event, du)


def _write_synthetic_trigger(path, with_gps: bool) -> None:
    """最小 teventadc：一个事件里 DU 5 出现两次（retrigger），DU 7 一次。"""
    import awkward as ak

    branches = {
        "run_number": np.array([7], dtype=np.int32),
        "event_number": np.array([42], dtype=np.int32),
        "du_id": ak.Array([[5, 5, 7]]),
        "gps_time": ak.Array([[20260828, 34708, 1787000000]]),
        "du_nanoseconds": ak.Array([[100, 200, 300]]),
    }
    if with_gps:
        branches["gps_lat"] = ak.Array([[40.1, 40.2, 40.3]])
        branches["gps_long"] = ak.Array([[94.1, 94.2, 94.3]])
        branches["gps_alt"] = ak.Array([[1260.0, 1261.0, 1262.0]])
    try:
        with uproot.recreate(path) as handle:
            handle["teventadc"] = branches
    except TypeError as exc:      # pragma: no cover - 旧版 uproot/awkward
        pytest.skip(f"本机 uproot/awkward 写不了 jagged ROOT: {exc}")


def _run_reader(root: str, out_dir) -> dict:
    proc = subprocess.run(
        [sys.executable, "-m", "readroot.read_header", root,
         "--date", "2026/08/28", "--out_dir_base", str(out_dir)],
        cwd=_REPO_ROOT, capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    files = sorted(out_dir.rglob("*.yaml"))
    assert len(files) == 1, files
    return yaml.safe_load(files[0].read_text())


def test_duplicate_du_id_keeps_rows_but_collapses_time(tmp_path):
    """重复 du_id 的语义（真实样本不一定有重复行，这里用合成文件钉住）。"""
    root = str(tmp_path / "Trigger_20260828034708_RUN1_x.root")
    _write_synthetic_trigger(root, with_gps=True)
    payload = _run_reader(root, tmp_path / "out")["42"]

    assert [int(v) for v in payload["du_id"]] == [5, 5, 7]     # 行不丢
    assert {k: int(v) for k, v in payload["time"].items()} == {"5": 200, "7": 300}
    assert payload["du_gps"]["5"] == {"lat": 40.2, "lon": 94.2, "alt": 1261.0}  # 后出现者覆盖


def test_missing_gps_branches_omit_du_gps(tmp_path):
    """没有 gps_* 分支时不该写 du_gps 键（而不是写 null）。"""
    root = str(tmp_path / "Trigger_20260828034708_RUN2_x.root")
    _write_synthetic_trigger(root, with_gps=False)
    payload = _run_reader(root, tmp_path / "out")["42"]

    assert "du_gps" not in payload
    assert {k: int(v) for k, v in payload["time"].items()} == {"5": 200, "7": 300}


def test_du_gps_matches_root_per_du(tmp_path):
    data, _ = _read_yaml(tmp_path)
    arrays = _root_arrays()

    for index in range(len(arrays["event_number"])):
        event = int(arrays["event_number"][index])
        gps = data[str(event)].get("du_gps")
        assert gps, f"event {event} 缺 du_gps"
        root_ids = [int(v) for v in np.atleast_1d(arrays["du_id"][index])]
        lat = np.atleast_1d(arrays["gps_lat"][index])
        lon = np.atleast_1d(arrays["gps_long"][index])
        alt = np.atleast_1d(arrays["gps_alt"][index])
        last = {}
        for slot, du in enumerate(root_ids):
            last[du] = {
                "lat": float(lat[slot]),
                "lon": float(lon[slot]),
                "alt": float(alt[slot]),
            }
        assert set(gps) == {str(du) for du in last}
        for du, value in last.items():
            assert gps[str(du)] == value, (event, du, gps[str(du)], value)
