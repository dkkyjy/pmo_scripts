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


def _read_yaml(tmp_path) -> tuple[dict, str]:
    out_dir = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, "-m", "readroot.read_header", ROOT_PATH,
         "--date", "2025/07/11", "--out_dir_base", str(out_dir)],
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
    """``time`` 是 dict：唯一 du_id 必须逐位相同；重复 du_id 按"后出现者覆盖"折叠。"""
    data, _ = _read_yaml(tmp_path)
    arrays = _root_arrays()

    duplicated = 0
    for index in range(len(arrays["event_number"])):
        event = int(arrays["event_number"][index])
        payload = data[str(event)]
        root_ids = [int(v) for v in np.atleast_1d(arrays["du_id"][index])]
        root_ns = [int(v) for v in np.atleast_1d(arrays["du_nanoseconds"][index])]
        last = {du: ns for du, ns in zip(root_ids, root_ns)}
        if len(last) != len(root_ids):
            duplicated += 1
        assert len(payload["time"]) == len(last)
        for du, ns in last.items():
            assert int(payload["time"][str(du)]) == ns, (event, du)

    # 这个样本里确实存在重复行，否则上面那条"后出现者覆盖"的分支没被覆盖
    assert duplicated > 0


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
            last[du] = [float(lat[slot]), float(lon[slot]), float(alt[slot])]
        assert set(gps) == {str(du) for du in last}
        for du, value in last.items():
            assert gps[str(du)] == value, (event, du, gps[str(du)], value)
