"""``loop.py`` 的命令构造、产物命名与 dry-run 副作用。

``loop.py`` 没有独立测试目录（仓库根的 ``/tests/`` 被 .gitignore 忽略），所以这些
测试随 ``calibration/tests`` 一起跑：它们钉住的正是 loop 交给标定编排脚本与 main 的 argv。
"""

from __future__ import annotations

import datetime
import os
import sys

import loop


def _flag_value(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def test_readheader_command_per_reader():
    trigger = loop.make_readheader_command("a/Trigger_x.root", "2026/08/28", "OUT")
    assert trigger[1] == "readroot/read_header.py"
    assert "--with-signal" not in trigger and "--max-events" not in trigger

    coreas = loop.make_readheader_command(
        "a/adc_0.root", "coreas", "OUT", reader="coreas", max_events=2,
        with_signal=True, left=1, right=9, channel="XY", max_radius=100.0,
    )
    assert coreas[1] == "readroot/read_coreas.py"
    assert "--with-signal" in coreas
    assert _flag_value(coreas, "--max-events") == "2"
    assert _flag_value(coreas, "--max-radius") == "100.0"
    assert _flag_value(coreas, "--left") == "1"
    assert _flag_value(coreas, "--right") == "9"
    assert _flag_value(coreas, "--channel") == "XY"

    starshape = loop.make_readheader_command(
        "a/x.root", "starshape", "OUT", reader="starshape", max_events=2,
        with_signal=True, max_radius=100.0,
    )
    assert starshape[1] == "readroot/read_starshape.py"
    assert "--left" not in starshape and "--right" not in starshape
    assert "--max-radius" not in starshape
    assert _flag_value(starshape, "--channel") == "XY"


def test_matching_yaml_path_adds_channel_suffix_for_every_reader(tmp_path):
    """``--with-signal`` 时三个 reader 都写 ``<stem>_<channel>.yaml``。"""
    plain = loop.matching_yaml_path("a/Trigger_x.root", "2026/08/28", str(tmp_path))
    assert plain == str(tmp_path / "2026/08/28" / "Trigger_x.yaml")

    for reader_date, stem in (("2026/08/28", "Trigger_x"), ("coreas", "adc_0"),
                              ("starshape", "Stshp_1")):
        path = loop.matching_yaml_path(
            f"a/{stem}.root", reader_date, str(tmp_path), with_signal=True, channel="F"
        )
        assert path == str(tmp_path / reader_date / f"{stem}_F.yaml")


def test_calibration_command_single_orchestrator_with_flags():
    source = "OUT/2026/08/28/Trigger_x.yaml"
    cmd = loop.make_calibration_command(source)
    assert cmd[1] == "calibration/run_calibration.py" and cmd[2] == source
    assert _flag_value(cmd, "--output") == "OUT/2026/08/28/Trigger_x_calibrated.yaml"
    assert "--skip-position" not in cmd
    assert "--skip-time-calibration" not in cmd
    assert "--offset-csv" not in cmd
    assert "rtk_positions.py" not in " ".join(cmd)
    assert "time_calibration.py" not in " ".join(cmd)

    flagged = loop.make_calibration_command(
        source, skip_position=True, skip_time_calibration=True, offset_csv="fixed.csv"
    )
    assert "--skip-position" in flagged and "--skip-time-calibration" in flagged
    assert _flag_value(flagged, "--offset-csv") == "fixed.csv"
    assert _flag_value(flagged, "--output").endswith("_calibrated.yaml")


def _task(tmp_path, **overrides):
    base = dict(
        file_path=str(tmp_path / "Trigger_x.root"),
        date="2026/08/28",
        out_dir_base=str(tmp_path / "out"),
        do_run=True,
        skip_read=True,
        only_read=False,
        with_signal=False,
        left=0,
        right=512,
        channel="XY",
        skip_matching=True,
        skip_fingerprint=True,
        force_recompute=False,
        reader="trigger",
        min_detectors=5,
        max_events=0,
        skip_footprint=True,
        skip_ringcut=True,
    )
    base.update(overrides)
    return loop.TaskSpec(**base)


def test_process_date_feeds_calibrated_yaml_to_main(tmp_path, monkeypatch):
    commands = []
    main_inputs = []

    def fake_run_stage(cmd, file_path, *, do_run, fatal, level="error", note=""):
        commands.append(cmd)
        if os.path.basename(cmd[1]) == "run_calibration.py":
            out = cmd[cmd.index("--output") + 1]
            os.makedirs(os.path.dirname(out), exist_ok=True)
            open(out, "w").write("{}\n")
        return None

    def fake_main_command(input_yaml, *args, **kwargs):
        main_inputs.append(input_yaml)
        return [sys.executable, "main.py", input_yaml]

    monkeypatch.setattr(loop, "_run_stage", fake_run_stage)
    monkeypatch.setattr(loop, "make_main_command", fake_main_command)

    code = loop.process_date(_task(tmp_path))

    assert code == (str(tmp_path / "Trigger_x.root"), 0)
    cal_cmds = [c for c in commands if os.path.basename(c[1]) == "run_calibration.py"]
    assert len(cal_cmds) == 1
    assert main_inputs and main_inputs[0].endswith("Trigger_x_calibrated.yaml")


def test_process_date_falls_back_when_calibration_produces_nothing(tmp_path, monkeypatch):
    commands, main_inputs = [], []

    def fake_run_stage(cmd, file_path, *, do_run, fatal, level="error", note=""):
        commands.append(cmd)
        return None                                   # 不产出 calibrated.yaml

    def fake_main_command(input_yaml, *args, **kwargs):
        main_inputs.append(input_yaml)
        return [sys.executable, "main.py", input_yaml]

    monkeypatch.setattr(loop, "_run_stage", fake_run_stage)
    monkeypatch.setattr(loop, "make_main_command", fake_main_command)

    loop.process_date(_task(tmp_path, offset_csv="fixed.csv", skip_position=True))

    cal_cmd = commands[0]
    assert os.path.basename(cal_cmd[1]) == "run_calibration.py"
    assert "--skip-position" in cal_cmd and _flag_value(cal_cmd, "--offset-csv") == "fixed.csv"
    assert main_inputs[0].endswith("Trigger_x.yaml") and "calibrated" not in main_inputs[0]


def test_process_date_skips_calibration_for_sim_readers(tmp_path, monkeypatch):
    commands, main_inputs = [], []

    def fake_run_stage(cmd, file_path, *, do_run, fatal, level="error", note=""):
        commands.append(cmd)
        return None

    def fake_main_command(input_yaml, *args, **kwargs):
        main_inputs.append(input_yaml)
        return [sys.executable, "main.py", input_yaml]

    monkeypatch.setattr(loop, "_run_stage", fake_run_stage)
    monkeypatch.setattr(loop, "make_main_command", fake_main_command)

    loop.process_date(_task(tmp_path, reader="coreas", date="coreas"))

    assert not any(os.path.basename(c[1]) == "run_calibration.py" for c in commands)
    assert main_inputs[0].endswith("Trigger_x.yaml")


def test_main_command_args():
    cmd = loop.make_main_command(
        "OUT/x_toffset.yaml", "x", skip_matching=True, skip_ringcut=True, min_detectors=4
    )
    assert cmd[1] == "main.py" and cmd[2] == "OUT/x_toffset.yaml"
    assert _flag_value(cmd, "--fig_name") == "x"
    assert "--skip-matching" in cmd and "--skip-ringcut" in cmd
    assert _flag_value(cmd, "--min-detectors") == "4"


def _trigger_args(tmp_path, **overrides):
    argv = ["2026-08-28T00:00:00", "2026-08-29T23:59:59",
            "--base-path", str(tmp_path), "--out-dir-base", str(tmp_path / "out")]
    args = loop.build_arg_parser().parse_args(argv)
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def _make_trigger_run(tmp_path, days=("2026/08/28", "2026/08/29")):
    for day in days:
        (tmp_path / day).mkdir(parents=True)
        stamp = day.replace("/", "")
        (tmp_path / day / f"Trigger_{stamp}000000_a.root").write_text("", encoding="utf-8")


def test_dry_run_does_not_touch_the_output_tree(tmp_path):
    _make_trigger_run(tmp_path)
    args = _trigger_args(tmp_path)

    tasks = loop.build_tasks(
        datetime.datetime(2026, 8, 28), datetime.datetime(2026, 8, 29, 23, 59, 59), args
    )

    assert len(tasks) == 2
    assert not (tmp_path / "out").exists()


def test_limit_stops_the_date_scan(tmp_path):
    _make_trigger_run(tmp_path, days=("2026/08/28", "2026/08/29", "2026/08/30"))
    args = _trigger_args(tmp_path)

    tasks = loop.build_tasks(
        datetime.datetime(2026, 8, 28), datetime.datetime(2026, 8, 30, 23, 59, 59), args,
        limit=1,
    )

    assert len(tasks) == 1
    assert not (tmp_path / "out").exists()
