"""``loop.py`` 的命令构造、产物命名与 dry-run 副作用。

``loop.py`` 没有独立测试目录（仓库根的 ``/tests/`` 被 .gitignore 忽略），所以这些
测试随 ``calibration/tests`` 一起跑：它们钉住的正是 loop 交给两个标定脚本的 argv。
"""

from __future__ import annotations

import datetime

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


def test_stage_outputs_come_from_the_shared_helpers():
    source = "OUT/2026/08/28/Trigger_x.yaml"
    position = loop.make_position_command(source)
    assert position[1] == "calibration/rtk_positions.py"
    assert _flag_value(position, "--output") == loop.position_yaml_path(source)

    position_yaml = loop.position_yaml_path(source)
    calibration = loop.make_time_calibration_command(position_yaml)
    assert calibration[1] == "calibration/time_calibration.py"
    assert _flag_value(calibration, "--output") == loop.time_calibrated_path(position_yaml)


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
