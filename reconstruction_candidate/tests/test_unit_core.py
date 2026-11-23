"""纯函数与文件解析层的单元测试（不依赖 ROOT 数据、不写盘）。"""

import os

import numpy as np
import pytest

import reconstruction_common as common
import reconstruction_io as rio
import reconstruction_direction as rf


# --- 统计与时间 -------------------------------------------------------------

def test_sigma_is_zero_at_zero_dchi2_and_monotone():
    assert rf.sigma(0.0, 1) == pytest.approx(0.0, abs=1e-9)
    s = [rf.sigma(x, 1) for x in (1.0, 4.0, 9.0)]
    assert all(np.isfinite(s)) and s[0] < s[1] < s[2], s


def test_gps_to_lst_is_deterministic_and_in_range():
    gps = 1.5e9
    a = common.gps_to_lst(gps)
    b = common.gps_to_lst(gps)
    assert a == b
    lst = float(np.ravel(a)[0])
    assert 0.0 <= lst < 24.0, lst
    # 一整天后 LST 基本相同；恒星日 vs 太阳日差约 86400/365.25 s = 0.0657 h
    assert abs(float(np.ravel(common.gps_to_lst(gps + 86400.0))[0]) - lst) == pytest.approx(0.0657, abs=5e-3)


def test_synthesize_gps_times_is_monotone_and_sized(tmp_path):
    root = tmp_path / "sim_Dunhuang_20170331_220000_RUN1_CD_test" / "adc_0-9_L1_0000.root"
    root.parent.mkdir(parents=True)
    root.write_text("x")
    # 返回扁平三元组 (year, hhmmss, unix) 每个 DU 一组
    out = np.asarray(rio._synthesize_gps_times(str(root), 3, 4))
    assert out.size == 3 * 4, out
    assert out[0] == 20170331 and out[1] == 220000
    assert np.all(out[2::3] == out[2])


# --- 几何 -------------------------------------------------------------------

def test_rotation_matrix_is_orthonormal():
    for theta, phi in ((0.0, 0.0), (25.0, 40.0), (80.0, 300.0)):
        r = np.asarray(common.rotation_m(np.radians(theta), np.radians(phi)))
        assert r.shape == (3, 3)
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-9), (theta, phi)
        assert np.isclose(np.linalg.det(r), 1.0, atol=1e-9), (theta, phi)


# --- 位置表解析 -------------------------------------------------------------

def test_read_du_position_table_comma_and_space(tmp_path):
    comma = tmp_path / "du_coords.txt"
    comma.write_text("0, 0.0, 0.0, 0.0\n1, -501.4150, 286.2280, 4.9852\n")
    a = np.asarray(rio._read_du_position_table(str(comma)))
    assert a.shape == (2, 4)
    assert a[1, 1] == pytest.approx(-501.4150)

    space = tmp_path / "gp65.txt"
    space.write_text("0 0.0 0.0 0.0\n1 10.0 20.0 30.0\n")
    b = np.asarray(rio._read_du_position_table(str(space)))
    assert b.shape == (2, 4)
    assert b[1, 3] == pytest.approx(30.0)


def test_read_xyz_coordinates_without_rotation(tmp_path, monkeypatch):
    table = tmp_path / "du_coords.txt"
    table.write_text("7, 11.0, 22.0, 33.0\n8, 44.0, 55.0, 66.0\n")
    x, y, z, rotated, all_rotated = rio.read_xyz_coordinates(str(table), [7, 8], rotate=False)
    assert (list(x), list(y), list(z)) == ([11.0, 44.0], [22.0, 55.0], [33.0, 66.0])
    # rotate=False 时"旋转后"与原文一致
    assert np.allclose(np.asarray(rotated)[:, 0], x)
    assert np.allclose(np.asarray(all_rotated)[:, 0], x)


# --- 驱动脚本的纯工具 -------------------------------------------------------

def test_driver_safe_helpers():
    import run_parallel_reconstruction_fixed as d

    assert d._safe(np.float64(1.5)) == 1.5
    assert d._safe(np.nan) is None
    assert d._safe(None) is None
    assert d._safe_list(np.array([1.0, np.nan])) == [1.0, None]
    assert d._safe_int_list(np.array([3.0, 4.0])) == [3, 4]


def test_driver_extract_date_from_filename():
    import run_parallel_reconstruction_fixed as d

    assert d._extract_date_from_filename("Trigger_20250101_120000.root") == ("2025", "01", "01")
    with pytest.raises(ValueError):
        d._extract_date_from_filename("no_date.root")


# --- SWF 有效折射率 ---------------------------------------------------------

def test_effective_refractive_index_matches_aires_scalar():
    """向量化版本必须与 AIRES 标量函数逐个一致（含两条分支）。"""
    rng = np.random.default_rng(3)
    xs, ys = 120.0, -80.0
    zs = 3500.0
    x = rng.uniform(-400, 400, 12)
    y = rng.uniform(-400, 400, 12)
    z = rng.uniform(1290, 1310, 12)

    got = rf.effective_refractive_index(xs, ys, zs, x, y, z)
    want = np.array(
        [
            rf.aires.GetZHSEffectiveRefractionIndex(xs, ys, zs, xi, yi, zi)
            for xi, yi, zi in zip(x, y, z)
        ]
    )
    assert np.allclose(got, want, rtol=0, atol=1e-12), (got - want)

    # modr < 1000 的近距离分支
    got_near = rf.effective_refractive_index(10.0, 5.0, 3000.0, x, y, z)
    want_near = np.array(
        [
            rf.aires.GetZHSEffectiveRefractionIndex(10.0, 5.0, 3000.0, xi, yi, zi)
            for xi, yi, zi in zip(x, y, z)
        ]
    )
    assert np.allclose(got_near, want_near, rtol=0, atol=1e-12), (got_near - want_near)


def test_swf_per_antenna_matches_mean_when_n_is_constant(monkeypatch):
    """折射率处处相同时，逐天线与平均值必须给出同一个 chi2（对照组）。"""
    monkeypatch.setattr(
        rf, "effective_refractive_index", lambda xs, ys, zs, x, y, z: np.full(np.size(x), 1.0003)
    )
    monkeypatch.setattr(
        rf.aires, "GetZHSEffectiveRefractionIndex", lambda *a, **k: 1.0003
    )
    rng = np.random.default_rng(7)
    x = rng.uniform(-300, 300, 12)
    y = rng.uniform(-300, 300, 12)
    z = np.full(12, 1300.0)
    t = (np.hypot(x - 40.0, y + 25.0) / rf.c) * 1.0003

    mean_model = rf.SWF(x, y, z, t, per_antenna_n=False)
    per_model = rf.SWF(x, y, z, t, per_antenna_n=True)

    assert per_model.chi2(40.0, -25.0, 2500.0, 1) == pytest.approx(
        mean_model.chi2(40.0, -25.0, 2500.0, 1), rel=1e-12
    )


def test_swf_per_antenna_changes_chi2_when_n_varies(monkeypatch):
    """天线间折射率不同时，两种做法的 chi2 必须不同（防止空改动被当成实现）。"""
    monkeypatch.setattr(
        rf,
        "effective_refractive_index",
        lambda xs, ys, zs, x, y, z: 1.0003 + 1e-6 * np.asarray(x, dtype=float).ravel(),
    )
    monkeypatch.setattr(
        rf.aires, "GetZHSEffectiveRefractionIndex", lambda *a, **k: 1.0003
    )
    rng = np.random.default_rng(11)
    x = rng.uniform(-300, 300, 12)
    y = rng.uniform(-300, 300, 12)
    z = np.full(12, 1300.0)
    t = np.hypot(x - 40.0, y + 25.0) / rf.c

    mean_model = rf.SWF(x, y, z, t, per_antenna_n=False)
    per_model = rf.SWF(x, y, z, t, per_antenna_n=True)

    assert per_model.chi2(40.0, -25.0, 2500.0, 1) != pytest.approx(
        mean_model.chi2(40.0, -25.0, 2500.0, 1), rel=1e-9
    )
