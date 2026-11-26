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


# --- SWF 发射时刻: 历元(invariance) -----------------------------------------

def _epoch_case(per_antenna_n_value=None):
    """合成一批可用事例：已知源点 + 逐天线折射率, 到达时间带 20 ms 历元。"""
    rng = np.random.default_rng(13)
    n_ant = 20
    x = rng.uniform(-400, 400, n_ant)
    y = rng.uniform(-600, 600, n_ant)
    z = rng.uniform(1260, 1280, n_ant)
    src = np.array([150.0, -220.0, 9200.0])
    n = rf.effective_refractive_index(src[0], src[1], src[2], x, y, z)
    d = np.linalg.norm(np.stack([x, y, z], axis=1) - src, axis=1)
    # 1 ns 计时噪声: 让 chi2 落在 O(N) 量级, 历元不变性才有可比的基准
    return x, y, z, src, n, d * n / rf.c + rng.normal(0.0, 1e-9, n_ant)


def test_swf_free_t0_recovers_source_and_is_epoch_invariant():
    """free_t0=True: 逐天线 n 下仍能恢复真值, 且整批时间平移不改变结果。"""
    x, y, z, src, _, t0 = _epoch_case()
    t = t0 + 0.02  # 20 ms 绝对历元
    seed = (src + np.array([30.0, 30.0, 300.0]))
    a = rf.SWF_fit(x, y, z, t, *seed, simplex=True, per_antenna_n=True, free_t0=True)
    b = rf.SWF_fit(x, y, z, t + 1.0, *seed, simplex=True, per_antenna_n=True, free_t0=True)

    # 1 ns 噪声 + 平谷几何: 数十米的谷内落点是统计上的正常量级, 只做数量级检查
    assert np.linalg.norm(np.asarray(a[:3]) - src) < 200.0, a[:3]
    # 平谷内极小点位置对初值/收敛路径有米级抖动；历元不变性应体现在 chi2 上
    assert np.allclose(a[:3], b[:3], rtol=0, atol=1.0), (a[:3], b[:3])
    assert a[3] == pytest.approx(b[3], rel=1e-3), (a[3], b[3])


def test_swf_analytic_t0_leaks_epoch_with_per_antenna_n():
    """负对照: 减均值消元 + 逐天线 n 会把历元泄漏进 chi2（单 n 则不会）。"""
    x, y, z, src, _, t0 = _epoch_case()
    # 被禁止的组合（逐天线 + 减均值消元）在构造期会抛 ValueError，
    # 这里构造后直接把开关翻回去，只用来量化泄漏量级
    per = rf.SWF(x, y, z, t0 + 0.02, per_antenna_n=True)
    per.free_t0 = False
    per_far = rf.SWF(x, y, z, t0 + 1.0, per_antenna_n=True)
    per_far.free_t0 = False
    mean = rf.SWF(x, y, z, t0 + 0.02, per_antenna_n=False)
    mean_far = rf.SWF(x, y, z, t0 + 1.0, per_antenna_n=False)

    c_per = per.chi2(*src, 1)
    c_per_far = per_far.chi2(*src, 1)
    assert c_per_far > 100 * max(c_per, 1e-30), (c_per, c_per_far)
    # 单 n 时两历元的 chi2 都应是数值零（差异只来自浮点）
    assert abs(mean.chi2(*src, 1) - mean_far.chi2(*src, 1)) < 1e-6


def test_swf_per_antenna_requires_free_t0():
    """逐天线折射率必须配自由发射时刻：显式 free_t0=False 要被拒绝。"""
    x = np.array([0.0, 100.0])
    y = np.array([0.0, 0.0])
    z = np.array([1300.0, 1300.0])
    t = np.array([0.0, 1e-7])

    with pytest.raises(ValueError):
        rf.SWF(x, y, z, t, per_antenna_n=True, free_t0=False)
    with pytest.raises(ValueError):
        rf.SWF_fit(x, y, z, t, 0.0, 0.0, 8000.0, per_antenna_n=True, free_t0=False)

    # 逐天线不指定时自动开；平均折射率默认关
    assert rf.SWF(x, y, z, t, per_antenna_n=True).free_t0 is True
    assert rf.SWF(x, y, z, t, per_antenna_n=False).free_t0 is False


# --- ADF: 切伦科夫角 ---

def _ring_case(n=40, radius=700.0, wc=0.0209):
    """合成一个以源点为中心的切伦科夫环，返回天线坐标与幅度。"""
    rng = np.random.default_rng(17)
    r = radius * np.sqrt(rng.uniform(0.0, 1.0, n))
    ang = rng.uniform(0.0, 2 * np.pi, n)
    x, y = r * np.cos(ang), r * np.sin(ang)
    z = np.full(n, 1300.0)
    xs, ys, zs = 150.0, -220.0, 7000.0
    d = np.sqrt((x - xs) ** 2 + (y - ys) ** 2 + (z - zs) ** 2)
    axis = np.array([0.0, 0.0, -1.0])
    omega = np.arccos(np.clip((-(x - xs) * axis[0] - (y - ys) * axis[1] - (z - zs) * axis[2]) / d, -1, 1))
    p = 1.0 / (1 + 4 * (((np.tan(omega) / np.tan(wc)) ** 2 - 1) / 1.0) ** 2)
    return x, y, z, p, (xs, ys, zs)


def test_adf_chi2_is_pure_and_does_not_move_wc():
    """目标函数不再改 self.wc：两次调用逐位相同，属性在调用前后不变。"""
    x, y, z, p, (xs, ys, zs) = _ring_case(n=60)
    adf = rf.ADF(x, y, z, p, xs, ys, zs, 0.0)
    wc_before = float(adf.wc)
    a = adf.chi2(25.0, 0.0, 1.0, 1.0, 0.01, 1)
    b = adf.chi2(25.0, 0.0, 1.0, 1.0, 0.01, 1)
    assert a == b
    assert float(adf.wc) == wc_before
    # 显式传入 wc 覆盖构造值，但同样不改状态
    c = adf.chi2(25.0, 0.0, 1.0, 1.0, 0.01, 1, wc=wc_before * 1.5)
    assert c != a
    assert float(adf.wc) == wc_before


def test_adf_two_stage_never_loses_to_fixed_wc():
    """两段法保证: 自由臂的 chi2 不高于固定臂; 未采纳时按"固定"语义返回。"""
    x, y, z, p, (xs, ys, zs) = _ring_case()
    A0 = float(np.max(p))
    free = rf.ADF_fit(x, y, z, p, xs, ys, zs, 24.5, 0.3, 1.0, A0, 0.0, free_wc=True)
    fixed = rf.ADF_fit(x, y, z, p, xs, ys, zs, 24.5, 0.3, 1.0, A0, 0.0, free_wc=False)

    assert free[4] <= fixed[4] * (1 + 1e-9), (free[4], fixed[4])
    if free[11]:                     # 采纳: wc 有值与误差
        assert np.isfinite(free[10]) and free[10] > 0, free[9:]
    else:                            # 回退: wc 保持初值, 误差按"未拟合"给 NaN
        assert free[9] == pytest.approx(fixed[9], rel=0, abs=1e-15)
        assert np.isnan(free[10])


def test_adf_adopts_free_wc_when_the_rule_says_so(monkeypatch):
    """采纳分支的接线: 规则为真时返回自由臂的解与 hesse 误差, 并标记 wc_fitted。"""
    x, y, z, p, (xs, ys, zs) = _ring_case()
    A0 = float(np.max(p))
    monkeypatch.setattr(rf, "_free_wc_wins", lambda *a, **k: True)
    r = rf.ADF_fit(x, y, z, p, xs, ys, zs, 24.5, 0.3, 1.0, A0, 0.0, free_wc=True)
    assert r[11] is True
    assert np.isfinite(r[9]) and np.isfinite(r[10]) and r[10] > 0, r[9:]


def test_reduced_chi2_per_branch():
    """每条分支各用自己的 dof: chi2/(n_used - n_params)；dof<=0 视为 inf。"""
    assert rf._reduced_chi2(100.0, 96, 4) == pytest.approx(100.0 / 92)
    assert rf._reduced_chi2(100.0, 96, 5) == pytest.approx(100.0 / 91)
    assert rf._reduced_chi2(100.0, 4, 4) == float("inf")


def test_free_wc_wins_rule():
    """两个分支的 reduced chi2 比较: 严格更小才采纳, 相等/更差/NaN 都回退。"""
    assert rf._free_wc_wins(1.10, 1.05) is True
    assert rf._free_wc_wins(1.05, 1.05) is False          # 相等 -> 回退
    assert rf._free_wc_wins(1.05, 1.10) is False
    assert rf._free_wc_wins(float("nan"), 1.0) is False
    assert rf._free_wc_wins(1.0, float("inf")) is False

    # 同一 n 下: 原始 chi2 相同但自由臂多占一个自由度 -> 它的 reduced chi2 更大 -> 回退
    n = 96
    red_f = rf._reduced_chi2(100.0, n, 4)
    red_g = rf._reduced_chi2(100.0, n, 5)
    assert rf._free_wc_wins(red_f, red_g) is False
    # 同一 n 下自由臂 chi2 要降 ~2% 才赚得回那 1 个自由度
    red_g2 = rf._reduced_chi2(100.0 * 0.98, n, 5)
    assert rf._free_wc_wins(red_f, red_g2) is True


def test_direction_tuple_reports_whether_wc_was_fitted():
    """20 元组带 wc_fitted 属性, 且 wc 与它的语义一致（拟合值 vs 初值）。"""
    x, y, z, p, (xs, ys, zs) = _ring_case()
    t = np.sqrt((x - xs) ** 2 + (y - ys) ** 2 + (z - zs) ** 2) / rf.c
    wc_init = float(rf.ADF(x, y, z, p, xs, ys, zs, 0.0).wc)
    res = rf.recons_direction_swf_adf(x, y, z, t, p, (24.0, 0.0, 1.0), 0.0)

    assert hasattr(res, "wc_fitted")
    if res.wc_fitted:
        assert np.isfinite(res[12])
    else:
        # 事件内的掩码/几何有微小差别, 初值只要求同量级一致
        assert abs(res[12] - wc_init) < 0.01 * wc_init, (res[12], wc_init)
    # 默认构造的元组按"未拟合"处理
    assert rf.DirectionTuple(tuple(range(20))).wc_fitted is False


def test_adf_real_geometry_wc_is_not_identifiable():
    """记录性测试：DC2 真实布局上 wc 不可辨识（拟合不动、valid=False）。

    这不是缺陷断言，而是把"该几何下 wc 停在初值"的实测固化下来；若将来几何/模型
    变化让它变得可辨识，这条会失败并提醒更新结论。
    """
    from find_event.io import load_data_from_file
    pos = load_data_from_file("position/du_coords_CoreasDC2.txt")
    ids = [0, 1, 2, 3, 5, 6, 11, 13, 19, 21]
    xyz = np.array([pos[i] for i in ids])
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    src = (300.0, -200.0, 7000.0)
    d = np.sqrt((x - src[0]) ** 2 + (y - src[1]) ** 2 + (z - src[2]) ** 2)
    axis = np.array([np.sin(np.deg2rad(26)), 0.0, -np.cos(np.deg2rad(26))])
    omega = np.arccos(np.clip(((src[0] - x) * axis[0] + (src[1] - y) * axis[1] + (src[2] - z) * axis[2]) / d, -1, 1))
    wc0 = float(rf.ADF(x, y, z, np.ones_like(d), *src, 0.0).wc)
    # 该几何下最近视角远大于 wc0 -> wc 不进入 χ² 的形状
    assert np.degrees(omega.min()) > 2 * np.degrees(wc0)
