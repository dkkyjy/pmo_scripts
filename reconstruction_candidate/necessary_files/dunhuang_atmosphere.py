#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GP300 重建使用的敦煌大气：密度、折射率、逐 DU 传播时间及 SWF 目标函数。

来源：radiotools/atmosphere/models.py 的 Dunhuang（model=41）。
源码版本：23af58c4d27c2c6f726f12f83107b4ebfbe988f6；核对日期：2026-11-17。
https://github.com/nu-radio/radiotools/blob/23af58c4d27c2c6f726f12f83107b4ebfbe988f6/radiotools/atmosphere/models.py

重要区别：
1. 这是一套公开的敦煌参数，尚未逐项核实为当前 COREAS-AN 批次的生产参数。
2. 海平面折射率采用上述源码 Dunhuang 注释给出的数值，而非 get_n 的通用默认值。
   当前 ROOT 报告里的 refractivity_model_parameters=[1,1,1] 不能确认这个数值。
3. n(h)-1 按密度比例变化；沿源点到各 DU 的直线路径积分，并考虑球形地球高度。
   这里没有计算折射导致的射线弯曲，也不自动修正 GPS/calibration jitter。

单位与坐标：
    位置、海拔：m；时间：s；get_density：g/m^3；get_atmosphere：g/cm^2。
    x、y 为原局部坐标；z 应当已加上 site_altitude，与当前重建代码保持一致。
    高度 h 是海拔，不能用距观测面的相对高度代替；本文件不再自动加 site_altitude。

仅依赖 NumPy。导入方式：import dunhuang_atmosphere as atm
"""

import numpy as np

# -----------------------------------------------------------------------------
# 所有配置集中在这里。获得这批模拟的实际折射率参数后，在这里统一修改。
# -----------------------------------------------------------------------------

default_model = 41
r_e = 6371000.0                         # 地球半径，m；与 radiotools 一致。
h_max = 112829.2                        # 模型大气顶，m。
speed_of_light = 299792458.0            # 真空光速，m/s。
SEA_LEVEL_REFRACTIVE_INDEX = 1.000273455776266
SIMULATION_MATCH_CONFIRMED = False      # 尚未取得本批次原始 DAT/REAS 参数作逐项核对。
SOURCE_COMMIT = '23af58c4d27c2c6f726f12f83107b4ebfbe988f6'

# CORSIKA 五层参数：前四层指数密度，第五层恒定密度；统一换算为 g、m。
_a = 1e4 * np.array([-213.042077, -116.247782, 0.00113274359, 0.000571786955, 0.01128292])
_b = 1e4 * np.array([1258.61938, 1170.17578, 1228.95805, 1228.88998, 1.0])
_c = 1e-2 * np.array([1065331.16, 949496.792, 696242.875, 969256.762, 1.e9])
_layers = np.array([3689.0, 9378.0, 26299.0, 100000.0])

# 先在层界处分段，再做 16 点高斯积分，避免跨越密度层界时出现积分跳动。
_nodes, _weights = np.polynomial.legendre.leggauss(16)


def get_density(h, allow_negative_heights=True, model=default_model):
    """输入海拔 h（m），返回敦煌密度（g/m^3）；乘 1e-3 得 kg/m^3。"""

    if model != 41:
        raise ValueError('本文件只提供敦煌 model=41，请去掉旧的 model=1。')

    h = np.asarray(h, dtype=float)
    if not np.all(np.isfinite(h)):
        raise ValueError('海拔 h 必须是有限数值，单位为 m。')

    layer = np.searchsorted(_layers, h, side='right')
    rho = _b[layer] / _c[layer] * np.exp(-h / _c[layer])
    rho = np.where(layer == 4, _b[4] / _c[4], rho)
    rho = np.where(h >= h_max, 0.0, rho)
    if not allow_negative_heights:
        rho = np.where(h < 0.0, np.nan, rho)

    return float(rho) if rho.ndim == 0 else rho


def get_atmosphere(h, model=default_model):
    """输入海拔 h（m），返回其上方的垂直大气深度（g/cm^2），不是斜深度。"""

    if model != 41:
        raise ValueError('本文件只提供敦煌 model=41。')

    h = np.asarray(h, dtype=float)
    if not np.all(np.isfinite(h)):
        raise ValueError('海拔 h 必须是有限数值。')

    layer = np.searchsorted(_layers, h, side='right')
    depth = _a[layer] + _b[layer] * np.exp(-h / _c[layer])
    depth = np.where(layer == 4, _a[4] - _b[4] * h / _c[4], depth)
    depth = np.where(h >= h_max, 0.0, depth) * 1e-4
    return float(depth) if depth.ndim == 0 else depth


def get_n(h, n0=None, allow_negative_heights=False, model=default_model):
    """局部折射率 n(h)=1+[n(0)-1]*rho(h)/rho(0)，返回 n，不能再加 1。"""

    n0 = SEA_LEVEL_REFRACTIVE_INDEX if n0 is None else float(n0)
    if not np.isfinite(n0) or n0 < 1.0:
        raise ValueError('海平面折射率 n0 必须是大于或等于 1 的有限数值。')

    rho = get_density(h, allow_negative_heights=allow_negative_heights, model=model)
    return 1.0 + (n0 - 1.0) * rho / get_density(0.0, model=model)


def get_local_altitude(pos):
    """局部坐标 (...,3) 转球形地球海拔（m）；pos 的 z 已含参考点海拔。"""

    pos = np.asarray(pos, dtype=float)
    if pos.ndim == 0 or pos.shape[-1] != 3 or not np.all(np.isfinite(pos)):
        raise ValueError('pos 应为有限的 (3,) 或 (...,3) 坐标，单位为 m。')

    x, y, z = np.moveaxis(pos, -1, 0)
    radius = np.sqrt(x*x + y*y + (r_e + z)**2)
    # 等价于 radius-r_e；这个写法避免两个大数相减，且保留负海拔的符号。
    altitude = (x*x + y*y + z*(2.0*r_e + z)) / (radius + r_e)
    return float(altitude) if altitude.ndim == 0 else altitude


def get_effective_refractive_index(source, receiver, n0=None):
    """
    对每条源点→DU 直线路径计算平均折射率 n_eff=积分[n(h) ds]/距离。
    source、receiver 支持 (3,) 或 (...,3)，例如一个源点和 (N_DU,3) 的 DU 坐标。
    返回 n_eff，而非 n_eff-1；两点重合时返回该点的局部折射率。
    """

    source = np.asarray(source, dtype=float)
    receiver = np.asarray(receiver, dtype=float)
    if source.ndim == 0 or receiver.ndim == 0 or source.shape[-1] != 3 or receiver.shape[-1] != 3:
        raise ValueError('source、receiver 的最后一维必须为 xyz 三个坐标。')

    source, receiver = np.broadcast_arrays(source, receiver)
    if not np.all(np.isfinite(source)) or not np.all(np.isfinite(receiver)):
        raise ValueError('源点和 DU 坐标必须是有限数值。')

    output_shape = source.shape[:-1]
    source = source.reshape(-1, 3)
    direction = receiver.reshape(-1, 3) - source
    length2 = np.sum(direction**2, axis=1)
    safe_length2 = np.where(length2 > 0.0, length2, 1.0)

    # 求直线与各个球形大气层界的交点，得到路径参数 u（0 为源点，1 为 DU）。
    earth_source = source + np.array([0.0, 0.0, r_e])
    dot = np.sum(earth_source * direction, axis=1)[:, None]
    levels = np.append(_layers, h_max)[None, :]
    radial_offset = np.sum(source[:, :2]**2, axis=1) + source[:, 2]*(2.0*r_e + source[:, 2])
    constant = radial_offset[:, None] - levels*(2.0*r_e + levels)
    discriminant = dot**2 - length2[:, None]*constant
    root = np.sqrt(np.maximum(discriminant, 0.0))

    # 稳定的二次方程求根，避免接近层界时的相消误差。
    q = -dot - np.copysign(root, dot)
    u1 = q / safe_length2[:, None]
    u2 = np.divide(constant, q, out=np.ones_like(constant), where=q != 0.0)
    valid = (discriminant >= 0.0) & (length2[:, None] > 0.0)
    u1 = np.where(valid & (u1 > 0.0) & (u1 < 1.0), u1, 1.0)
    u2 = np.where(valid & (u2 > 0.0) & (u2 < 1.0), u2, 1.0)

    knots = np.sort(np.column_stack([np.zeros(len(source)), u1, u2, np.ones(len(source))]), axis=1)
    widths = np.diff(knots, axis=1)
    u = knots[:, :-1, None] + 0.5*widths[:, :, None]*(_nodes + 1.0)
    points = source[:, None, None, :] + u[:, :, :, None]*direction[:, None, None, :]
    altitude = get_local_altitude(points)
    if np.any(altitude < 0.0):
        raise ValueError('积分路径穿过海平面以下区域，请检查源点/DU 的坐标与海拔基准。')

    # 积分 n-1，最后再加 1，减少传播延迟这一小量的数值误差。
    refractivity = get_n(altitude, n0=n0) - 1.0
    effective = 1.0 + np.sum(0.5*widths * np.sum(refractivity*_weights, axis=2), axis=1)
    effective = effective.reshape(output_shape)
    return float(effective) if effective.ndim == 0 else effective


def GetZHSEffectiveRefractionIndex(x0, y0, z0, xant=0.0, yant=0.0, zant=0.0, n0=None):
    """兼容原代码前六个位置参数；内部已经改用敦煌模型，不再使用 ZHAireS 指数式。"""

    source = np.stack(np.broadcast_arrays(x0, y0, z0), axis=-1)
    receiver = np.stack(np.broadcast_arrays(xant, yant, zant), axis=-1)
    return get_effective_refractive_index(source, receiver, n0=n0)


def get_propagation_time(source, receiver, n0=None):
    """返回源点到每个 DU 的传播时间（s），不含共同发射时刻。"""

    n_eff = get_effective_refractive_index(source, receiver, n0=n0)
    distance = np.linalg.norm(np.asarray(receiver, dtype=float) - np.asarray(source, dtype=float), axis=-1)
    return n_eff * distance / speed_of_light


def spherical_wave_chi2(source, receivers, arrival_time, sigma_t=6e-9, n0=None):
    """SWF chi2：逐 DU 传播时间、解析消去共同发射时刻；时间和 sigma_t 均为 s。"""

    receivers = np.asarray(receivers, dtype=float)
    arrival_time = np.asarray(arrival_time, dtype=float)
    if receivers.ndim != 2 or receivers.shape[1] != 3 or arrival_time.shape != (len(receivers),) or len(receivers) < 2:
        raise ValueError('receivers 应为 (N_DU,3)，arrival_time 应为 (N_DU,)，且至少两个 DU。')

    sigma_t = np.broadcast_to(np.asarray(sigma_t, dtype=float), arrival_time.shape)
    if not np.all(np.isfinite(arrival_time)) or not np.all(np.isfinite(sigma_t)) or np.any(sigma_t <= 0.0):
        raise ValueError('到达时间须有限，时间误差须有限且为正数。')

    delay = get_propagation_time(source, receivers, n0=n0)
    residual = (arrival_time - arrival_time[0]) - (delay - delay[0])
    weights = 1.0 / sigma_t**2
    residual -= np.sum(weights*residual) / np.sum(weights)
    return float(np.sum((residual / sigma_t)**2))


if __name__ == '__main__':
    print('Dunhuang atmosphere: model =', default_model, ', source commit =', SOURCE_COMMIT)
    print('与当前模拟批次逐项核实：', SIMULATION_MATCH_CONFIRMED)
    print('采用的海平面折射率：', SEA_LEVEL_REFRACTIVE_INDEX)
    for height in [0.0, 1265.542, 5000.0, 10000.0, 20000.0]:
        print(f'h = {height:10.3f} m, rho = {get_density(height)*1e-3:.6f} kg/m^3, n = {get_n(height):.12f}')
