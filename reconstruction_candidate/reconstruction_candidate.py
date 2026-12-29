import os
import matplotlib.pyplot as plt
import sys
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import hilbert, windows # 引入希尔伯特变换和窗函数
from scipy import integrate # 引入数值积分函数
import iminuit
import glob
import scipy.io
import uproot
import scienceplots

plt.rcParams.update({"text.usetex": False})
plt.style.use(['science', 'grid', 'no-latex'])

# 这部分函数为官方可下载函数

#--------------------------------------------------------------------------

# 这部分为自定义函数, 见文件夹python代码文件
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'necessary_files'))

from galacticnoise_get import gala_new # 引入获取银河噪声的函数
from vad2voc_fixed import vad2voc # 引入从Vad计算Voc的核心函数 (新版, 支持直接传真实频点)
from interpolation_ import inter
from complex_expansion import expan
import coordinatesystems, helper
import dunhuang_atmosphere as atm
from array_layout import array_layout

#--------------------------------------------------------------------------

# 定义一些全局参数和常量

tukey_wind = windows.tukey(200) # 创建一个长度为200的Tukey窗函数
time_wind = 100 # 定义时间窗口大小

thetaList, phiList = np.linspace(90, 180, 6), np.linspace(0, 360, 6) # 定义初始角度列表, 用于波前拟合的初始猜测

xList, yList, zList = np.linspace(-3e5, 3e5, 4), np.linspace(-3e5, 3e5, 4), np.linspace(1e3, 2e4, 4) # 定义网格搜索的 Xmax 位置列表, 单位为m

magnetic_field_vector = helper.spherical_to_cartesian(np.deg2rad(60.79) + np.pi / 2, 0) # GRAND 站点的地磁场矢量, 单位矢量, 笛卡尔坐标系下

SITE_ALTITUDE_M = 1280.0  # 保留旧版参考原点海拔; 使用同一 RTK 原点的实测值核对

#--------------------------------------------------------------------------

efield_rec_dir = './Reconstruction_calibrated_root_file/'
if not os.path.exists(efield_rec_dir): os.makedirs(efield_rec_dir)

#--------------------------------------------------------------------------

def gps_to_lst(gps_times):
    GPS_UTC_OFFSET = 18
    LON_DEG = 93.97111533
    gps_times = np.array(gps_times)
    valid_mask = np.isfinite(gps_times)
    if not np.any(valid_mask): return None
    valid_gps = gps_times[valid_mask]
    unix_times = valid_gps - GPS_UTC_OFFSET
    jd = 2440587.5 + unix_times / 86400.0
    d = jd - 2451545.0
    T = d / 36525.0
    gmst_deg = 280.46061837 + 360.98564736629 * d + 0.000387933 * T**2 - T**3 / 38710000.0
    gmst_hr = (gmst_deg / 15.0) % 24
    lon_hr = LON_DEG / 15.0
    lst_hr = (gmst_hr + lon_hr) % 24
    return lst_hr

#--------------------------------------------------------------------------

def rotation_m(theta, phi):
    # 定义旋转矩阵，用于坐标系转换
    # 输入: theta (天顶角), phi (方位角)
    # 输出: 3x3 旋转矩阵
    return np.array([[np.cos(theta) * np.cos(phi), -np.sin(phi), np.sin(theta) * np.cos(phi)],
                     [np.cos(theta) * np.sin(phi),  np.cos(phi), np.sin(theta) * np.sin(phi)],
                     [             -np.sin(theta),            0,               np.cos(theta)]])

#--------------------------------------------------------------------------

def e_recons_real_MHz(Voc, Lce, Vnoise):
    """真实频点版: Voc / Lce / Vnoise 第一维为同一频点数组 (30-250MHz 内的真实 rfft 频点)."""
    nfreq = Voc.shape[0]
    Et_rec, Ep_rec = np.zeros(nfreq, dtype = complex), np.zeros(nfreq, dtype = complex)
    invM_Ett = np.zeros(nfreq); invM_Epp = np.zeros(nfreq); invM_Etp = np.zeros(nfreq, dtype = complex)

    for k in range(nfreq):
        V1, V2, V3 = Voc[k, :]
        A = np.array([[Lce[k, 0, 0], Lce[k, 1, 0]],
                      [Lce[k, 0, 1], Lce[k, 1, 1]],
                      [Lce[k, 0, 2], Lce[k, 1, 2]]])          # (3,2)
        sig_V = np.diag(np.abs(Vnoise[k, :]) ** 2)            # (3,3) 对角
        # sig_V_inv = np.linalg.solve(sig_V, np.eye(3))
        sig_V_inv = np.linalg.solve(sig_V, np.eye(sig_V.shape[0], dtype = sig_V.dtype)) # 用 solve 等价计算 sig_V_inv，避免显式求逆放大数值误差
        AT = A.conj().T
        ATVA = AT @ sig_V_inv @ A
        # ATVA_inv = np.linalg.solve(ATVA, np.eye(2))
        ATVA_inv = np.linalg.solve(ATVA, np.eye(ATVA.shape[0], dtype = ATVA.dtype)) # 用 solve 等价计算 ATVA_inv，避免显式求逆带来的病态放大
        A_ = ATVA_inv @ AT @ sig_V_inv
        et, ep = A_ @ np.array([V1, V2, V3])
        Et_rec[k], Ep_rec[k] = et, ep
        invM_Ett[k], invM_Epp[k], invM_Etp[k] = ATVA_inv[0, 0], ATVA_inv[1, 1], ATVA_inv[0, 1]

    return Et_rec, Ep_rec, np.array([invM_Ett, invM_Epp, invM_Etp])

#--------------------------------------------------------------------------

REfile_grand = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'necessary_files', 'parameter_files', 'EFL_data_3.2m_XYZ_20250313.mat'
)  # GRAND antenna effective-length data; relative to this script so any CWD works

mat_data = scipy.io.loadmat(REfile_grand)
EFL_all_grand = mat_data['EFL_all']

def _interp_complex_1d(f_src, y_src, f_tar, kind = "cubic"):
    """
    复数一维插值 (实部/虚部分别插值, 与 vad2voc 风格一致).
    范围外的频点置 0 (与 get_lec_grand 中 expan 在 30-250 MHz 之外为 0 的行为一致).
    """
    f_src = np.asarray(f_src, dtype = float)
    f_tar = np.asarray(f_tar, dtype = float)
    y_src = np.asarray(y_src).reshape(len(f_src), -1)      # (Nsrc, 1)

    out = np.empty((f_tar.size, y_src.shape[1]), dtype = np.complex128)
    for k in range(y_src.shape[1]):
        re_f = interp1d(f_src, y_src[:, k].real, kind = kind, bounds_error = False, fill_value = 0.0)
        im_f = interp1d(f_src, y_src[:, k].imag, kind = kind, bounds_error = False, fill_value = 0.0)
        out[:, k] = re_f(f_tar) + 1j * im_f(f_tar)

    return out[:, 0]   # 返回 1D

# 真实频点版有效长度: 可指定天顶角/方位角/任意频点数组
def get_lec_grand_real_MHz(e_theta, e_phi, freq_target_MHz):
    """
    获取 GRAND 天线在指定真实频点上的有效长度 (球面坐标系).

    参数
    ----
    e_theta : float, 天顶角 (度), 与 get_lec_grand 完全一致.
    e_phi : float, 方位角 (度), 与 get_lec_grand 完全一致.
    freq_target_MHz : array_like
        目标频点数组 (MHz), 可为真实 FFT 频点 (如 0.488 MHz 间隔).
        仅 30-250 MHz 内的频点有效, 范围外置 0.

    返回
    ----
    Lce_sphere_real : (Nfreq_target, 3, 3) complex
        索引 [频点, 球面分量, 端口]:
          分量 0 = theta, 1 = phi, 2 = r;
          端口 0/1/2 = X/Y/Z.
        与 get_lec_grand 返回语义完全一致 (可直接给 e_recons 用 [:, 0, p] 与 [:, 1, p]),
        只是频率轴由 1 MHz 网格换成你指定的 freq_target_MHz.
    """
    freq_target_MHz = np.asarray(freq_target_MHz, dtype = float)

    # 1) 取该方向的辐射响应 (与原函数相同)
    e_radiation = inter(EFL_all_grand, e_theta, e_phi)     # (221, 3 ports, 3 comps)

    nfreq = freq_target_MHz.size
    Lce_cart_real = np.zeros((nfreq, 3, 3), dtype = complex)   # [freq, comp, port]

    # 2) 把 1 MHz 网格频响插值到目标真实频点
    for i in range(3):        # 笛卡尔分量
        for p in range(3):    # 端口
            Lce_cart_real[:, i, p] = _interp_complex_1d(
                np.arange(30, 251, 1), e_radiation[:, p, i], freq_target_MHz, kind = "cubic"
            )

    # 3) 笛卡尔 -> 球面 (与原函数相同, 修掉了硬编码 2000 的隐患)
    R_sph2cart = rotation_m(e_theta * np.pi / 180.0, e_phi * np.pi / 180.0)
    R_cart2sph = np.asarray(np.linalg.inv(np.matrix(R_sph2cart)))

    Lce_sphere_real = np.zeros((nfreq, 3, 3), dtype = complex)
    for i in range(nfreq):
        for j in range(3):    # 端口
            Lce_sphere_real[i, :, j] = R_cart2sph @ Lce_cart_real[i, :, j]

    return Lce_sphere_real

#--------------------------------------------------------------------------

class PWF:
    """
    平面波前 (Plane Wave Front) 拟合类。
    
    用于定义平面波前拟合的目标函数 (chi2)。
    """
    def __init__(self, x, y, z, t):
        """
        初始化 PWF 类。
        
        参数:
            x, y, z (numpy.ndarray): 天线位置坐标。
            t (numpy.ndarray): 信号到达时间。
        """
        self.x = x
        self.y = y
        self.z = z
        self.t = t
        
    def chi2(self, theta, phi, rc):
        """
        计算卡方值 (Chi-squared)。
        
        目标是最小化观测到的时间差与平面波模型预测的时间差之间的差异。
        
        参数:
            theta (float): 天顶角 (度)。
            phi (float): 方位角 (度)。
            rc (float): 相对光速因子 (通常接近 1)。
            
        返回:
            float: Chi2 值。
        """
        theta = np.deg2rad(theta)
        phi = np.deg2rad(phi)
        # print('pars:', theta, phi, rc)
        sint, cost = np.sin(theta), np.cos(theta)
        sinp, cosp = np.sin(phi), np.cos(phi)
        
        # 计算位置差和时间差矩阵
        dxx = self.x.reshape(1, -1) - self.x.reshape(-1, 1)
        dyy = self.y.reshape(1, -1) - self.y.reshape(-1, 1)
        dzz = self.z.reshape(1, -1) - self.z.reshape(-1, 1)
        dtt = self.t.reshape(1, -1) - self.t.reshape(-1, 1)
        
        # 平面波方程残差: r * n - c * t
        # 这里使用的是差分形式
        fmin = dxx * sint * cosp + dyy * sint * sinp + dzz * cost - rc * 299792458 * dtt
        # 修正卡方公式：如果是基于时间分辨率 (6 ns) 计算误差 (sigma)，分母应该是方差 (sigma**2)
        chi2 = (fmin ** 2 / (6e-9 * 299792458) ** 2).sum()
        
        return chi2
        
    def __call__(self, theta, phi, rc):
        """
        使类实例可调用，以便 iminuit 使用。
        """
        chi2 = self.chi2(theta, phi, rc)
        return chi2

def PWF_fit(x, y, z, ant_t, theta0, phi0):
    """
    执行平面波前拟合。
    
    使用 iminuit 最小化 PWF 类的 chi2 函数，以求解最佳的到达方向 (theta, phi)。
    
    参数:
        x, y, z (numpy.ndarray): 天线位置。
        ant_t (numpy.ndarray): 天线信号到达时间。
        theta0 (float): 天顶角初始猜测值。
        phi0 (float): 方位角初始猜测值。
    
    返回:
        tuple: (theta, phi, fval)
            theta (float): 拟合得到的天顶角。
            phi (float): 拟合得到的方位角。
            fval (float): 最小化的函数值 (chi2)。
    """
    m = iminuit.Minuit(PWF(x, y, z, ant_t), theta = theta0, phi = phi0, rc = 1)
    m.limits = ([90, 180], [0, 360], [0, 1]) # 参数限制范围
    m.fixed = (False, False, True) # 固定 rc = 1
    m.errors = (1, 1, 0.1) # 初始误差步长，rc虽固定但error需为正数以避免警告
    m.errordef = 1
    m.tol = 1e-5
    m.migrad() # 执行最小化

    theta = m.values["theta"]
    phi = m.values["phi"]
    # fval = m.fval
    fval = m.fval if m.valid and np.isfinite(m.fval) else np.inf
    
    return theta, phi, fval / (len(x) - 2)

#--------------------------------------------------------------------------

def read_root_file_from_path(root_path, event_number_int):

    # event_number_int 沿用旧接口，表示文件内从 0 开始的 entry。
    entry = int(event_number_int)
    adc_keys = ['event_number', 'du_id', 'gps_time', 'du_seconds', 'du_nanoseconds', 'trace_1', 'trace_2', 'trace_3']
    pos_keys = ['event_number', 'du_id', 'pos_x', 'pos_y', 'pos_z']

    with uproot.open(root_path) as root_file:
        adc_tree = root_file['teventadc']
        pos_tree = root_file['teventvoltage']
        if not 0 <= entry < min(adc_tree.num_entries, pos_tree.num_entries): raise IndexError(f'entry {entry} 超出两棵树的共同范围')
        data = adc_tree.arrays(adc_keys, entry_start = entry, entry_stop = entry + 1, library = 'ak')[0]
        pos = pos_tree.arrays(pos_keys, entry_start = entry, entry_stop = entry + 1, library = 'ak')[0]

    event_num = int(data['event_number'])
    du_ids_all = np.asarray(data['du_id'])
    input_du_count = len(du_ids_all)

    if event_num != int(pos['event_number']) or not np.array_equal(du_ids_all, np.asarray(pos['du_id'])):
        raise ValueError(f'entry {entry}: 两棵树的 event_number、DU 编号或顺序不一致')

    if np.unique(du_ids_all).size != input_du_count:
        raise ValueError(f'entry {entry}: 出现重复 DU 编号')

    if input_du_count < 6:
        skip_reason = f'校准文件只有 {input_du_count} 个 DU，少于 6 个'
        print(f'[SKIP] event {event_num}: {skip_reason}', flush = True)
        return None

    # ROOT 为北、东、上，原重建为北、西、上。z 仍为相对高度。
    DU_positions_rotated = np.column_stack([np.asarray(pos['pos_x']), -np.asarray(pos['pos_y']),
                                            np.asarray(pos['pos_z'])]).astype(float)

    du_gps_s = np.asarray(data['gps_time'], dtype = float)[2::3]
    du_seconds = np.asarray(data['du_seconds'], dtype = np.int64)
    du_nanoseconds = np.asarray(data['du_nanoseconds'], dtype = float)

    if DU_positions_rotated.shape != (input_du_count, 3) or not np.isfinite(DU_positions_rotated).all():
        raise ValueError(f'entry {entry}: DU 坐标无效')
    if any(a.shape != du_ids_all.shape for a in (du_seconds, du_nanoseconds, du_gps_s)):
        raise ValueError(f'entry {entry}: DU 与时间数组长度不一致')

    # 同一秒直接使用校准后的纳秒。若跨秒，只统一时间原点，不再做 offset 修正。
    du_nanoseconds += (du_seconds - du_seconds[0]) * 1e9
    valid = du_gps_s[np.isfinite(du_gps_s) & (du_gps_s >= 1e9)]
    if valid.size == 0:
        skip_reason = '没有有效的 GPS 时间'
        print(f'[SKIP] event {event_num}: {skip_reason}', flush = True)
        return None

    event_gps_s = float(valid[0])
    LST_time = int(np.rint(gps_to_lst(event_gps_s)[0])) % 24
    print(f'entry={entry}, event_number={event_num}, DU={du_ids_all}, GPS={event_gps_s}, LST={LST_time}', flush = True)

    # 只从 ADC 树读取三路计数，保留原来的通道映射和 ADC 到 Voc 的单位换算。
    try:
        traces = np.stack([np.asarray(data[key]) for key in ('trace_1', 'trace_2', 'trace_3')])
        if traces.ndim != 3 or traces.shape[1] != input_du_count or traces.shape[2] == 0:
            raise ValueError('invalid ADC waveform shape')
    except (TypeError, ValueError) as exc:
        skip_reason = f'ADC 波形异常: {exc}'
        print(f'[SKIP] event {event_num}: {skip_reason}', flush = True)
        return None

    return event_num, du_ids_all, du_nanoseconds, LST_time, *traces, du_gps_s, DU_positions_rotated

#--------------------------------------------------------------------------

def ADC_trace_to_Voc_time(trace_1, trace_2, trace_3):

    '''
    # 给定 3 个通道的 Vad 时域数据, 计算对应的 Voc 时域数据
    # 输入: trace_1, trace_2, trace_3: 3 个通道的时域数据, 形状为 (N_time, 3)
    # 输出: Voc_time: 对应的 Voc 时域数据, 形状为 (N_time, 3)
    '''

    N_time = len(trace_1) # 动态获取长度, 支持 1024 或 512.
        
    ADC_single_du_time = np.array([trace_1, trace_2, trace_3]).T # 形状 (N_time, 3)，每列对应一个通道的时域数据

    #-----------------------------------------------------------------------
    
    ADC_single_du_rfft = np.fft.rfft(ADC_single_du_time, axis = 0) # 对每个通道进行实数快速傅里叶变换，得到频域数据，形状为 (N_time/2 + 1, 3)
    
    freqs_real_MHz = np.fft.rfftfreq(N_time, d = 2e-9) / 1e6 # 计算对应的频率点, 单位 MHz, 长度为 N_time/2 + 1

    ADC_single_du_rfft[freqs_real_MHz > 120, :] = 0 # 频域滤波: 将 120 MHz 以上的频点置零, 根据实际情况调整截止频率

    ADC_single_du_time_filtered = np.fft.irfft(ADC_single_du_rfft, n = N_time, axis = 0) # 对滤波后的频域数据进行逆变换，得到滤波后的时域数据，形状为 (N_time, 3)

    #-----------------------------------------------------------------------
        
    band_mask = (freqs_real_MHz >= 30) & (freqs_real_MHz <= 250) # 频带掩码, 选取有效频率范围内的频点
        
    freqs_band = freqs_real_MHz[band_mask] # 选取有效频率范围内的频点, 长度根据实际数据而定, 满足 vad2voc 的输入要求

    freqs_band_hz = freqs_band * 1e6 # 26-08-26 新加代码

    ADC_band = ADC_single_du_rfft[band_mask, :] # 获取高精度的原始信号有效频带 (完全不经过任何降采样插值)

    Voc_rfft_band = vad2voc(ADC_band, target_freq_hz = freqs_band_hz) # 直接在真实频点上一步计算 Voc

    #-----------------------------------------------------------------------
    
    window_real = np.pad(windows.tukey(len(freqs_band) - 8, alpha = 0.5), (4, 4), mode = 'constant')
    
    Voc_rfft_band *= window_real[:, None]

    #-----------------------------------------------------------------------

    Voc_full_rfft = np.zeros_like(ADC_single_du_rfft, dtype = complex) 
    # 必须创建一个完整的频点数组, 包括直流分量, 再把对应频点数据放上去, 才可以逆傅立叶变换
    
    Voc_full_rfft[band_mask, :] = Voc_rfft_band # 拼装回完整的 RFFT 数组中进行 IRFFT
    
    Voc_time = np.fft.irfft(Voc_full_rfft, n = N_time, axis = 0) * (109.86) # units of uV.

    #-----------------------------------------------------------------------

    return Voc_time, ADC_single_du_time_filtered, N_time, freqs_real_MHz, freqs_band

#--------------------------------------------------------------------------

def Voc_fft_real_MHz(Voc_time, freqs_real_MHz, ADC_single_du_time_filtered, time_wind):

    """
    # 给定开路电压 Voc_time, 在峰值位置加窗函数, 傅立叶变换, 只取位于 30--250 MHz频段内的数据, 输出用于电场重建.
    """

    vx_std, vy_std, vz_std = np.std(Voc_time[int(len(Voc_time) * 0.75) : , :], axis = 0) # 计算噪声标准差
    stds_V = np.array([vx_std, vy_std, vz_std])

    # 2026-09-07 新加代码
    peak_pos = np.argmax(abs(Voc_time[0 : 300, :]), axis = 0) # 获取每个通道的峰值位置索引, 以便后续加窗使用

    peaks_V = np.max(abs(Voc_time[0 : 300, :]), axis = 0) # 获取每个通道的峰值电压, 用于信号筛选和加窗判断

    #----------------------------------------------------------------------

    Voc_time_windows = np.zeros(Voc_time.shape) # 初始化加窗后的时域 Voc 数组, 形状与原始 Voc_time 相同

    for cmp in range(3): 
            
        best_ch = np.argmax(peaks_V) # 确定峰值的中心基准点.
        
        if peaks_V[best_ch] / stds_V[best_ch] > 5:
            
            # if peaks_V[cmp] / stds_V[cmp] > 5: center_idx = peak_pos[cmp]
            
            # else: 
            
            center_idx = peak_pos[best_ch] # 2026-09-07 修正代码
        
        else: # center_idx = np.argmax(np.abs(ADC_single_du_time_filtered))

            # 2026-09-07 修正代码
            center_idx = np.argmax(np.max(np.abs(ADC_single_du_time_filtered[0 : 300, :]), axis = 1)) - 25
        
        
        left_ideal, right_ideal = center_idx - time_wind, center_idx + time_wind # 计算理想窗口游标
        
        left_actual, right_actual = max(0, left_ideal), min(len(Voc_time), right_ideal) # 计算实际能切出的合法边界 (限制在 0 到 数组最大长度 之间)
        
        
        crop_start, crop_end = left_actual - left_ideal, 2 * time_wind - (right_ideal - right_actual) # 判断合法边界到理想边界失去了多少点，从而裁剪对应的 Tukey 窗并赋值

        if right_actual > left_actual: # 确保存在有效窗口切片
            
            Voc_time_windows[left_actual : right_actual, cmp] = Voc_time[left_actual : right_actual, cmp] * tukey_wind[crop_start : crop_end]

    Voc_fft_windows = np.fft.rfft(Voc_time_windows, axis = 0) # 将加窗后的时域信号重新变回频域, 得到无瑕的 rfft 形式，提供极干净的边界供物理方程匹配

    # Voc_fft_windows = np.fft.rfft(Voc_time, axis = 0)

    #----------------------------------------------------------------------------------

    band_mask = (freqs_real_MHz >= 30) & (freqs_real_MHz <= 250)

    Voc_fft_band = Voc_fft_windows[band_mask, :]

    return Voc_fft_band

#--------------------------------------------------------------------------

def calculate_energy_fluence_and_error(Et_rec, Ep_rec, E_inv, freqs_real_MHz, N_time):

    E_rec_complex = np.zeros((len(freqs_real_MHz), 2), dtype = complex)

    band_mask = (freqs_real_MHz >= 30) & (freqs_real_MHz <= 250)

    E_rec_complex[band_mask, 0], E_rec_complex[band_mask, 1] = Et_rec, Ep_rec

    E_rec_time = np.fft.irfft(E_rec_complex, n = N_time, axis = 0)

    #----------------------------------------------------------------------

    E_rec_amp = np.sqrt(E_rec_time[:, 0] ** 2 + E_rec_time[:, 1] ** 2) # 计算重建电场的振幅，供后续物理方程正演使用

    # Fluence = np.sum(E_rec_amp[np.argmax(E_rec_amp) -50 : np.argmax(E_rec_amp) + 50] ** 2) # 计算重建电场的 fluence, 供后续物理方程正演使用
    Fluence, Fluence_theta, Fluence_phi = np.sum(E_rec_amp ** 2), np.sum(E_rec_time[:, 0] ** 2), np.sum(E_rec_time[:, 1] ** 2) 
    # 计算重建电场的 fluence，供后续物理方程正演使用, 同时分离 theta 和 phi 分量的 fluence 以供分析
    Fluence_theta_phi = np.sum(E_rec_time[:, 0] * E_rec_time[:, 1]) # 计算 theta 和 phi 分量的 fluence 交叉项, 用于分析两者之间的相关性

    transform_factor = 6.242e18 * 1e-12 * 2e-9 / 377 # 根据实际情况调整能量因子, 以使得 fluence 的单位为 eV/m^2

    Fluence *= transform_factor ; Fluence_theta *= transform_factor ; Fluence_phi *= transform_factor ; Fluence_theta_phi *= transform_factor

    #----------------------------------------------------------------------

    invM_Ett, invM_Epp, invM_Etp = np.real(E_inv[0]), np.real(E_inv[1]), E_inv[2]

    var_freq_sum = np.sum((invM_Ett ** 2 + 2 * invM_Ett * np.abs(Et_rec) ** 2) + (invM_Epp ** 2 + 2 * invM_Epp * np.abs(Ep_rec) ** 2))
    var_freq_sum += np.sum(2 * np.abs(invM_Etp) ** 2 + 4 * np.real(invM_Etp * np.conj(Et_rec) * Ep_rec)) # 加上 Et 和 Ep 的协方差项, 以考虑两者之间的相关性

    parseval_factor = 2.0 / N_time  # N = N_time 时域点数, 频段内均非DC/Nyquist频点
    Fluence_sigma = np.sqrt(var_freq_sum) * parseval_factor * transform_factor
    
    Fluence_frequency = parseval_factor * np.sum(np.abs(Et_rec) ** 2 + np.abs(Ep_rec) ** 2) * transform_factor

    print(f"Reconstructed E-field Fluence frequency = {Fluence_frequency:.3e} eV/m^2, time {Fluence:.3e} eV/m^2, relative error = {(Fluence_frequency / Fluence - 1.0):.3f}", flush=True)
    print(f"Reconstructed E-field Fluence = {Fluence:.3e} eV/m^2 ± {Fluence_sigma:.3e} eV/m^2", flush=True)
    
    #----------------------------------------------------------------------

    return E_rec_time, Fluence, Fluence_theta, Fluence_phi, Fluence_theta_phi, Fluence_sigma

#-------------------------------------------------------------------------

def re_calculate_Voc_from_reconstruction(LST_time, N_time, freqs_band, freqs_real_MHz, Lce_sphere, Et_rec, Ep_rec):

    _, galactic_v_complex_double = gala_new((LST_time, 0), N_time)

    noise_mask = freqs_band > 120.0

    galactic_v_complex_double[noise_mask, :] = 0.0 # 将高于 120 MHz 的银河噪声频点置零, 以便后续重建 Voc 时不引入高频噪声


    Voc_recalc_complex_band = np.zeros((len(freqs_band), 3), dtype = complex) # 初始化输出电压的频域容器
    
    for k in range(len(freqs_band)):
        for p in range(3):
            Voc_recalc_complex_band[k, p] = (Lce_sphere[k, 0, p] * Et_rec[k] + Lce_sphere[k, 1, p] * Ep_rec[k] + galactic_v_complex_double[k, p]) # 直接在频域下根据物理方程重建 Voc，注意这里的 galactic noise 也是频域表示, 直接乘以对应的 Lce 分量后叠加到 Voc 中, 完美保护时间相位


    Voc_recalc_complex_real_MHz = np.zeros((len(freqs_real_MHz), 3), dtype = complex)

    band_mask = (freqs_real_MHz >= 30) & (freqs_real_MHz <= 250)

    Voc_recalc_complex_real_MHz[band_mask, :] = Voc_recalc_complex_band

    Voc_recalc_time = np.fft.irfft(Voc_recalc_complex_real_MHz, n = N_time, axis = 0) # 将重新计算的频域电压进行 IRFFT，得到时域波形，供与原始 Voc 的时域波形进行对比

    return Voc_recalc_time

#--------------------------------------------------------------------------

def efield_recons_from_efield_PWF(root_path, event_number_int): # 基于平面波前拟合 (PWF) 的电场重建

    print("Starting E-field reconstruction using PWF from", root_path, ", event: ", int(event_number_int), flush = True)

    filename = os.path.splitext(os.path.basename(root_path))[0] + f"_event_{int(event_number_int)}" # 得到文件名和事件编号

    if not os.path.exists(efield_rec_dir + filename + '/'): os.makedirs(efield_rec_dir + filename + '/')

    #---------------------------------------------------------------------------

    result = read_root_file_from_path(root_path, event_number_int)
    if result is None: return -1

    (event_num, triggered_du_ids, du_nanoseconds_filtered, LST_time, trace_1_filtered, trace_2_filtered, trace_3_filtered, gps_filtered, DU_positions_rotated) = result

    n_triggered = len(triggered_du_ids)

    #---------------------------------------------------------------------------

    rec_theta_plane, rec_phi_plane, chi2Plane = np.inf, np.inf, np.inf # 平面波前拟合 (PWF) 寻找最佳角度

    for theta0 in thetaList:
        for phi0 in phiList:
            theta, phi, fval = PWF_fit(DU_positions_rotated[:, 0], DU_positions_rotated[:, 1], DU_positions_rotated[:, 2], du_nanoseconds_filtered * 1e-9, theta0, phi0)
            if fval < chi2Plane:
                chi2Plane, rec_theta_plane, rec_phi_plane = fval, theta, phi
            
    rec_theta_plane, rec_phi_plane = 180 - rec_theta_plane, rec_phi_plane + 180
    if rec_phi_plane > 360: rec_phi_plane = rec_phi_plane - 360

    print(f"Best PWF fit: theta = {rec_theta_plane:.2f} deg, phi = {rec_phi_plane:.2f} deg, chi2/dof = {chi2Plane:.2e}", flush = True)

    #---------------------------------------------------------------------------

    plt.figure(figsize=(8, 6)) # 绘制触发天线位置图
    east, north = array_layout(gps_filtered)
    plt.scatter(east, north, c='lightgray', s=28, zorder=0, label='Array layout')
    plt.scatter(-1 * DU_positions_rotated[:, 1], DU_positions_rotated[:, 0], c = du_nanoseconds_filtered - np.median(du_nanoseconds_filtered), label = 'Triggered DUs', s = 100, cmap = 'viridis', edgecolors = 'black')
    cbar = plt.colorbar()
    cbar.set_label('Relative Time [ns]', fontsize = 16)
    cbar.ax.tick_params(labelsize = 12)
    for j_, du_ in enumerate(triggered_du_ids): plt.text(-1 * DU_positions_rotated[j_, 1], DU_positions_rotated[j_, 0], str(du_), fontsize = 10, fontweight = 'bold', ha = 'left', va = 'bottom', color = 'black')
    plt.arrow(0, 0, -1 * 500 * np.sin(np.deg2rad(rec_theta_plane)) * np.sin(np.deg2rad(rec_phi_plane)), 500 * np.sin(np.deg2rad(rec_theta_plane)) * np.cos(np.deg2rad(rec_phi_plane)), color = 'red', width = 20, head_width = 80, head_length = 120, label = 'PWM Fit')
    plt.xlabel("West-East [m]", fontsize = 16)
    plt.ylabel("South-North [m]", fontsize = 16)
    plt.title("Triggered DUs Position", fontsize = 18)
    plt.legend(loc = 'upper left', fontsize = 12)
    plt.tick_params(axis='both', which='major', labelsize=16, width=1.2, length=8)
    plt.tick_params(axis='both', which='minor', labelsize=16, width=0.6, length=4)
    for spine in plt.gca().spines.values(): spine.set_linewidth(1.5)
    for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels(): label.set_fontweight('bold')
    plt.tick_params(axis='x', pad=6)
    plt.tick_params(axis='y', pad=6)
    # plt.savefig(os.path.join(efield_rec_dir + filename + '/', f'event_{event_num}_Triggered_DUs_Position.png'), dpi = 300, bbox_inches = 'tight')
    plt.close()

    #---------------------------------------------------------------------------
    #---------------------------------------------------------------------------
    #---------------------------------------------------------------------------

    saved_data = np.zeros([n_triggered, 17]) # 新增第16列: Fluence_sigma (物理传播误差, 见下方计算)
    E_rec_time_all_DUs = [] # 初始化一个列表来保存每个 DU 的重建电场时域数据

    for i in range(n_triggered):

        #-----------------------------------------------------------------------

        Voc_time, ADC_single_du_time_filtered, N_time, freqs_real_MHz, freqs_band \
        = ADC_trace_to_Voc_time(trace_1_filtered[i], trace_2_filtered[i], trace_3_filtered[i])
        
        #-----------------------------------------------------------------------

        plt.figure(figsize=(10, 4)) # 绘制时域ADC波形图
        plt.plot(ADC_single_du_time_filtered[:, 0], color = 'red', linewidth = 1.0, label = 'Port X')
        plt.plot(ADC_single_du_time_filtered[:, 1], color = 'green', linewidth = 1.0, label = 'Port Y')
        plt.plot(ADC_single_du_time_filtered[:, 2], color = 'blue', linewidth = 1.0, label = 'Port Z')
        plt.title(f"DU {triggered_du_ids[i]}: ADC Time Domain", fontsize = 18)
        plt.xlabel("Time index (2 ns interval)", fontsize = 16)
        plt.ylabel("ADC", fontsize = 16)
        plt.tick_params(axis='both', which='major', labelsize=16, width=1.2, length=8)
        plt.tick_params(axis='both', which='minor', labelsize=16, width=0.6, length=4)
        for spine in plt.gca().spines.values(): spine.set_linewidth(1.5)
        for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels(): label.set_fontweight('bold')
        plt.tick_params(axis='x', pad=6)
        plt.tick_params(axis='y', pad=6)
        plt.legend(fontsize = 14, loc = 'upper right')
        # plt.savefig(os.path.join(efield_rec_dir + filename + '/', f'event_{event_num}_DU_{triggered_du_ids[i]}_ADC_Traces.png'), dpi = 300, bbox_inches = 'tight')
        plt.close()

        #-----------------------------------------------------------------------

        plt.figure(figsize=(10, 4)) # 绘制时域 Voc 波形图
        plt.plot(Voc_time[:, 0], color = 'red', linewidth = 1.0, label = 'Port X')
        plt.plot(Voc_time[:, 1], color = 'green', linewidth = 1.0, label = 'Port Y')
        plt.plot(Voc_time[:, 2], color = 'blue', linewidth = 1.0, label = 'Port Z')
        plt.title(f"DU {triggered_du_ids[i]}: Voc Time Domain (After IRFFT)", fontsize = 18)
        plt.xlabel("Time index (2 ns interval)", fontsize = 16)
        plt.ylabel("Voltage [uV]", fontsize = 16)
        plt.tick_params(axis='both', which='major', labelsize=16, width=1.2, length=8)
        plt.tick_params(axis='both', which='minor', labelsize=16, width=0.6, length=4)
        for spine in plt.gca().spines.values(): spine.set_linewidth(1.5)
        for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels(): label.set_fontweight('bold')
        plt.tick_params(axis='x', pad=6)
        plt.tick_params(axis='y', pad=6)
        plt.legend(fontsize = 14, loc = 'upper right')
        # plt.savefig(os.path.join(efield_rec_dir + filename + '/', f'event_{event_num}_DU_{triggered_du_ids[i]}_Voc_Time_Domain.png'), dpi = 300, bbox_inches = 'tight')
        plt.close()

        #----------------------------------------------------------------------------------

        Voc_fft_band = Voc_fft_real_MHz(Voc_time, freqs_real_MHz, ADC_single_du_time_filtered, time_wind)

        #--------------------------------------------------------------------------------------------------------

        Lce_sphere = get_lec_grand_real_MHz(rec_theta_plane, rec_phi_plane, freqs_band)
        # 获取对应方向的天线有效长度, 指定频率点 freqs_band.

        _, galactic_v_complex_double = gala_new((LST_time, 0), N_time)

        Et_rec, Ep_rec, E_inv = e_recons_real_MHz(Voc_fft_band, Lce_sphere, galactic_v_complex_double)

        #--------------------------------------------------------------------------------------------------------

        plt.figure(figsize=(10, 7)) # 绘制重建电场的频域图
        plt.plot(freqs_band, np.abs(Et_rec) * 2 / N_time, 'r-', label = 'Theta component')
        plt.plot(freqs_band, np.abs(Ep_rec) * 2 / N_time, 'b-', label = 'Phi component')
        plt.title(f"DU {triggered_du_ids[i]}: Reconstructed E-field in Frequency Domain", fontsize = 18)
        plt.xlabel("Frequency [MHz]", fontsize = 16)
        plt.ylabel("Electric Field [uV/m]", fontsize = 16)
        plt.tick_params(axis='both', which='major', labelsize=16, width=1.2, length=8)
        plt.tick_params(axis='both', which='minor', labelsize=16, width=0.6, length=4)
        for spine in plt.gca().spines.values(): spine.set_linewidth(1.5)
        for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels(): label.set_fontweight('bold')
        plt.tick_params(axis='x', pad=6)
        plt.tick_params(axis='y', pad=6)
        plt.legend(fontsize = 14, loc = 'upper right')
        # plt.savefig(os.path.join(efield_rec_dir + filename + '/', f'event_{event_num}_DU_{triggered_du_ids[i]}_Efield_Reconstruction_Frequency.png'), dpi = 300, bbox_inches = 'tight')
        plt.close()

        #------------------------------------------------------------------------------------------------------------------

        E_rec_time, Fluence, Fluence_theta, Fluence_phi, Fluence_theta_phi, Fluence_sigma \
        = calculate_energy_fluence_and_error(Et_rec, Ep_rec, E_inv, freqs_real_MHz, N_time)

        #---------------------------- [新增] Fluence 物理误差传播 -------------------------------------------------

        plt.figure(figsize=(10, 4)) # 绘制重建电场的时域波形图
        plt.plot(E_rec_time[:, 0], color = 'red', linewidth = 1.0, label = 'Theta component')
        plt.plot(E_rec_time[:, 1], color = 'blue', linewidth = 1.0, label = 'Phi component')
        # plt.plot(E_rec_amp, color = 'black', linewidth = 1.5, label = 'Total')
        plt.title(f"DU {triggered_du_ids[i]}: Reconstructed E-field in Time Domain", fontsize = 18)
        plt.xlabel("Time index (2 ns interval)", fontsize = 16)
        plt.ylabel("Electric Field [uV/m]", fontsize = 16)
        plt.tick_params(axis='both', which='major', labelsize=16, width=1.2, length=8)
        plt.tick_params(axis='both', which='minor', labelsize=16, width=0.6, length=4)
        for spine in plt.gca().spines.values(): spine.set_linewidth(1.5)
        for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels(): label.set_fontweight('bold')
        plt.tick_params(axis='x', pad=6)
        plt.tick_params(axis='y', pad=6)
        plt.legend(fontsize = 14, loc = 'upper right')
        # plt.savefig(os.path.join(efield_rec_dir + filename + '/', f'event_{event_num}_DU_{triggered_du_ids[i]}_Efield_Reconstruction_Time.png'), dpi = 300, bbox_inches = 'tight')
        plt.close()

        #------------------------------------------------------------------------------------------------------------------

        Voc_recalc_time = re_calculate_Voc_from_reconstruction(LST_time, N_time, freqs_band, freqs_real_MHz, Lce_sphere, Et_rec, Ep_rec)


        fig, axs = plt.subplots(3, 1, figsize = (12, 10), sharex = True, gridspec_kw = {'hspace': 0.0})
        ports = ['X', 'Y', 'Z']

        for ch in range(3):
            ax = axs[ch]
            ax.tick_params(axis='both', which='major', labelsize=16, width=1.2, length=8)
            ax.tick_params(axis='both', which='minor', labelsize=16, width=0.6, length=4)
            for spine in ax.spines.values(): spine.set_linewidth(1.5)
            for label in ax.get_xticklabels() + ax.get_yticklabels(): label.set_fontweight('bold')
            ax.tick_params(axis='x', pad=6)
            ax.plot(Voc_time[:, ch], 'k-', alpha = 0.8, linewidth = 1.5, label = 'Original Voc') # 原始 Voc 时域波形 (经过 IRFFT 后的结果)
            ax.plot(Voc_recalc_time[:, ch], 'r--', linewidth = 1.5, label='Recalculated Voc') # 根据重建电场重新计算的 Voc 时域波形
            # ax.set_ylabel(f'Voltage {ports[ch]} [uV]', fontsize = 18)
            ax.set_ylim(1.1 * np.min(Voc_time[50 : 250, :]), 1.1 * np.max(Voc_time[50 : 250, :])) # 根据原始 Voc 的范围动态调整 y 轴范围
            if ch == 0: 
                ax.legend(loc='upper left', fontsize = 15)
                # ax.set_xlim(50, 250) # 只显示峰值附近的部分时间窗口以便对比
                ax.set_title('Voc Consistency Check', fontsize = 18)

        axs[-1].set_xlabel('Time index (2 ns interval)', fontsize = 18)
        plt.savefig(os.path.join(efield_rec_dir + filename + '/', f'event_{event_num}_DU_{triggered_du_ids[i]}_Voc_Consistency_Check.png'), dpi = 300, bbox_inches = 'tight')
        plt.close()

        #-------------------------------------------------------------------------------------------
        #-------------------------------------------------------------------------------------------

        saved_data[i] = [event_num, gps_filtered[i], LST_time, triggered_du_ids[i], rec_theta_plane, rec_phi_plane, chi2Plane, du_nanoseconds_filtered[i], DU_positions_rotated[i, 0], DU_positions_rotated[i, 1], DU_positions_rotated[i, 2], Fluence, Fluence_theta, Fluence_phi, Fluence_theta_phi, Fluence_sigma, N_time] # 保存 DU ID, 三通道峰值电压, 重建电场的 fluence 及其物理误差到数组中

        E_rec_time_all_DUs.append(E_rec_time.copy()) # 将每个触发 DU 的重建电场时域波形保存到列表中, 供后续分析使用

    #---------------------------------------------------------------------------

    np.savetxt(efield_rec_dir + filename + '/' + f'/event_{event_num}_reconstruction_results.txt', saved_data) # 将结果保存为 文本文件, 包含每个触发 DU 的 ID, 到达时间, 位置坐标, 和重建电场的 fluence
    
    #---------------------------------------------------------------------------

    E_rec_time_all_DUs = np.array(E_rec_time_all_DUs) # 将列表转换为 numpy 数组, 形状为 (触发 DU 数量, 时间点数量, 2) 对应 (DU, 时间, E-field 分量)

    E_rec_time_all_DUs_2d = E_rec_time_all_DUs.reshape(E_rec_time_all_DUs.shape[0], -1) # 将 3D 数组重塑为 2D 数组, 形状为 (触发 DU 数量, 时间点数量 * E-field 分量数量)，以便保存为 CSV 文件

    np.savetxt(efield_rec_dir + filename + '/' + f'/event_{event_num}_E_rec_time_all_DUs.txt', E_rec_time_all_DUs_2d, delimiter = ' ', header = 'E_theta_time_0, E_phi_time_0, E_theta_time_1, E_phi_time_1, ..., E_theta_time_N, E_phi_time_N') # 将重建电场的时域波形保存为 txt 文件, 每行对应一个触发 DU, 列对应时间点和 E-field 分量

    #---------------------------------------------------------------------------

    return 0

    #---------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------

def find_core(x, y, z, theta, phi, z_det):
    """
    计算簇射轴与给定海拔平面 z = z_det 的交点(芯位)，并返回 Xmax 到芯位的距离。

    参数:
        x, y, z (float): Xmax 坐标。
        theta (float): 天顶角(度)。
        phi (float): 方位角(度)。
        z_det (float): 探测器平面海拔(米)。

    返回:
        tuple: (core_x, core_y, core_z, dmax)
            core_x, core_y, core_z (float): 芯位坐标。
            dmax (float): Xmax 到芯位的几何距离。

    说明:
        若轴向 z 分量过小(近水平)，直线与平面交点不稳定，函数返回 (nan, nan, nan, inf)。
    """
    
    theta_rad, phi_rad = np.deg2rad(theta), np.deg2rad(phi)

    # 与 helper.spherical_to_cartesian 的角度约定保持一致
    ux = np.sin(theta_rad) * np.cos(phi_rad)
    uy = np.sin(theta_rad) * np.sin(phi_rad)
    uz = np.cos(theta_rad)

    if np.abs(uz) < 1e-12:
        return np.nan, np.nan, np.nan, np.inf

    s = (z_det - z) / uz
    core_x = x + s * ux
    core_y = y + s * uy
    core_z = z_det
    dmax = np.sqrt((core_x - x) ** 2 + (core_y - y) ** 2 + (core_z - z) ** 2)

    return core_x, core_y, core_z, dmax

#--------------------------------------------------------------------------

class SWF:
    """
    球面波前 (Spherical Wave Front) 拟合类。
    
    用于定义球面波前拟合的目标函数 (chi2)，以重建簇射源点位置。
    """
    def __init__(self, x, y, z, t):
        """
        初始化 SWF 类。
        
        参数:
            x, y, z (numpy.ndarray): 天线位置坐标。
            t (numpy.ndarray): 信号到达时间。
        """
        self.x = x
        self.y = y
        self.z = z
        self.t = t
    '''
    def chi2(self, xs, ys, zs, rc):
        """
        计算卡方值 (Chi-squared)。
        
        目标是最小化观测到的时间与球面波模型预测的时间之间的差异。
        模型假设信号从源点 (xs, ys, zs) 以球面波形式传播。
        
        参数:
            xs, ys, zs (float): 假设的源点坐标。
            rc (float): 相对光速因子 (未使用，保留接口)。
            
        返回:
            float: Chi2 值。
        """
        dx = self.x - xs
        dy = self.y - ys
        dz = self.z - zs
        
        n_eff_mean = np.mean(aires.GetZHSEffectiveRefractionIndex(xs, ys, zs, np.mean(self.x), np.mean(self.y), np.mean(self.z))) # 获取有效折射率
        # 所有天线共用一个有效折射率, 合适吗????
        
        dr = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
        ts = (self.t * c / n_eff_mean - dr).mean() # unit of t is s, 估算发射时间 ts
        fmin = (self.t * c / n_eff_mean - ts) - dr # 计算残差: (t_obs - t_emit) * c/n - distance
        chi2 = (fmin ** 2 / (6e-9 * 299792458) ** 2).sum()
        return chi2
    '''
    def chi2(self, xs, ys, zs, rc):

        positions = np.column_stack((self.x, self.y, self.z))

        return atm.spherical_wave_chi2([xs, ys, zs], positions, self.t, sigma_t = 6e-9)
    
    def __call__(self, xs, ys, zs, rc):
        """
        使类实例可调用，以便 iminuit 使用。
        """
        chi2 = self.chi2(xs, ys, zs, rc)
        return chi2


def SWF_fit(x, y, z, ant_t, x0, y0, z0, site_altitude = 0.0):
    """
    执行球面波前拟合。
    
    使用 iminuit 寻找最佳的源点位置 (xs, ys, zs)。
    
    参数:
        x, y, z (numpy.ndarray): 天线位置。
        ant_t (numpy.ndarray): 信号到达时间。
        x0, y0, z0 (float): 源点坐标的初始猜测值。
        
    返回:
        tuple: (xs, ys, zs, fval)
        xs, ys, zs (float): 拟合得到的源点坐标。
        fval (float): 最小化的函数值 (chi2)。
    """
    m = iminuit.Minuit(SWF(x, y, z, ant_t), xs = x0, ys = y0, zs = z0, rc = 1)
    
    m.limits = ([-3e5, 3e5], [-3e5, 3e5], [1e3 + site_altitude, 5e4 + site_altitude], [0, 1]) # 坐标限制范围
    # 源坐标(x, y, z)的范围限制目前合理吗?????

    m.fixed = (False, False, False, True) # 固定 rc
    m.errordef = 1
    m.tol = 0.0001
    m.simplex() # 先用单纯形法粗略搜索
    m.migrad()  # 再用 MIGRAD 算法精确最小化
    m.hesse()   # 计算海森矩阵 (误差估计)
    xs = m.values["xs"]
    ys = m.values["ys"]
    zs = m.values["zs"]
    fval = m.fval
    return xs, ys, zs, fval

#--------------------------------------------------------------------------

class ADF:
    """
    角分布函数 (Angular Distribution Function) 拟合类。
    
    用于定义切伦科夫辐射角分布的拟合目标函数 (chi2)。
    考虑了地磁效应修正。
    """
    def __init__(self, x, y, z, p, xs, ys, zs, obs_altitude, p_sigma=None):
        """
        初始化 ADF 类。
        
        参数:
            x, y, z (numpy.ndarray): 天线位置。
            p (numpy.ndarray): 观测到的信号幅度或能量通量。
            xs, ys, zs (float): 簇射源点 (Xmax) 坐标。
            obs_altitude (float): 观测站海拔高度 (米)，用于计算芯位和距离。
            p_sigma (numpy.ndarray): 【新增】每根天线 Fluence 的物理传播误差 (来自 e_recons 协方差),
                用作 chi2 归一化分母。若为 None, 回退到旧的经验公式 (向后兼容)。
        """
        self.x = x
        self.y = y
        self.z = z
        self.p = p
        self.xs = xs
        self.ys = ys
        self.zs = zs
        self.obs_altitude = obs_altitude
        self.p_sigma = p_sigma
        
        # n = np.mean(aires.GetZHSEffectiveRefractionIndex(xs, ys, zs, np.mean(self.x), np.mean(self.y), np.mean(self.z))) # 计算源点到平均天线位置的有效折射率
        # self.wc = np.arccos(1 / n) # 计算切伦科夫角 (Cherenkov angle)

        n = atm.GetZHSEffectiveRefractionIndex(xs, ys, zs, np.mean(self.x), np.mean(self.y), np.mean(self.z))
        self.wc = np.arccos(1.0 / n)
    
        
    def chi2(self, theta, phi, dw, A, B, rc):
        """
        计算卡方值 (Chi-squared)。
        
        参数:
            theta (float): 簇射轴天顶角 (度)。
            phi (float): 簇射轴方位角 (度)。
            dw (float): 切伦科夫环宽度参数。
            A (float): 幅度参数。
            B (float): 地磁不对称参数 (通常固定)。
            rc (float): 未使用。
            
        返回:
            float: Chi2 值。
        """
        
        cs = coordinatesystems.cstrafo(np.deg2rad(theta), np.deg2rad(phi), magnetic_field_vector) # 坐标变换到 vxB 系统
        
        corex, corey, corez, dXmax = find_core(self.xs, self.ys, self.zs, theta, phi, self.obs_altitude) # 直接计算芯位坐标和 Xmax 到芯位的距离
        shower_core = np.array([corex, corey, corez])
        
        pos = np.array([self.x, self.y, self.z]).T
        pos_vxB = cs.transform_to_vxB_vxvxB(pos, shower_core)

        xmax_vxB = cs.transform_to_vxB_vxvxB(np.array([[self.xs, self.ys, self.zs]]), shower_core) #坐标系一致的写法, 先把 Xmax 也变到 vxB, 再在同一坐标系下算几何量
        l_ = np.sqrt((pos_vxB[:, 0] - xmax_vxB[0]) ** 2 + (pos_vxB[:, 1] - xmax_vxB[1]) ** 2 + (pos_vxB[:, 2] - xmax_vxB[2]) ** 2)
        #omega = np.arcsin(np.sqrt(pos_vxB[:, 0] ** 2 + pos_vxB[:, 1] ** 2) / l_) # 计算每个天线的视角 (viewing angle) omega
        omega = np.arcsin(np.clip(np.sqrt(pos_vxB[:, 0] ** 2 + pos_vxB[:, 1] ** 2) / np.maximum(l_, 1e-10), 0.0, 1.0)) # 数值稳定性修正, 避免输入 arcsin 的值超过 [0, 1]
        
        # 地磁效应修正
        shower_axis = helper.spherical_to_cartesian(np.deg2rad(theta), np.deg2rad(phi))
        eta = helper.get_normalized_angle(np.arctan2(pos_vxB[:, 1], pos_vxB[:, 0]))
        alpha = np.arccos(np.dot(shower_axis, magnetic_field_vector))
        f_GeoM = 1 + B * np.sin(alpha) ** 2 * np.cos(eta)
        
        ant2Xmax_dis = ((self.x - self.xs) ** 2 + (self.y - self.ys) ** 2 + (self.z - self.zs) ** 2) ** 0.5 # 天线到 Xmax 的距离
        early_late = np.square(ant2Xmax_dis / dXmax)

        f_Cerenkov = 1 / (1 + 4 * (((np.tan(omega) / np.tan(self.wc)) ** 2 - 1) / dw) ** 2) # 切伦科夫函数模型

        # 预测值
        adf = A * f_Cerenkov * f_GeoM / early_late
        
        
        # 计算残差
        # 【修改】归一化分母改用 e_recons 协方差传播得到的物理 Fluence 误差 (self.p_sigma),
        # 不再使用"10%*p + 1%*max(p)"的经验公式; 若未提供 p_sigma 则回退到旧公式 (向后兼容)。
        denom = self.p_sigma if self.p_sigma is not None else (0.1 * self.p + 0.01 * np.max(self.p))
        fmin = (self.p - adf) / denom
        chi2 = (fmin ** 2).sum()
        
        return chi2

def ADF_fit_freewc(x, y, z, ant_p, xs, ys, zs, theta0, phi0, dw0, A0, obs_altitude, ant_p_sigma=None):

    """返回原来的9个量, 再追加 wc、wc_err; 两者单位均为弧度."""

    adf = ADF(x, y, z, ant_p, xs, ys, zs, obs_altitude, ant_p_sigma)

    if len(ant_p) < 6: raise ValueError('自由 wc 的 ADF 拟合至少需要6个有效DU')

    def chi2(theta, phi, dw, A, wc):
        adf.wc = wc  # 每次使用当前试探的 wc，B 和 rc 仍固定。
        return adf.chi2(theta, phi, dw, A, 0.01, 1.0)

    # 大气计算值作为初值；测试范围0.05—3度，内部统一用弧度。
    wc_limits = np.deg2rad([0.05, 3.0])

    m = iminuit.Minuit(chi2, theta=theta0, phi=phi0, dw=dw0, A=A0, wc=float(np.clip(adf.wc, *wc_limits)))

    m.limits = ([theta0 - 1.0, theta0 + 1.0],
                [phi0 - 1.0, phi0 + 1.0],
                [0.01, 5.0],
                [A0 / 2, A0 * 1e3],
                wc_limits)

    m.errors['wc'] = np.deg2rad(0.02)
    m.errordef, m.tol = 1, 1e-4
    m.migrad()

    if not m.valid:
        m.simplex()
        m.migrad()

    m.hesse()

    # 无效结果交给外层网格搜索跳过。
    fval = m.fval if m.valid and m.fmin.has_posdef_covar else np.inf

    dw_err = m.errors['dw']
    return (m.values['theta'], m.values['phi'], m.values['dw'], m.values['A'], fval,
            m.errors['theta'], m.errors['phi'], dw_err, m.errors['A'],
            m.values['wc'], m.errors['wc'])

#--------------------------------------------------------------------------

def recons_angle(x, y, z, t, p, init_input, obs_altitude, p_sigma=None, site_altitude=0.0):  # time given in ns
    """
    联合重建簇射方向和 Xmax 位置。
    
    首先使用 SWF_fit 网格搜索最佳的源点位置 (Xmax)。
    然后使用 ADF_fit 网格搜索最佳的方向 (theta, phi) 和切伦科夫参数。
    
    参数:
        x, y, z (numpy.ndarray): 天线位置。
        t (numpy.ndarray): 到达时间。
        p (numpy.ndarray): 信号幅度/能量。
        init_input (tuple): 初始猜测 (zenith_ini, azimuth_ini, chi2Plane)。
        obs_altitude (float): 观测高度，用于计算芯位。
        
    返回:
        tuple: 重建结果 (初始角度, 平面波chi2, 重建Xmax坐标, 球面波chi2, 重建角度, dw, A, 最小chi2)。
    """
    rec_x_xmax, rec_y_xmax, rec_z_xmax, chi2Sph = np.inf, np.inf, np.inf, np.inf
    
    for x0 in xList: # 网格搜索最佳 Xmax 位置 (SWF 拟合)
        for y0 in yList:
            for z0 in zList + site_altitude:
                x_xmax, y_xmax, z_xmax, fval = SWF_fit(x, y, z, t, x0, y0, z0, site_altitude = site_altitude)
                if fval < chi2Sph:
                    chi2Sph = fval
                    rec_x_xmax = x_xmax
                    rec_y_xmax = y_xmax
                    rec_z_xmax = z_xmax
                    
    zenith_ini, azimuth_ini, chi2Plane  = init_input
    rec_dw, rec_A, rec_theta, rec_phi, fmin = np.inf, np.inf, np.inf, np.inf, np.inf
    rec_dw_err, rec_A_err, rec_theta_err, rec_phi_err = 0, 0, 0, 0
    
    rec_wc, rec_wc_err = np.nan, 0.0 # 新方法: 自由拟合 wc; free_wc = False  # 原方法：由敦煌折射率确定 wc
    
    thetalist = np.linspace(zenith_ini - 0.5, zenith_ini + 0.5, 3)
    philist = np.linspace(azimuth_ini - 0.5, azimuth_ini + 0.5, 3) # 这两个参数范围是否给的太窄, 真实情况应当是 0-90, 0-360 ????
    dwList = np.linspace(0.1, 4., 4)
    Alist = np.linspace(max(p), 3 * max(p), 3)
    
    for theta0 in thetalist: # 网格搜索最佳方向和 ADF 参数
        for phi0 in philist:
            for dw0 in dwList:
                for A0 in Alist:
                    p_sigma_masked = p_sigma[~np.isnan(p)] if p_sigma is not None else None

                    theta, phi, dw, A, fval, theta_err, phi_err, dw_err, A_err, wc, wc_err = ADF_fit_freewc(
                        x[~np.isnan(p)], y[~np.isnan(p)], z[~np.isnan(p)], p[~np.isnan(p)],
                        rec_x_xmax, rec_y_xmax, rec_z_xmax, theta0, phi0, dw0, A0,
                        obs_altitude, p_sigma_masked)
                    
                    if fval < fmin:
                        fmin = fval
                        rec_theta = theta
                        rec_phi = phi
                        rec_dw = dw
                        rec_A = A
                        rec_theta_err = theta_err
                        rec_phi_err = phi_err
                        rec_dw_err = dw_err
                        rec_A_err = A_err
                        rec_wc, rec_wc_err = wc, wc_err

    if not np.isfinite(fmin): raise RuntimeError('所有ADF初值均未得到有效拟合')

    ndf_adf = np.count_nonzero(~np.isnan(p)) - 5
    chi2_adf_red = fmin / ndf_adf if ndf_adf > 0 else np.nan

    print(f'ADF wc = {np.rad2deg(rec_wc):.6f} ± 'f'{np.rad2deg(rec_wc_err):.6f} deg, ndf = {ndf_adf}', flush=True)

    return (zenith_ini, azimuth_ini, chi2Plane, rec_x_xmax, rec_y_xmax, rec_z_xmax, chi2Sph / (len(x) - 4),
            rec_theta, rec_phi, rec_dw, rec_A, chi2_adf_red, rec_wc, rec_theta_err, rec_phi_err, rec_dw_err, rec_A_err, rec_wc_err)

#--------------------------------------------------------------------------

def f_Che(par, omega_):
    """
    切伦科夫函数模型。
    
    参数:
        par (list): [幅度, 切伦科夫角, 宽度]。
        omega_ (float): 视角。
    """

    return par[0] / (1 + 4 * (((np.tan(omega_) / np.tan(par[1])) ** 2 - 1) / par[2]) ** 2)

def f_adf(par, omega_, alpha_, phi_):
    """
    带有地磁不对称修正的 ADF 函数。
    
    参数:
        par (list): [幅度, 切伦科夫角, 宽度]。
        omega_ (float): 视角。
        alpha_ (float): 地磁角。
        phi_ (float): 方位角。
    """
    asym_corr = (1 + 0.01 * np.sin(alpha_) ** 2 * np.cos(phi_))

    return asym_corr * par[0] / (1 + 4 * (((np.tan(omega_) / np.tan(par[1])) ** 2 - 1) / par[2]) ** 2)

#--------------------------------------------------------------------------

def che_fit_chi2(omega_, data, amp0, w_c0, domega0):
    """
    切伦科夫函数拟合。
    
    使用 iminuit 进行拟合。
    
    参数:
        omega_ (numpy.ndarray): 视角。
        data (numpy.ndarray): 能量通量。
        amp0 (float): 幅度初始值。
        w_c0 (float): 切伦科夫角初始值。
        domega0 (float): 宽度初始值。
    """
    
    def che_fit_predict(amp, w_c, domega):
        predicted = f_Che([amp, w_c, domega], omega_)
        return ((data - predicted) ** 2).sum()
        # return ((data - predicted) ** 2 / (0.1 * data + 0.01 * np.max(data)) ** 2).sum()

    wc_limits = np.deg2rad([0.05, 3.0])
    w_c0 = float(np.clip(w_c0, *wc_limits))
    initial_params = {'amp': amp0, 'w_c': w_c0, 'domega': domega0}

    m = iminuit.Minuit(che_fit_predict, **initial_params)
    m.limits = [(amp0 / 10, amp0 * 1000), wc_limits, (0.01, 5.0)]
    m.fixed = (False, False, False) # 全部参数自由拟合
    m.errordef = 1
    m.tol = 1e-4
    m.migrad()
    m.hesse()
    amp_fit, amp_err = m.values["amp"], m.errors["amp"]
    w_c_fit, w_c_err = m.values["w_c"], m.errors["w_c"]
    domega_fit, domega_err = m.values["domega"], m.errors["domega"]
    chi2 = m.fval
    
    return amp_fit, w_c_fit, domega_fit, chi2, amp_err, w_c_err, domega_err

def che_fit(omega_, data, amp0, w_c0, domega0):

    amp, w_c, domega, chi2_min = np.inf, np.inf, np.inf, np.inf
    amp_err, w_c_err, domega_err = 0, 0, 0

    amp_list, domega_list = np.linspace(amp0 / 2, amp0 * 3, 5), np.linspace(0.01, domega0 + 2.0, 5)
    wc_min, wc_max = np.deg2rad(0.05), np.deg2rad(3.00)
    wc_grid = np.linspace(wc_min, wc_max, 4)
    wc_start = float(np.clip(w_c0, wc_min, wc_max))
    w_c_list = np.unique(np.append(wc_grid, wc_start))

    for amp_ in amp_list:
        for w_c_ in w_c_list:
            for domega_ in domega_list:
                fit_results = che_fit_chi2(omega_, data, amp_, w_c_, domega_) # fix_dw = 0, 全参数自由拟合
                if fit_results[3] < chi2_min:
                    amp, w_c, domega = fit_results[0], fit_results[1], fit_results[2]
                    chi2_min = fit_results[3]
                    amp_err, w_c_err, domega_err = fit_results[4], fit_results[5], fit_results[6]

    n_params = 3

    return amp, w_c, domega, chi2_min / (len(omega_) - n_params), amp_err, w_c_err, domega_err

#--------------------------------------------------------------------------

def reconstruct_em_energy(E_rad_total_GeV):
    """用 ADF 的 Geo + CE 总辐射能量（GeV）计算电磁簇射能量（EeV）。"""
    return (E_rad_total_GeV / 0.10) ** (1.0 / 2.00) if E_rad_total_GeV > 0 else np.nan

def density_and_alpha_correction(E_em_GeV, rho, alpha):
    """
    计算地磁修正后的能量。
    
    参数:
        E_em_GeV (float): 重建的地磁辐射能量 (GeV)。
        rho (float): 大气密度 (kg/m^3)。
        alpha (float): 地磁角。

    返回:
        float: 地磁修正后的能量 (GeV)。

    公式说明:
        参考自: https://arxiv.org/pdf/2507.06698v1 (公式7和图3)
    """

    density_correction = 1 - 47.90 + 47.90 * np.exp(-0.01 * (rho - 0.23)) - 0.03 * rho ** (-1) + 0.19
    
    return E_em_GeV / (density_correction ** 2 * np.sin(alpha) ** 1.06)

#--------------------------------------------------------------------------

def energy_restruction(root_path, event_number_int):

    print("Starting energy reconstruction using ADF from", root_path, ", event: ", int(event_number_int), flush = True)

    filename = os.path.splitext(os.path.basename(root_path))[0] + f"_event_{int(event_number_int)}" # 得到文件名和事件编号

    filename_escaped = filename.replace("_", "-")

    #-------------------------------------------------------------------------------------------------

    fluence_data = np.loadtxt(glob.glob(os.path.join(efield_rec_dir + filename + '/', '*reconstruction_results.txt'))[0])

    du_ids = fluence_data[:, 3].astype(int) # 从保存的重建结果中提取天线 ID 列

    rec_theta_plane, rec_phi_plane, chi2Plane = fluence_data[:, 4], fluence_data[:, 5], fluence_data[:, 6] # 从保存的重建结果中提取平面波重建的角度和 chi2 列

    nanosecond_time = fluence_data[:, 7] * 1e-9 # 从保存的重建结果中提取纳秒时间列

    positions_x, positions_y, positions_z = fluence_data[:, 8], fluence_data[:, 9], fluence_data[:, 10] # 从保存的重建结果中提取位置坐标列
    positions_z += SITE_ALTITUDE_M # 将天线位置的 z 坐标加上 1280 米的海拔高度, 2026-11-05 新加

    positions_all = np.array([positions_x, positions_y, positions_z]).T

    Fluence, Fluence_theta, Fluence_phi = fluence_data[:, 11], fluence_data[:, 12], fluence_data[:, 13] # 从保存的重建结果中提取 fluence 列
    Fluence_theta_phi = fluence_data[:, 14]
    Fluence_sigma = fluence_data[:, 15] # 【新增】物理传播得到的 Fluence 误差, 用作 ADF 拟合的 chi2 归一化分母

    obs_altitude = np.mean(positions_z) # 使用天线位置的平均高度作为观测高度

    N_time = int(fluence_data[:, 16][0]) # 从保存的重建结果中提取时间点数量

    #-------------------------------------------------------------------------------------------------

    E_rec_time_all_DUs_data = np.loadtxt(glob.glob(os.path.join(efield_rec_dir + filename + '/', '*E_rec_time_all_DUs.txt'))[0])

    E_rec_time_sph = E_rec_time_all_DUs_data.reshape(E_rec_time_all_DUs_data.shape[0], N_time, 2) # 

    #-------------------------------------------------------------------------------------------------

    init_input = [rec_theta_plane[0], rec_phi_plane[0], chi2Plane[0]] # 使用平面波重建结果作为 ADF 重建的初始输入

    rec_theta_plane, rec_phi_plane, chi2Plane, rec_x_xmax, rec_y_xmax, rec_z_xmax, \
    chi2Sph, rec_theta_sph, rec_phi_sph, rec_dw, rec_A, fmin, rec_wc, \
    rec_theta_err, rec_phi_err, rec_dw_err, rec_A_err, rec_wc_err = \
    recons_angle(positions_x, positions_y, positions_z, nanosecond_time, Fluence, init_input, obs_altitude, Fluence_sigma, site_altitude = SITE_ALTITUDE_M)


    print("Reconstructed Xmax coordinates (m) and chi2:", rec_x_xmax, rec_y_xmax, rec_z_xmax, chi2Sph, flush = True)

    print("Reconstructed shower direction (theta, phi in degrees and errors):", rec_theta_sph, rec_theta_err, rec_phi_sph, rec_phi_err, flush = True)

    print("Reconstructed ADF parameters (A, wc, dw, fmin/DOF):", rec_A, rec_wc, rec_dw, fmin, flush = True)

    print("Reconstructed ADF parameter errors (A_err, wc_err, dw_err):", rec_A_err, rec_wc_err, rec_dw_err, flush = True)

    #-------------------------------------------------------------------------------------------------

    height = atm.get_local_altitude([rec_x_xmax, rec_y_xmax, rec_z_xmax])
    print("Local altitude at reconstructed Xmax (m):", height, flush = True)

    #-------------------------------------------------------------------------------------------------

    rho = atm.get_density(height) * 1e-3  # kg/m³
    print("Reconstructed Xmax altitude:", height, "rho at reconstructed Xmax (kg/m^3):", rho, flush = True)

    #-------------------------------------------------------------------------------------------------

    shower_axis = helper.spherical_to_cartesian(np.deg2rad(rec_theta_sph), np.deg2rad(rec_phi_sph))
    print("Shower axis unit vector:", shower_axis, flush = True)

            
    alpha = np.arccos(np.dot(shower_axis, magnetic_field_vector) / (np.linalg.norm(shower_axis) * np.linalg.norm(magnetic_field_vector)))
    print("alpha:", alpha * 180 / np.pi, flush = True)

    #-------------------------------------------------------------------------------------------------

    corex, corey, corez, dXmax = find_core(rec_x_xmax, rec_y_xmax, rec_z_xmax, rec_theta_sph, rec_phi_sph, obs_altitude)
    shower_core = np.array([corex, corey, corez])
    print("Shower core:", shower_core, "dXmax:", dXmax, flush = True)


    #-------------------------------------------------------------------------------------------------

    nanosecond_time_relative = nanosecond_time - np.median(nanosecond_time) # 相对时间, 以中位数为基准
    nanosecond_time_order = np.argsort(np.argsort(nanosecond_time_relative))  # 排名: 最早->最小, 最晚->最大


    X_grid, Y_grid = np.linspace(-10000, 10000, 400), np.linspace(-10000, 10000, 400)
    XX_plot, YY_plot = np.meshgrid(X_grid, Y_grid)

    physics_Y, physics_X = -XX_plot, YY_plot # 转换为物理坐标系 (西-东, 南-北)
    physics_Z = np.zeros_like(physics_X) + obs_altitude # 平面图，Z 坐标为 0

    obs_X, obs_Y, obs_Z = rec_x_xmax - physics_X, rec_y_xmax - physics_Y, rec_z_xmax - physics_Z # 观测点坐标 (Xmax)

    L_grid = np.sqrt(obs_X ** 2 + obs_Y ** 2 + obs_Z ** 2) # 传播距离
    omega_grid = np.arccos(np.clip(shower_axis[0] * obs_X / L_grid + shower_axis[1] * obs_Y / L_grid + shower_axis[2] * obs_Z / L_grid, -1.0, 1.0)) # 视角

    plt.figure(figsize = (8, 6))
    east, north = array_layout(fluence_data[:, 1])
    plt.scatter(east, north, c='lightgray', s=28, zorder=0)
    # cbar = plt.scatter(-1 * positions_y, positions_x, c = Fluence, s = 100 + ((Fluence - np.min(Fluence)) / (np.max(Fluence) - np.min(Fluence))) * 300, edgecolors = 'k', cmap = 'viridis')
    cbar = plt.scatter(-1 * positions_y, positions_x, c = Fluence, s = 50 + nanosecond_time_order / max(len(nanosecond_time_order) - 1, 1) * 350, edgecolors = 'k', cmap = 'viridis')
    cbar = plt.colorbar()
    cbar.ax.tick_params(labelsize = 12)
    cbar.set_label(r'Fluence$\rm [eV/m^2]$', fontsize = 16)
    for i in range(len(positions_x)): plt.text(-1 * positions_y[i], positions_x[i], str(int(du_ids[i])), fontsize = 10, ha = 'left', va = 'bottom', color = 'black')
    contours = plt.contour(XX_plot, YY_plot, omega_grid, levels = [rec_wc], colors = 'teal', alpha = 0.7, linewidths = 2, linestyles = '--')
    plt.scatter(float(-1 * corey), float(corex), c = 'red', s = 100, marker = '*', label = 'Shower Core')
    plt.arrow(-1 * corey, float(corex), -500 * np.sin(np.deg2rad(rec_theta_sph)) * np.sin(np.deg2rad(rec_phi_sph)), 500 * np.sin(np.deg2rad(rec_theta_sph)) * np.cos(np.deg2rad(rec_phi_sph)), head_width = 50, head_length = 100, fc = 'red', ec = 'red')
    plt.xlabel('West-East [m]', fontsize = 16)
    plt.ylabel('South-North [m]', fontsize = 16)
    plt.title(f'{filename_escaped} \n z = {rec_theta_sph:.2f} deg, a = {rec_phi_sph:.2f} deg, chi2/dof = {fmin:.2f}', fontsize = 12)
    plt.xlim(-6000, 4000)
    # plt.ylim(-6000, 2000)
    plt.ylim(-5000, 5000)
    plt.tick_params(axis='both', which='major', labelsize=16, width=1.2, length=8)
    plt.tick_params(axis='both', which='minor', labelsize=16, width=0.6, length=4)
    for spine in plt.gca().spines.values(): spine.set_linewidth(1.5)
    for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels(): label.set_fontweight('bold')
    plt.tick_params(axis='x', pad=6)
    plt.tick_params(axis='y', pad=6)
    plt.legend(fontsize = 14, loc = 'lower left')
    plt.grid(True, linestyle='--', alpha=0.7)
    # plt.axis('equal')
    plt.savefig(os.path.join(efield_rec_dir + filename + '/', 'shower_core_position.png'), dpi = 300, bbox_inches = 'tight')
    plt.close()

    #-------------------------------------------------------------------------------------------------

    cs = coordinatesystems.cstrafo(np.deg2rad(rec_theta_sph), np.deg2rad(rec_phi_sph), magnetic_field_vector)

    R_sph2cart = rotation_m(np.deg2rad(rec_theta_plane), np.deg2rad(rec_phi_plane))
    e_theta_vxB, e_phi_vxB = cs.transform_to_vxB_vxvxB(R_sph2cart[:, 0]), cs.transform_to_vxB_vxvxB(R_sph2cart[:, 1])
    
    fluence_vxB = np.zeros((len(Fluence), 3))

    for cmp in range(3):
        a, b = e_theta_vxB[cmp], e_phi_vxB[cmp]
        fluence_vxB[:, cmp] = (a ** 2 * Fluence_theta + b ** 2 * Fluence_phi + 2 * a * b * Fluence_theta_phi)

    pos_vxB = cs.transform_to_vxB_vxvxB(positions_all, shower_core)

    #-------------------------------------------------------------------------------------------------
    
    ant2Xmax_dis = ((positions_x - rec_x_xmax) ** 2 + (positions_y - rec_y_xmax) ** 2 + (positions_z - rec_z_xmax) ** 2) ** 0.5
    early_late = np.square(ant2Xmax_dis / dXmax)

    f_vxB, f_vxvxB = fluence_vxB[:, 0] * early_late, fluence_vxB[:, 1] * early_late
    phi = helper.get_normalized_angle(np.arctan2(pos_vxB[:, 1], pos_vxB[:, 0]))
    vxB_axis = np.abs(np.sin(phi)) < np.abs(np.sin(10 * np.pi / 180)) # 定义一个小范围来判断是否接近 vxB 轴线, 避免数值问题

    #-------------------------------------------------------------------------------------------------

    f_geo_pos = np.zeros(len(positions_x))

    peak_vB_voltage, peak_vvB_voltage = np.zeros(len(positions_x)), np.zeros(len(positions_x))

    for ant in range(len(positions_x)):

        E_sph_t = np.zeros((E_rec_time_sph.shape[1], 3))
        E_sph_t[:, 0], E_sph_t[:, 1] = E_rec_time_sph[ant, :, 0], E_rec_time_sph[ant, :, 1]

        E_cart_t = np.dot(E_sph_t, R_sph2cart.T)

        E_shower_t = cs.transform_to_vxB_vxvxB(E_cart_t.T).T

        E_vxB_t, E_vxvxB_t = E_shower_t[:, 0], E_shower_t[:, 1]

        #--------------------------------------------------------------------------------------------------------------------

        env_vxB, env_vxvxB = np.abs(hilbert(E_vxB_t)), np.abs(hilbert(E_vxvxB_t)) # Hilbert envelope of each component

        env_tot = np.sqrt(env_vxB ** 2 + env_vxvxB ** 2) # Total envelope

        t_peak, half = np.argmax(env_tot), np.max(env_tot) / 2.0

        left = np.where(env_tot[:t_peak] < half)[0]
        t_start = left[-1] + 1 if len(left) > 0 else 0

        right = np.where(env_tot[t_peak:] < half)[0]
        t_end = t_peak + right[0] if len(right) > 0 else len(env_tot)

        # peak_vB_voltage[ant], peak_vvB_voltage[ant] = np.mean(E_vxB_t[t_start : t_end]), np.mean(E_vxvxB_t[t_start : t_end])

        peak_vB_voltage[ant], peak_vvB_voltage[ant] = E_vxB_t[np.argmax(env_tot)], E_vxvxB_t[np.argmax(env_tot)]

        #--------------------------------------------------------------------------------------------------------------------
        
        phi_iter = phi[ant]
        # denom = np.abs(np.sin(phi_iter)) if np.abs(np.sin(phi_iter)) >= 1e-4 else 1e-4 * np.sign(np.sin(phi_iter)) + 1e-12 # 避免除以零
        denom = np.sin(phi_iter) if np.abs(np.sin(phi_iter)) >= 1e-4 else np.copysign(1e-4, np.sin(phi_iter)) # 避免除以零
        cot_phi = np.cos(phi_iter) / denom

        E_geo_t = E_vxB_t - E_vxvxB_t * cot_phi

        # f_geo_pos[ant] = np.sum(E_geo_t ** 2) * early_late[ant] * (6.242e18 * 1e-12 * 2e-9 / 377) # 这里的地磁修正公式在 vxB_axis 区域会出现除以 sin(phi) 的问题，使用 cot_phi 来避免，同时整个表达式在 vxB_axis 区域被设置为 0

        # print(np.sum(E_vxB_t ** 2) * early_late[ant] * (6.242e18 * 1e-12 * 2e-9 / 377), np.sum(E_vxvxB_t ** 2) * early_late[ant] * (6.242e18 * 1e-12 * 2e-9 / 377), flush = True)

    #------------------------- 计算视角 omega -----------------------------------------------

    f_geo_pos = (lambda m: np.where(m, np.square(np.sqrt(np.clip(f_vxB, 0.0, None)) - (np.cos(phi) / np.maximum(np.abs(np.sin(phi)), 1e-6)) * np.sqrt(np.clip(f_vxvxB, 0.0, None))), 0.0))(~vxB_axis)
    # 这里的地磁修正公式在 vxB_axis 区域会出现除以 sin(phi) 的问题，使用 np.maximum 来避免除以零，同时 np.clip 来确保 sqrt 的输入非负，整个表达式在 vxB_axis 区域被设置为 0

    #----------------------------------------------------------------------------------------
    #-------------------------------------------------------------------------------------------------

    angle_meas = np.arctan2(peak_vvB_voltage, peak_vB_voltage) * 180 / np.pi
    # print("Measured polarization angles (degrees):", angle_meas, flush = True)

    angle_expected = np.arctan2(0.10 * pos_vxB[:, 1] / np.sqrt(pos_vxB[:, 0] ** 2 + pos_vxB[:, 1] ** 2), 1.0 + 0.10 * pos_vxB[:, 0] / np.sqrt(pos_vxB[:, 0] ** 2 + pos_vxB[:, 1] ** 2)) * 180 / np.pi
    # print("Expected polarization angles (degrees):", angle_expected, flush = True)

    angle_meas, angle_expected = angle_meas % 180, angle_expected % 180 # 将角度折叠到 [0, 180) 范围内，因为偏振方向具有 180 度周期性

    delta_angle = np.minimum(np.abs(angle_meas - angle_expected), 180 - np.abs(angle_meas - angle_expected)) # 计算测量和期望偏振角之间的最小差值，考虑到周期性
    print("Difference (degrees):", np.abs(delta_angle), flush=True)

    mean_delta_angle, median_delta_angle = np.mean(np.abs(delta_angle)), np.median(np.abs(delta_angle))
    print("Mean difference (degrees):", mean_delta_angle, "Median difference (degrees):", median_delta_angle, flush=True)

    #-------------------------------------------------------------------------------------------------
    #-------------------------------------------------------------------------------------------------
    
    '''
    #------排除指定 DU(测试用，注释掉则显示全部)--------------------------------------
    _exclude_du = {1046, 1054, 1065, 1074}
    _show_du = np.array([d not in _exclude_du for d in du_ids])

    du_ids, pos_vxB, angle_meas, delta_angle = du_ids[_show_du], pos_vxB[_show_du], angle_meas[_show_du], delta_angle[_show_du]
    #-------<<<>>>---------------------------------------------------------------
    '''
    
    plt.figure(figsize=(9, 9))
    plt.scatter(pos_vxB[:, 0], pos_vxB[:, 1], c = 'blue', s = 50, alpha = 0.8)
    for i in range(len(du_ids)): 
        
        if i == 0: 
            plt.arrow(pos_vxB[i, 0], pos_vxB[i, 1], -200, 0, head_width = 5, head_length = 20, fc = 'red', ec = 'red', label = 'Geomagnetic')
            plt.arrow(pos_vxB[i, 0], pos_vxB[i, 1], -1 * pos_vxB[i, 0] / np.sqrt(pos_vxB[i, 0] ** 2 + pos_vxB[i, 1] ** 2) * 20, -1 * pos_vxB[i, 1] / np.sqrt(pos_vxB[i, 0] ** 2 + pos_vxB[i, 1] ** 2) * 20, head_width = 5, head_length = 20, fc = 'blue', ec = 'blue', label = 'Charge-excess')
            plt.arrow(pos_vxB[i, 0], pos_vxB[i, 1], -200 -1 * pos_vxB[i, 0] / np.sqrt(pos_vxB[i, 0] ** 2 + pos_vxB[i, 1] ** 2) * 20, -1 * pos_vxB[i, 1] / np.sqrt(pos_vxB[i, 0] ** 2 + pos_vxB[i, 1] ** 2) * 20, head_width = 5, head_length = 20, fc = 'black', ec = 'black', label = 'Expected')
            # plt.plot([pos_vxB[i, 0], 0], [pos_vxB[i, 1], 0], 'k--', linewidth = 0.5, alpha = 0.5)

            if (-200 -1 * pos_vxB[i, 0] / np.sqrt(pos_vxB[i, 0] ** 2 + pos_vxB[i, 1] ** 2) * 20) * (-200 * np.cos(np.deg2rad(angle_meas[i]))) \
            + (-1 * pos_vxB[i, 1] / np.sqrt(pos_vxB[i, 0] ** 2 + pos_vxB[i, 1] ** 2) * 20) * (-200 * np.sin(np.deg2rad(angle_meas[i]))) < 0:
                plt.arrow(pos_vxB[i, 0], pos_vxB[i, 1], 200 * np.cos(np.deg2rad(angle_meas[i])), 200 * np.sin(np.deg2rad(angle_meas[i])), head_width=5, head_length=20, fc='green', ec='green', label = 'Measured')
            else:
                plt.arrow(pos_vxB[i, 0], pos_vxB[i, 1], -200 * np.cos(np.deg2rad(angle_meas[i])), -200 * np.sin(np.deg2rad(angle_meas[i])), head_width=5, head_length=20, fc='green', ec='green', label = 'Measured')
    
        else:
            plt.arrow(pos_vxB[i, 0], pos_vxB[i, 1], -200, 0, head_width = 5, head_length = 20, fc = 'red', ec = 'red')
            plt.arrow(pos_vxB[i, 0], pos_vxB[i, 1], -1 * pos_vxB[i, 0] / np.sqrt(pos_vxB[i, 0] ** 2 + pos_vxB[i, 1] ** 2) * 20, -1 * pos_vxB[i, 1] / np.sqrt(pos_vxB[i, 0] ** 2 + pos_vxB[i, 1] ** 2) * 20, head_width = 5, head_length = 20, fc = 'blue', ec = 'blue')
            plt.arrow(pos_vxB[i, 0], pos_vxB[i, 1], -200 -1 * pos_vxB[i, 0] / np.sqrt(pos_vxB[i, 0] ** 2 + pos_vxB[i, 1] ** 2) * 20, -1 * pos_vxB[i, 1] / np.sqrt(pos_vxB[i, 0] ** 2 + pos_vxB[i, 1] ** 2) * 20, head_width = 5, head_length = 20, fc = 'black', ec = 'black')
            # plt.plot([pos_vxB[i, 0], 0], [pos_vxB[i, 1], 0], 'k--', linewidth = 0.5, alpha = 0.5)

            if (-200 -1 * pos_vxB[i, 0] / np.sqrt(pos_vxB[i, 0] ** 2 + pos_vxB[i, 1] ** 2) * 20) * (-200 * np.cos(np.deg2rad(angle_meas[i]))) \
            + (-1 * pos_vxB[i, 1] / np.sqrt(pos_vxB[i, 0] ** 2 + pos_vxB[i, 1] ** 2) * 20) * (-200 * np.sin(np.deg2rad(angle_meas[i]))) < 0:
                plt.arrow(pos_vxB[i, 0], pos_vxB[i, 1], 200 * np.cos(np.deg2rad(angle_meas[i])), 200 * np.sin(np.deg2rad(angle_meas[i])), head_width=5, head_length=20, fc='green', ec='green')
            else:
                plt.arrow(pos_vxB[i, 0], pos_vxB[i, 1], -200 * np.cos(np.deg2rad(angle_meas[i])), -200 * np.sin(np.deg2rad(angle_meas[i])), head_width=5, head_length=20, fc='green', ec='green')

        plt.text(pos_vxB[i, 0] - 150, pos_vxB[i, 1] + 40, rf"{du_ids[i]},$\Delta\beta$={delta_angle[i]:.1f}deg", fontsize = 12, color = 'black')
    
    # plt.scatter(0, 0, c = 'black', s = 150, marker = '+')
    plt.title(f'{filename_escaped} \n z = {rec_theta_sph:.2f} deg, a = {rec_phi_sph:.2f} deg, chi2/dof = {fmin:.2f}', fontsize = 12)
    plt.xlabel(r'$\hat{v} \times \hat{B}$ [m]', fontsize = 20)
    plt.ylabel(r'$\hat{v} \times (\hat{v} \times \hat{B})$ [m]', fontsize = 20)
    plt.tick_params(axis='both', which='major', labelsize=16, width=1.2, length=8)
    plt.tick_params(axis='both', which='minor', labelsize=16, width=0.6, length=4)
    for spine in plt.gca().spines.values(): spine.set_linewidth(1.5)
    for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels(): label.set_fontweight('bold')
    plt.tick_params(axis='x', pad=6)
    plt.legend(fontsize = 12, loc = 'best')
    x_axis_center = (pos_vxB[:, 0].max() + pos_vxB[:, 0].min()) / 2 # 计算数据在 vxB 平面上的中心位置
    y_axis_center = (pos_vxB[:, 1].max() + pos_vxB[:, 1].min()) / 2
    half_range = max(pos_vxB[:, 0].max() - pos_vxB[:, 0].min(), pos_vxB[:, 1].max() - pos_vxB[:, 1].min()) / 2 # 取 x 和 y 跨度的最大值，确保两轴范围一致
    margin = half_range * 0.15 # 加上 10~20% 边距，让箭头不贴边
    plt.xlim(x_axis_center - half_range - margin, x_axis_center + half_range + margin)
    plt.ylim(y_axis_center - half_range - margin, y_axis_center + half_range + margin)
    # plt.axis("square")
    plt.axis("equal")
    plt.savefig(os.path.join(efield_rec_dir, filename, 'polarization_map_shower_plane.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    #--------------------------------------------------------------------------------------------------

    obs = np.array([rec_x_xmax - positions_x, rec_y_xmax - positions_y, rec_z_xmax - positions_z])
    l = np.sqrt((positions_x - rec_x_xmax) ** 2 + (positions_y - rec_y_xmax) ** 2 + (positions_z - rec_z_xmax) ** 2)

    u_ant = obs / l
    w = np.arccos(np.clip(np.dot(shower_axis, u_ant), -1.0, 1.0))
    
    #---------------------- 拟合切伦科夫分布 ---------------------------------------------------
    
    omega_c, dw = rec_wc, rec_dw # 使用 ADF 重建得到的结果作为初始值，避免拟合陷入局部最小值
    
    if int(np.count_nonzero(~vxB_axis)) >=4: chi2_che = che_fit(w[~vxB_axis], f_geo_pos[~vxB_axis], max(f_geo_pos[~vxB_axis]), omega_c, dw)
    else: chi2_che = np.zeros(7)

    f_che_pars = np.array([chi2_che[0], chi2_che[1], chi2_che[2]])

    chi2_che_err = np.array([chi2_che[4], chi2_che[5], chi2_che[6]])

    print("Initial Che parameters:", f_che_pars, "with errors:", chi2_che_err, "Chi2/dof", chi2_che[3], flush = True)

    #---------------------- 计算辐射能量 ------------------------------------------------------
    
    def compute_radiation_energy(amp, wc, dw, control):

        if control == "ldf":
            integral = integrate.quad(lambda omega: omega * f_Che([amp, wc, dw], omega), 0, 0.1,
                                      points = [wc] if 0 < wc < 0.1 else None, epsabs = 0, epsrel = 1e-8)[0]

            return 2 * np.pi * dXmax ** 2 * integral / 1e9 # fluence：eV/m²；乘面积后为 eV，再转换为 GeV。

        if control == "adf":
            integral = integrate.dblquad(lambda omega, phi: omega * f_adf([amp, wc, dw], omega, alpha, phi),
                                         0, 2 * np.pi, lambda phi: 0, lambda phi: 0.1, epsabs = 0, epsrel = 1e-8)[0]

            return dXmax ** 2 * integral / 1e9 # 方位角已经积分，乘距离平方后将 eV 转为 GeV。

    # 第 0 行：纯地磁 LDF 参数；第 1 行：总电场 fluence 的 ADF 参数。
    adf_pars = np.array([rec_A, rec_wc, rec_dw], dtype = float)
    energy_pars = np.array([f_che_pars, adf_pars], dtype = float)

    # energy_pars_err = np.array([chi2_che_err, [rec_A_err, 0.0, rec_dw_err]], dtype = float) # ADF 没有输出 wc 的误差，因此目前不传播这一项。
    energy_pars_err = np.array([chi2_che_err, [rec_A_err, rec_wc_err, rec_dw_err]], dtype = float)  # 延续目前按参数独立处理的误差近似。

    energy_GeV, energy_err_GeV = np.zeros(2), np.zeros(2)
    energy_functions = ["ldf", "adf"]


    for method in range(2):

        if method == 0 and int(np.count_nonzero(~vxB_axis)) < 4: continue

        pars, funcs = energy_pars[method], energy_functions[method]
        energy_GeV[method] = compute_radiation_energy(*pars, funcs)
        energy_changes = np.zeros(3)

        for j in range(3):

            sigma = energy_pars_err[method, j]
            if sigma == 0: continue

            # 小步长计算数值导数，再乘参数误差，进行一阶误差传播。
            step = 1e-4 * abs(pars[j])

            pars_plus, pars_minus = pars.copy(), pars.copy()
            pars_plus[j] += step
            pars_minus[j] -= step

            derivative = (compute_radiation_energy(*pars_plus, control = funcs) - compute_radiation_energy(*pars_minus, control = funcs)) / (2 * step)

            energy_changes[j] = derivative * sigma

        # 暂按参数独立处理，合并各参数产生的能量误差。
        energy_err_GeV[method] = np.sqrt(np.sum(energy_changes ** 2))

    E_rad_geo_GeV, E_rad_total_GeV = energy_GeV
    E_rad_geo_err_GeV, E_rad_total_err_GeV = energy_err_GeV

    print(f'纯地磁辐射能量: {E_rad_geo_GeV:.6e} ± 'f'{E_rad_geo_err_GeV:.6e} GeV', flush = True)
    print(f'总辐射能量（地磁与电荷过剩）: {E_rad_total_GeV:.6e} ± 'f'{E_rad_total_err_GeV:.6e} GeV', flush = True)

    #------------------------------------------------------------------------------------------------

    E_rec_EeV = reconstruct_em_energy(E_rad_total_GeV)
    print(f'重建电磁簇射能量: {E_rec_EeV:.6e} EeV', flush = True)
    
    #------------------------------------------------------------------------------------------------
    #------------------------------ 绘制切伦科夫拟合结果 ------------------------------------------------

    # print("energy flux:", Fluence * early_late, flush = True)
    # print("energy flux error:", Fluence_sigma * early_late, flush = True)

    plt.figure(figsize = (8, 6))

    w_line = np.linspace(0, 0.1, 200)
    f_che_line_as = f_Che(adf_pars, w_line) # 这里的 phi 参数对拟合曲线影响较小，暂时固定为 0 来展示 ADF 曲线
    # f_che_line = f_Che(f_che_pars, w_line)

    # plt.plot(w_line * 180 / np.pi, f_che_line, color = 'blue', label = 'Fitted distribution')
    # plt.scatter(w[~vxB_axis] * 180 / np.pi, f_geo_pos[~vxB_axis], color = 'blue', label = 'Data points')
    plt.plot(w_line * 180 / np.pi, f_che_line_as, color = 'red')#, label = 'Asymmetric ADF function')
    plt.errorbar(w * 180 / np.pi, Fluence * early_late, yerr = Fluence_sigma * early_late, fmt = 's', color = 'red')
    # plt.errorbar(w * 180 / np.pi, Fluence * early_late, yerr = 0.1 * Fluence * early_late + 0.01 * np.max(Fluence * early_late), fmt = 's',  color = 'red')
    for j_, du_ in enumerate(du_ids): plt.text(w[j_] * 180 / np.pi, Fluence[j_] * early_late[j_], f'DU{int(du_)}', fontsize=8, color='gray', alpha=0.8, ha='left', va='bottom')
    # plt.errorbar(w[~vxB_axis] * 180 / np.pi, f_geo_pos[~vxB_axis], yerr = f_geo_pos[~vxB_axis] * 0.1 + 0.01 * np.max(f_geo_pos[~vxB_axis]), fmt = 'o', color = 'blue', label = 'Data points')
    # plt.errorbar(w[~vxB_axis] * 180 / np.pi, f_geo_pos[~vxB_axis], yerr = np.sqrt(f_geo_pos[~vxB_axis]), fmt = 'o', color = 'blue', label = 'Data points')
    # plt.axvline(x = f_che_pars[1] * 180 / np.pi, color = 'blue', linestyle = '--', label = f'Cherenkov angle: {f_che_pars[1] * 180 / np.pi:.2f} deg')
    plt.axvline(x = rec_wc * 180 / np.pi, color = 'red', linestyle = '--', label = f'ADF Cherenkov angle: {rec_wc * 180 / np.pi:.2f} deg')
    plt.xlabel(r'$\omega$ [deg]', fontsize = 16)
    plt.ylabel(r'Fluence [$\rm eV/m^2$]', fontsize = 16)
    # plt.title('Cherenkov Angle Distribution', fontsize = 18)
    plt.title(f'{filename_escaped} \n z = {rec_theta_sph:.2f} deg, a = {rec_phi_sph:.2f} deg, chi2/dof = {fmin:.2f}', fontsize = 12)
    plt.tick_params(axis='both', which='major', labelsize=16, width=1.2, length=8)
    plt.tick_params(axis='both', which='minor', labelsize=16, width=0.6, length=4)
    for spine in plt.gca().spines.values(): spine.set_linewidth(1.5)
    for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels(): label.set_fontweight('bold')
    plt.tick_params(axis='x', pad=6)
    plt.tick_params(axis='y', pad=6)
    plt.legend(fontsize = 12, loc = 'upper right')
    plt.xlim(0, 3.0)
    plt.grid(False)
    # plt.ylim(0, max(f_geo_pos) * 1.1)
    plt.savefig(os.path.join(efield_rec_dir + filename + '/', 'che_fit_figure.png'), dpi = 300)
    plt.close()

    #----------------------------------------------------------------------------------------
    
    shower_output = np.array([rec_x_xmax, rec_y_xmax, rec_z_xmax, chi2Sph,
                              rec_theta_sph, rec_theta_err, rec_phi_sph, rec_phi_err,
                              rec_A, rec_A_err, rec_wc, rec_wc_err, rec_dw, rec_dw_err, fmin,
                              height, rho, alpha, corex, corey, corez, dXmax,
                              chi2_che[0], chi2_che[4], chi2_che[1], chi2_che[5],
                              chi2_che[2], chi2_che[6], chi2_che[3],
                              E_rad_total_GeV, E_rad_total_err_GeV, E_rad_geo_GeV, E_rad_geo_err_GeV,
                              E_rec_EeV])

    np.savetxt(os.path.join(efield_rec_dir + filename + '/', 'shower_output.txt'), shower_output, fmt = '%.6e')

    #----------------------------------------------------------------------------------------

    print("------------------------------------------------------------------------------------------------", flush = True)
    print('\n', flush = True)

    #----------------------------------------------------------------------------------------

    return w, Fluence * early_late, delta_angle

#--------------------------------------------------------------------------
#--------------------------------------------------------------------------

def reconstruct_by_path_index(root_path, entry):

    root_path = str(root_path)

    if efield_recons_from_efield_PWF(root_path, entry) != 0:
        return None

    energy_restruction(root_path, entry)

    return root_path, entry

#--------------------------------------------------------------------------

def reconstruct_by_run_event(run_number, event_number):

    from pathlib import Path

    root_dir = Path('/sharegp/project/Grand/saveroot/')

    root_files = sorted(root_dir.rglob(f'Trigger_*_RUN{run_number}_*_calibrated.root'))

    if not root_files:
        print(f'未找到 RUN{run_number} 对应的 ROOT 文件')
        return

    for root_path in root_files:

        with uproot.open(root_path) as root_file:

            event_numbers = root_file['teventadc']['event_number'].array(library = 'np')
            indices = np.flatnonzero(event_numbers == event_number)

        if len(indices) == 0: continue

        entry = int(indices[0])
        root_path = str(root_path)

        print(f'ROOT file: {root_path}', flush = True)
        print(f'Run number: {run_number}, Event number: {event_number}, Entry: {entry}', flush = True)

        return reconstruct_by_path_index(root_path, entry)

    print(f'未找到 RUN{run_number} 中的 event_number = {event_number}')

#--------------------------------------------------------------------------

if __name__ == '__main__':

    # Method 1: Run number + Event number
    reconstruct_by_run_event(10502, 10652)

    # Method 2: ROOT file path + Entry index
    # reconstruct_by_path_index('/path/to/file_calibrated.root', 0)

#--------------------------------------------------------------------------