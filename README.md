# pmo_scripts

敦煌 DU 阵列数据分析脚本：从 ROOT 文件读取事件数据，完成时间戳/时间的提取、
时间/位置标定、因果律（causality）匹配、时间差指纹过滤与定制化筛选，
并用平面波模型（PWM）、PWF 精修、球面波模型（SWM/SWF）与切伦科夫环幅度分布
拟合（ADF）得到出射方向，最后输出拟合参数与可视化图表。

按数据来源分三种输入布局（由 `loop.py --reader` 选择）：

| reader | 输入（`--base-path`） | TTree / 布局 | 说明 |
| --- | --- | --- | --- |
| `trigger`（默认） | 目录 `base-path/<date>/Trigger*.root` | `teventadc` | 真实触发数据，含 `gps_time`、`trace_0..3`（F/X/Y/Z）；需给 `start`/`end` 日期范围 |
| `coreas` | 目录，递归扫描 `**/adc_*.root` | `tadc` | CoREAS/Dunhuang 模拟，`trace_ch` 形状 `(n_du, 3, n_time)`（X/Y/Z），无 `gps_time`，逐事件内嵌 `du_xyz`（取自 run tree 的 `du_xyz`）|
| `starshape` | 目录（递归扫描 `*stshp*.root`）或单个 `*stshp*.root` 文件 | 三个 collection | StarShape（ZHAireS）模拟，无 `gps_time`/`du_id`/`du_nanoseconds`，逐事件内嵌 `det_pos`（并复制成 `du_xyz`）|

> `coreas` / `starshape` **仅由 `--base-path` 限定分析文件**，不需要日期参数
> （即使传了也会被忽略），输出分别固定落在 `coreas/`、`starshape/` 子目录
> （不按日期分目录）。`trigger` 仍需 `start`/`end` 日期范围。

trigger 的 TTree 类型由 `readroot/common.py` 的 `find_event_tree_key` 自动识别；
`coreas` / `starshape` 由各自的专用 reader（`readroot/read_coreas.py`、
`readroot/read_starshape.py`）读取，均把逐事件探测器布局写入 matching YAML 的
`du_xyz` 字段（StarShape 另存 `det_pos`）。`main.py` 只认 `du_xyz`。

## 目录结构

```
.
├── loop.py                     # 批量驱动：read → 标定（trigger）→ main → PDF
├── main.py                     # 单文件主入口：matching（默认跳过）→ fingerprint（默认跳过）→ PWM → 筛选 → SWM → PWM
├── logger_config.py            # 统一日志配置（loguru）
├── du_pair_theoretical.py      # 由坐标文件生成/加载 DU 对理论时间差
├── du_coords_CoreasDC2.txt     # CoREAS DC2 静态坐标（根目录）
├── environment.yml             # 推荐 conda 环境
├── readroot/
│   ├── common.py               # TTree 识别、时间映射、YAML 读写等公共函数
│   ├── read_header.py          # trigger：读取 du_id / gps_time / du_nanoseconds → <file>.yaml
│   ├── read_trace.py           # trigger：读取波形并计算 [left:right] 内 ADC 峰值 → <file>_<ch>.yaml
│   ├── read_coreas.py          # coreas：读取 tadc 并合并 companion 文件 → 逐事件 du_xyz/truth YAML
│   ├── read_starshape.py       # starshape：读取 SimShower/SimEfield 等 collection → 逐事件 du_xyz/det_pos/truth YAML
│   └── tests/                  # trigger YAML reader 测试
├── find_event/
│   ├── io.py                   # 读取 DU 坐标文件
│   ├── matching_times_graph.py # 因果律匹配（causality matching，主用）
│   ├── matching_times.py       # 因果律匹配（旧实现，保留）
│   ├── time_difference_fingerprint.py  # 时间差指纹过滤（剔除固定源）
│   ├── plane_wave_model_gradient.py    # 平面波模型（PWM）拟合（主用）
│   ├── spherical_wave_model_nopenal.py # 球面波模型（SWM）拟合（主用）
│   ├── pwf_refine.py           # PWM 方向 PWF 精修
│   ├── plane_wave_model.py / spherical_wave_model.py  # 早期模型实现（保留）
│   ├── shower_footprint_filter.py      # PWM 与 SWM 之间的定制化筛选（footprint + ring cut）
│   ├── time_offset.py          # DU 时间偏移配置（旧）
│   ├── estimation.py / plotting.py / utils.py / background_rejection.py  # 估计、绘图与通用工具
│   └── ...
├── calibration/
│   ├── run_calibration.py      # 标定编排：RTK 位置 + DU 状态 + 时间标定 → <stem>_calibrated.yaml
│   ├── rtk_positions.py        # du_gps → du_xyz；默认布局 _gp65_rtksort.txt + RTK CSV
│   ├── du_status.py            # status_X/Y/Z；默认根目录 du_status_hourly/
│   ├── time_calibration.py     # 按事例 datetime 选日表并施加 time_offset
│   ├── time_position_offset.py # offset 窗口 CSV 读取
│   ├── GRAND_GP65_RTK_positions_with13.csv  # RTK 位置表
│   ├── _gp65_rtksort.txt       # RTK 默认布局表（ID x y z）
│   ├── jul24_locked_xyz_additive_utc.csv    # 固定时间窗标定表（可用 --offset-csv 指定）
│   ├── time_offset_by_day/     # 默认按日时间偏移 CSV
│   ├── du_status_hourly/       # DU 状态小时表
│   └── tests/                  # 标定/loop CLI 测试
├── reconstruction_candidate/   # 当前重建链 + 旧模块/旧文档
├── saveroot/                   # 独立 PyROOT 选择/标定工具（需 ROOT 环境）
├── restoration/                # 旧重建链快照 — 不要修改
├── docs/                       # 本地计划/审查/解决方案（gitignored）
└── requirements.txt
```

## 安装

推荐使用仓库自带的 conda 环境（Python 3.10.8，包含固定版本的流水线依赖）：

```bash
conda env create -f environment.yml
conda activate pmo_scripts
```

也可以使用已有的 Python 3.10 环境：

```bash
pip install -r requirements.txt
```

主要依赖：`numpy`、`scipy`、`numba`、`matplotlib`、`scienceplots`、`loguru`、
`uproot`、`pyyaml`；测试依赖 `pytest`、`pytest-cov`。绘图到 PDF 合并需要
`Pillow`（`loop.py` 中可选，缺失时跳过 PDF 生成）；重建/标定需要 `iminuit`、
`h5py`、`awkward`。`saveroot/` 需要额外的 PyROOT/ROOT 环境（环境文件不包含
ROOT；可使用已有 ROOT 环境或在独立 env 中从 conda-forge 安装 `root`）。

## 使用

### 1. 批量驱动 `loop.py`

默认只打印将要执行的命令，加 `--run` 才会真正执行：

```bash
# 只预览命令（trigger：需给日期范围）
python loop.py 2025-01-01T00:00:00 2025-01-01T23:59:59

# 真正执行（trigger 数据）
python loop.py 2025-01-01T00:00:00 2025-01-01T23:59:59 --run --jobs 4

# 处理 CoREAS 模拟数据（无需日期，--base-path 指向目录）
python loop.py --reader coreas --base-path /path/to/sim \
    --out-dir-base ../Reco_Dir --run

# 处理 StarShape 模拟数据（无需日期；--base-path 可为目录或单个 ROOT 文件）
python loop.py --reader starshape \
    --base-path /path/to/Proton_EeV_Mazongshan_stshp_2100Events.root \
    --out-dir-base ../Reco_StarShape --max-events 10 --run
```

`loop.py` 对每个 ROOT 文件依次执行：

1. read 阶段：trigger 用 `readroot/read_header.py`（`--with-signal` 时改用
   `readroot/read_trace.py`）；`--reader coreas` 用 `readroot/read_coreas.py`，
   `--reader starshape` 用 `readroot/read_starshape.py`；
2. 标定步骤（仅 trigger）：`loop.py` 调用一次 `calibration/run_calibration.py
   <read_yaml> --output <stem>_calibrated.yaml`，一次完成三个子步骤：
   - **RTK 位置**：`calibration/rtk_positions.py` 按 `--layout`（默认
     `calibration/_gp65_rtksort.txt`）的 `du_id → xyz` 匹配
     `calibration/GRAND_GP65_RTK_positions_with13.csv`（布局表 `(x, -y)` 与 CSV `new_cs`
     只差 y 反号，残差 <5 m 才算命中），把每根天线的 `du_xyz` 写入 YAML（取该记录
     `new_cs` 三列原值，不旋转）；布局表没有的 DU 才回落 `du_gps` 最近邻（板载 GPS
     ~330 m，500 m 间距下会复用邻居记录并告警）；
   - **DU 状态**：`calibration/du_status.py` 按事例时间从
     `calibration/du_status_hourly/` 读取状态，写 `status_X` / `status_Y` / `status_Z`；
   - **时间标定**：`calibration/time_calibration.py` 按每个事例自带的 `datetime` 从
     `calibration/time_offset_by_day/` 选择最近日表并加 `time_offset_add_ns`，写
     `toffset` / `calibration` 字段。
   结果落在单个 **`<stem>_calibrated.yaml`**；`--skip-position` /
   `--skip-time-calibration` 只跳过对应子步骤，输出文件名仍是 `_calibrated.yaml`。
3. `main.py` 以 `_calibrated.yaml`（trigger）或 reader 产出的 matching YAML
   （coreas/starshape）为输入，坐标从 YAML 的逐事例 `du_xyz` 派生为
   `<stem>_du_xyz.txt`（无 `--det-pos` 参数）。**`main.py` 不做任何标定**：时间偏移由
   标定步骤施加，坐标以 YAML 的 `du_xyz` 为准；`--skip-position` 跳过位置子步骤或
   reader 未写 `du_xyz` 时，`main.py` 报错退出（返回码 2）而不是猜一张表。
4. `main.py` 默认跳过 matching/fingerprint，直接做 PWM → 定制化筛选 → SWM → PWM；
   需要完整匹配/指纹时显式传 `--no-skip-matching --no-skip-fingerprint`。
5. 把当日产生的 PNG 合并为同名 PDF（需 Pillow）。

常用参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `start` `end` | 无（`trigger` 必填） | 时间范围，格式 `YYYY-MM-DDThh:mm:ss`；仅 `trigger` 使用，coreas/starshape 忽略 |
| `--reader` | `trigger` | 输入布局：`trigger` / `coreas` / `starshape` |
| `--base-path` | `/sharegp/project/Grand/DunhuangData/ROOTFile/TD` | trigger：含 `base-path/<date>/Trigger*.root` 的目录；coreas：递归扫描 `adc_*.root` 的目录；starshape：递归扫描 `*[sS]tshp*.root`（大小写不敏感，兼容 `Stshp_...` / `..._stshp_...`）的目录，或单个 `*[sS]tshp*.root` 文件 |
| `--out-dir-base` | `../Reco_Dir` | 输出根目录（trigger 按 `yyyy/mm/dd` 组织；coreas/starshape 分别固定落在 `coreas/`、`starshape/`） |
| `--run` | 关 | 实际执行；否则仅打印命令（不创建输出目录、不写文件） |
| `--jobs` | `1` | 并行 worker 数 |
| `--limit` | `0` | 限制处理文件数（0=全部） |
| `--skip-read` | 关 | 跳过 read 阶段 |
| `--skip-position` | 关 | 跳过标定中的 RTK 位置子步骤（不写 `du_xyz`）；输出仍为 `_calibrated.yaml` |
| `--skip-time-calibration` | 关 | 跳过标定中的时间子步骤（不写 `toffset`/`calibration`；事例保持原始时间，`main.py` 不再补标）；输出仍为 `_calibrated.yaml` |
| `--only-read` | 关 | 只跑 read（trigger 另加标定流水线），不跑 `main.py` 与 PDF 合并 |
| `--with-signal` | 关 | 读取波形/幅值，并让 `main.py` 处理信号 |
| `--left` / `--right` | `0` / `512` | `read_trace`（trigger）与 coreas reader 的采样窗口区间；starshape 无窗口概念，不透传 |
| `--channel` | `XY` | 匹配文件通道后缀：`F`/`X`/`Y`/`Z`/`XY` |
| `--skip-matching` / `--no-skip-matching` | 开 | 跳过因果律匹配阶段（`--no-skip-matching` 可关闭） |
| `--skip-fingerprint` / `--no-skip-fingerprint` | 开 | 跳过指纹过滤阶段（`--no-skip-fingerprint` 可关闭） |
| `--force-recompute` | 关 | 忽略已有 `_matched`/`_PWM`/`_SWM` 缓存并重算 |
| `--max-events` | `0` | 转发给 coreas/starshape reader，只读前 N 个事件（0=全部） |
| `--max-radius` | `0` | **仅 `--reader coreas` 生效**：按水平半径 `sqrt(x²+y²) ≤ R`（米，几何原点）只保留中心致密阵列的 DU，取空的事件整条丢弃；`0`=不裁剪。starshape/trigger 显式传入时静默忽略 |
| `--min-detectors` | `5` | 匹配阶段最少探测器数，转发给 `main.py` |
| `--skip-footprint` | trigger 关；coreas/starshape 强制开 | 跳过定制化 footprint 形状筛选；sim 默认/强制跳过（无 CLI 覆盖），见下文差异说明 |
| `--skip-ringcut` | trigger 关；coreas/starshape 强制开 | 跳过定制化 d_max ring cut；sim 默认/强制跳过（无 CLI 覆盖），见下文差异说明 |
| `--offset-csv` | `None`（按事件选 `calibration/time_offset_by_day/` 最近日表） | 时间标定步骤使用的固定标定 CSV；指定后覆盖按日选择（例如 `calibration/jul24_locked_xyz_additive_utc.csv`） |

`--skip-matching` 与 `--skip-fingerprint` 默认对所有 reader 都启用（跳过 matching/fingerprint）。
显式传入 `--skip-matching`/`--no-skip-matching`（指纹同理）可覆盖该默认。

> 说明：这两个阶段是面向真实触发数据设计的——因果律匹配用于剔除偶然符合，
> 指纹过滤用于剔除固定重复源。需要做完整匹配/指纹时请显式传入
> `--no-skip-matching --no-skip-fingerprint`。

坐标没有开关：`main.py` 一律用 matching YAML 的逐事例 `du_xyz`。trigger 由 `loop.py`
的 rtk 位置步骤写入，coreas 由 reader 从 run tree 写入，starshape 由 reader 把逐事例
`det_pos` 复制过来；YAML 缺 `du_xyz` 时 `main.py` 报错退出。

### 2. 单文件分步执行

`read_header`（trigger，读取 du_id / gps_time / du_nanoseconds）：

```bash
python readroot/read_header.py /path/to/Trigger_xxx.root \
    --date 2025/01/01 --out_dir_base ../Reco_Dir
# 输出 ../Reco_Dir/2025/01/01/Trigger_xxx.yaml
```

`read_trace`（trigger，读取波形并计算区间内 ADC 峰值）：

```bash
python readroot/read_trace.py /path/to/Trigger_xxx.root \
    --left 0 --right 512 --channel XY \
    --date 2025/01/01 --out_dir_base ../Reco_Dir
# 输出 ../Reco_Dir/2025/01/01/Trigger_xxx_XY.yaml
```

`read_coreas` / `read_starshape`（模拟数据，可选 `--with-signal`、`--max-events`）：

```bash
python readroot/read_coreas.py /path/to/adc_0001-0100_L1_1.root \
    --date 2025/01/01 --out_dir_base ../Reco_Dir --with-signal
python readroot/read_starshape.py /path/to/*_stshp_*Events.root \
    --out_dir_base ../Reco_StarShape --max-events 10
```

`main.py`（对匹配文件做方向重建）：

```bash
python main.py ../Reco_Dir/2025/01/01/Trigger_xxx_calibrated.yaml \
    --fig_name Trigger_xxx
```

`main.py` 参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `matching_file` | 必填 | read 阶段产出的 YAML 文件 |
| `--fig_name` | 输入文件名（去 `.yaml`） | 图表输出前缀 |
| `--with-signal` | 关 | 启用信号幅值相关处理 |
| `--force-recompute` | 关 | 忽略缓存重算 |
| `--skip-matching` / `--no-skip-matching` | 开 | 跳过匹配阶段（`--no-skip-matching` 可关闭）；默认跳过 |
| `--skip-fingerprint` / `--no-skip-fingerprint` | 开 | 跳过指纹阶段（`--no-skip-fingerprint` 可关闭）；默认跳过 |
| `--min-detectors` | `5` | 匹配阶段最少探测器数 |
| `--skip-footprint` | 关 | 跳过 PWM→SWM 之间的 footprint 形状筛选 |
| `--skip-ringcut` | 关 | 跳过 PWM→SWM 之间的 d_max ring cut |
| `--skip-pwf-refine` | 关 | 跳过 PWM 方向的 PWF 精修（默认启用：把 PWM 方向反射到 `zenith≤90` 后，对同一组成对平面波残差重新最小化；消除 PWM 的镜像解（`zenith>90`）与残余天顶偏差） |

## 三者（trigger / coreas / starshape）刻意差异

三类输入共享 `loop.py` 的同一套 read→`main.py`→合并 PDF 流程，但以下差异是**刻意设计**，
并非缺陷：

| 行为 | trigger | coreas / starshape |
| --- | --- | --- |
| `start` / `end` 位置参数 | **必填**（缺则报错退出） | 可选并忽略（模拟数据无 wall-clock 日期） |
| `--base-path` 含义 | 只作**日期前缀**，实际文件由 `base-path/<yyyy>/<mm>/<dd>/Trigger*.root` + 日期筛选决定 | **完全限定**分析文件集合：coreas 递归 `adc_*.root`；starshape 递归 `*[sS]tshp*.root` 或单文件 |
| 输出目录 | `--out-dir-base` 下按 `yyyy/mm/dd` 分目录 | 固定子目录 `coreas/`、`starshape/` |
| read 命令 | `read_header.py`；`--with-signal` 时改 `read_trace.py`（两条独立命令） | `read_coreas.py` / `read_starshape.py` |
| `--left` / `--right` | 透传（`read_trace` 采样窗口） | coreas 透传（其 ADC 树型有窗口概念）；**starshape 不透传**（无窗口概念） |
| `--skip-matching` / `--skip-fingerprint` | 默认 **True** | 默认 **True** |
| `--skip-footprint` / `--skip-ringcut` | 默认 **False**（启用定制化 cut） | 默认 **True**（跳过；见下） |
| 时间/位置标定 | 默认启用 | 自动跳过（无真实 `gps_time`） |

**关于 sim 默认跳过 footprint/ringcut**：`main.py` 的定制化 footprint/ringcut 使用由
**首个事例的 `du_xyz`** 派生的静态表，对仿真布局没有意义。sim 若启用 cut 就会拿这张表比较、
把**所有**模拟事件丢弃（实测触发 `n_du < 4`）。因此 sim 默认跳过这两个 cut。注意
`--skip-footprint`/`--skip-ringcut` 是 `store_true`，**当前无 CLI 开关为 sim 重新启用** cut。

## 时间/位置标定

trigger 的标定由 `loop.py` 调用的 `calibration/run_calibration.py` 一次完成，输出 `<stem>_calibrated.yaml`：

- **位置**：`calibration/rtk_positions.py` 用 RTK 表
  `calibration/GRAND_GP65_RTK_positions_with13.csv` 和布局表 `calibration/_gp65_rtksort.txt`
  （默认；`--layout` 可覆盖）把 `du_gps` 映射为每个 DU 的 `du_xyz`；
  每根天线取 RTK 记录 `new_cs` 三列原值（不旋转），布局表缺失时回落到 `du_gps` 最近邻并告警。
- **DU 状态**：`calibration/du_status.py` 按事例时间从 `calibration/du_status_hourly/`
  读取 `status_X/Y/Z`。
- **时间**：`calibration/time_calibration.py` 按事例 `datetime`（UTC）从
  `calibration/time_offset_by_day/` 选取最近日表，加 `time_offset_add_ns`，写 `toffset`。
  `--offset-csv` 可指定固定表覆盖按日选择（例如
  `calibration/jul24_locked_xyz_additive_utc.csv`）；`main.py` 不做标定，输入 YAML 的
  `time` 一律当作已标定值。
- **坐标**：一律以 YAML 的 `du_xyz` 为准；`det_pos` 仅作为 StarShape 兼容字段/旧缓存 fallback。

标定只在 `loop.py` 的 trigger 步骤发生；coreas/starshape reader 直接把各自布局写入
`du_xyz`，`main.py` 对 trigger 与仿真一视同仁，不做任何偏移。`--skip-position` 跳过位置子步骤，
`--skip-time-calibration` 跳过时间子步骤，两者都仍写 `_calibrated.yaml`。

## 数据流与产物

以 trigger 输入 `Trigger_xxx.yaml` 为例（`<stem>` 为 `main.py` 输入文件去 `.yaml` 后的名字）：

```
Trigger_xxx.yaml                    # read 阶段产出（含 time、du_id）
  └─ Trigger_xxx_calibrated.yaml    # loop 标定产出（trigger；main.py 输入）
      ├─ <stem>_matched.yaml        # 仅 --no-skip-matching 时产生（默认跳过）
      ├─ <stem>_fingerprint.yaml    # 仅 --no-skip-fingerprint 时产生（默认跳过）
      ├─ <stem>_PWM.yaml / <stem>_SWM.yaml  # PWM/SWM 阶段缓存（按输入 stem 追加后缀）
      ├─ <fig_prefix>_PWM_rec.png      # PWM 拟合：重建位置
      ├─ <fig_prefix>_PWM_overtime.png # PWM 拟合：随时间参数
      │   （PWM 与 SWM 之间：trigger 默认启用定制化筛选；sim 强制跳过）
      ├─ <fig_prefix>_SWM_rec.png      # SWM 拟合：重建位置
      ├─ <fig_prefix>_SWM_overtime.png # SWM 拟合：随时间参数
      └─ （第二次 PWM 刷新 <fig_prefix>_PWM_*）
```

- `<fig_prefix>` 即 `--fig_name`（默认去 `.yaml` 的文件名）。
- `--skip-footprint` / `--skip-ringcut` 均开启时跳过定制化筛选；否则
  `find_event/shower_footprint_filter.py` 写出诊断 CSV
  (`<fig_prefix>_footprint_filter_diagnostics.csv`) 与散点图
  (`<fig_prefix>_footprint_ratio_diagnostic.png`)。
- `loop.py --run` 会在每份 `main.py` 完成后把当日 PNG 合并为 `Trigger_xxx.pdf`
  （`--with-signal` 时仅合并 `*_with_signal.png`）。

## 输入文件格式

**ROOT 事件数据**

- `teventadc`（trigger）：`run_number`、`event_number`、`du_id`、`gps_time`、
  `du_nanoseconds`、`trace_0`~`trace_3`（F/X/Y/Z）。
- `tadc`（coreas）：`run_number`、`event_number`、`du_id`、`du_nanoseconds`、
  `trace_ch`（形状 `(n_du, 3, n_time)`，X/Y/Z；无 F 口，F 通道回退为 X）。
  无 `gps_time`，由运行目录时间戳合成单调时间轴；配套 `shower`/`run`/`showersim`/
  `runefieldsim` companion 文件提供 `truth` / `efield_config`，逐事件 `du_xyz` 取自 run tree。
- `tefield` / `tvoltage`（coreas 真值，`efield_<lo>-<hi>_L0_*.root`）：`event_number`、
  `du_id`、`trace`（形状 `(n_du, 3, n_time)`，X/Y/Z）。**没有 `du_nanoseconds`**，
  读取时置 0 并打一条 `logger.warning` —— 依赖时间差的 PWF/SWF 不要走这条路径。
  检索顺序为 `teventadc` → `tadc` → `tefield` → `tvoltage` → `SimuCollection`，
  同时含 `tadc` 与 `tefield` 的文件仍解析为 `tadc`。
- StarShape（starshape）：`SimuCollection/SimShowerBranch`（shower truth）、
  `EfieldCollection/SimEfieldBranch`（`Detectors_det_id`、`Detectors_det_pos_shc`、
  `Detectors_t_0` 逐天线布局与到达时间）。无 `gps_time`/`du_id`/`du_nanoseconds`，
  `t_0` 为浮点 ns；文件名不含日期，逐事件内嵌 `det_pos`（并复制为 `du_xyz`）。

> 约定：每个 DU 在一次事件内最多触发一次，因此事件内 `du_id` 唯一，
> 时间映射为一一对应的标量 `{du: t}`。所有 YAML 都带逐事件 `du_xyz`（`{du_id: {x, y, z}}`；
> `du_gps` 为 `{du_id: {lat, lon, alt}}`），
> 这是 `main.py` 的坐标来源；Starshape 另含 `det_pos` 兼容字段（同一套数，可作为 per-event override），仿真判别看 `truth` 块而不是布局字段。

**探测器坐标表**（`main.py` 从 YAML 的 `du_xyz` 派生；独立工具仍可用 `--det-pos` 传）
每行一个探测器，`#` 开头为注释：

```
ID x y z
1032  -265.726  -522.760  7.422
1029  -546.161  -1027.024 12.317
```

`du_coords_CoreasDC2.txt` 为逗号分隔版本（CoREAS DC2 布局，位于仓库根目录）。
**该表的 z 是海拔（a.s.l.，站点高度 1265.5424 m 已加入，2026-11-23）**，不是相对阵面的高度；
消费方不得再自己补 `+1280` 之类的偏移。读到旧的 `_SWM.yaml`/`yaml` 前先确认它是哪一帧
（2026-11-23 之前生成的源点 z 是相对阵面的）。
`du_pair_theoretical.py` 会在坐标表同目录生成同 stem 的
`<layout>_du_pair_theoretical.csv` 缓存（字段 `du_a, du_b, distance_m, theoretical_delta_ns`）。

### 坐标帧对照（2026-11 实测）

| 帧 | 字段 / 文件 |
|---|---|
| **阵面相对**（z=0 在阵列平面） | `tshower.xmax_pos_shc`（Xmax 位置）、`tshower.shower_core_pos`（z 恒为 0）、`xmax_pos_shc` 的 x/y 供 `sep` 类比较 |
| **a.s.l.**（海拔） | `trun.origin_geoid[2]`、`trun.du_geoid[*][2]`、`du_coords_CoreasDC2.txt`（2026-11-23 起）、`tshower.xmax_grams` 反推出的大气高度 |

`a.s.l. = 阵面相对 + 1265.5424`。判据：`shower_core_pos.z ≡ 0`；用 `xmax_grams·cosθ` 反推高度得
`z − h ≈ −1092 m`、`z + 1265.54 − h ≈ +174 m`（平大气近似残差）。

**把真值 z 喂给 `GetZHSEffectiveRefractionIndex` / `effective_refractive_index` 前必须加上海拔**：
少 1.27 km 会让 `n−1` 高估 14%、`w_c` 高估 7.4%（11.4 km 处 80.7 → 69.2 ppm，0.728° → 0.674°）。
比较重建 z 与真值时则相反（`Δz = rec_z − 1265.5424 − xmax_pos_shc.z`）。

## ADF 方向重建（解析幅度 A）

`reconstruction_candidate/reconstruction_candidate_fluence_error_fixed.py` 末节的 ADF
链条。ADF 模型对幅度 `A` 是线性的，因此 `A` 不再交给 Minuit：

```
A*      = Σ(p·g/σ²) / Σ(g²/σ²)
χ²_min  = Σ(p²/σ²) − (Σ(p·g/σ²))² / Σ(g²/σ²)
```

`g = f_Cerenkov · f_GeoM / early_late`，一次几何遍历即可，于是

- `ADF_fit_analytic()`：幅度解析消去，只优化 (θ, φ, d_w)
- `ADF_fit_analytic_fixdw()`：d_w 固定时只优化 (θ, φ)，用于 `d_w>3.499` 的回退分支
- `recons_angle()` 的 ADF 网格：**3×3 θ/φ × 4 d_w = 36 起点**（原为 108，A 那层已删除）

与原 108 起点版（`ADF_fit`，A 自由 + 边界 `[A0/2, A0·1e3]`）对比：**快 5.8×**，
χ² 在同一参数下逐位相同；全量 14873 事例上集合统计略优（见下），但**逐事例不等价**
（约 1/5 落进不同局部极小，最大差 3.4°）—— **不可用作逐事例回归门禁**。

### 直接用带噪电压，跳过电场反演

```python
adf_angles_from_voc(x, y, z, t, voc, p, init_angles, obs_altitude,
                    fluence_window=5)          # ±5 样点窗内 ΣV²
```

`fluence_window=0` 退化为整迹。CLI 侧：`RECON_ADF_VOC_WINDOW=N`
（CoREAS 还需 `RECON_COREAS_DET_POS` 提供天线坐标）。

> 时间参数 `t` 的单位是**秒**（早期 docstring 写 ns 是错的）。

### 实测角分辨率（全量 14873 事例，仿真 CoREAS-AN，真值对比）

| fluence 来源 | median | 68% | >1° |
|---|---|---|---|
| 真电场 | **0.135°** | 0.260° | 2.0% |
| 真电压 | **0.166°** | 0.402° | 4.9% |
| 带噪电压（ADC，±5 样点窗） | **0.287°** | 0.613° | 19.5% |

按天线数：NDU 60–120 最好（0.09–0.10°）；**NDU 120–300 呈双峰**（中位 0.165° 但
第 68 百分位 1.073°、>1° 占 33.1%），坏尾与拟合器无关，首选嫌疑是 `ADF.chi2` 中
`len(x)>50` 时 `wc` 被 `omega[argmax(p·early_late)]` 覆写。

### 并行批处理注意

- 模块 import 不再创建 `./Reconstruction/`（只有电场反演才需要，按事例 `makedirs`）；
- 所有 `makedirs` 均带 `exist_ok=True` —— 否则上百个并行进程会因 TOCTOU 竞态
  大量抛 `FileExistsError`；
- GRAND 天线有效长度表（961 MB `.mat`）**懒加载**：纯电压 ADF 路径 import 内存
  从 ~4.2 GB 降到 ~0.13 GB，实测单任务峰值 ~0.5 GB（`--mem=2G` 足够）。

分析与出图脚本另见 `../tools/sim_dunhuang/`：`adf_speedup.md`（解析 A 与加速比）、
`RUN_3src.md`（三源一致性复现方法）、`FIGURES.md`（图注）。

## 参考

- 代码内各模块的 docstring 记录了三类 TTree / collection 的 schema 差异与算法细节。
- 阈值、通道选择等会影响匹配/拟合结果，请结合具体数据调整 `--left`/`--right`、
  `--channel`、`--min-detectors` 等参数。
