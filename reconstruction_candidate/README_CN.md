# GP65 单事例重建

使用校准后的 `*_calibrated.root` 文件。请保留 `reconstruction_candidate.py` 和同级的 `necessary_files/` 目录结构，在脚本所在目录运行以下命令。

## 1. 安装依赖

建议使用 Python 3.11。

```bash
python -m pip install numpy scipy matplotlib SciencePlots iminuit uproot awkward h5py
```

## 2. 配置天线有效长度文件

文件较大，未随仓库提供。

- 服务器路径：`/sharegp/project/Grand/pmo_scripts/reconstruction_candidate/necessary_files/parameter_files/EFL_data_3.2m_XYZ_20250313.mat`
- 配置位置：`reconstruction_candidate.py` 中的 `REfile_grand`

脚本按自身所在目录解析 `REfile_grand`（`necessary_files/parameter_files/EFL_data_3.2m_XYZ_20250313.mat`），因此在任意当前工作目录下运行都可找到该文件。如果文件在其他位置，请将文件复制到可访问的位置，再把 `REfile_grand` 改为该文件的完整路径。脚本导入时就会读取此文件。

## 3. 运行一个事例

任选一种方式。以下两个例子对应同一个事例。

**按 run number 和 event number 查找**

```bash
python -c 'from reconstruction_candidate import reconstruct_by_run_event; reconstruct_by_run_event(10502, 10652)'
```

默认在 `/sharegp/project/Grand/saveroot/` 下递归查找。数据目录不同时，修改 `reconstruct_by_run_event()` 中的 `root_dir`，或直接使用下面的方式。

**指定文件路径和 entry**

```bash
python - <<'PY'
from reconstruction_candidate import reconstruct_by_path_index

root_path = (
    "/sharegp/project/Grand/saveroot/2026/12/01/"
    "Trigger_20261201072402_RUN10502_CD20dB-GP65-62DUs-512trace-"
    "FY2Float-Normal-newcsdaq-3steps-timedriven-CD-100000-4_calibrated.root"
)
reconstruct_by_path_index(root_path, 153)
PY
```

`entry` 是校准文件内从 0 开始的条目索引。示例中 `entry=153` 对应 `event_number=10652`。原始文件和校准文件的索引可能不同。

也可以修改脚本末尾 `if __name__ == '__main__':` 下的示例，只保留一种调用，然后执行：

```bash
python -u reconstruction_candidate.py
```

## 4. 查看结果

默认输出到当前工作目录下的 `Reconstruction_calibrated_root_file/<ROOT文件名去掉.root>_event_<entry>/`。重复运行同一事例会覆盖同名结果。修改 `efield_rec_dir` 可更换输出目录，请保留路径末尾的 `/`。

| 文件                                       | 内容                     |
| ---------------------------------------- | ---------------------- |
| `shower_output.txt`                      | 事例重建结果，末项为参考电磁能量（EeV）  |
| `event_*_reconstruction_results.txt`     | 各 DU 的到达时间、坐标、能量通量及误差等 |
| `event_*_E_rec_time_all_DUs.txt`         | 重建电场波形                 |
| `shower_core_position.png`               | 阵列分布与簇射核心位置            |
| `polarization_map_shower_plane.png`      | 簇射平面偏振图                |
| `che_fit_figure.png`                     | 拟合结果图                  |
| `event_*_DU_*_Voc_Consistency_Check.png` | 各 DU 的电压对比图            |

如果只有空目录，请查看终端中的 `[SKIP]` 提示。少于 6 个 DU 的事例会跳过。输入文件需包含 `teventadc` 和 `teventvoltage`，且同一条目的事例号和 DU 顺序须一致。
