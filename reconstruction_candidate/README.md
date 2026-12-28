# GP65 Single-Event Reconstruction

Use a calibrated ROOT file (`*_calibrated.root`). Keep the entire `necessary_files/` directory alongside `reconstruction_candidate.py`. Run the commands below from the directory containing the script.

## 1. Install dependencies

Python 3.11 is recommended.

```bash
python -m pip install numpy scipy matplotlib SciencePlots iminuit uproot awkward h5py
```

## 2. Configure the antenna effective length file

The antenna effective length file is stored on the server because it is too large to include in the repository.

**Server path**

```text
/sharegp/project/Grand/pmo_scripts/reconstruction_candidate/necessary_files/parameter_files/EFL_data_3.2m_XYZ_20250313.mat
```

The script resolves `REfile_grand` relative to its own directory (`necessary_files/parameter_files/EFL_data_3.2m_XYZ_20250313.mat`), so it works from any current working directory. If the file is stored elsewhere, copy it to an accessible location and set `REfile_grand` in `reconstruction_candidate.py` to the full path of your copy. The script loads the file at import time.

## 3. Reconstruct an event

Choose either option. Both examples select the same event.

### Option A. Look up an event by run number and event number

```bash
python -c 'from reconstruction_candidate import reconstruct_by_run_event; reconstruct_by_run_event(10502, 10652)'
```

By default, the script searches `/sharegp/project/Grand/saveroot/` and its subdirectories. If your files are elsewhere, change `root_dir` in `reconstruct_by_run_event()` or use Option B.

### Option B. Specify the ROOT file and entry index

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

The entry index starts at zero and refers to the calibrated file. In this example, `entry=153` corresponds to `event_number=10652`. The same event may have a different entry index in the raw file.

### Run the script directly

You can also edit the example at the bottom of `reconstruction_candidate.py` under `if __name__ == '__main__':`. Leave only one reconstruction call uncommented, then run the script.

```bash
python -u reconstruction_candidate.py
```

## 4. Find the results

The script writes results to the following directory relative to your current working directory.

```text
Reconstruction_calibrated_root_file/<ROOT_file_stem>_event_<entry>/
```

`<ROOT_file_stem>` is the filename without the `.root` extension. The directory name uses the entry index. The individual event files use the event number. Rerunning an event overwrites files with the same names.

To change the output directory, edit `efield_rec_dir` and keep the trailing `/`.

| File                                     | Contents                                                                                                               |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `shower_output.txt`                      | Reconstructed shower parameters. The last value is a preliminary estimate of the electromagnetic shower energy in EeV. |
| `event_*_reconstruction_results.txt`     | Arrival time, coordinates, energy fluence and its uncertainty for each detector unit (DU)                              |
| `event_*_E_rec_time_all_DUs.txt`         | Reconstructed electric field waveforms                                                                                 |
| `shower_core_position.png`               | Array layout and reconstructed shower core                                                                             |
| `polarization_map_shower_plane.png`      | Polarization map in the shower plane                                                                                   |
| `che_fit_figure.png`                     | Fit results                                                                                                            |
| `event_*_DU_*_Voc_Consistency_Check.png` | Original and recalculated open-circuit voltage traces for each DU                                                      |

If the output directory is empty, check the terminal for `[SKIP]` messages. The script skips events with fewer than six DUs. The input file must contain both `teventadc` and `teventvoltage`. For the selected entry, both trees must have the same event number and list the same DUs in the same order.
