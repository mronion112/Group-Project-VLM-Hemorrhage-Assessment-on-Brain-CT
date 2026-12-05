# CT Motion Artifact Simulator V1

Muốn hiểu chi tiết luồng xử lý, công thức, từng output và cách diễn giải metric: xem [báo cáo hướng dẫn chi tiết](Motion_Simulator_Report.md).

This standalone research prototype models a simplified **2D parallel-beam CT** scan from a selected axial plane in a 3D NIfTI volume. It applies one deterministic rigid patient-motion state per projection angle, creates clean and motion-corrupted sinograms, reconstructs both with ASTRA FBP, and saves image comparisons and metrics. It is not a complete clinical scanner simulation and does not make diagnostic claims.

## Install

Use a 64-bit Python environment on a supported platform, then install the packages from this folder:

```bash
python -m pip install -r requirements.txt
```

The simulator is explicitly CPU-only: it creates ASTRA's `linear` CPU projector and uses ASTRA's CPU `FBP` algorithm. It never calls a CUDA projector or CUDA reconstruction algorithm, so a GPU is not required. ASTRA's pip distribution may install CUDA runtime packages even though this program does not use them. If you want an ASTRA build without CUDA dependencies, install its CPU-only Conda-forge build in the same environment:

```bash
conda create -n ct-motion-cpu -c conda-forge python=3.12 "astra-toolbox=*=py*" numpy matplotlib simpleitk scikit-image
conda activate ct-motion-cpu
```

That Conda command installs the CPU-only ASTRA build and all simulator dependencies. The simpler pip route above also works without GPU hardware; it may download CUDA runtime packages that this simulator will leave unused. ASTRA documents its pip and CPU-only Conda installation options in the [installation guide](https://astra-toolbox.com/docs/install.html). The forward projector and FBP CPU behavior are documented in [2D Projectors](https://astra-toolbox.com/docs/proj2d.html) and [FBP](https://astra-toolbox.com/docs/algs/FBP.html).

## Choose and run a volume

Volumes are in `data/train_2/data`. Select one file manually. From this directory, for example:

```bash
python ct_motion_artifact_simulator.py --input "data/train_2/data/001.nii.gz"
```

You can instead set `INPUT_NIFTI` near the top of `ct_motion_artifact_simulator.py`. Edit `SELECTED_LAYERS` at the top to choose one or more 0-based layer indices. In the supplied example case `001.nii.gz`, the volume has 29 layers, so valid indices are 0 through 28 and the default `[14]` selects its middle layer. Every selected index is checked against the chosen volume before processing.

The tool treats input intensities as HU according to this dataset's convention. Verify that assumption from source metadata before using another dataset. HU values below -1000 are clamped to -1000 for the illustrative attenuation conversion; the original NIfTI and in-memory HU array are not modified.

## Configure a simulation

Edit the configuration constants near the beginning of `ct_motion_artifact_simulator.py`:

- `MOTION_MODE`: `translation_xy`, `rotation_z`, or `translation_z` (which physical component moves).
- `MOTION_PATTERN`: `one_way` or `round_trip` (how that component moves over projection angles).
- Motion magnitude: X/Y/Z translation in mm or Z rotation in degrees.
- `MOTION_START_ANGLE_DEG`, `MOTION_END_ANGLE_DEG`, and `MOTION_RETURN_END_ANGLE_DEG`.
- `NUM_ANGLES`, `NUM_DETECTORS`, `DETECTOR_SPACING_MM`, and `RECONSTRUCTION_SIZE`.
- HU display window and `MU_WATER_CM_INV`.

Motion translation and rotation are physical-coordinate transforms in SimpleITK's LPS system. Rotation defaults to the physical center of the volume. The selected layer is index axis 2 (`array[z, y, x]`); the code checks that this axis is close to the physical superior-inferior direction. Positive physical Z displacement is superior.

The motion trajectory is piecewise linear and continuous. For an XY target `(2 mm, 2 mm)`, both components use the same progress fraction, so the head moves along a straight diagonal from `(0, 0)` to `(2, 2)`. With the default angles, the outbound movement takes 30°–90°. `one_way` then holds the target position; `round_trip` returns linearly to `(0, 0)` over 90°–120° and stays there. No abrupt jump or smoothstep ramp is used.

For each angle, the program resamples a one-plane 3D reference grid from the original attenuation volume using the inverse of the global rigid transform. This is equivalent to resampling the transformed 3D volume and then extracting that layer, while avoiding materializing an entire 3D transformed copy for every view. The motion sinogram is assembled from single-angle ASTRA forward projections. ASTRA geometry distances are in cm to match attenuation in cm⁻¹; detector settings are configured in mm.

The reconstruction uses ASTRA's CPU FBP with a single Ram-Lak filtering stage. The official ASTRA documentation describes FBP as a CPU algorithm for 2D parallel geometry and lists Ram-Lak as a supported filter: [FBP documentation](https://astra-toolbox.com/docs/algs/FBP.html).

## Outputs

Each run creates a unique timestamped directory under `CT_Motion_Experiment/`, so prior experiments are retained:

```text
CT_Motion_Experiment/<case>_<timestamp>/
├── Configuration/experiment_config.json
├── Motion/motion_trajectory.png
├── Layer_<index>/
│   ├── Original_CT.png
│   ├── Clean_Sinogram.png
│   ├── Motion_Sinogram.png
│   ├── Sinogram_Comparison.png
│   ├── Clean_Reconstruction.png
│   ├── Motion_Reconstruction.png
│   ├── Image_Comparison.png
│   ├── Difference.png
│   ├── Clean_Sinogram.npy
│   └── Motion_Sinogram.npy
└── Evaluation/
    ├── Metrics.csv
    └── Experiment_Summary.txt
```

Sinogram panels share a common color scale. Image panels share a configurable HU display window. MAE, RMSE, PSNR, and SSIM (when scikit-image is available) compare the clean and motion FBP reconstructions after clipping both to that fixed HU window; they do not measure clinical diagnostic accuracy. No lesion-specific metrics are computed.

The configuration JSON records input hash, source geometry, motion and projection parameters, software versions, reconstruction settings, metrics, and hashes of generated artifacts.

## Runtime expectations

Each selected layer requires one clean multi-angle forward projection, a motion forward projection per acquisition angle, and two CPU FBP reconstructions. Motion sampling caches identical rigid states and samples only the requested physical plane; the acquisition projections are still evaluated at each configured angle.
