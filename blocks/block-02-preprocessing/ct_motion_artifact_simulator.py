#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3-D head CT motion-artifact simulator (circular cone-beam research model).

This is a research simulator, not a vendor-calibrated clinical scanner emulator.
It improves the supplied 2-D parallel-beam implementation in several important
ways:

* Uses the complete 3-D CT attenuation volume, not isolated 2-D slices.
* Uses circular cone-beam geometry with a one-line CPU/GPU switch:
  USE_GPU=True -> ASTRA FP3D_CUDA / FDK_CUDA;
  USE_GPU=False -> RTK CPU Joseph forward projection / FDK reconstruction.
* Models patient motion as a rigid 6-DoF pose at every projection view:
  (tx, ty, tz, rx, ry, rz).
* GPU mode applies the inverse patient pose to source/detector vectors
  (cone_vec); CPU mode rigidly resamples the 3-D patient volume per view and
  uses RTK's multithreaded Joseph projector. Both retain all six rigid DOFs.
* Provides start-anchored Akima-10, cubic B-spline-5 / B-spline-20, jerk,
  drift, and measured-CSV trajectories.
* Includes optional monoenergetic Beer-Lambert Poisson quantum noise, detector
  blur, scatter approximation and electronic readout noise.
* Optionally accepts a user-calibrated spectrum/material table for a simple
  two-basis polychromatic model.
* Resamples/orients NIfTI into LPS-aligned coordinates and preserves physical
  voxel spacing in the selected tomography backend.
* Writes motion trajectories, sinogram previews, 3-D HU reconstructions,
  selected-slice figures, CSV metrics, and a reproducibility JSON manifest.

Important physical limitations:
* The default acquisition is a 360-degree circular cone-beam / CBCT-like scan.
  It is NOT a helical multi-detector CT (MDCT) scanner model. A helical CT model
  needs scanner-specific source trajectory, table feed, detector-row geometry,
  bow-tie filter and reconstruction details.
* A static reconstructed NIfTI does not contain the original scanner spectrum,
  raw detector counts, calibration, bow-tie filter, scatter correction, focal
  spot, detector response, or proprietary reconstruction kernel. These cannot
  be recovered uniquely. The default attenuation model is therefore an
  effective monoenergetic HU-to-mu approximation. For a better spectral model,
  pass --spectrum-csv containing calibrated energy-bin coefficients.
* The synthetic motion is a controllable statistical trajectory, not a measured
  human motion record. For the strongest realism, use --trajectory-csv with a
  tracked 6-DoF head trajectory. CSV columns:
  time_s,tx_mm,ty_mm,tz_mm,rx_deg,ry_deg,rz_deg.
* FDK is an approximate analytic reconstruction for circular cone-beam scans;
  it has its own cone-beam incompleteness artifacts even without motion. All
  motion comparisons therefore use the clean FDK reconstruction as the paired
  reference, while additional metrics compare clean FDK with the input volume.

Research alignment (checked 2026-11-21):
* Chen et al., HM-EDM, Computerized Medical Imaging and Graphics, 2025:
  5-control-point B-spline motion model used to create paired motion-corrupted
  fixed head CT data; this paper is primarily an image-domain correction method.
* Wang et al., SPIE, 2026, "Joint Cone-Beam CT Reconstruction and Rigid Motion
  Compensation Using A Differentiable Projector": per-view 6-DoF pose model,
  B-spline trajectory, simulated circular CBCT projections and physical phantom.
* Yun & Cho, arXiv:2611.23788, 2026-11-18, "Geometry-Bridge Flow Matching for
  Blind Rigid-Motion Correction in Head Cone-Beam CT": 360-view head CBCT and
  Akima trajectories with 10 nodes/component. This implementation is start-
  anchored at zero pose and amplitude-normalized; it is method-inspired, not a
  bit-for-bit reproduction of the paper's trajectory sampler.
* ASTRA Toolbox 2.4+ supports cone_vec with FP3D_CUDA and FDK_CUDA; ASTRA 2.5.0
  is recommended (current documentation checked 2026-11-21).

Install common dependencies:
    python -m pip install numpy scipy matplotlib SimpleITK scikit-image

CPU backend (no NVIDIA GPU required):
    python -m pip install itk-rtk

GPU backend (NVIDIA CUDA required):
    python -m pip install astra-toolbox

Set USE_GPU near the top of this file to True or False.

Run:
    python ct_brain_motion_simulator_optimized.py --input patient.nii.gz
    python ct_brain_motion_simulator_optimized.py --input patient.nii.gz \\
        --motion-mode rigid_6dof --profile akima10 --layers 90 100
    python ct_brain_motion_simulator_optimized.py --input patient.nii.gz \\
        --trajectory-csv tracked_head_motion.csv --motion-mode rigid_6dof
    python ct_brain_motion_simulator_optimized.py --input patient.nii.gz \\
        --spectrum-csv spectrum_materials.csv --quantum-noise

Spectrum CSV columns:
    energy_keV, photon_weight, mu_water_cm_inv, mu_bone_cm_inv
The linear attenuation coefficients must be in cm^-1 and correspond to the
same material definitions / effective calibration used for the HU basis split.
The weights are relative incident fluence weights (they are normalized).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import Akima1DInterpolator, make_interp_spline
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

try:
    import SimpleITK as sitk
except ImportError:  # pragma: no cover - dependency diagnostic is tested separately
    sitk = None  # type: ignore[assignment]

try:
    import astra
except ImportError:  # pragma: no cover - dependency diagnostic is tested separately
    astra = None  # type: ignore[assignment]

# RTK is an ITK remote module. Import both names explicitly: the CPU backend
# uses `itk` for image conversion/types and `rtk` for cone-beam filters.
_ITK_RTK_IMPORT_ERROR: Exception | None = None
try:
    import itk
    from itk import RTK as rtk
except Exception as exc:  # pragma: no cover - depends on optional CPU backend
    itk = None  # type: ignore[assignment]
    rtk = None  # type: ignore[assignment]
    _ITK_RTK_IMPORT_ERROR = exc

try:
    from skimage.metrics import structural_similarity
except ImportError:  # pragma: no cover
    structural_similarity = None


# =============================================================================
# USER CONFIGURATION
# =============================================================================
HERE = Path(__file__).resolve().parent

# >>> CHỈ CẦN ĐỔI DÒNG NÀY <<<
# False: CPU-only backend (RTK; no NVIDIA/CUDA required)
# True : GPU backend (ASTRA CUDA; requires a supported NVIDIA GPU)
USE_GPU = False

# CPU thread count for ITK/RTK. 0 = let ITK choose its default/all available cores.
CPU_THREADS = 0

DEFAULT_INPUT: Path | None = None
DEFAULT_OUTPUT_DIR = HERE / "CT_Motion_Experiment_3D"
DEFAULT_LAYERS = [13]  # Slice 14 (1-based): axial/transverse plane, array z-index 13 after LPS reorientation / resampling

# Input intensity interpretation. Set this only when the NIfTI voxel values are
# truly Hounsfield Units. SimpleITK cannot infer this reliably from every NIfTI.
INPUT_IS_HU = True

# Motion experiment.
MOTION_MODE = "all"  # all = run the 3 requested motion cases in separate subfolders
MOTION_PROFILE = "akima10"  # akima10 | bspline5 | bspline20 | jerk | drift | measured
RANDOM_SEED = 42
SCAN_DURATION_SECONDS = 10.0
NUM_ANGLES = 360
ANGLE_START_DEG = 0.0
ANGLE_END_DEG = 360.0

# Nominal upper bounds of per-component motion. Synthetic trajectories start at
# zero pose and are bounded to these absolute maxima after interpolation.
TRANSLATION_LIMITS_MM = (5.0, 5.0, 5.0)       # tx, ty, tz
ROTATION_LIMITS_DEG = (5.0, 5.0, 5.0)         # rx, ry, rz
AKIMA_CONTROL_NODES = 10
BSPLINE_CONTROL_NODES = 5

# Rotation pivot in centred LPS coordinates: volume_center or neck_posterior.
ROTATION_PIVOT = "volume_center"
CUSTOM_ROTATION_PIVOT_MM: tuple[float, float, float] | None = None

# Regrid CT to isotropic voxel spacing before 3-D projection. Set None to retain
# the native post-orientation spacing. 1.0 mm is a practical starting point for
# full-volume head CBCT experiments; use 0.5 mm only with sufficient GPU memory.
TARGET_VOXEL_SPACING_MM: float | None = 1.0

# Circular cone-beam scanner geometry (CBCT-like, not helical MDCT).
SOURCE_ORIGIN_DISTANCE_MM = 600.0
ORIGIN_DETECTOR_DISTANCE_MM = 400.0
DETECTOR_SPACING_MM = 0.8
DETECTOR_ROWS = 384
DETECTOR_COLS = 512
AUTO_EXPAND_DETECTOR = True
DETECTOR_MARGIN_MM = 10.0

# GPU controls (used only when USE_GPU=True).
GPU_INDEX = 0
ANGLE_BATCH_SIZE = 16
DETECTOR_SUPERSAMPLING = 1
VOXEL_SUPERSAMPLING = 1
FBP_FILTER = "shepp-logan"

# Effective monoenergetic approximation. mu_water at 65 keV is configurable;
# it is not a substitute for the scanner's measured polychromatic spectrum.
REFERENCE_ENERGY_KEV = 65.0
MU_WATER_CM_INV = 0.192
SPECTRUM_CSV: Path | None = None

# Measurement chain; disabled by default so motion-only experiments remain
# separately attributable. Scatter is a low-frequency detector-domain proxy.
ENABLE_QUANTUM_NOISE = False
PHOTON_FLUX_I0 = 8.0e5
DETECTOR_BLUR_SIGMA_PX = 0.0
SCATTER_FRACTION = 0.0
SCATTER_SIGMA_PX = 12.0
ELECTRONIC_NOISE_STD_PHOTONS = 0.0
SAVE_SINOGRAMS = True

# Display / metrics.
BRAIN_WINDOW_LEVEL_HU = 40.0
BRAIN_WINDOW_WIDTH_HU = 80.0
BONE_WINDOW_LEVEL_HU = 300.0
BONE_WINDOW_WIDTH_HU = 1500.0

ALLOWED_MOTION_MODES = (
    "all", "translation_xy", "translation_z", "rotation_z", "rigid_6dof"
)
CASE_LABELS = {
    "translation_xy": "In-plane translation (tx, ty)",
    "translation_z": "Through-plane translation (tz)",
    "rotation_z": "Axial rotation (rz)",
    "rigid_6dof": "Rigid 6-DoF head motion",
}
MOTION_COLUMNS = ("tx_mm", "ty_mm", "tz_mm", "rx_deg", "ry_deg", "rz_deg")


# =============================================================================
# DATA STRUCTURES AND CONFIGURATION
# =============================================================================
@dataclass(frozen=True)
class MotionState:
    tx_mm: float = 0.0
    ty_mm: float = 0.0
    tz_mm: float = 0.0
    rx_deg: float = 0.0
    ry_deg: float = 0.0
    rz_deg: float = 0.0

    def vector(self) -> np.ndarray:
        return np.asarray(
            [self.tx_mm, self.ty_mm, self.tz_mm,
             self.rx_deg, self.ry_deg, self.rz_deg], dtype=np.float64
        )


@dataclass(frozen=True)
class SpectrumBin:
    energy_keV: float
    photon_weight: float
    mu_water_cm_inv: float
    mu_bone_cm_inv: float


def require_dependencies(use_gpu: bool) -> None:
    """Load only the selected tomography backend; never silently change physics."""
    missing = []
    if sitk is None:
        missing.append("SimpleITK")
    if use_gpu:
        if astra is None:
            missing.append("astra-toolbox")
    else:
        if itk is None or rtk is None:
            detail = (f" Import failure: {_ITK_RTK_IMPORT_ERROR}"
                      if _ITK_RTK_IMPORT_ERROR is not None else "")
            missing.append("itk-rtk (CPU cone-beam projector and FDK)." + detail)
    if missing:
        install_hint = (
            "pip install numpy scipy matplotlib SimpleITK scikit-image astra-toolbox"
            if use_gpu else
            "pip install numpy scipy matplotlib SimpleITK scikit-image itk-rtk"
        )
        raise RuntimeError(
            "Missing required dependency/dependencies: " + ", ".join(missing) +
            f". Install with: {install_hint}"
        )

    if use_gpu:
        use_cuda = getattr(astra, "use_cuda", None)
        if callable(use_cuda):
            try:
                if not bool(use_cuda()):
                    raise RuntimeError(
                        "USE_GPU=True nhưng ASTRA không phát hiện CUDA device. "
                        "Hãy đổi USE_GPU=False để chạy RTK CPU hoặc bật NVIDIA GPU."
                    )
            except RuntimeError:
                raise
            except Exception as exc:
                raise RuntimeError(f"Could not query ASTRA CUDA availability: {exc}") from exc
    else:
        # ITK's thread count is process-global. Setting 0 leaves ITK's own default.
        if int(CPU_THREADS) > 0:
            try:
                itk.MultiThreaderBase.SetGlobalDefaultNumberOfThreads(int(CPU_THREADS))
            except Exception as exc:
                raise RuntimeError(f"Could not configure RTK CPU thread count: {exc}") from exc


def get_config() -> dict[str, Any]:
    return {
        "input_path": DEFAULT_INPUT,
        "output_dir": DEFAULT_OUTPUT_DIR,
        "use_gpu": bool(USE_GPU),
        "cpu_threads": int(CPU_THREADS),
        "selected_layers": list(DEFAULT_LAYERS),
        "input_is_hu": INPUT_IS_HU,
        "motion_mode": MOTION_MODE,
        "motion_profile": MOTION_PROFILE,
        "random_seed": RANDOM_SEED,
        "scan_duration_seconds": SCAN_DURATION_SECONDS,
        "num_angles": NUM_ANGLES,
        "angle_start_deg": ANGLE_START_DEG,
        "angle_end_deg": ANGLE_END_DEG,
        "translation_limits_mm": tuple(TRANSLATION_LIMITS_MM),
        "rotation_limits_deg": tuple(ROTATION_LIMITS_DEG),
        "akima_control_nodes": AKIMA_CONTROL_NODES,
        "bspline_control_nodes": BSPLINE_CONTROL_NODES,
        "rotation_pivot": ROTATION_PIVOT,
        "custom_rotation_pivot_mm": CUSTOM_ROTATION_PIVOT_MM,
        "target_voxel_spacing_mm": TARGET_VOXEL_SPACING_MM,
        "source_origin_distance_mm": SOURCE_ORIGIN_DISTANCE_MM,
        "origin_detector_distance_mm": ORIGIN_DETECTOR_DISTANCE_MM,
        "detector_spacing_mm": DETECTOR_SPACING_MM,
        "detector_rows": DETECTOR_ROWS,
        "detector_cols": DETECTOR_COLS,
        "auto_expand_detector": AUTO_EXPAND_DETECTOR,
        "detector_margin_mm": DETECTOR_MARGIN_MM,
        "gpu_index": GPU_INDEX,
        "angle_batch_size": ANGLE_BATCH_SIZE,
        "detector_supersampling": DETECTOR_SUPERSAMPLING,
        "voxel_supersampling": VOXEL_SUPERSAMPLING,
        "fbp_filter": FBP_FILTER,
        "reference_energy_kev": REFERENCE_ENERGY_KEV,
        "mu_water_cm_inv": MU_WATER_CM_INV,
        "spectrum_csv": SPECTRUM_CSV,
        "enable_quantum_noise": ENABLE_QUANTUM_NOISE,
        "photon_flux_i0": PHOTON_FLUX_I0,
        "detector_blur_sigma_px": DETECTOR_BLUR_SIGMA_PX,
        "scatter_fraction": SCATTER_FRACTION,
        "scatter_sigma_px": SCATTER_SIGMA_PX,
        "electronic_noise_std_photons": ELECTRONIC_NOISE_STD_PHOTONS,
        "save_sinograms": SAVE_SINOGRAMS,
        "brain_window_level_hu": BRAIN_WINDOW_LEVEL_HU,
        "brain_window_width_hu": BRAIN_WINDOW_WIDTH_HU,
        "bone_window_level_hu": BONE_WINDOW_LEVEL_HU,
        "bone_window_width_hu": BONE_WINDOW_WIDTH_HU,
    }


def validate_config(c: dict[str, Any]) -> None:
    if c["motion_mode"] not in ALLOWED_MOTION_MODES:
        raise ValueError(f"motion_mode must be one of {ALLOWED_MOTION_MODES}")
    if c["motion_profile"] not in {"akima10", "bspline5", "bspline20", "jerk", "drift", "measured"}:
        raise ValueError("motion_profile must be akima10, bspline5, bspline20, jerk, drift or measured")
    if c["rotation_pivot"] not in {"volume_center", "neck_posterior", "custom"}:
        raise ValueError("rotation_pivot must be volume_center, neck_posterior or custom")
    if c["rotation_pivot"] == "custom" and c["custom_rotation_pivot_mm"] is None:
        raise ValueError("custom rotation pivot requires --pivot-mm X Y Z")
    if not c["selected_layers"]:
        raise ValueError("At least one selected layer is required")
    if len(set(c["selected_layers"])) != len(c["selected_layers"]):
        raise ValueError("selected_layers contains duplicate indices")
    if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in c["selected_layers"]):
        raise ValueError("Layer indices must be integers (0-based)")
    for key in ("scan_duration_seconds", "source_origin_distance_mm", "origin_detector_distance_mm",
                "detector_spacing_mm", "photon_flux_i0", "scatter_sigma_px"):
        if float(c[key]) <= 0 or not math.isfinite(float(c[key])):
            raise ValueError(f"{key} must be finite and positive")
    for key in ("num_angles", "detector_rows", "detector_cols", "angle_batch_size"):
        if int(c[key]) < 1:
            raise ValueError(f"{key} must be >= 1")
    if c["num_angles"] < 180:
        raise ValueError("Use at least 180 views for this full circular FDK experiment")
    if c["angle_end_deg"] <= c["angle_start_deg"]:
        raise ValueError("angle_end_deg must exceed angle_start_deg")
    if c["angle_end_deg"] - c["angle_start_deg"] < 359.0:
        raise ValueError("This implementation currently expects a full ~360-degree circular scan")
    if c["target_voxel_spacing_mm"] is not None and c["target_voxel_spacing_mm"] <= 0:
        raise ValueError("target_voxel_spacing_mm must be positive or None")
    if len(c["translation_limits_mm"]) != 3 or len(c["rotation_limits_deg"]) != 3:
        raise ValueError("Translation and rotation limits must each contain three values")
    if not np.all(np.isfinite(np.asarray(c["translation_limits_mm"], float))):
        raise ValueError("Translation limits must be finite")
    if not np.all(np.isfinite(np.asarray(c["rotation_limits_deg"], float))):
        raise ValueError("Rotation limits must be finite")
    if min(c["translation_limits_mm"]) < 0 or min(c["rotation_limits_deg"]) < 0:
        raise ValueError("Motion limits cannot be negative")
    if not 0.0 <= float(c["scatter_fraction"]) <= 1.0:
        raise ValueError("scatter_fraction must be in [0, 1]")
    if c["detector_blur_sigma_px"] < 0 or c["electronic_noise_std_photons"] < 0:
        raise ValueError("Detector blur and electronic noise cannot be negative")
    if c["fbp_filter"].lower() not in {
        "ram-lak", "shepp-logan", "cosine", "hamming", "hann", "tukey",
        "lanczos", "triangular", "gaussian", "barlett-hann", "blackman",
        "nuttall", "blackman-harris", "blackman-nuttall", "flat-top", "kaiser", "parzen"
    }:
        raise ValueError("Unsupported ASTRA FDK filter")


# =============================================================================
# INPUT VOLUME HANDLING
# =============================================================================
def resolve_input_path(config: dict[str, Any], cli_input: Path | None) -> Path:
    chosen = cli_input if cli_input is not None else config["input_path"]
    if chosen is None:
        raise ValueError("Specify a NIfTI input using --input or DEFAULT_INPUT at the top of the script")
    path = Path(chosen).expanduser().resolve()
    if path.suffix != ".nii" and path.suffixes[-2:] != [".nii", ".gz"]:
        raise ValueError(f"Expected .nii or .nii.gz, got: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Input NIfTI not found: {path}")
    return path


def orient_and_resample_nifti(path: Path, target_spacing_mm: float | None):
    """Read NIfTI, reorient to LPS, and optionally resample to isotropic spacing."""
    if sitk is None:
        raise RuntimeError("SimpleITK is required to read NIfTI")
    image = sitk.ReadImage(str(path))
    if image.GetDimension() != 3:
        raise ValueError(f"Expected 3-D NIfTI, received {image.GetDimension()}-D")
    image = sitk.DICOMOrient(image, "LPS")

    original_size = np.asarray(image.GetSize(), dtype=int)
    original_spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(original_spacing)) or np.any(original_spacing <= 0):
        raise ValueError(f"Invalid NIfTI voxel spacing: {original_spacing.tolist()}")
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-3):
        raise ValueError("NIfTI direction matrix is not orthonormal")

    if target_spacing_mm is None:
        out_spacing = original_spacing
        out_image = image
    else:
        out_spacing = np.asarray([float(target_spacing_mm)] * 3, dtype=np.float64)
        physical_size = (original_size - 1) * original_spacing
        out_size = np.maximum(1, np.round(physical_size / out_spacing).astype(int) + 1)
        old_center_index = (original_size - 1) / 2.0
        center_physical = np.asarray(
            image.TransformContinuousIndexToPhysicalPoint(tuple(float(x) for x in old_center_index)),
            dtype=np.float64,
        )
        half_extent_index = (out_size - 1) / 2.0
        new_origin = center_physical - direction @ (half_extent_index * out_spacing)
        out_image = sitk.Resample(
            image,
            [int(x) for x in out_size],
            sitk.Transform(3, sitk.sitkIdentity),
            sitk.sitkLinear,
            tuple(float(x) for x in new_origin),
            tuple(float(x) for x in out_spacing),
            image.GetDirection(),
            -1000.0,
            sitk.sitkFloat32,
        )

    hu = sitk.GetArrayFromImage(out_image).astype(np.float32, copy=False)
    if hu.ndim != 3 or not np.isfinite(hu).all():
        raise ValueError("The CT array is not a finite 3-D volume")
    info = {
        "size_xyz": [int(x) for x in out_image.GetSize()],
        "array_shape_zyx": [int(x) for x in hu.shape],
        "spacing_xyz_mm": [float(x) for x in out_image.GetSpacing()],
        "origin_lps_mm": [float(x) for x in out_image.GetOrigin()],
        "direction_lps": np.asarray(out_image.GetDirection()).reshape(3, 3).tolist(),
        "input_pixel_type": image.GetPixelIDTypeAsString(),
        "hu_min": float(np.min(hu)),
        "hu_max": float(np.max(hu)),
        "hu_percentiles_1_50_99": [float(x) for x in np.percentile(hu, [1, 50, 99])],
        "original_size_xyz": [int(x) for x in original_size],
        "original_spacing_xyz_mm": [float(x) for x in original_spacing],
    }
    return out_image, hu, info


def build_astra_volume_geometry(volume_zyx: np.ndarray, spacing_xyz_mm: Sequence[float]):
    """Create centred ASTRA volume geometry; array order is [z, y, x]."""
    nz, ny, nx = volume_zyx.shape
    sx, sy, sz = [float(x) for x in spacing_xyz_mm]
    if astra is None:
        raise RuntimeError("ASTRA is required")
    return astra.create_vol_geom(
        int(ny), int(nx), int(nz),
        -0.5 * nx * sx, 0.5 * nx * sx,
        -0.5 * ny * sy, 0.5 * ny * sy,
        -0.5 * nz * sz, 0.5 * nz * sz,
    )


def estimate_object_radius_mm(hu: np.ndarray, spacing_xyz_mm: Sequence[float]) -> float:
    """Estimate object support radius for detector coverage from the head foreground."""
    nz, ny, nx = hu.shape
    sx, sy, sz = [float(x) for x in spacing_xyz_mm]
    mask = hu > -500.0
    coords = np.argwhere(mask)
    if coords.size == 0:
        return 0.5 * math.sqrt((nx * sx) ** 2 + (ny * sy) ** 2 + (nz * sz) ** 2)
    # Deterministic subsampling bounds memory while retaining the support envelope.
    if len(coords) > 250_000:
        coords = coords[:: int(math.ceil(len(coords) / 250_000))]
    xyz = np.column_stack((
        (coords[:, 2] - (nx - 1) / 2.0) * sx,
        (coords[:, 1] - (ny - 1) / 2.0) * sy,
        (coords[:, 0] - (nz - 1) / 2.0) * sz,
    ))
    radii = np.linalg.norm(xyz, axis=1)
    return float(np.percentile(radii, 99.9))


def resolve_detector_size(
    c: dict[str, Any], hu: np.ndarray, spacing_xyz_mm: Sequence[float],
    pivot_mm: Sequence[float], trajectories: dict[str, tuple[np.ndarray, dict[str, Any]]],
):
    radius = estimate_object_radius_mm(hu, spacing_xyz_mm)
    translation_bound = float(np.linalg.norm(np.asarray(c["translation_limits_mm"], dtype=float)))
    rotation_bound_rad = float(np.linalg.norm(np.deg2rad(np.asarray(c["rotation_limits_deg"], dtype=float))))
    pivot_radius = float(np.linalg.norm(np.asarray(pivot_mm, dtype=float)))
    theoretical_pivot_shift = 2.0 * pivot_radius * math.sin(min(rotation_bound_rad, math.pi) / 2.0)
    max_motion_offset = translation_bound + theoretical_pivot_shift
    # Measured CSV trajectories may exceed the synthetic default amplitude.
    for poses, _ in trajectories.values():
        for pose in poses:
            rot = Rotation.from_euler("xyz", pose[3:6], degrees=True).as_matrix()
            effective_translation = np.asarray(pivot_mm) - rot @ np.asarray(pivot_mm) + pose[:3]
            max_motion_offset = max(max_motion_offset, float(np.linalg.norm(effective_translation)))
    required_object_diameter = 2.0 * radius + 2.0 * max_motion_offset + 2.0 * float(c["detector_margin_mm"])
    magnification = (
        float(c["source_origin_distance_mm"]) + float(c["origin_detector_distance_mm"])
    ) / float(c["source_origin_distance_mm"])
    required_detector_pixels = int(math.ceil(required_object_diameter * magnification / c["detector_spacing_mm"]))
    det_rows = int(c["detector_rows"])
    det_cols = int(c["detector_cols"])
    if c["auto_expand_detector"]:
        det_rows = max(det_rows, required_detector_pixels)
        det_cols = max(det_cols, required_detector_pixels)
    elif det_rows < required_detector_pixels or det_cols < required_detector_pixels:
        raise ValueError(
            f"Detector may truncate the head: need at least {required_detector_pixels}x"
            f"{required_detector_pixels}, configured {det_rows}x{det_cols}. "
            "Enable AUTO_EXPAND_DETECTOR or increase detector dimensions."
        )
    return det_rows, det_cols, {
        "foreground_radius_99_9_mm": radius,
        "max_pose_offset_mm": max_motion_offset,
        "required_detector_pixels_square": required_detector_pixels,
        "magnification": magnification,
        "estimated_object_fov_mm": [
            det_cols * c["detector_spacing_mm"] / magnification,
            det_rows * c["detector_spacing_mm"] / magnification,
        ],
    }


# =============================================================================
# ATTENUATION / SPECTRUM MODEL
# =============================================================================
def hu_to_mu_mm(hu: np.ndarray, mu_water_cm_inv: float) -> np.ndarray:
    """Effective monoenergetic HU -> linear attenuation in mm^-1."""
    hu_nonnegative_mu = np.maximum(np.asarray(hu, dtype=np.float32), -1000.0)
    mu_cm = float(mu_water_cm_inv) * (1.0 + hu_nonnegative_mu / 1000.0)
    return np.maximum(mu_cm, 0.0).astype(np.float32) / 10.0


def mu_mm_to_hu(mu_mm: np.ndarray, mu_water_cm_inv: float) -> np.ndarray:
    mu_cm = np.asarray(mu_mm, dtype=np.float32) * 10.0
    return ((mu_cm / float(mu_water_cm_inv)) - 1.0) * 1000.0


def load_spectrum(path: Path | None) -> list[SpectrumBin] | None:
    if path is None:
        return None
    if not path.is_file():
        raise FileNotFoundError(f"Spectrum CSV not found: {path}")
    bins: list[SpectrumBin] = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"energy_keV", "photon_weight", "mu_water_cm_inv", "mu_bone_cm_inv"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"Spectrum CSV must contain columns: {sorted(required)}")
        for row in reader:
            item = SpectrumBin(
                energy_keV=float(row["energy_keV"]),
                photon_weight=float(row["photon_weight"]),
                mu_water_cm_inv=float(row["mu_water_cm_inv"]),
                mu_bone_cm_inv=float(row["mu_bone_cm_inv"]),
            )
            if not all(math.isfinite(v) for v in asdict(item).values()):
                raise ValueError("Spectrum CSV contains non-finite values")
            if item.energy_keV <= 0 or item.photon_weight < 0 or item.mu_water_cm_inv <= 0 or item.mu_bone_cm_inv <= 0:
                raise ValueError("Spectrum energies / attenuation must be positive; weights non-negative")
            bins.append(item)
    if not bins or sum(x.photon_weight for x in bins) <= 0:
        raise ValueError("Spectrum CSV contains no positive photon fluence")
    total = sum(x.photon_weight for x in bins)
    return [SpectrumBin(x.energy_keV, x.photon_weight / total,
                        x.mu_water_cm_inv, x.mu_bone_cm_inv) for x in bins]


def build_spectral_basis_volumes(
    hu: np.ndarray,
    spectrum: Sequence[SpectrumBin],
) -> list[tuple[SpectrumBin, np.ndarray]]:
    """Build approximate water/cortical-bone mixture volumes for each energy bin.

    A reconstructed single-energy HU image does not uniquely identify tissue
    composition. This is an explicitly approximate two-material decomposition:
    HU <= 300 is treated as water-equivalent soft tissue; higher HU is blended
    between a 1.3 g/cm3 soft-tissue basis and the supplied cortical-bone basis.
    The high-HU split is calibrated at the spectrum's fluence-weighted median
    energy. Use material maps / vendor calibration for rigorous spectral work.
    """
    energies = np.asarray([x.energy_keV for x in spectrum])
    weights = np.asarray([x.photon_weight for x in spectrum])
    ref_index = int(np.argsort(energies)[np.searchsorted(np.cumsum(weights[np.argsort(energies)]), 0.5)])
    ref = spectrum[ref_index]
    if ref.mu_bone_cm_inv <= 1.3 * ref.mu_water_cm_inv:
        raise ValueError("At reference energy, mu_bone must exceed 1.3 * mu_water for the two-basis split")

    hu_f = np.asarray(hu, dtype=np.float32)
    soft_density = np.clip(1.0 + hu_f / 1000.0, 0.0, 1.3)
    bone_fraction = np.zeros_like(hu_f, dtype=np.float32)
    high = hu_f > 300.0
    mu_target = ref.mu_water_cm_inv * (1.0 + hu_f[high] / 1000.0)
    denom = ref.mu_bone_cm_inv - 1.3 * ref.mu_water_cm_inv
    bone_fraction[high] = np.clip(
        (mu_target - 1.3 * ref.mu_water_cm_inv) / denom, 0.0, 1.0
    )
    soft_density[high] = 1.3 * (1.0 - bone_fraction[high])

    output: list[tuple[SpectrumBin, np.ndarray]] = []
    for item in spectrum:
        mu_cm = soft_density * item.mu_water_cm_inv + bone_fraction * item.mu_bone_cm_inv
        output.append((item, (np.maximum(mu_cm, 0.0) / 10.0).astype(np.float32)))
    return output


# =============================================================================
# MOTION TRAJECTORIES (6-DoF)
# =============================================================================
def _normalize_start_zero(values: np.ndarray, limit: float) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64).copy()
    if x.size == 0 or limit <= 0:
        return np.zeros_like(x)
    x -= x[0]
    peak = float(np.max(np.abs(x)))
    if peak > 0:
        x *= float(limit) / peak
    x[0] = 0.0
    return x


def _generate_akima(times: np.ndarray, limit: float, rng: np.random.Generator, nodes: int) -> tuple[np.ndarray, np.ndarray]:
    control_times = np.linspace(float(times[0]), float(times[-1]), int(nodes))
    control = rng.uniform(-limit, limit, size=int(nodes))
    control[0] = 0.0  # Head starts at the reference pose (no arbitrary initial offset).
    interpolator = Akima1DInterpolator(control_times, control, method="akima", extrapolate=True)
    return _normalize_start_zero(np.asarray(interpolator(times)), limit), control_times


def _generate_bspline5(times: np.ndarray, limit: float, rng: np.random.Generator, nodes: int) -> tuple[np.ndarray, np.ndarray]:
    control_times = np.linspace(float(times[0]), float(times[-1]), int(nodes))
    control = rng.uniform(-limit, limit, size=int(nodes))
    control[0] = 0.0
    spline = make_interp_spline(control_times, control, k=3)
    return _normalize_start_zero(np.asarray(spline(times)), limit), control_times


def _smooth_pulse(times: np.ndarray, onset: float, rise: float, hold: float, fall: float) -> np.ndarray:
    """Asymmetric smooth involuntary displacement: onset -> hold -> recovery."""
    x = np.zeros_like(times, dtype=np.float64)
    t1, t2, t3 = onset, onset + rise, onset + rise + hold
    t4 = t3 + fall
    up = (times >= t1) & (times < t2)
    flat = (times >= t2) & (times <= t3)
    down = (times > t3) & (times <= t4)
    if rise > 0:
        u = np.clip((times[up] - t1) / rise, 0.0, 1.0)
        x[up] = 0.5 - 0.5 * np.cos(np.pi * u)
    x[flat] = 1.0
    if fall > 0:
        u = np.clip((times[down] - t3) / fall, 0.0, 1.0)
        x[down] = 0.5 + 0.5 * np.cos(np.pi * u)
    return x


def _generate_jerk(times: np.ndarray, limit: float, rng: np.random.Generator) -> np.ndarray:
    if limit <= 0:
        return np.zeros_like(times)
    duration = float(times[-1] - times[0])
    onset = float(rng.uniform(0.20, 0.65) * duration)
    rise = float(rng.uniform(0.08, 0.22))
    hold = float(rng.uniform(0.08, 0.35))
    fall = float(rng.uniform(0.25, 0.65))
    if onset + rise + hold + fall > duration:
        fall = max(0.05, duration - onset - rise - hold)
    direction = float(rng.choice([-1.0, 1.0]))
    pulse = _smooth_pulse(times, onset, rise, hold, fall)
    # A small low-frequency baseline reflects imperfect post-event settling.
    baseline = 0.08 * limit * (times - times[0]) / max(duration, 1e-9)
    result = direction * 0.85 * limit * pulse + baseline
    return _normalize_start_zero(result, limit)


def _generate_drift(times: np.ndarray, limit: float, rng: np.random.Generator, nodes: int) -> np.ndarray:
    control_times = np.linspace(float(times[0]), float(times[-1]), max(5, nodes))
    increments = rng.normal(0.0, 1.0, size=len(control_times) - 1)
    control = np.concatenate(([0.0], np.cumsum(increments)))
    control -= control[0]
    control /= max(float(np.max(np.abs(control))), 1e-12)
    control *= limit
    # Cubic interpolation makes gradual drift rather than stepwise random walk.
    spline = make_interp_spline(control_times, control, k=3)
    return _normalize_start_zero(np.asarray(spline(times)), limit)


def load_measured_trajectory(path: Path, query_times: np.ndarray) -> np.ndarray:
    required = {"time_s", *MOTION_COLUMNS}
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"Measured trajectory CSV requires columns: {sorted(required)}")
        rows = list(reader)
    if len(rows) < 2:
        raise ValueError("Measured trajectory requires at least two samples")
    source_t = np.asarray([float(r["time_s"]) for r in rows], dtype=np.float64)
    if not np.all(np.isfinite(source_t)) or np.any(np.diff(source_t) <= 0):
        raise ValueError("CSV time_s must be finite and strictly increasing")
    source = np.column_stack([
        np.asarray([float(r[k]) for r in rows], dtype=np.float64) for k in MOTION_COLUMNS
    ])
    if not np.isfinite(source).all():
        raise ValueError("Measured trajectory CSV contains non-finite values")
    source -= source[0:1, :]  # Anchor the first frame to the original head pose.
    result = np.column_stack([
        np.interp(query_times, source_t, source[:, j], left=source[0, j], right=source[-1, j])
        for j in range(6)
    ])
    return result


def generate_motion_trajectory(
    c: dict[str, Any], mode: str, angles_rad: np.ndarray,
    measured_csv: Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    start = math.radians(float(c["angle_start_deg"]))
    end = math.radians(float(c["angle_end_deg"]))
    u = np.clip((angles_rad - start) / (end - start), 0.0, 1.0)
    times = u * float(c["scan_duration_seconds"])
    limits = np.asarray(list(c["translation_limits_mm"]) + list(c["rotation_limits_deg"]), dtype=float)

    if measured_csv is not None:
        poses = load_measured_trajectory(measured_csv, times)
        profile_used = "measured_csv"
        metadata: dict[str, Any] = {"source_csv": str(measured_csv), "profile": profile_used}
    else:
        profile_used = c["motion_profile"]
        poses = np.zeros((len(times), 6), dtype=np.float64)
        node_times: dict[str, list[float]] = {}
        for axis in range(6):
            rng = np.random.default_rng(int(c["random_seed"]) + 1009 * (axis + 1))
            limit = float(limits[axis])
            if profile_used == "akima10":
                values, ctr_t = _generate_akima(times, limit, rng, int(c["akima_control_nodes"]))
            elif profile_used in {"bspline5", "bspline20"}:
                nodes = 5 if profile_used == "bspline5" else 20
                values, ctr_t = _generate_bspline5(times, limit, rng, nodes)
            elif profile_used == "jerk":
                values = _generate_jerk(times, limit, rng)
                ctr_t = np.asarray([], dtype=float)
            elif profile_used == "drift":
                values = _generate_drift(times, limit, rng, int(c["akima_control_nodes"]))
                ctr_t = np.asarray([], dtype=float)
            else:
                raise ValueError(f"Unsupported synthetic motion profile: {profile_used}")
            poses[:, axis] = values
            if ctr_t.size:
                node_times[MOTION_COLUMNS[axis]] = [float(x) for x in ctr_t]
        metadata = {"profile": profile_used, "control_node_times_s": node_times}

    if mode == "translation_xy":
        poses[:, 2:] = 0.0
    elif mode == "translation_z":
        poses[:, [0, 1, 3, 4, 5]] = 0.0
    elif mode == "rotation_z":
        poses[:, :5] = 0.0
    elif mode == "rigid_6dof":
        pass
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    states = np.asarray(poses, dtype=np.float64)
    if not np.isfinite(states).all():
        raise RuntimeError("Generated motion trajectory contains NaN / Inf")
    metadata.update({
        "mode": mode,
        "start_pose": states[0].tolist(),
        "end_pose": states[-1].tolist(),
        "component_peak_absolute": np.max(np.abs(states), axis=0).tolist(),
        "component_peak_to_peak": np.ptp(states, axis=0).tolist(),
        "time_s": times.tolist(),
    })
    return states, metadata


# =============================================================================
# CONE-BEAM GEOMETRY AND RIGID MOTION
# =============================================================================
def build_nominal_cone_vectors(
    angles_rad: np.ndarray, c: dict[str, Any], detector_rows: int, detector_cols: int
) -> np.ndarray:
    """ASTRA cone_vec rows: source, detector centre, detector U, detector V."""
    sod = float(c["source_origin_distance_mm"])
    odd = float(c["origin_detector_distance_mm"])
    ds = float(c["detector_spacing_mm"])
    theta = np.asarray(angles_rad, dtype=np.float64)
    vectors = np.zeros((len(theta), 12), dtype=np.float64)
    s, co = np.sin(theta), np.cos(theta)
    # ASTRA's documented cone geometry convention.
    vectors[:, 0] = s * sod
    vectors[:, 1] = -co * sod
    vectors[:, 2] = 0.0
    vectors[:, 3] = -s * odd
    vectors[:, 4] = co * odd
    vectors[:, 5] = 0.0
    vectors[:, 6] = co * ds
    vectors[:, 7] = s * ds
    vectors[:, 8] = 0.0
    vectors[:, 9] = 0.0
    vectors[:, 10] = 0.0
    vectors[:, 11] = ds
    return vectors


def resolve_rotation_pivot_mm(c: dict[str, Any], volume_shape_zyx: Sequence[int], spacing_xyz_mm: Sequence[float]) -> np.ndarray:
    if c["rotation_pivot"] == "custom":
        return np.asarray(c["custom_rotation_pivot_mm"], dtype=np.float64)
    if c["rotation_pivot"] == "volume_center":
        return np.zeros(3, dtype=np.float64)
    nz, ny, nx = [int(x) for x in volume_shape_zyx]
    sx, sy, sz = [float(x) for x in spacing_xyz_mm]
    # LPS convention: +Y is posterior; inferior is negative Z.
    return np.asarray([0.0, 0.30 * ny * sy, -0.25 * nz * sz], dtype=np.float64)


def apply_inverse_patient_poses_to_vectors(
    nominal_vectors: np.ndarray,
    poses: np.ndarray,
    pivot_mm: Sequence[float],
) -> np.ndarray:
    """Transform each fixed scanner view into patient coordinates.

    Patient-to-scanner pose is p_sc = R (p_patient - pivot) + pivot + t.
    Therefore the equivalent fixed-volume geometry is transformed by its
    inverse: source/detector points use R.T @ (p_sc - t_eff), and detector
    basis vectors use R.T. This implements true per-view 6-DoF rigid geometry.
    """
    vec = np.asarray(nominal_vectors, dtype=np.float64)
    pose = np.asarray(poses, dtype=np.float64)
    if vec.shape != (pose.shape[0], 12) or pose.shape[1] != 6:
        raise ValueError("Expected nominal vectors [views,12] and poses [views,6]")
    pivot = np.asarray(pivot_mm, dtype=np.float64).reshape(3)
    out = np.empty_like(vec)
    for i, p in enumerate(pose):
        r = Rotation.from_euler("xyz", p[3:6], degrees=True).as_matrix()
        translation = p[:3]
        t_eff = pivot - r @ pivot + translation
        inv_r = r.T
        src = vec[i, 0:3]
        det = vec[i, 3:6]
        u = vec[i, 6:9]
        v = vec[i, 9:12]
        out[i, 0:3] = inv_r @ (src - t_eff)
        out[i, 3:6] = inv_r @ (det - t_eff)
        out[i, 6:9] = inv_r @ u
        out[i, 9:12] = inv_r @ v
    if not np.isfinite(out).all():
        raise RuntimeError("Non-finite cone_vec geometry after motion transform")
    return out


def build_astra_cone_geometry(vectors: np.ndarray, c: dict[str, Any], detector_rows: int, detector_cols: int):
    if astra is None:
        raise RuntimeError("ASTRA is required")
    return astra.create_proj_geom("cone_vec", int(detector_rows), int(detector_cols), np.asarray(vectors, dtype=np.float32))


def build_nominal_astra_cone_geometry(angles_rad: np.ndarray, c: dict[str, Any], detector_rows: int, detector_cols: int):
    return astra.create_proj_geom(
        "cone",
        float(c["detector_spacing_mm"]),
        float(c["detector_spacing_mm"]),
        int(detector_rows),
        int(detector_cols),
        np.asarray(angles_rad, dtype=np.float32),
        float(c["source_origin_distance_mm"]),
        float(c["origin_detector_distance_mm"]),
    )


# =============================================================================
# RTK CPU CONE-BEAM BACKEND
# =============================================================================
def _rtk_image_from_array(array_zyx: np.ndarray, spacing_xyz_mm: Sequence[float],
                           origin_xyz_mm: Sequence[float]):
    """Create an ITK float 3-D image from a NumPy [z,y,x] array."""
    if itk is None or rtk is None:
        raise RuntimeError("CPU backend requires `pip install itk-rtk`")
    image = itk.image_from_array(np.ascontiguousarray(array_zyx, dtype=np.float32))
    image.SetSpacing(tuple(float(v) for v in spacing_xyz_mm))
    image.SetOrigin(tuple(float(v) for v in origin_xyz_mm))
    image.SetDirection(itk.matrix_from_array(np.eye(3, dtype=np.float64)))
    return image


def _rtk_centered_volume_origin(shape_zyx: Sequence[int], spacing_xyz_mm: Sequence[float]):
    nz, ny, nx = [int(v) for v in shape_zyx]
    sx, sy, sz = [float(v) for v in spacing_xyz_mm]
    # Place the physical centre of the voxel grid at (0,0,0).
    return (-0.5 * (nx - 1) * sx,
            -0.5 * (ny - 1) * sy,
            -0.5 * (nz - 1) * sz)


def _rtk_make_geometry(angles_rad: np.ndarray, c: dict[str, Any]):
    """Create RTK circular cone-beam geometry using millimetres and degrees."""
    if rtk is None:
        raise RuntimeError("CPU backend requires `pip install itk-rtk`")
    geometry = rtk.ThreeDCircularProjectionGeometry.New()
    sid = float(c["source_origin_distance_mm"])
    sdd = sid + float(c["origin_detector_distance_mm"])
    for angle in np.asarray(angles_rad, dtype=np.float64):
        geometry.AddProjection(sid, sdd, float(np.degrees(angle)))
    return geometry


def _rtk_projection_template(detector_rows: int, detector_cols: int, n_views: int,
                             c: dict[str, Any]):
    """Allocate an RTK projection stack; image axes are [u,v,view]."""
    image_type = itk.Image[itk.F, 3]
    ds = float(c["detector_spacing_mm"])
    blank = rtk.ConstantImageSource[image_type].New()
    blank.SetOrigin([
        -0.5 * (int(detector_cols) - 1) * ds,
        -0.5 * (int(detector_rows) - 1) * ds,
        0.0,
    ])
    blank.SetSpacing([ds, ds, 1.0])
    blank.SetSize([int(detector_cols), int(detector_rows), int(n_views)])
    blank.SetConstant(0.0)
    return blank


def _rtk_project_itk_volume(volume_image, angles_rad: np.ndarray,
                            detector_rows: int, detector_cols: int,
                            c: dict[str, Any]) -> np.ndarray:
    """RTK CPU Joseph projection; returns ASTRA-compatible [row,view,col]."""
    image_type = itk.Image[itk.F, 3]
    geometry = _rtk_make_geometry(angles_rad, c)
    blank = _rtk_projection_template(detector_rows, detector_cols, len(angles_rad), c)
    projector_type = rtk.JosephForwardProjectionImageFilter[image_type, image_type]
    projector = projector_type.New()
    projector.SetGeometry(geometry)
    projector.SetInput(blank.GetOutput())
    projector.SetInput(1, volume_image)
    projector.Update()
    projected_vuc = np.asarray(itk.array_from_image(projector.GetOutput()), dtype=np.float32)
    expected = (len(angles_rad), int(detector_rows), int(detector_cols))
    if projected_vuc.shape != expected:
        raise RuntimeError(
            f"RTK returned projection stack {projected_vuc.shape}, expected {expected}. "
            "Check itk-rtk version and projection image orientation."
        )
    return np.transpose(projected_vuc, (1, 0, 2)).copy()


def _sitk_centered_mu_image(mu_volume_mm: np.ndarray,
                            spacing_xyz_mm: Sequence[float]):
    """Create a centred SimpleITK attenuation image for per-view patient motion."""
    if sitk is None:
        raise RuntimeError("SimpleITK is required for CPU motion resampling")
    image = sitk.GetImageFromArray(np.asarray(mu_volume_mm, dtype=np.float32))
    image.SetSpacing(tuple(float(v) for v in spacing_xyz_mm))
    image.SetOrigin(_rtk_centered_volume_origin(mu_volume_mm.shape, spacing_xyz_mm))
    image.SetDirection(tuple(np.eye(3, dtype=np.float64).ravel()))
    return image


def _sitk_resample_patient_pose(mu_image, pose: np.ndarray,
                               pivot_mm: Sequence[float]) -> np.ndarray:
    """Resample a moving patient into scanner coordinates for one projection view."""
    state = np.asarray(pose, dtype=np.float64)
    rotation = Rotation.from_euler("xyz", state[3:6], degrees=True).as_matrix()
    forward = sitk.AffineTransform(3)
    forward.SetMatrix(tuple(float(x) for x in rotation.ravel()))
    forward.SetCenter(tuple(float(x) for x in pivot_mm))
    forward.SetTranslation(tuple(float(x) for x in state[:3]))
    # Resample maps output(scanner) coordinates back to input(patient) coordinates.
    moved = sitk.Resample(
        mu_image, mu_image, forward.GetInverse(), sitk.sitkLinear, 0.0, sitk.sitkFloat32
    )
    return sitk.GetArrayFromImage(moved).astype(np.float32, copy=False)


def _rtk_cpu_forward_project_volume(mu_volume_mm: np.ndarray,
                                    angles_rad: np.ndarray,
                                    c: dict[str, Any],
                                    detector_rows: int, detector_cols: int,
                                    poses: np.ndarray | None = None,
                                    pivot_mm: Sequence[float] = (0.0, 0.0, 0.0),
                                    progress_label: str = "CPU") -> np.ndarray:
    """CPU 3-D cone-beam projection with RTK.

    For moving acquisitions, each view is generated from a rigidly resampled
    3-D attenuation volume and projected with that view's nominal gantry angle.
    This is slower than transformed-vector projection on CUDA but keeps all six
    rigid DOFs and a genuine 3-D cone-beam acquisition on CPU.
    """
    angles = np.asarray(angles_rad, dtype=np.float64)
    if poses is None:
        origin = _rtk_centered_volume_origin(mu_volume_mm.shape, c["resolved_spacing_xyz_mm"])
        volume_image = _rtk_image_from_array(
            mu_volume_mm, c["resolved_spacing_xyz_mm"], origin
        )
        return _rtk_project_itk_volume(
            volume_image, angles, detector_rows, detector_cols, c
        )

    poses = np.asarray(poses, dtype=np.float64)
    if poses.shape != (len(angles), 6):
        raise ValueError(f"Expected poses shape {(len(angles), 6)}, got {poses.shape}")
    mu_sitk = _sitk_centered_mu_image(mu_volume_mm, c["resolved_spacing_xyz_mm"])
    output = np.empty((int(detector_rows), len(angles), int(detector_cols)), dtype=np.float32)
    for view_index, (angle, pose) in enumerate(zip(angles, poses)):
        if np.max(np.abs(pose)) <= 1e-12:
            moved_array = mu_volume_mm
        else:
            moved_array = _sitk_resample_patient_pose(mu_sitk, pose, pivot_mm)
        origin = _rtk_centered_volume_origin(moved_array.shape, c["resolved_spacing_xyz_mm"])
        volume_image = _rtk_image_from_array(moved_array, c["resolved_spacing_xyz_mm"], origin)
        projection = _rtk_project_itk_volume(
            volume_image, np.asarray([angle]), detector_rows, detector_cols, c
        )
        output[:, view_index:view_index + 1, :] = projection
        if (view_index + 1) % 10 == 0 or view_index + 1 == len(angles):
            print(f"  {progress_label}: CPU projected views {view_index + 1}/{len(angles)}")
        del volume_image, moved_array, projection
    return output


def _rtk_cpu_reconstruct_fdk(sinogram: np.ndarray, angles_rad: np.ndarray,
                             volume_shape_zyx: Sequence[int],
                             spacing_xyz_mm: Sequence[float],
                             c: dict[str, Any]) -> np.ndarray:
    """3-D CPU FDK reconstruction using RTK's FDKConeBeamReconstructionFilter."""
    if itk is None or rtk is None:
        raise RuntimeError("CPU reconstruction requires `pip install itk-rtk`")
    image_type = itk.Image[itk.F, 3]
    nz, ny, nx = [int(v) for v in volume_shape_zyx]
    sx, sy, sz = [float(v) for v in spacing_xyz_mm]
    detector_rows, n_views, detector_cols = sinogram.shape
    # NumPy sinogram layout is [detector-row, view, detector-column]. ITK uses [z,y,x].
    projection_image = itk.image_from_array(
        np.ascontiguousarray(np.transpose(sinogram, (1, 0, 2)), dtype=np.float32)
    )
    ds = float(c["detector_spacing_mm"])
    projection_image.SetSpacing((ds, ds, 1.0))
    projection_image.SetOrigin((
        -0.5 * (detector_cols - 1) * ds,
        -0.5 * (detector_rows - 1) * ds,
        0.0,
    ))
    projection_image.SetDirection(itk.matrix_from_array(np.eye(3, dtype=np.float64)))

    geometry = _rtk_make_geometry(angles_rad, c)
    volume_source = rtk.ConstantImageSource[image_type].New()
    volume_source.SetOrigin(_rtk_centered_volume_origin((nz, ny, nx), (sx, sy, sz)))
    volume_source.SetSpacing((sx, sy, sz))
    volume_source.SetSize((nx, ny, nz))
    volume_source.SetConstant(0.0)

    # RTK 3.x requires the full template signature, while the published
    # RTK 2.7 Python wheel still uses the one-image-type shorthand. Try the
    # current API first, then fall back to the stable 2.x wrapper signature.
    fdk_filter = rtk.FDKConeBeamReconstructionFilter
    try:
        fdk_type = fdk_filter[image_type, image_type, itk.F]
    except Exception:
        try:
            fdk_type = fdk_filter[image_type]
        except Exception as exc:
            version = getattr(rtk, "__version__", "unknown")
            raise RuntimeError(
                "Cannot instantiate RTK FDKConeBeamReconstructionFilter. "
                f"Detected RTK version: {version}. Check that itk and itk-rtk "
                "are installed from compatible releases."
            ) from exc
    fdk = fdk_type.New()
    fdk.SetInput(0, volume_source.GetOutput())
    fdk.SetInput(1, projection_image)
    fdk.SetGeometry(geometry)
    # RTK's CPU FDK uses its ramp-filter implementation. ASTRA's named FDK
    # filter choices are not identical; keep RTK's unwindowed ramp default.
    fdk.GetRampFilter().SetTruncationCorrection(0.0)
    fdk.GetRampFilter().SetHannCutFrequency(0.0)
    fdk.Update()
    reconstruction = np.asarray(itk.array_from_image(fdk.GetOutput()), dtype=np.float32)
    expected = (nz, ny, nx)
    if reconstruction.shape != expected or not np.isfinite(reconstruction).all():
        raise RuntimeError(
            f"RTK CPU FDK returned invalid volume {reconstruction.shape}; expected {expected}"
        )
    return reconstruction


# =============================================================================
# ASTRA FORWARD PROJECTION AND FDK RECONSTRUCTION
# =============================================================================
def _astra_forward_project_volume(
    mu_volume_mm: np.ndarray,
    vectors: np.ndarray,
    volume_geometry,
    c: dict[str, Any],
    detector_rows: int,
    detector_cols: int,
    progress_label: str,
) -> np.ndarray:
    """Chunked 3-D ASTRA FP3D_CUDA projection; output order [det_row, view, det_col]."""
    if astra is None:
        raise RuntimeError("ASTRA is required")
    n_views = len(vectors)
    output = np.empty((detector_rows, n_views, detector_cols), dtype=np.float32)
    volume_id = None
    try:
        volume_id = astra.data3d.create(
            "-vol", volume_geometry, np.ascontiguousarray(mu_volume_mm, dtype=np.float32)
        )
        batch_size = int(c["angle_batch_size"])
        for start in range(0, n_views, batch_size):
            stop = min(start + batch_size, n_views)
            proj_geom = build_astra_cone_geometry(
                vectors[start:stop], c, detector_rows, detector_cols
            )
            sino_id = algorithm_id = None
            try:
                sino_id = astra.data3d.create("-sino", proj_geom)
                cfg = astra.astra_dict("FP3D_CUDA")
                cfg["ProjectionDataId"] = sino_id
                cfg["VolumeDataId"] = volume_id
                cfg["option"] = {
                    "GPUindex": int(c["gpu_index"]),
                    "DetectorSuperSampling": int(c["detector_supersampling"]),
                }
                algorithm_id = astra.algorithm.create(cfg)
                astra.algorithm.run(algorithm_id)
                batch = np.asarray(astra.data3d.get(sino_id), dtype=np.float32)
                expected_shape = (detector_rows, stop - start, detector_cols)
                if batch.shape != expected_shape:
                    raise RuntimeError(
                        f"Unexpected ASTRA sinogram shape {batch.shape}, expected {expected_shape}"
                    )
                output[:, start:stop, :] = batch
            finally:
                if algorithm_id is not None:
                    astra.algorithm.delete(algorithm_id)
                if sino_id is not None:
                    astra.data3d.delete(sino_id)
            print(f"  {progress_label}: forward projected views {stop}/{n_views}")
    except Exception as exc:
        raise RuntimeError(f"ASTRA FP3D_CUDA failed during {progress_label}: {exc}") from exc
    finally:
        if volume_id is not None:
            astra.data3d.delete(volume_id)
    return output


def forward_project_acquisition(
    hu_volume: np.ndarray,
    mu_mono_mm: np.ndarray | None,
    spectral_volumes: list[tuple[SpectrumBin, np.ndarray]] | None,
    vectors: np.ndarray | None,
    angles_rad: np.ndarray,
    volume_geometry,
    c: dict[str, Any],
    detector_rows: int,
    detector_cols: int,
    label: str,
    poses: np.ndarray | None = None,
    pivot_mm: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Return ideal primary line-integral data (or polychromatic effective logs)."""
    def project_one(mu_volume: np.ndarray, progress: str) -> np.ndarray:
        if c["use_gpu"]:
            if vectors is None:
                raise ValueError("GPU projector needs cone_vec geometry")
            return _astra_forward_project_volume(
                mu_volume, vectors, volume_geometry, c, detector_rows, detector_cols, progress
            )
        return _rtk_cpu_forward_project_volume(
            mu_volume, angles_rad, c, detector_rows, detector_cols,
            poses=poses, pivot_mm=pivot_mm, progress_label=progress,
        )

    if spectral_volumes is None:
        if mu_mono_mm is None:
            raise ValueError("Monoenergetic attenuation map is required")
        return project_one(mu_mono_mm, label)

    # Polychromatic model: integrate transmitted fluence over supplied energy bins.
    transmission = None
    for idx, (spec, mu_energy_mm) in enumerate(spectral_volumes, start=1):
        line_integral = project_one(
            mu_energy_mm,
            f"{label} spectrum {idx}/{len(spectral_volumes)} ({spec.energy_keV:g} keV)",
        )
        transmitted = float(spec.photon_weight) * np.exp(-np.clip(line_integral, 0.0, 80.0))
        if transmission is None:
            transmission = transmitted.astype(np.float32, copy=False)
        else:
            transmission += transmitted.astype(np.float32, copy=False)
        del line_integral, transmitted
    if transmission is None:
        raise RuntimeError("Spectrum has no energy bins")
    return -np.log(np.maximum(transmission, 1e-12)).astype(np.float32)


def apply_detector_and_counting_model(
    ideal_line_integral: np.ndarray,
    c: dict[str, Any],
    seed: int,
) -> np.ndarray:
    """Optional detector blur/scatter/Poisson/electronic noise in count domain."""
    sigma_blur = float(c["detector_blur_sigma_px"])
    scatter_fraction = float(c["scatter_fraction"])
    electronic_std = float(c["electronic_noise_std_photons"])
    quantum = bool(c["enable_quantum_noise"])
    if sigma_blur <= 0 and scatter_fraction <= 0 and not quantum and electronic_std <= 0:
        return np.asarray(ideal_line_integral, dtype=np.float32).copy()

    rng = np.random.default_rng(int(seed))
    line = np.clip(np.asarray(ideal_line_integral, dtype=np.float32), 0.0, 80.0)
    primary = float(c["photon_flux_i0"]) * np.exp(-line)
    # Detector blur and scatter operate in detector coordinates, independently
    # for every angle; no filtering is performed along the view/time dimension.
    if sigma_blur > 0:
        primary = gaussian_filter(primary, sigma=(sigma_blur, 0.0, sigma_blur), mode="nearest")
    expected = primary
    if scatter_fraction > 0:
        broad = gaussian_filter(primary, sigma=(float(c["scatter_sigma_px"]), 0.0,
                                                 float(c["scatter_sigma_px"])), mode="nearest")
        expected = expected + scatter_fraction * broad
    if quantum:
        measured = rng.poisson(np.maximum(expected, 0.0)).astype(np.float32)
    else:
        measured = expected.astype(np.float32, copy=True)
    if electronic_std > 0:
        measured += rng.normal(0.0, electronic_std, size=measured.shape).astype(np.float32)
    measured = np.maximum(measured, 1.0)
    return -np.log(measured / float(c["photon_flux_i0"])).astype(np.float32)


def reconstruct_fdk(
    sinogram: np.ndarray,
    angles_rad: np.ndarray,
    volume_geometry,
    c: dict[str, Any],
    detector_rows: int,
    detector_cols: int,
    volume_shape_zyx: Sequence[int] | None = None,
    spacing_xyz_mm: Sequence[float] | None = None,
) -> np.ndarray:
    """Reconstruct with nominal circular cone geometry (motion is not corrected)."""
    if not c["use_gpu"]:
        if volume_shape_zyx is None or spacing_xyz_mm is None:
            raise ValueError("CPU FDK requires volume_shape_zyx and spacing_xyz_mm")
        return _rtk_cpu_reconstruct_fdk(
            sinogram, angles_rad, volume_shape_zyx, spacing_xyz_mm, c
        )
    if astra is None:
        raise RuntimeError("GPU backend requires ASTRA")
    proj_geom = build_nominal_astra_cone_geometry(angles_rad, c, detector_rows, detector_cols)
    sino_id = recon_id = algorithm_id = None
    try:
        sino_id = astra.data3d.create("-sino", proj_geom, np.ascontiguousarray(sinogram, dtype=np.float32))
        recon_id = astra.data3d.create("-vol", volume_geometry)
        cfg = astra.astra_dict("FDK_CUDA")
        cfg["ProjectionDataId"] = sino_id
        cfg["ReconstructionDataId"] = recon_id
        cfg["option"] = {
            "FilterType": str(c["fbp_filter"]).lower(),
            "GPUindex": int(c["gpu_index"]),
            "VoxelSuperSampling": int(c["voxel_supersampling"]),
            "ShortScan": False,
        }
        algorithm_id = astra.algorithm.create(cfg)
        astra.algorithm.run(algorithm_id)
        result = np.asarray(astra.data3d.get(recon_id), dtype=np.float32)
        if result.ndim != 3 or not np.isfinite(result).all():
            raise RuntimeError("FDK returned invalid / non-finite 3-D reconstruction")
        return result
    except Exception as exc:
        raise RuntimeError(f"ASTRA FDK_CUDA failed: {exc}") from exc
    finally:
        if algorithm_id is not None:
            astra.algorithm.delete(algorithm_id)
        if recon_id is not None:
            astra.data3d.delete(recon_id)
        if sino_id is not None:
            astra.data3d.delete(sino_id)


# =============================================================================
# METRICS, OUTPUT AND PLOTTING
# =============================================================================
def safe_ssim(a: np.ndarray, b: np.ndarray, data_range: float) -> float | None:
    if structural_similarity is None or min(a.shape) < 7:
        return None
    return float(structural_similarity(a, b, data_range=float(data_range)))


def compute_volume_metrics(
    ground_truth_hu: np.ndarray,
    clean_recon_hu: np.ndarray,
    motion_recon_hu: np.ndarray,
    selected_layers: Sequence[int],
    c: dict[str, Any],
) -> dict[str, float | None]:
    """Paired motion-vs-clean metrics plus input-vs-clean reconstruction metrics."""
    gt = np.asarray(ground_truth_hu, dtype=np.float32)
    clean = np.asarray(clean_recon_hu, dtype=np.float32)
    motion = np.asarray(motion_recon_hu, dtype=np.float32)
    if gt.shape != clean.shape or clean.shape != motion.shape:
        raise ValueError(f"Metric shape mismatch: {gt.shape}, {clean.shape}, {motion.shape}")
    brain_mask = (gt >= 0.0) & (gt <= 100.0)
    overall_mask = gt > -100.0
    if not np.any(brain_mask):
        brain_mask = overall_mask if np.any(overall_mask) else np.ones_like(gt, dtype=bool)
    if not np.any(overall_mask):
        overall_mask = np.ones_like(gt, dtype=bool)

    motion_diff = clean - motion
    truth_diff = gt - clean
    brain_ssim_values: list[float] = []
    for layer in selected_layers:
        lo = c["brain_window_level_hu"] - c["brain_window_width_hu"] / 2.0
        hi = c["brain_window_level_hu"] + c["brain_window_width_hu"] / 2.0
        a = np.clip(clean[int(layer)], lo, hi)
        b = np.clip(motion[int(layer)], lo, hi)
        ssim_value = safe_ssim(a, b, c["brain_window_width_hu"])
        if ssim_value is not None:
            brain_ssim_values.append(ssim_value)

    def mae(x: np.ndarray) -> float:
        return float(np.mean(np.abs(x)))
    def rmse(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(x))))

    return {
        "motion_vs_clean_brain_mae_hu": mae(motion_diff[brain_mask]),
        "motion_vs_clean_brain_rmse_hu": rmse(motion_diff[brain_mask]),
        "motion_vs_clean_overall_mae_hu": mae(motion_diff[overall_mask]),
        "motion_vs_clean_overall_rmse_hu": rmse(motion_diff[overall_mask]),
        "motion_vs_clean_brain_ssim_mean_selected_slices": (
            float(np.mean(brain_ssim_values)) if brain_ssim_values else None
        ),
        "clean_vs_input_brain_mae_hu": mae(truth_diff[brain_mask]),
        "clean_vs_input_brain_rmse_hu": rmse(truth_diff[brain_mask]),
        "clean_vs_input_overall_mae_hu": mae(truth_diff[overall_mask]),
        "clean_vs_input_overall_rmse_hu": rmse(truth_diff[overall_mask]),
    }


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def save_image(path: Path, image: np.ndarray, title: str, vmin: float, vmax: float, cmap: str = "gray") -> None:
    _ensure_parent(path)
    fig, ax = plt.subplots(figsize=(6.4, 6.4), constrained_layout=True)
    handle = ax.imshow(image, cmap=cmap, origin="upper", vmin=vmin, vmax=vmax, aspect="equal")
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    fig.colorbar(handle, ax=ax, shrink=0.76)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_hu_nifti(path: Path, hu_volume: np.ndarray, reference_image) -> None:
    """Save reconstructed HU volume as compressed NIfTI, preserving reference geometry."""
    if sitk is None:
        raise RuntimeError("SimpleITK is required to save NIfTI outputs")
    output_image = sitk.GetImageFromArray(np.asarray(hu_volume, dtype=np.float32))
    output_image.CopyInformation(reference_image)
    _ensure_parent(path)
    sitk.WriteImage(output_image, str(path), useCompression=True)


def save_trajectory_csv(path: Path, times: np.ndarray, poses: np.ndarray) -> None:
    _ensure_parent(path)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", *MOTION_COLUMNS])
        for t, pose in zip(times, poses):
            writer.writerow([f"{float(t):.8f}", *[f"{float(x):.8f}" for x in pose]])


def plot_trajectory(path: Path, times: np.ndarray, poses: np.ndarray, mode: str) -> None:
    _ensure_parent(path)
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), constrained_layout=True)
    units = ["mm", "mm", "mm", "deg", "deg", "deg"]
    for i, ax in enumerate(axes.ravel()):
        ax.plot(times, poses[:, i], lw=1.6)
        ax.axhline(0.0, color="black", lw=0.7, alpha=0.45)
        ax.set_title(f"{MOTION_COLUMNS[i]} ({units[i]})", fontsize=9)
        ax.set_xlabel("Scan time (s)")
        ax.grid(True, alpha=0.25)
    fig.suptitle(f"{CASE_LABELS[mode]} — per-view rigid pose", fontsize=12)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_sinogram_preview(path: Path, clean: np.ndarray, motion: np.ndarray, c: dict[str, Any]) -> None:
    """Visualize the central detector row as angle × detector-column sinograms."""
    row = clean.shape[0] // 2
    a = clean[row, :, :]
    b = motion[row, :, :]
    diff = b - a
    limit = float(np.percentile(np.abs(diff), 99.0))
    if not math.isfinite(limit) or limit <= 0:
        limit = 1e-5
    lo = float(min(a.min(), b.min()))
    hi = float(max(a.max(), b.max()))
    if hi <= lo:
        hi = lo + 1e-6
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    panels = [(a, "Clean central-row sinogram", "gray", lo, hi),
              (b, "Motion central-row sinogram", "gray", lo, hi),
              (diff, "Motion − clean", "seismic", -limit, limit)]
    for ax, (image, title, cmap, vmin, vmax) in zip(axes, panels):
        h = ax.imshow(image, cmap=cmap, aspect="auto", origin="lower",
                      extent=(0, image.shape[1], c["angle_start_deg"], c["angle_end_deg"]),
                      vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Detector column")
        ax.set_ylabel("Gantry angle (deg)")
        fig.colorbar(h, ax=ax, shrink=0.82)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_slice_comparison(
    output_dir: Path,
    ground_truth: np.ndarray,
    clean_recon: np.ndarray,
    motion_recon: np.ndarray,
    layer: int,
    mode: str,
    c: dict[str, Any],
) -> None:
    b_lo = c["brain_window_level_hu"] - c["brain_window_width_hu"] / 2.0
    b_hi = c["brain_window_level_hu"] + c["brain_window_width_hu"] / 2.0
    s_lo = c["bone_window_level_hu"] - c["bone_window_width_hu"] / 2.0
    s_hi = c["bone_window_level_hu"] + c["bone_window_width_hu"] / 2.0
    gt = ground_truth[layer]
    clean = clean_recon[layer]
    motion = motion_recon[layer]
    diff = motion - clean
    diff_lim = float(np.percentile(np.abs(diff), 99.0))
    if diff_lim <= 0:
        diff_lim = 1.0

    save_image(output_dir / "Original_CT_BrainWindow.png", gt,
               f"Input CT — layer {layer}", b_lo, b_hi)
    save_image(output_dir / "Clean_FDK_BrainWindow.png", clean,
               f"Clean FDK — layer {layer}", b_lo, b_hi)
    save_image(output_dir / "Motion_FDK_BrainWindow.png", motion,
               f"Motion FDK — {mode}", b_lo, b_hi)
    save_image(output_dir / "Motion_FDK_BoneWindow.png", motion,
               f"Motion FDK — bone window — {mode}", s_lo, s_hi)
    save_image(output_dir / "MotionMinusClean_HU.png", diff,
               f"Motion − clean FDK (HU) — {mode}", -diff_lim, diff_lim, "seismic")

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.8), constrained_layout=True)
    panels = [(gt, "Input CT\nBrain window", b_lo, b_hi, "gray"),
              (clean, "Clean FDK\nBrain window", b_lo, b_hi, "gray"),
              (motion, "Motion FDK\nBrain window", b_lo, b_hi, "gray"),
              (motion, "Motion FDK\nBone window", s_lo, s_hi, "gray"),
              (diff, "Motion − clean\n(HU)", -diff_lim, diff_lim, "seismic")]
    for ax, (im, title, lo, hi, cmap) in zip(axes, panels):
        h = ax.imshow(im, cmap=cmap, origin="upper", aspect="equal", vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        fig.colorbar(h, ax=ax, shrink=0.72)
    fig.suptitle(f"Layer {layer} | {CASE_LABELS[mode]}", fontsize=11)
    fig.savefig(output_dir / "Image_Comparison.png", dpi=160)
    plt.close(fig)


def write_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    _ensure_parent(path)
    fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_default(value: Any):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"Cannot JSON-serialize {type(value).__name__}")


def package_versions() -> dict[str, str | None]:
    result: dict[str, str | None] = {"python": sys.version.split()[0]}
    for package in ("numpy", "scipy", "matplotlib", "SimpleITK", "scikit-image", "astra-toolbox", "itk", "itk-rtk"):
        try:
            result[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            result[package] = None
    return result


def unique_experiment_dir(root: Path, case_name: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = root / f"{case_name}_{stamp}"
    suffix = 1
    while candidate.exists():
        candidate = root / f"{case_name}_{stamp}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


# =============================================================================
# MAIN EXPERIMENT PIPELINE
# =============================================================================
def run_experiment(
    cli_input: Path | None = None,
    cli_output: Path | None = None,
    cli_mode: str | None = None,
    cli_profile: str | None = None,
    cli_layers: list[int] | None = None,
    cli_seed: int | None = None,
    cli_trajectory: Path | None = None,
    cli_spectrum: Path | None = None,
    cli_quantum_noise: bool | None = None,
    cli_spacing: float | None = None,
    cli_num_angles: int | None = None,
    cli_batch_size: int | None = None,
    cli_pivot: str | None = None,
    cli_pivot_mm: Sequence[float] | None = None,
) -> Path:
    c = get_config()
    require_dependencies(use_gpu=bool(c["use_gpu"]))
    if cli_output is not None:
        c["output_dir"] = cli_output
    if cli_mode is not None:
        c["motion_mode"] = cli_mode
    if cli_profile is not None:
        c["motion_profile"] = cli_profile
    if cli_layers is not None:
        c["selected_layers"] = list(cli_layers)
    if cli_seed is not None:
        c["random_seed"] = int(cli_seed)
    if cli_spectrum is not None:
        c["spectrum_csv"] = cli_spectrum
    if cli_quantum_noise is not None:
        c["enable_quantum_noise"] = bool(cli_quantum_noise)
    if cli_spacing is not None:
        c["target_voxel_spacing_mm"] = float(cli_spacing)
    if cli_num_angles is not None:
        c["num_angles"] = int(cli_num_angles)
    if cli_batch_size is not None:
        c["angle_batch_size"] = int(cli_batch_size)
    if cli_pivot is not None:
        c["rotation_pivot"] = cli_pivot
    if cli_pivot_mm is not None:
        c["rotation_pivot"] = "custom"
        c["custom_rotation_pivot_mm"] = tuple(float(x) for x in cli_pivot_mm)
    validate_config(c)

    input_path = resolve_input_path(c, cli_input)
    measured_csv = Path(cli_trajectory).expanduser().resolve() if cli_trajectory else None
    if c["motion_profile"] == "measured" and measured_csv is None:
        raise ValueError("motion_profile=measured requires --trajectory-csv")
    if measured_csv is not None and not measured_csv.is_file():
        raise FileNotFoundError(f"Measured trajectory CSV not found: {measured_csv}")

    print(f"[1/8] Loading and orienting volume: {input_path}")
    source_image, ground_truth_hu, volume_info = orient_and_resample_nifti(
        input_path, c["target_voxel_spacing_mm"]
    )
    if not c["input_is_hu"]:
        raise ValueError(
            "This simulator currently requires HU input. Convert the source CT to HU "
            "using its DICOM/NIfTI rescale slope/intercept before running."
        )
    if volume_info["hu_min"] > -100 and volume_info["hu_max"] < 300:
        print("[WARN] Voxel range looks unusual for a complete head CT in HU; verify input rescale slope/intercept.")

    nz, ny, nx = ground_truth_hu.shape
    for idx in c["selected_layers"]:
        if not 0 <= int(idx) < nz:
            if cli_layers is None:
                fallback = nz // 2
                print(f"[INFO] Default layer {idx} out of range (depth={nz}); using middle layer {fallback}.")
                c["selected_layers"] = [fallback]
                break
            raise IndexError(f"Layer {idx} outside 0..{nz - 1}")

    spacing_xyz = [float(x) for x in source_image.GetSpacing()]
    volume_geometry = (
        build_astra_volume_geometry(ground_truth_hu, spacing_xyz)
        if c["use_gpu"] else None
    )
    # CPU RTK works in a centred physical image coordinate system. Pass spacing
    # through config so the same generic projection wrapper can use either backend.
    c["resolved_spacing_xyz_mm"] = [float(x) for x in spacing_xyz]
    angles = np.deg2rad(np.linspace(
        c["angle_start_deg"], c["angle_end_deg"], int(c["num_angles"]),
        endpoint=False, dtype=np.float64,
    ))
    pivot_mm = resolve_rotation_pivot_mm(c, ground_truth_hu.shape, spacing_xyz)

    modes = ["translation_xy", "rotation_z", "translation_z"] if c["motion_mode"] == "all" else [c["motion_mode"]]
    trajectories: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
    for mode in modes:
        trajectories[mode] = generate_motion_trajectory(c, mode, angles, measured_csv)

    det_rows, det_cols, detector_info = resolve_detector_size(
        c, ground_truth_hu, spacing_xyz, pivot_mm, trajectories
    )
    if det_rows != c["detector_rows"] or det_cols != c["detector_cols"]:
        print(f"[INFO] Detector auto-expanded to {det_rows} rows x {det_cols} cols to cover the object support.")
    nominal_vectors = (
        build_nominal_cone_vectors(angles, c, det_rows, det_cols)
        if c["use_gpu"] else None
    )

    spectrum = load_spectrum(Path(c["spectrum_csv"]).expanduser().resolve() if c["spectrum_csv"] else None)
    spectral_volumes = build_spectral_basis_volumes(ground_truth_hu, spectrum) if spectrum else None
    mu_mono = None if spectrum else hu_to_mu_mm(ground_truth_hu, c["mu_water_cm_inv"])

    case_name = input_path.name.removesuffix(".nii.gz").removesuffix(".nii")
    experiment_dir = unique_experiment_dir(Path(c["output_dir"]), case_name)
    for name in ("Configuration", "Reconstructions", "Sinograms", "Evaluation"):
        (experiment_dir / name).mkdir(parents=True, exist_ok=True)

    print("[2/8] Acquisition summary")
    print(f"  Volume [z,y,x]: {ground_truth_hu.shape}; spacing [x,y,z] mm: {spacing_xyz}")
    print(f"  Circular cone-beam: {len(angles)} views, SOD={c['source_origin_distance_mm']} mm, "
          f"ODD={c['origin_detector_distance_mm']} mm")
    print(f"  Detector: {det_rows}x{det_cols} @ {c['detector_spacing_mm']} mm; "
          f"magnification={detector_info['magnification']:.3f}")
    print(f"  Motion modes: {modes}; profile={c['motion_profile']}; scan={c['scan_duration_seconds']} s")
    backend_label = "ASTRA CUDA GPU" if c["use_gpu"] else "RTK multithreaded CPU"
    print(f"  Backend: {backend_label}; spectrum={'polychromatic' if spectrum else 'effective monoenergetic'}")
    if not c["use_gpu"] and str(c["fbp_filter"]).lower() != "ram-lak":
        print("  [NOTE] CPU RTK uses its unwindowed ramp filter; FBP_FILTER is only applied by ASTRA GPU mode.")
    if c["use_gpu"]:
        print(f"  GPU index={c['gpu_index']}; angle batch={c['angle_batch_size']}")
        print("  Geometry: per-view inverse 6-DoF transform of source/detector (cone_vec)")
    else:
        print(f"  CPU threads={CPU_THREADS if CPU_THREADS > 0 else 'ITK default'}")
        print("  Geometry: per-view rigid resampling of the 3-D patient volume + RTK Joseph projector")

    # Estimate sinogram memory before allocating it; fail clearly instead of
    # silently exhausting RAM/GPU memory on very large detector configurations.
    sino_bytes = int(det_rows) * int(len(angles)) * int(det_cols) * 4
    print(f"  One sinogram: approximately {sino_bytes / (1024**3):.2f} GiB in host RAM (float32)")

    print("[3/8] Forward-projecting motion-free reference")
    clean_ideal = forward_project_acquisition(
        ground_truth_hu, mu_mono, spectral_volumes, nominal_vectors,
        angles, volume_geometry, c, det_rows, det_cols, "clean reference",
    )
    clean_measured = apply_detector_and_counting_model(
        clean_ideal, c, int(c["random_seed"]) + 100_000
    )
    del clean_ideal

    print("[4/8] Reconstructing motion-free reference (FDK)")
    clean_recon_mu_mm = reconstruct_fdk(
        clean_measured, angles, volume_geometry, c, det_rows, det_cols,
        volume_shape_zyx=ground_truth_hu.shape, spacing_xyz_mm=spacing_xyz,
    )
    clean_recon_hu = mu_mm_to_hu(clean_recon_mu_mm, c["mu_water_cm_inv"])
    del clean_recon_mu_mm
    np.save(experiment_dir / "Reconstructions" / "Clean_FDK_HU.npy", clean_recon_hu)
    np.save(experiment_dir / "Reconstructions" / "Input_HU.npy", ground_truth_hu.astype(np.float32))
    save_hu_nifti(experiment_dir / "Reconstructions" / "Input_HU.nii.gz", ground_truth_hu, source_image)
    save_hu_nifti(experiment_dir / "Reconstructions" / "Clean_FDK_HU.nii.gz", clean_recon_hu, source_image)
    if c["save_sinograms"]:
        np.save(experiment_dir / "Sinograms" / "Clean_Sinogram.npy", clean_measured)

    metrics_rows: list[dict[str, Any]] = []

    print("[5/8] Simulating motion cases and reconstructing each acquisition")
    for mode_index, mode in enumerate(modes):
        print(f"\n--- {mode}: {CASE_LABELS[mode]} ---")
        case_folder_names = {
            "translation_xy": "Case_01_Translation_XY",
            "rotation_z": "Case_02_Rotation_Z",
            "translation_z": "Case_03_Translation_Z",
            "rigid_6dof": "Case_Extra_Rigid_6DoF",
        }
        mode_dir = experiment_dir / "Motion_Cases" / case_folder_names.get(mode, mode)
        mode_dir.mkdir(parents=True, exist_ok=True)
        poses, traj_meta = trajectories[mode]
        moving_vectors = (
            apply_inverse_patient_poses_to_vectors(nominal_vectors, poses, pivot_mm)
            if c["use_gpu"] else None
        )

        times = np.linspace(0.0, float(c["scan_duration_seconds"]), len(angles), endpoint=False)
        save_trajectory_csv(mode_dir / "motion_trajectory.csv", times, poses)
        plot_trajectory(mode_dir / "motion_trajectory.png", times, poses, mode)

        motion_ideal = forward_project_acquisition(
            ground_truth_hu, mu_mono, spectral_volumes, moving_vectors,
            angles, volume_geometry, c, det_rows, det_cols, mode,
            poses=poses, pivot_mm=pivot_mm,
        )
        # Common random seed makes noisy clean/motion comparisons paired rather
        # than adding an avoidable independent noise-realization difference.
        motion_measured = apply_detector_and_counting_model(
            motion_ideal, c, int(c["random_seed"]) + 100_000
        )
        del motion_ideal

        print(f"  Reconstructing {mode} with nominal scanner geometry (FDK)")
        motion_recon_mu_mm = reconstruct_fdk(
            motion_measured, angles, volume_geometry, c, det_rows, det_cols,
            volume_shape_zyx=ground_truth_hu.shape, spacing_xyz_mm=spacing_xyz,
        )
        motion_recon_hu = mu_mm_to_hu(motion_recon_mu_mm, c["mu_water_cm_inv"])
        del motion_recon_mu_mm
        np.save(experiment_dir / "Reconstructions" / f"{mode}_FDK_HU.npy", motion_recon_hu)
        save_hu_nifti(experiment_dir / "Reconstructions" / f"{mode}_FDK_HU.nii.gz", motion_recon_hu, source_image)
        if c["save_sinograms"]:
            np.save(experiment_dir / "Sinograms" / f"{mode}_Sinogram.npy", motion_measured)
        plot_sinogram_preview(mode_dir / "Sinogram_Comparison.png", clean_measured, motion_measured, c)

        metrics = compute_volume_metrics(
            ground_truth_hu, clean_recon_hu, motion_recon_hu, c["selected_layers"], c
        )
        base_row = {"motion_mode": mode, "motion_profile": traj_meta["profile"], **metrics}
        metrics_rows.append(base_row)
        (mode_dir / "motion_metadata.json").write_text(
            json.dumps(traj_meta, indent=2, ensure_ascii=False, default=json_default) + "\n",
            encoding="utf-8",
        )

        for layer in c["selected_layers"]:
            layer_dir = mode_dir / f"Layer_{int(layer)}"
            plot_slice_comparison(
                layer_dir, ground_truth_hu, clean_recon_hu,
                motion_recon_hu, int(layer), mode, c,
            )
            slice_row = compute_volume_metrics(
                ground_truth_hu[int(layer):int(layer)+1],
                clean_recon_hu[int(layer):int(layer)+1],
                motion_recon_hu[int(layer):int(layer)+1],
                [0], c,
            )
            metrics_rows.append({"motion_mode": mode, "layer_index": int(layer), **slice_row})

        del moving_vectors, motion_measured

    print("[6/8] Writing metrics and reconstruction summaries")
    metrics_path = experiment_dir / "Evaluation" / "Metrics.csv"
    write_metrics_csv(metrics_path, metrics_rows)
    summary = {
        "project": "3-D Head CT Rigid Motion Artifact Simulator",
        "model_scope": "Circular cone-beam / CBCT-like research acquisition, not helical MDCT",
        "input_nifti": str(input_path),
        "input_sha256": sha256_file(input_path),
        "input_intensity_assumption": "HU" if c["input_is_hu"] else "not HU",
        "volume_metadata": volume_info,
        "selected_layers_0_based_after_resampling": c["selected_layers"],
        "modes_simulated": modes,
        "motion_profile": c["motion_profile"],
        "compute_backend": "ASTRA CUDA GPU" if c["use_gpu"] else "RTK CPU",
        "use_gpu": bool(c["use_gpu"]),
        "cpu_threads": int(CPU_THREADS),
        "random_seed": c["random_seed"],
        "motion_limits": {
            "translation_mm": c["translation_limits_mm"],
            "rotation_deg": c["rotation_limits_deg"],
        },
        "rotation_pivot_lps_centered_mm": pivot_mm.tolist(),
        "trajectories": {k: v[1] for k, v in trajectories.items()},
        "acquisition": {
            "gantry_angles_deg": [c["angle_start_deg"], c["angle_end_deg"]],
            "num_views": len(angles),
            "scan_duration_seconds": c["scan_duration_seconds"],
            "source_origin_distance_mm": c["source_origin_distance_mm"],
            "origin_detector_distance_mm": c["origin_detector_distance_mm"],
            "detector_shape_rows_cols": [det_rows, det_cols],
            "detector_pixel_spacing_mm": c["detector_spacing_mm"],
            "detector_coverage": detector_info,
            "fbp_filter_requested": c["fbp_filter"],
            "fbp_filter_applied": c["fbp_filter"] if c["use_gpu"] else "RTK unwindowed ramp (Ram-Lak-like)",
            "compute_backend": "ASTRA CUDA GPU" if c["use_gpu"] else "RTK CPU",
            "reconstruction": (
                "ASTRA FDK_CUDA with nominal circular cone geometry"
                if c["use_gpu"] else
                "RTK FDKConeBeamReconstructionFilter CPU with nominal circular cone geometry"
            ),
            "forward_projector": (
                "ASTRA FP3D_CUDA using per-view inverse-pose cone_vec geometry"
                if c["use_gpu"] else
                "RTK JosephForwardProjectionImageFilter CPU; patient volume rigidly resampled per view"
            ),
        },
        "measurement_model": {
            "spectrum_mode": "polychromatic two-basis approximation" if spectrum else "effective monoenergetic",
            "spectrum_bins": [asdict(x) for x in spectrum] if spectrum else None,
            "reference_energy_keV": c["reference_energy_kev"],
            "mu_water_cm_inv_mono": c["mu_water_cm_inv"],
            "quantum_noise": c["enable_quantum_noise"],
            "incident_photon_flux": c["photon_flux_i0"],
            "detector_blur_sigma_px": c["detector_blur_sigma_px"],
            "scatter_fraction_proxy": c["scatter_fraction"],
            "scatter_sigma_px": c["scatter_sigma_px"],
            "electronic_noise_std_photons": c["electronic_noise_std_photons"],
        },
        "metrics": metrics_rows,
        "software_versions": package_versions(),
        "physical_limitations": [
            "A reconstructed NIfTI does not provide original scanner projection data or vendor calibration.",
            "Default model is circular cone-beam / CBCT-like, not helical MDCT.",
            "Default HU-to-mu conversion is effective monoenergetic.",
            "Scatter is only a low-frequency detector-domain proxy when enabled.",
            "Synthetic motion is statistical; tracked CSV trajectories are preferred for physiological realism.",
            "FDK cone-beam incompleteness exists in the clean reference too; motion metrics are paired against clean FDK.",
            "CPU mode uses RTK's CPU Joseph projector and CPU FDK; moving volume is resampled once per view and is slower than GPU mode.",
            "CPU RTK ramp filter is not numerically identical to ASTRA's named filter implementations.",
        ],
    }
    config_path = experiment_dir / "Configuration" / "experiment_config.json"
    config_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=json_default) + "\n",
        encoding="utf-8",
    )

    print("[7/8] Saving final outputs")
    print("[8/8] Finished")
    print("\n=== Paired Motion Metrics (motion reconstruction vs clean FDK) ===")
    for row in metrics_rows:
        if "layer_index" not in row:
            print(
                f"{row['motion_mode']:>16s} | Brain MAE={row['motion_vs_clean_brain_mae_hu']:.3f} HU | "
                f"Overall MAE={row['motion_vs_clean_overall_mae_hu']:.3f} HU | "
                f"SSIM={row['motion_vs_clean_brain_ssim_mean_selected_slices']}"
            )
    print(f"\nAll outputs saved to: {experiment_dir}")
    return experiment_dir


# =============================================================================
# LIGHTWEIGHT SELF-TESTS (NO CUDA REQUIRED)
# =============================================================================
def run_self_tests() -> None:
    """Test trajectory and geometry math without loading ASTRA / SimpleITK / ITK-RTK."""
    dummy_c = get_config()
    dummy_c["num_angles"] = 360
    dummy_c["scan_duration_seconds"] = 10.0
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    for profile in ("akima10", "bspline5", "bspline20", "jerk", "drift"):
        dummy_c["motion_profile"] = profile
        for mode in ("translation_xy", "translation_z", "rotation_z", "rigid_6dof"):
            p, _ = generate_motion_trajectory(dummy_c, mode, angles)
            assert p.shape == (360, 6)
            assert np.isfinite(p).all()
            assert np.allclose(p[0], 0.0, atol=1e-8)
    # Identity motion must preserve every scanner vector exactly.
    nominal = build_nominal_cone_vectors(angles[:5], dummy_c, 32, 32)
    zeros = np.zeros((5, 6), dtype=np.float64)
    transformed = apply_inverse_patient_poses_to_vectors(nominal, zeros, (0, 0, 0))
    assert np.allclose(nominal, transformed, atol=1e-10)
    # Pure translation must not rotate detector basis vectors.
    shifted = np.zeros((5, 6), dtype=np.float64)
    shifted[:, 0] = 2.0
    translated = apply_inverse_patient_poses_to_vectors(nominal, shifted, (0, 0, 0))
    assert np.allclose(nominal[:, 6:12], translated[:, 6:12], atol=1e-10)
    # Rotation matrices remain proper orthonormal transforms.
    for deg in (-12.0, -2.0, 0.0, 3.0, 14.0):
        r = Rotation.from_euler("xyz", [deg, deg / 2, -deg / 3], degrees=True).as_matrix()
        assert np.allclose(r.T @ r, np.eye(3), atol=1e-10)
        assert math.isclose(float(np.linalg.det(r)), 1.0, abs_tol=1e-10)
    print("Self-tests passed: trajectories, identity geometry, translations and rigid rotations.")


# =============================================================================
# CLI
# =============================================================================
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, help="3-D head CT NIfTI (.nii / .nii.gz), in HU")
    p.add_argument("--output-dir", type=Path, help="Experiment output root")
    p.add_argument("--motion-mode", choices=ALLOWED_MOTION_MODES, help="Motion mode; all runs the 3 individual cases plus 6-DoF")
    p.add_argument("--profile", choices=["akima10", "bspline5", "bspline20", "jerk", "drift", "measured"], help="Synthetic or measured trajectory profile")
    p.add_argument("--trajectory-csv", type=Path, help="Measured 6-DoF trajectory CSV (time_s, tx_mm, ty_mm, tz_mm, rx_deg, ry_deg, rz_deg)")
    p.add_argument("--spectrum-csv", type=Path, help="Optional calibrated spectrum/material CSV")
    p.add_argument("--layers", type=int, nargs="+", help="0-based axial layer indices after LPS orientation/resampling (default slice 14 = index 13)")
    p.add_argument("--seed", type=int, help="Random seed")
    p.add_argument("--spacing", type=float, help="Resample voxel spacing in mm (use 1.0 or 0.5)")
    p.add_argument("--num-angles", type=int, help="Number of full 360-degree projection views")
    p.add_argument("--angle-batch-size", type=int, help="Number of views per ASTRA FP3D_CUDA GPU batch (GPU backend only)")
    p.add_argument("--quantum-noise", action="store_true", help="Enable Poisson photon-counting noise")
    p.add_argument("--pivot", choices=["volume_center", "neck_posterior"], help="Rigid rotation pivot")
    p.add_argument("--pivot-mm", type=float, nargs=3, metavar=("X", "Y", "Z"), help="Custom rotation pivot in centred LPS mm")
    p.add_argument("--self-test", action="store_true", help="Run trajectory/geometry unit tests without initializing CPU/GPU backends")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        try:
            run_self_tests()
            return 0
        except Exception as exc:
            print(f"SELF-TEST FAILED: {exc}", file=sys.stderr)
            return 2
    try:
        run_experiment(
            cli_input=args.input,
            cli_output=args.output_dir,
            cli_mode=args.motion_mode,
            cli_profile=args.profile,
            cli_layers=args.layers,
            cli_seed=args.seed,
            cli_trajectory=args.trajectory_csv,
            cli_spectrum=args.spectrum_csv,
            cli_quantum_noise=True if args.quantum_noise else None,
            cli_spacing=args.spacing,
            cli_num_angles=args.num_angles,
            cli_batch_size=args.angle_batch_size,
            cli_pivot=args.pivot,
            cli_pivot_mm=args.pivot_mm,
        )
    except KeyboardInterrupt:
        print("Interrupted by user", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
