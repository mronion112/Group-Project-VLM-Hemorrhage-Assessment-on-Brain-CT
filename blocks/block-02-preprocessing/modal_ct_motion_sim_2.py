import os
import json
import time
import shutil
import random
import subprocess
from pathlib import Path
import modal

# ==============================================================================
# 1. CẤU HÌNH MODAL APP & DOCKER IMAGE (GIỮ NGUYÊN ĐỂ DÙNG LẠI CACHE IMAGE)
# ==============================================================================
app = modal.App("ct-motion-noise-simulator-l4")
dispatch_state = modal.Dict.from_name("ct-motion-sim-dispatch-v1", create_if_missing=True)


def build_image_setup():
    """Đăng ký thư viện CUDA 11 & 12, patch repo gốc và kiểm tra toàn bộ .so lúc build."""
    import sys
    import site
    import ctypes
    import subprocess
    from pathlib import Path

    site_roots = [Path(p) for p in site.getsitepackages()] + [Path(site.getusersitepackages())]
    lib_dirs = sorted({str(p) for root in site_roots for p in (root / "nvidia").glob("*/lib") if p.is_dir()})
    if lib_dirs:
        Path("/etc/ld.so.conf.d/nvidia-cuda.conf").write_text("\n".join(lib_dirs) + "\n", encoding="utf-8")
        subprocess.run(["ldconfig"], check=False)

    required_patterns = (
        "libcudart.so.11.0*",
        "libcufft.so.10*",
        "libcudart.so.12*",
        "libcurand.so.10*",
        "libcublas.so.12*",
        "libcublasLt.so.12*",
        "libcufft.so.11*",
        "libcusolver.so.11*",
        "libcusparse.so.12*",
        "libnvrtc.so.12*",
    )
    _handles = []
    for pattern in required_patterns:
        matches = sorted(
            [p for d in lib_dirs for p in Path(d).glob(pattern)],
            key=lambda x: (x.name.count(".") > 2, len(x.name)),
        )
        if not matches:
            raise RuntimeError(f"Thiếu thư viện CUDA khớp mẫu {pattern} trong {lib_dirs}")
        _handles.append(ctypes.CDLL(str(matches[0]), mode=ctypes.RTLD_GLOBAL))

    import cupy as cp  # noqa: F401
    import cupyx.scipy.ndimage as cpx_ndimage  # noqa: F401

    rm_path = Path("/root/Diffusion_for_CT_motion/motion_simulation/transformation/rotation_matrix_from_angle.py")
    rm_code = rm_path.read_text(encoding="utf-8")
    scalar_guard = '''    _arr = np.asarray(ang)
    if _arr.ndim == 0:
        ang = float(_arr)
    elif _arr.size == 1:
        ang = float(_arr.reshape(-1)[0])
    else:
        return np.stack([rotation_matrix(float(a), matrix_type) for a in _arr.reshape(-1)], axis=0)
'''
    if "_arr = np.asarray(ang)" not in rm_code:
        pos = rm_code.find("def rotation_matrix(ang, matrix_type=")
        if pos != -1:
            insert_pos = rm_code.find("\n", pos) + 1
            rm_code = rm_code[:insert_pos] + scalar_guard + rm_code[insert_pos:]
            rm_path.write_text(rm_code, encoding="utf-8")

    for p in ["/root/CTProjector/src", "/root/CTProjector", "/root"]:
        if p not in sys.path:
            sys.path.insert(0, p)

    import Diffusion_for_CT_motion.functions_collection as ff  # noqa: F401
    import Diffusion_for_CT_motion.motion_simulation.ct_basic as ct  # noqa: F401
    import Diffusion_for_CT_motion.motion_simulation.transformation as transform  # noqa: F401
    import Diffusion_for_CT_motion.utils.Data_processing as dp  # noqa: F401


image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "rclone", "libgomp1", "libgl1", "libglib2.0-0")
    .pip_install(
        "numpy<2.0",
        "scipy",
        "pandas",
        "matplotlib",
        "Pillow",
        "scikit-image",
        "scikit-learn",
        "opencv-python-headless",
        "imageio",
        "natsort",
        "openpyxl",
        "pydicom",
        "tqdm",
        "h5py",
        "cupy-cuda12x",
        "nvidia-cuda-runtime-cu12",
        "nvidia-curand-cu12",
        "nvidia-cublas-cu12",
        "nvidia-cufft-cu12",
        "nvidia-cusolver-cu12",
        "nvidia-cusparse-cu12",
        "nvidia-cuda-nvrtc-cu12",
        "nvidia-cuda-runtime-cu11",
        "nvidia-cufft-cu11",
        "nibabel",
        "dipy",
        "SimpleITK",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/zhennongchen/Diffusion_for_CT_motion.git /root/Diffusion_for_CT_motion",
        "git clone --depth 1 https://github.com/wudufan/CTProjector.git /root/CTProjector",
    )
    .run_function(build_image_setup)
)

gdrive_secret = modal.Secret.from_name("gdrive-rclone-secret")

# ==============================================================================
# 2. CẤU HÌNH ĐƯỜNG DẪN DRIVE & THAM SỐ MÔ PHỎNG
# ==============================================================================
GDRIVE_BLOCK2_ROOT = "gdrive:Brain_Noise_Block2"
GDRIVE_INPUT_DIR = f"{GDRIVE_BLOCK2_ROOT}/data/train_2/data"
GDRIVE_DATASET_ROOT = f"{GDRIVE_BLOCK2_ROOT}/Noise_Simulator_Dataset"

NUM_CASES = 15
TRAIN_RATIO = 0.80
VALID_RATIO = 0.10
TEST_RATIO = 0.10

SPLIT_SEED = 2026
BASE_SIM_SEED = 20261129
FORCE_REGENERATE = False

TARGET_SPACING_MM = (1.0, 1.0, 1.0)
INPLANE_SIZE = (256, 256)
SLAB_THICKNESS_MM = 10
AIR_HU = -1000.0
HU_MIN, HU_MAX = -800.0, 1500.0

SIM_PARAMS = {
    "amplitude_max_severe": 10.0,
    "displacement_max_severe": 6.0,
    "amplitude_max_mild": 5.0,
    "displacement_max_mild": 3.0,
    "motion_freq": 0.5,
    "severe_freq": 0.5,
    "double_skull_freq": 0.25,
    "change_direction_limit": 2,
    "CP_num": 5,
    "geometry": "fan",
    "total_view": 1400,
    "gantry_rotation_time": 500,
    "view_increment": 28,
}


# ==============================================================================
# 3. HÀM TIỆN ÍCH RCLONE
# ==============================================================================
def setup_rclone_config():
    conf_data = os.environ.get("RCLONE_CONF_DATA", "").strip()
    if not conf_data:
        raise RuntimeError("Thiếu biến môi trường RCLONE_CONF_DATA trong Secret 'gdrive-rclone-secret'.")
    conf_dir = Path("/root/.config/rclone")
    conf_dir.mkdir(parents=True, exist_ok=True)
    (conf_dir / "rclone.conf").write_text(conf_data + "\n", encoding="utf-8")


def run_rclone(args: list[str], retries: int = 8) -> str:
    cmd = [
        "rclone",
        "--transfers=2",
        "--checkers=4",
        "--tpslimit=4",
        "--tpslimit-burst=8",
        "--low-level-retries=10",
        "--drive-chunk-size=64M",
    ] + args
    for attempt in range(1, retries + 1):
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return res.stdout
        if attempt == retries:
            raise RuntimeError(f"Rclone lỗi sau {retries} lần thử: {' '.join(cmd)}\nSTDERR: {res.stderr}")
        time.sleep(min(30.0, (1.8 ** attempt) + random.uniform(0.3, 1.5)))
    return ""


def drive_file_exists(remote_file: str, retries: int = 5) -> bool:
    cmd = ["rclone", "--tpslimit=4", "--low-level-retries=6", "lsf", remote_file]
    for attempt in range(1, retries + 1):
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return bool(res.stdout.strip())
        if res.returncode in (3, 4):
            return False
        time.sleep((1.5 ** attempt) + random.uniform(0.2, 1.0))
    return False


def list_remote_files(remote_dir: str, retries: int = 5) -> set[str]:
    cmd = ["rclone", "--tpslimit=4", "--low-level-retries=6", "lsf", "-R", "--files-only", remote_dir]
    for attempt in range(1, retries + 1):
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return {line.strip() for line in res.stdout.splitlines() if line.strip()}
        if res.returncode in (3, 4):
            return set()
        time.sleep((1.5 ** attempt) + random.uniform(0.2, 1.0))
    return set()


# ==============================================================================
# 4. WORKER CHẠY TRÊN TỐI ĐA 5 CONTAINERS NVIDIA L4 (LƯU CHECKPOINT TỪNG BIẾN THỂ)
# ==============================================================================
@app.function(
    image=image,
    gpu="L4",
    max_containers=5,
    timeout=3600,
    retries=modal.Retries(max_retries=3, initial_delay=5.0, backoff_coefficient=2.0),
    secrets=[gdrive_secret],
)
def process_single_patient_volume(row: dict) -> dict:
    import sys
    import gc
    import math
    import site
    import ctypes
    import traceback
    import scipy
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import cupy as cp
    import cupyx.scipy.ndimage as cpx_ndimage
    import nibabel as nb
    import pandas as pd

    nb.openers.Opener.default_compresslevel = 1
    setup_rclone_config()

    sp = row["split"]
    c_idx = int(row["case_idx"])
    p_id = str(row["patient_id"])
    base_seed = int(row["base_seed"])
    src_filename = row["source_filename"]
    case_uid = f"{sp}/{c_idx}"

    remote_case_dir = f"{GDRIVE_DATASET_ROOT}/{sp}/{c_idx}"
    remote_stage_file = f"{GDRIVE_DATASET_ROOT}/_staging_standardized/{sp}/{c_idx}/img_1mm.nii.gz"
    local_root = Path(f"/tmp/work_{sp}_{c_idx}")

    try:
        # 1. Kiểm tra trên Drive xem ca này đã đủ 15 biến thể chưa
        existing_remote = set() if FORCE_REGENERATE else list_remote_files(remote_case_dir)
        needed = {"static.nii.gz"}
        for k in range(1, NUM_CASES + 1):
            prefix = f"case_{c_idx}_sim_{k:02d}"
            needed.add(f"{k}.nii.gz")
            needed.add(f"metadata/{prefix}_trajectory.csv")
            needed.add(f"metadata/{prefix}_motion_metadata.json")
        if not FORCE_REGENERATE and needed.issubset(existing_remote):
            print(f"[SKIP] {case_uid} ({p_id}) đã hoàn tất đủ {NUM_CASES}/{NUM_CASES} trên Drive.")
            return {"case_uid": case_uid, "status": "skipped", "completed": NUM_CASES}

        t_case_start = time.time()

        # 2. Preload thư viện CUDA 11 & 12 vào tiến trình
        site_roots = [Path(p) for p in site.getsitepackages()] + [Path(site.getusersitepackages())]
        lib_dirs = sorted({str(p) for root in site_roots for p in (root / "nvidia").glob("*/lib") if p.is_dir()})
        os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs + [os.environ.get("LD_LIBRARY_PATH", "")])
        _handles = []
        for pattern in (
            "libcudart.so.11.0*",
            "libcufft.so.10*",
            "libcudart.so.12*",
            "libcurand.so.10*",
            "libcublas.so.12*",
            "libcublasLt.so.12*",
            "libcufft.so.11*",
            "libcusolver.so.11*",
            "libcusparse.so.12*",
            "libnvrtc.so.12*",
        ):
            matches = sorted(
                [p for d in lib_dirs for p in Path(d).glob(pattern)],
                key=lambda x: (x.name.count(".") > 2, len(x.name)),
            )
            if not matches:
                raise RuntimeError(f"Không tìm thấy thư viện CUDA khớp mẫu {pattern} trong {lib_dirs}")
            _handles.append(ctypes.CDLL(str(matches[0]), mode=ctypes.RTLD_GLOBAL))

        repo_dir = Path("/root/Diffusion_for_CT_motion")
        ctproj_dir = Path("/root/CTProjector")
        for p in [str(ctproj_dir / "src"), str(ctproj_dir), "/root"]:
            if p not in sys.path:
                sys.path.insert(0, p)
        os.chdir(repo_dir)

        cp.cuda.Device(0).use()
        import CTProjector.src.ct_projector.projector.cupy as ct_projector
        import CTProjector.src.ct_projector.projector.cupy.fan_equiangular as ct_fan
        import Diffusion_for_CT_motion.functions_collection as ff
        import Diffusion_for_CT_motion.motion_simulation.ct_basic as ct
        import Diffusion_for_CT_motion.motion_simulation.transformation as transform
        import Diffusion_for_CT_motion.utils.Data_processing as dp

        ct_projector.set_device(0)

        # 3. Gắn hàm GPU affine_transform + zero-motion bypass
        def gpu_fp_w_spline_motion_model(
            img, projector, angles,
            spline_tx, spline_ty, spline_tz,
            spline_rx, spline_ry, spline_rz,
            geometry, total_view=1400, gantry_rotation_time=500,
            slice_num=None, increment=28, order=1
        ):
            if slice_num is None:
                slice_num = [0, img.shape[1]]
            projection = np.zeros([slice_num[1] - slice_num[0], angles.shape[0], 1, projector.nu], dtype=np.float32)
            view_to_time = gantry_rotation_time / total_view

            t_eval = np.linspace(0.0, gantry_rotation_time, total_view, endpoint=False)
            is_static = all(
                np.max(np.abs(fn(t_eval))) < 1e-7
                for fn in (spline_tx, spline_ty, spline_tz, spline_rx, spline_ry, spline_rz)
            )
            eff_increment = int(angles.shape[0]) if is_static else int(increment)

            I_cpu = img[0, ...]
            cu_I = cp.asarray(I_cpu, dtype=cp.float32)

            view = 0
            while view < angles.shape[0]:
                view_start = view
                view_end = min(view + eff_increment, angles.shape[0])
                t_end = view_end * view_to_time

                if is_static:
                    cu_img_new = cu_I
                else:
                    translation_ = [spline_tz(np.array([t_end])), spline_tx(np.array([t_end])), spline_ty(np.array([t_end]))]
                    rotation_ = [spline_rz(np.array([t_end])), spline_rx(np.array([t_end])), spline_ry(np.array([t_end]))]
                    _, _, _, mat = transform.generate_transform_matrix(translation_, rotation_, [1, 1, 1], I_cpu.shape)
                    mat = transform.transform_full_matrix_offset_center(mat, I_cpu.shape)

                    cu_mat = cp.asarray(mat[:3, :3], dtype=cp.float32)
                    cu_off = cp.asarray(mat[:3, 3], dtype=cp.float32)
                    cu_img_new = cpx_ndimage.affine_transform(
                        cu_I, cu_mat, offset=cu_off, order=1, mode="constant", cval=0.0
                    )

                cuimg = cp.ascontiguousarray(cu_img_new[slice_num[0]:slice_num[1], np.newaxis, :, :], dtype=cp.float32)
                cuangles = cp.array(angles[view_start:view_end], dtype=cp.float32, order="C")

                if geometry[0:2] == "fa":
                    projector.set_projector(ct_fan.distance_driven_fp, angles=cuangles, branchless=False)
                else:
                    raise ValueError("wrong geometry")

                cufp = projector.fp(cuimg, angles=cuangles)
                projection[:, view_start:view_end, ...] = cufp.get()
                view += eff_increment

            return projection

        ct.fp_w_spline_motion_model = gpu_fp_w_spline_motion_model

        with open(repo_dir / "step1_motion_simulation.ipynb", "r", encoding="utf-8") as f:
            nb_data = json.load(f)
        code_cells = [
            "".join(c["source"]) if isinstance(c["source"], list) else str(c["source"])
            for c in nb_data["cells"] if c.get("cell_type") == "code"
        ]
        OFFICIAL_STATIC_CODE = [s for s in code_cells if "rotation_num = 1" in s and "random_folder" in s and "'static'" in s][0]
        OFFICIAL_MOTION_CODE = [s for s in code_cells if "L = np.arange(1,2)" in s and "motion_status" in s][0].replace(
            "os.path.join(main_path, 'simulations', patient_id, patient_subid, 'static', 'image_data', 'recon.nii.gz')",
            "os.path.join(save_folder, patient_id, patient_subid, 'static', 'image_data', 'recon.nii.gz')",
        )

        # 4. Chuẩn bị thư mục NVMe cục bộ
        shutil.rmtree(local_root, ignore_errors=True)
        local_stage_dir = local_root / "staging" / sp / str(c_idx)
        local_work_dir = local_root / "work"
        local_out_dir = local_root / "out" / sp / str(c_idx)
        (local_out_dir / "metadata").mkdir(parents=True, exist_ok=True)
        local_stage_dir.mkdir(parents=True, exist_ok=True)
        local_work_dir.mkdir(parents=True, exist_ok=True)

        staged_nii_path = local_stage_dir / "img_1mm.nii.gz"

        if drive_file_exists(remote_stage_file) and not FORCE_REGENERATE:
            run_rclone(["copyto", remote_stage_file, str(staged_nii_path)])
        else:
            raw_local = local_root / src_filename
            run_rclone(["copyto", f"{GDRIVE_INPUT_DIR}/{src_filename}", str(raw_local)])
            nii = nb.load(str(raw_local))
            orig_ornt = nb.orientations.io_orientation(nii.affine)
            ras_ornt = nb.orientations.axcodes2ornt(("R", "A", "S"))
            nii = nii.as_reoriented(nb.orientations.ornt_transform(orig_ornt, ras_ornt))

            zooms = np.asarray(nii.header.get_zooms()[:3], dtype=float)
            if not np.allclose(zooms, TARGET_SPACING_MM, atol=1e-3):
                nii = dp.resample_nifti(
                    nii, order=3, mode="nearest",
                    cval=float(np.min(nii.get_fdata(dtype=np.float32))),
                    in_plane_resolution_mm=1.0, slice_thickness_mm=1.0,
                )

            vol = np.nan_to_num(nii.get_fdata(dtype=np.float32), nan=AIR_HU, posinf=HU_MAX, neginf=AIR_HU)
            nx, ny, nz = vol.shape
            tx, ty = INPLANE_SIZE
            new_affine = nii.affine.copy()

            if nx > tx:
                sx = (nx - tx) // 2
                vol = vol[sx:sx + tx, :, :]
                new_affine[:3, 3] += new_affine[:3, 0] * sx
            elif nx < tx:
                pb = (tx - nx) // 2
                vol = np.pad(vol, ((pb, tx - nx - pb), (0, 0), (0, 0)), mode="constant", constant_values=AIR_HU)
                new_affine[:3, 3] -= new_affine[:3, 0] * pb

            if ny > ty:
                sy = (ny - ty) // 2
                vol = vol[:, sy:sy + ty, :]
                new_affine[:3, 3] += new_affine[:3, 1] * sy
            elif ny < ty:
                pb = (ty - ny) // 2
                vol = np.pad(vol, ((0, 0), (pb, ty - ny - pb), (0, 0)), mode="constant", constant_values=AIR_HU)
                new_affine[:3, 3] -= new_affine[:3, 1] * pb

            pad_z = (SLAB_THICKNESS_MM - (vol.shape[2] % SLAB_THICKNESS_MM)) % SLAB_THICKNESS_MM
            if pad_z > 0:
                vol = np.pad(vol, ((0, 0), (0, 0), (0, pad_z)), mode="constant", constant_values=AIR_HU)

            out_nii = nb.Nifti1Image(vol.astype(np.float32), new_affine, header=nii.header.copy())
            out_nii.header.set_data_dtype(np.float32)
            out_nii.header.set_zooms((1.0, 1.0, 1.0))
            nb.save(out_nii, str(staged_nii_path))
            run_rclone(["copyto", str(staged_nii_path), remote_stage_file])
            raw_local.unlink(missing_ok=True)
            del nii, vol, out_nii
            gc.collect()

        # 5. Chạy Static FBP (Ground Truth) & đẩy ngay lên Drive
        sim_ns_static = {
            **globals(),
            **locals(),
            **SIM_PARAMS,
            "np": np, "cp": cp, "nb": nb, "pd": pd, "plt": plt,
            "math": math, "scipy": scipy, "dp": dp, "ff": ff, "ct": ct, "transform": transform,
            "ct_projector": ct_projector, "ct_fan": ct_fan,
            "main_path": str(local_work_dir),
            "data_folder": str(local_root / "staging"),
            "save_folder": str(local_work_dir),
            "patient_list": np.array([str(local_stage_dir)]),
        }
        exec(compile(OFFICIAL_STATIC_CODE, "official_static.py", "exec"), sim_ns_static)
        del sim_ns_static
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()

        work_static_avg = local_work_dir / sp / str(c_idx) / "static" / "image_data" / "recon_resample_avg.nii.gz"
        local_static_out = local_out_dir / "static.nii.gz"
        shutil.copy2(str(work_static_avg), str(local_static_out))
        if "static.nii.gz" not in existing_remote or FORCE_REGENERATE:
            run_rclone(["copyto", str(local_static_out), f"{remote_case_dir}/static.nii.gz"])
        clean_vol = nb.load(str(local_static_out)).get_fdata(dtype=np.float32)

        # 6. Chạy lần lượt 15 biến thể chuyển động & lưu ngay từng biến thể lên Drive
        total_view = int(SIM_PARAMS["total_view"])
        rot_time = float(SIM_PARAMS["gantry_rotation_time"])
        t_views = np.linspace(0.0, rot_time, total_view, endpoint=False)

        for sim_id in range(1, NUM_CASES + 1):
            prefix = f"case_{c_idx}_sim_{sim_id:02d}"
            if (
                not FORCE_REGENERATE
                and f"{sim_id}.nii.gz" in existing_remote
                and f"metadata/{prefix}_trajectory.csv" in existing_remote
                and f"metadata/{prefix}_motion_metadata.json" in existing_remote
            ):
                continue

            sample_seed = base_seed + sim_id
            np.random.seed(sample_seed)
            random.seed(sample_seed)
            cp.random.seed(sample_seed)

            single_motion_code = OFFICIAL_MOTION_CODE.replace("L = np.arange(1,2)", f"L = np.array([{sim_id}])", 1)
            sim_ns = {
                **globals(),
                **locals(),
                **SIM_PARAMS,
                "np": np, "cp": cp, "nb": nb, "pd": pd, "plt": plt,
                "math": math, "scipy": scipy, "dp": dp, "ff": ff, "ct": ct, "transform": transform,
                "ct_projector": ct_projector, "ct_fan": ct_fan,
                "main_path": str(local_work_dir),
                "data_folder": str(local_root / "staging"),
                "save_folder": str(local_work_dir),
                "patient_list": np.array([str(local_stage_dir)]),
            }
            exec(compile(single_motion_code, f"motion_{prefix}.py", "exec"), sim_ns)

            work_random_dir = local_work_dir / sp / str(c_idx) / f"random_{sim_id}"
            work_motion_nii = work_random_dir / "image_data" / "recon_resample_avg.nii.gz"
            local_motion_nii = local_out_dir / f"{sim_id}.nii.gz"
            shutil.copy2(str(work_motion_nii), str(local_motion_nii))

            amp_collect = np.asarray(sim_ns["amplitude_collect"], dtype=np.float64)
            t_cp = np.asarray(sim_ns["t"], dtype=np.float64)
            del sim_ns

            n_slabs = amp_collect.shape[0]
            keys = ("tx", "ty", "tz", "rx", "ry", "rz")
            all_cols = {k: np.zeros((n_slabs, total_view), dtype=np.float64) for k in keys}
            for s in range(n_slabs):
                for ax_i, k in enumerate(keys):
                    vals = amp_collect[s, :, ax_i]
                    if np.any(np.abs(vals) > 1e-7):
                        sp_fn = transform.interp_func(t_cp, vals)
                        all_cols[k][s] = np.asarray(sp_fn(t_views), dtype=np.float64)

            slab_idx = np.repeat(np.arange(n_slabs, dtype=np.int32), total_view)
            view_idx = np.tile(np.arange(total_view, dtype=np.int32), n_slabs)
            stacked = np.stack([all_cols[k] for k in keys], axis=0)
            slab_active = (np.max(np.abs(stacked), axis=(0, 2)) > 1e-6).astype(np.int32)

            traj_df = pd.DataFrame({
                "slab_idx": slab_idx,
                "z_start_mm": slab_idx * SLAB_THICKNESS_MM,
                "z_end_mm": (slab_idx + 1) * SLAB_THICKNESS_MM,
                "view_idx": view_idx,
                "time_ms": np.round(view_idx * (rot_time / total_view), 4),
                "motion_active": np.repeat(slab_active, total_view),
                "tx_mm": all_cols["tx"].ravel(),
                "ty_mm": all_cols["ty"].ravel(),
                "tz_mm": all_cols["tz"].ravel(),
                "rx_deg": all_cols["rx"].ravel(),
                "ry_deg": all_cols["ry"].ravel(),
                "rz_deg": all_cols["rz"].ravel(),
            })
            traj_csv_path = local_out_dir / "metadata" / f"{prefix}_trajectory.csv"
            traj_df.to_csv(traj_csv_path, index=False)

            motion_vol = nb.load(str(local_motion_nii)).get_fdata(dtype=np.float32)
            fg_mask = clean_vol > -100.0
            brain_mask = (clean_vol >= 0.0) & (clean_vol <= 100.0)
            fg_mae = float(np.mean(np.abs(clean_vol[fg_mask] - motion_vol[fg_mask]))) if np.any(fg_mask) else 0.0
            brain_mae = float(np.mean(np.abs(clean_vol[brain_mask] - motion_vol[brain_mask]))) if np.any(brain_mask) else 0.0

            meta_payload = {
                "split": sp,
                "case_idx": c_idx,
                "patient_id": p_id,
                "sim_id": sim_id,
                "seed": sample_seed,
                "scanner_and_motion_params": SIM_PARAMS,
                "trajectory_summary": {
                    "total_records": int(len(traj_df)),
                    "active_motion_views": int(traj_df["motion_active"].sum()),
                    "max_abs_translation_mm": {
                        "tx": round(float(traj_df["tx_mm"].abs().max()), 4),
                        "ty": round(float(traj_df["ty_mm"].abs().max()), 4),
                        "tz": round(float(traj_df["tz_mm"].abs().max()), 4),
                    },
                    "max_abs_rotation_deg": {
                        "rx": round(float(traj_df["rx_deg"].abs().max()), 4),
                        "ry": round(float(traj_df["ry_deg"].abs().max()), 4),
                        "rz": round(float(traj_df["rz_deg"].abs().max()), 4),
                    },
                },
                "quality_metrics_hu": {
                    "foreground_mae_hu": round(fg_mae, 4),
                    "brain_mae_hu": round(brain_mae, 4),
                },
                "files": {
                    "motion_nifti": f"{sp}/{c_idx}/{sim_id}.nii.gz",
                    "clean_nifti": f"{sp}/{c_idx}/static.nii.gz",
                    "trajectory_csv": f"{sp}/{c_idx}/metadata/{prefix}_trajectory.csv",
                    "trajectory_png": None,
                    "demo_png": None,
                },
            }
            meta_json_path = local_out_dir / "metadata" / f"{prefix}_motion_metadata.json"
            meta_json_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8")

            # Push ngay biến thể vừa chạy xong lên Drive (checkpoint từng sim_id)
            run_rclone(["copyto", str(local_motion_nii), f"{remote_case_dir}/{sim_id}.nii.gz"])
            run_rclone(["copyto", str(traj_csv_path), f"{remote_case_dir}/metadata/{prefix}_trajectory.csv"])
            run_rclone(["copyto", str(meta_json_path), f"{remote_case_dir}/metadata/{prefix}_motion_metadata.json"])

            shutil.rmtree(work_random_dir, ignore_errors=True)
            local_motion_nii.unlink(missing_ok=True)
            del motion_vol, traj_df, all_cols, stacked
            plt.close("all")
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()

        dt_total = time.time() - t_case_start
        print(f"[DONE] {case_uid} ({p_id}) hoàn tất đủ 15/15 biến thể trên Drive trong {dt_total:.1f}s")
        return {"case_uid": case_uid, "status": "completed", "completed": NUM_CASES, "seconds": round(dt_total, 1)}

    except Exception as exc:
        print(f"[ERROR] {case_uid} ({p_id}) gặp lỗi: {exc}\n{traceback.format_exc()}")
        return {"case_uid": case_uid, "status": "failed", "completed": 0, "error": str(exc)}

    finally:
        shutil.rmtree(local_root, ignore_errors=True)
        gc.collect()


# ==============================================================================
# 5. HÀM ĐIỀU PHỐI & TỰ PHỤC HỒI (CHẠY ĐỊNH KỲ MỖI 20 PHÚT TRÊN DEPLOYED APP)
# ==============================================================================
def _prepare_or_finalize(mode: str = "prepare") -> list[dict]:
    import pandas as pd

    setup_rclone_config()
    tmp_dir = Path("/tmp/manifest_sync")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    local_manifest = tmp_dir / "split_manifest.csv"
    remote_manifest = f"{GDRIVE_DATASET_ROOT}/split_manifest.csv"

    if mode == "prepare":
        if drive_file_exists(remote_manifest) and not FORCE_REGENERATE:
            run_rclone(["copyto", remote_manifest, str(local_manifest)])
            df = pd.read_csv(local_manifest)
            if "source_filename" not in df.columns:
                df["source_filename"] = df["source_file"].apply(lambda x: Path(str(x)).name)
                df.to_csv(local_manifest, index=False)
                run_rclone(["copyto", str(local_manifest), remote_manifest])
            return df.to_dict(orient="records")

        raw_list = sorted([f for f in list_remote_files(GDRIVE_INPUT_DIR) if f.endswith((".nii.gz", ".nii"))])
        total_n = len(raw_list)
        indices = list(range(total_n))
        rng = random.Random(SPLIT_SEED)
        rng.shuffle(indices)

        n_train = int(round(total_n * TRAIN_RATIO))
        n_valid = int(round(total_n * VALID_RATIO))
        split_assignment = {}
        for idx in indices[:n_train]:
            split_assignment[idx] = "train"
        for idx in indices[n_train:n_train + n_valid]:
            split_assignment[idx] = "valid"
        for idx in indices[n_train + n_valid:]:
            split_assignment[idx] = "test"

        counters = {"train": 0, "valid": 0, "test": 0}
        rows = []
        for orig_idx, fname in enumerate(raw_list):
            sp = split_assignment[orig_idx]
            counters[sp] += 1
            c_idx = counters[sp]
            g_num = orig_idx + 1
            stem = fname[:-7] if fname.endswith(".nii.gz") else Path(fname).stem
            rows.append({
                "split": sp,
                "case_idx": c_idx,
                "global_case_num": g_num,
                "patient_id": stem,
                "case_dir": f"{sp}/{c_idx}",
                "source_filename": fname,
                "base_seed": BASE_SIM_SEED + g_num * 10000,
                "status": "pending",
            })

        order_map = {"train": 0, "valid": 1, "test": 2}
        df = (
            pd.DataFrame(rows)
            .assign(_ord=lambda d: d["split"].map(order_map))
            .sort_values(["_ord", "case_idx"])
            .drop(columns="_ord")
            .reset_index(drop=True)
        )
        df.to_csv(local_manifest, index=False)
        run_rclone(["copyto", str(local_manifest), remote_manifest])
        print(f"[NEW] Đã tạo split_manifest.csv ({total_n} volumes).")
        return df.to_dict(orient="records")

    elif mode == "finalize":
        run_rclone(["copyto", remote_manifest, str(local_manifest)])
        df = pd.read_csv(local_manifest)

        local_meta_cache = tmp_dir / "meta_cache"
        shutil.rmtree(local_meta_cache, ignore_errors=True)
        run_rclone(["copy", GDRIVE_DATASET_ROOT, str(local_meta_cache), "--include", "**/*_motion_metadata.json"])

        all_remote_files = list_remote_files(GDRIVE_DATASET_ROOT)
        pair_records = []
        drive_prefix = "/content/drive/MyDrive/Brain_Noise_Block2/Noise_Simulator_Dataset"

        for row in df.itertuples(index=False):
            sp = row.split
            c_idx = int(row.case_idx)
            clean_rel = f"{sp}/{c_idx}/static.nii.gz"
            if clean_rel not in all_remote_files:
                continue

            case_done = 0
            for k in range(1, NUM_CASES + 1):
                motion_rel = f"{sp}/{c_idx}/{k}.nii.gz"
                prefix = f"case_{c_idx}_sim_{k:02d}"
                meta_rel = f"{sp}/{c_idx}/metadata/{prefix}_motion_metadata.json"
                local_meta = local_meta_cache / meta_rel
                if motion_rel in all_remote_files and local_meta.is_file():
                    case_done += 1
                    meta = json.loads(local_meta.read_text(encoding="utf-8"))
                    metrics = meta.get("quality_metrics_hu", {})
                    pair_records.append({
                        "split": sp,
                        "case_idx": c_idx,
                        "patient_id": row.patient_id,
                        "sim_id": k,
                        "seed": meta.get("seed", int(row.base_seed) + k),
                        "clean_path": f"{drive_prefix}/{clean_rel}",
                        "motion_path": f"{drive_prefix}/{motion_rel}",
                        "clean_rel_path": clean_rel,
                        "motion_rel_path": motion_rel,
                        "trajectory_csv": f"{drive_prefix}/{sp}/{c_idx}/metadata/{prefix}_trajectory.csv",
                        "metadata_json": f"{drive_prefix}/{meta_rel}",
                        "foreground_mae_hu": metrics.get("foreground_mae_hu", ""),
                        "brain_mae_hu": metrics.get("brain_mae_hu", ""),
                    })
            if case_done == NUM_CASES:
                df.loc[(df["split"] == sp) & (df["case_idx"] == c_idx), "status"] = "completed"

        df.to_csv(local_manifest, index=False)
        run_rclone(["copyto", str(local_manifest), remote_manifest])

        pairs_df = pd.DataFrame(pair_records)
        local_pairs = tmp_dir / "training_pairs.csv"
        pairs_df.to_csv(local_pairs, index=False)
        run_rclone(["copyto", str(local_pairs), f"{GDRIVE_DATASET_ROOT}/training_pairs.csv"])
        print(f"[FINALIZE] Hoàn tất! Tổng số cặp dữ liệu trên Drive: {len(pairs_df)} / {len(df) * NUM_CASES}")
        return []
    return []


@app.function(
    image=image,
    secrets=[gdrive_secret],
    timeout=1800,
    schedule=modal.Period(minutes=20),
)
def supervisor_tick():
    if dispatch_state.get("finalized_done", False) and not FORCE_REGENERATE:
        print("[IDLE] Toàn bộ 100/100 volumes đã hoàn tất và xuất training_pairs.csv.")
        return

    records = _prepare_or_finalize(mode="prepare")
    existing_all = set() if FORCE_REGENERATE else list_remote_files(GDRIVE_DATASET_ROOT)

    pending_records = []
    for rec in records:
        sp = rec["split"]
        c_idx = int(rec["case_idx"])
        needed = {f"{sp}/{c_idx}/static.nii.gz"}
        for k in range(1, NUM_CASES + 1):
            prefix = f"case_{c_idx}_sim_{k:02d}"
            needed.add(f"{sp}/{c_idx}/{k}.nii.gz")
            needed.add(f"{sp}/{c_idx}/metadata/{prefix}_trajectory.csv")
            needed.add(f"{sp}/{c_idx}/metadata/{prefix}_motion_metadata.json")
        if not needed.issubset(existing_all):
            pending_records.append(rec)

    done_count = len(records) - len(pending_records)
    print(f"[SUPERVISOR] Tiến độ hiện tại trên Drive: {done_count}/{len(records)} volumes.")

    if len(pending_records) == 0:
        _prepare_or_finalize(mode="finalize")
        dispatch_state["finalized_done"] = True
        print("[ALL DONE] Đã xuất training_pairs.csv và cập nhật split_manifest.csv!")
        return

    now = time.time()
    spawned = 0
    for rec in pending_records:
        case_uid = f"{rec['split']}/{rec['case_idx']}"
        last_ts = float(dispatch_state.get(case_uid, 0.0))
        # Chỉ đẩy mới hoặc đẩy bù nếu ca đó đã xếp hàng quá 45 phút mà vẫn chưa xong
        if (now - last_ts) > 2700:
            process_single_patient_volume.spawn(rec)
            dispatch_state[case_uid] = now
            spawned += 1

    print(f"[SUPERVISOR] Đã đẩy thêm {spawned} ca vào hàng đợi 5 GPU L4 (đang chờ/chạy: {len(pending_records)} ca).")
