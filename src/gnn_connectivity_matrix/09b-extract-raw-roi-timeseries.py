"""Extract raw, unfiltered ROI BOLD time series across MNI and CIFTI atlases.

Reads fMRIPrep volumetric MNI152NLin2009cAsym (res-2) and CIFTI-2 fsLR-91k
derivatives once per target family and writes per-session compressed `.npz`
bundles containing raw ROI mean BOLD time series (`[T, N]`, float32), valid-ROI
masks, unit counts, coverage ratios, TR, and ROI metadata.

Supported extraction targets:
- ``schaefer200_subcort14_mni``: 200 cortical Schaefer-2018 parcels + 14
  Harvard-Oxford subcortical nuclei in MNI 2mm space (214 ROIs).
- ``destrieux148_subcort14_mni``: 148 cortical Destrieux-2009 parcels + 14
  Harvard-Oxford subcortical nuclei in MNI 2mm space (162 ROIs).
- ``schaefer200_subcort14_cifti``: 200 cortical Schaefer-2018 parcels on
  fsLR-32k/91k grayordinates + 14 subcortical CIFTI volume structures matching the
  same 214-ROI ordering as ``schaefer200_subcort14_mni``.
- ``destrieux148_subcort14_cifti``: 148 cortical Destrieux-2009 parcels on
  fsLR-32k/91k grayordinates (DiedrichsenLab ``fs_LR_32``) + 14 subcortical
  CIFTI volume structures matching the same 162-ROI ordering as
  ``destrieux148_subcort14_mni``.

Both MNI targets share a single chunked 4D BOLD read and both CIFTI targets
share a single ``dtseries.nii`` read per session when multiple targets in the same
space need extraction, halving scratch I/O. Confound regression, motion
censoring, and bandpass filtering are intentionally deferred to downstream
QC-FC benchmarking so multiple denoising strategies can be compared locally
without re-reading raw 4D fMRIPrep derivatives.
"""

from __future__ import annotations

import os

for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import json
from pathlib import Path
import re
import time
import traceback
from typing import Any
import urllib.request

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import sparse

SUPPORTED_TARGETS: tuple[str, ...] = (
    "schaefer200_subcort14_mni",
    "destrieux148_subcort14_mni",
    "schaefer200_subcort14_cifti",
    "destrieux148_subcort14_cifti",
)

MNI_TARGET_TO_ATLAS: dict[str, str] = {
    "schaefer200_subcort14_mni": "schaefer200_subcort14",
    "destrieux148_subcort14_mni": "destrieux148_subcort14",
}

CBIG_SCHAEFER200_FSLR32K_DLABEL_URL = (
    "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/"
    "stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/"
    "Parcellations/HCP/fslr32k/cifti/"
    "Schaefer2018_200Parcels_7Networks_order.dlabel.nii"
)

DIEDRICHSEN_DESTRIEUX_FSLR32K_L_URL = (
    "https://raw.githubusercontent.com/DiedrichsenLab/fs_LR_32/master/"
    "Dextrieux.32k.L.label.gii"
)

DIEDRICHSEN_DESTRIEUX_FSLR32K_R_URL = (
    "https://raw.githubusercontent.com/DiedrichsenLab/fs_LR_32/master/"
    "Dextrieux.32k.R.label.gii"
)

# Exact 14 subcortical nuclei in the same order as roi_index 201..214 in
# schaefer200_subcort14_roi_metadata.tsv (Left 7, then Right 7).
CIFTI_SUBCORTICAL_ORDER: tuple[tuple[str, str], ...] = (
    ("CIFTI_STRUCTURE_THALAMUS_LEFT", "Subcort_Left-Thalamus"),
    ("CIFTI_STRUCTURE_CAUDATE_LEFT", "Subcort_Left-Caudate"),
    ("CIFTI_STRUCTURE_PUTAMEN_LEFT", "Subcort_Left-Putamen"),
    ("CIFTI_STRUCTURE_PALLIDUM_LEFT", "Subcort_Left-Pallidum"),
    ("CIFTI_STRUCTURE_HIPPOCAMPUS_LEFT", "Subcort_Left-Hippocampus"),
    ("CIFTI_STRUCTURE_AMYGDALA_LEFT", "Subcort_Left-Amygdala"),
    ("CIFTI_STRUCTURE_ACCUMBENS_LEFT", "Subcort_Left-Accumbens-area"),
    ("CIFTI_STRUCTURE_THALAMUS_RIGHT", "Subcort_Right-Thalamus"),
    ("CIFTI_STRUCTURE_CAUDATE_RIGHT", "Subcort_Right-Caudate"),
    ("CIFTI_STRUCTURE_PUTAMEN_RIGHT", "Subcort_Right-Putamen"),
    ("CIFTI_STRUCTURE_PALLIDUM_RIGHT", "Subcort_Right-Pallidum"),
    ("CIFTI_STRUCTURE_HIPPOCAMPUS_RIGHT", "Subcort_Right-Hippocampus"),
    ("CIFTI_STRUCTURE_AMYGDALA_RIGHT", "Subcort_Right-Amygdala"),
    ("CIFTI_STRUCTURE_ACCUMBENS_RIGHT", "Subcort_Right-Accumbens-area"),
)

DEFAULT_REPO_DIR = Path(__file__).resolve().parents[2]
DEFAULT_SESSIONS_LIST = DEFAULT_REPO_DIR / "sessions_list.tsv"
DEFAULT_DERIVATIVES_DIR = Path("/scratch/users/moghaddami/fmriprep-output/derivatives")
DEFAULT_OUTPUT_ROOT = DEFAULT_REPO_DIR / "extracted_raw_roi_timeseries"
DEFAULT_ATLAS_CACHE_DIR = DEFAULT_REPO_DIR / "data" / "atlases"

MANIFEST_COLUMNS: list[str] = [
    "sub_id",
    "ses_id",
    "session_tag",
    "target_name",
    "status",
    "n_timepoints",
    "tr_seconds",
    "n_rois",
    "n_valid_rois",
    "min_roi_coverage",
    "median_roi_coverage",
    "n_dropped_nan_units",
    "npz_path",
    "source_file",
    "error_message",
]

_MOD09_CACHE: Any = None
_WORKER_CTX: dict[str, Any] = {}


def _load_module_09() -> Any:
    """Dynamically load 09-extract-fc-matrices.py without relying on package naming."""
    global _MOD09_CACHE
    if _MOD09_CACHE is not None:
        return _MOD09_CACHE
    script_09 = Path(__file__).with_name("09-extract-fc-matrices.py")
    if not script_09.exists():
        raise FileNotFoundError(f"Required helper script not found: {script_09}")
    spec = importlib.util.spec_from_file_location("adni_extract_fc_09", str(script_09))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for {script_09}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _MOD09_CACHE = mod
    return mod


def _parse_targets(raw_targets: str) -> list[str]:
    """Parse and validate comma-separated target names, preserving order."""
    parts = [t.strip() for t in raw_targets.split(",") if t.strip()]
    if not parts:
        raise ValueError("At least one extraction target must be specified via --targets.")
    unknown = [t for t in parts if t not in SUPPORTED_TARGETS]
    if unknown:
        raise ValueError(f"Unsupported target(s): {unknown}. Supported: {list(SUPPORTED_TARGETS)}")
    seen: set[str] = set()
    ordered: list[str] = []
    for target in parts:
        if target not in seen:
            seen.add(target)
            ordered.append(target)
    return ordered


def _download_if_missing(url: str, dest_path: Path) -> Path:
    """Atomically download a static atlas file if not already cached locally."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if not dest_path.exists():
        tmp_path = dest_path.parent / f".tmp.{os.getpid()}.{dest_path.name}"
        urllib.request.urlretrieve(url, tmp_path)
        os.replace(tmp_path, dest_path)
    return dest_path


def _validate_subcort_metadata_map(base_meta_df: pd.DataFrame, n_cortical: int) -> dict[str, int]:
    """Validate 14 trailing subcortical rows and return CIFTI structure -> 1-based ROI index map."""
    expected_total = n_cortical + len(CIFTI_SUBCORTICAL_ORDER)
    if len(base_meta_df) != expected_total:
        raise ValueError(
            f"Expected {expected_total} ROIs ({n_cortical} cortical + {len(CIFTI_SUBCORTICAL_ORDER)} "
            f"subcortical) in metadata, got {len(base_meta_df)}."
        )
    subcort_rows = base_meta_df.iloc[n_cortical:]
    subcort_struct_to_roi: dict[str, int] = {}
    for offset, (cifti_struct, expected_roi_name) in enumerate(CIFTI_SUBCORTICAL_ORDER):
        row = subcort_rows.iloc[offset]
        actual_name = str(row["roi_name"]).strip()
        actual_idx = int(row["roi_index"])
        expected_idx = n_cortical + 1 + offset
        if actual_name != expected_roi_name or actual_idx != expected_idx:
            raise ValueError(
                f"Subcortical metadata mismatch at row {n_cortical + offset}: "
                f"expected ({expected_idx}, {expected_roi_name}), got ({actual_idx}, {actual_name})."
            )
        subcort_struct_to_roi[cifti_struct] = actual_idx
    return subcort_struct_to_roi


def _canonical_destrieux_name(name: str) -> str:
    """Normalize FreeSurfer/GIFTI Destrieux region names to a common comparison form."""
    s = name.strip().lower()
    s = re.sub(r"^(ctx[_-]?[lr]h[_-]|[lr]h[_.\s-]|[lr][_.\s-])", "", s)
    s = s.replace("&", "_and_")
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def _build_cifti_destrieux148_gii_lut(
    lh_gii_path: Path,
    rh_gii_path: Path,
    base_meta_df: pd.DataFrame,
) -> dict[str, Any]:
    """Build cortical fsLR-32k vertex-to-ROI lookup arrays from L/R Destrieux label GIFTI files."""
    for p in (lh_gii_path, rh_gii_path):
        if not p.exists():
            raise FileNotFoundError(f"Destrieux fsLR-32k GIFTI label file not found: {p}")

    subcort_struct_to_roi = _validate_subcort_metadata_map(base_meta_df, n_cortical=148)
    ignored_canon = {"", "unknown", "medial_wall", "background", "cortex"}

    cortex_vertex_to_roi: dict[str, np.ndarray] = {}
    cortical_template_counts = np.zeros(148, dtype=np.int32)

    hemi_specs = (
        ("LH", lh_gii_path, "CIFTI_STRUCTURE_CORTEX_LEFT", base_meta_df.iloc[:74]),
        ("RH", rh_gii_path, "CIFTI_STRUCTURE_CORTEX_RIGHT", base_meta_df.iloc[74:148]),
    )
    for hemi, gii_path, cifti_struct, hemi_df in hemi_specs:
        gii_img = nib.load(str(gii_path))
        if not isinstance(gii_img, nib.gifti.GiftiImage) or len(gii_img.darrays) < 1:
            raise ValueError(f"Expected GiftiImage with >= 1 data array in {gii_path}, got {type(gii_img)}")

        label_dict = gii_img.labeltable.get_labels_as_dict()
        canon_to_key: dict[str, int] = {}
        for key, raw_label in label_dict.items():
            if int(key) <= 0:
                continue
            canon = _canonical_destrieux_name(str(raw_label))
            if not canon or canon in ignored_canon or canon.endswith("medial_wall"):
                continue
            canon_to_key[canon] = int(key)

        key_to_roi: dict[int, int] = {}
        missing_rois: list[str] = []
        for row in hemi_df.itertuples(index=False):
            roi_idx = int(row.roi_index)
            fs_name = str(getattr(row, "fs_struct_name", "") or "").strip()
            roi_name = str(row.roi_name).strip()
            matched_key = None
            for candidate in (fs_name, roi_name):
                if not candidate:
                    continue
                canon = _canonical_destrieux_name(candidate)
                if canon in canon_to_key:
                    matched_key = canon_to_key[canon]
                    break
            if matched_key is None:
                missing_rois.append(f"{roi_idx}:{roi_name}")
                continue
            if matched_key in key_to_roi:
                raise ValueError(
                    f"Duplicate GIFTI label key {matched_key} in {gii_path.name} matched to '{roi_name}'."
                )
            key_to_roi[matched_key] = roi_idx

        if missing_rois:
            raise ValueError(
                f"Failed to match {len(missing_rois)} {hemi} Destrieux ROI(s) in {gii_path.name}: "
                f"{missing_rois[:5]}. Sample GIFTI labels: {list(label_dict.items())[:8]}"
            )

        raw_verts = np.rint(np.asarray(gii_img.darrays[0].data)).astype(np.int32).ravel()
        max_key = max([0, *key_to_roi.keys(), int(raw_verts.max())])
        key_lut = np.zeros(max_key + 1, dtype=np.int32)
        for k, roi_idx in key_to_roi.items():
            key_lut[k] = roi_idx

        clipped = np.clip(raw_verts, 0, key_lut.size - 1)
        vert_lut = np.where((raw_verts > 0) & (raw_verts < key_lut.size), key_lut[clipped], 0).astype(
            np.int32, copy=False
        )
        cortex_vertex_to_roi[cifti_struct] = vert_lut
        valid_mapped = vert_lut[vert_lut > 0]
        if valid_mapped.size > 0:
            cortical_template_counts += np.bincount(valid_mapped, minlength=149)[1:149].astype(np.int32)

    zero_rois = np.flatnonzero(cortical_template_counts == 0) + 1
    if zero_rois.size > 0:
        raise ValueError(
            f"Destrieux fsLR-32k GIFTI labels assign 0 vertices to cortical ROIs: {zero_rois.tolist()[:10]}"
        )

    return {
        "lh_gii_path": lh_gii_path,
        "rh_gii_path": rh_gii_path,
        "cortex_vertex_to_roi": cortex_vertex_to_roi,
        "subcort_struct_to_roi": subcort_struct_to_roi,
        "cortical_template_counts": cortical_template_counts,
        "n_cortical": 148,
    }


def _load_cifti_safe(path: Path) -> nib.cifti2.Cifti2Image:
    """Load a CIFTI-2 image, tolerating legacy negative/invalid NIfTI-2 pixdim zooms."""
    try:
        img = nib.load(str(path))
        if not isinstance(img, nib.cifti2.Cifti2Image):
            raise ValueError(f"Expected Cifti2Image from {path}, got {type(img)}")
        return img
    except nib.spatialimages.HeaderDataError:
        from nibabel.cifti2.cifti2 import reshape_dataobj
        from nibabel.cifti2.parse_cifti2 import Cifti2Extension, _Cifti2AsNiftiImage

        file_map = nib.cifti2.Cifti2Image.make_file_map({"image": str(path)})
        nifti_img = _Cifti2AsNiftiImage.from_file_map(file_map)
        cifti_header = None
        for item in nifti_img.header.extensions:
            if isinstance(item, Cifti2Extension):
                cifti_header = item.get_content()
                break
        if cifti_header is None:
            raise ValueError(f"NIfTI-2 header in {path} does not contain a CIFTI-2 extension.")
        dataobj = nifti_img.dataobj
        return nib.cifti2.Cifti2Image(
            reshape_dataobj(dataobj, dataobj.shape[4:]),
            header=cifti_header,
            nifti_header=None,
            file_map=file_map,
        )


def _build_cifti_schaefer200_dlabel_lut(
    dlabel_path: Path,
    base_meta_df: pd.DataFrame,
) -> dict[str, Any]:
    """Build cortical fsLR-32k vertex-to-ROI lookup arrays and verify 1-to-1 214-ROI alignment."""
    if not dlabel_path.exists():
        raise FileNotFoundError(f"CIFTI Schaefer dlabel file not found: {dlabel_path}")

    dlabel_img = _load_cifti_safe(dlabel_path)
    label_axis = dlabel_img.header.get_axis(0)
    bm_axis = dlabel_img.header.get_axis(1)
    if not isinstance(label_axis, nib.cifti2.LabelAxis):
        raise ValueError(f"Expected LabelAxis on axis 0 of {dlabel_path}, got {type(label_axis)}")
    if not isinstance(bm_axis, nib.cifti2.BrainModelAxis):
        raise ValueError(f"Expected BrainModelAxis on axis 1 of {dlabel_path}, got {type(bm_axis)}")

    label_table = label_axis.label[0]
    name_to_key: dict[str, int] = {}
    for key, (label_name, _rgba) in label_table.items():
        if int(key) <= 0:
            continue
        clean_name = str(label_name).strip()
        if clean_name:
            name_to_key[clean_name] = int(key)

    cortical_rows = base_meta_df.iloc[:200]
    if len(cortical_rows) != 200:
        raise ValueError(f"Expected 200 cortical rows in base metadata, found {len(cortical_rows)}")

    key_to_roi: dict[int, int] = {}
    for row in cortical_rows.itertuples(index=False):
        roi_idx = int(row.roi_index)
        roi_name = str(row.roi_name).strip()
        if roi_name not in name_to_key:
            raise ValueError(
                f"Cortical ROI '{roi_name}' (roi_index={roi_idx}) not found in {dlabel_path.name}. "
                f"Sample keys: {list(name_to_key.keys())[:5]}"
            )
        label_key = name_to_key[roi_name]
        if label_key in key_to_roi:
            raise ValueError(f"Duplicate dlabel key {label_key} mapped to '{roi_name}'.")
        key_to_roi[label_key] = roi_idx

    subcort_struct_to_roi = _validate_subcort_metadata_map(base_meta_df, n_cortical=200)

    dlabel_vec = np.rint(np.asarray(dlabel_img.dataobj)[0]).astype(np.int32)
    max_key = max([0, *key_to_roi.keys(), int(dlabel_vec.max())])
    key_lut = np.zeros(max_key + 1, dtype=np.int32)
    for k, roi_idx in key_to_roi.items():
        key_lut[k] = roi_idx

    cortex_vertex_to_roi: dict[str, np.ndarray] = {}
    cortical_template_counts = np.zeros(200, dtype=np.int32)
    for struct_name, sl, model in bm_axis.iter_structures():
        if struct_name not in ("CIFTI_STRUCTURE_CORTEX_LEFT", "CIFTI_STRUCTURE_CORTEX_RIGHT"):
            continue
        n_total_verts = int(model.nvertices[struct_name])
        vert_lut = np.zeros(n_total_verts, dtype=np.int32)
        raw_keys = np.clip(dlabel_vec[sl], 0, key_lut.size - 1)
        mapped_rois = np.where((dlabel_vec[sl] > 0) & (dlabel_vec[sl] < key_lut.size), key_lut[raw_keys], 0)
        vert_idx = np.asarray(model.vertex, dtype=np.int64)
        vert_lut[vert_idx] = mapped_rois
        cortex_vertex_to_roi[struct_name] = vert_lut
        valid_mapped = mapped_rois[mapped_rois > 0]
        if valid_mapped.size > 0:
            cortical_template_counts += np.bincount(valid_mapped, minlength=201)[1:201].astype(np.int32)

    missing_hemis = [
        h
        for h in ("CIFTI_STRUCTURE_CORTEX_LEFT", "CIFTI_STRUCTURE_CORTEX_RIGHT")
        if h not in cortex_vertex_to_roi
    ]
    if missing_hemis:
        raise ValueError(f"Missing cortical structure(s) in {dlabel_path.name}: {missing_hemis}")
    zero_rois = np.flatnonzero(cortical_template_counts == 0) + 1
    if zero_rois.size > 0:
        raise ValueError(f"dlabel file {dlabel_path.name} assigns 0 vertices to cortical ROIs: {zero_rois.tolist()[:10]}")

    return {
        "dlabel_path": dlabel_path,
        "cortex_vertex_to_roi": cortex_vertex_to_roi,
        "subcort_struct_to_roi": subcort_struct_to_roi,
        "cortical_template_counts": cortical_template_counts,
        "n_cortical": 200,
    }


def prepare_target_resources(
    targets: list[str],
    atlas_cache_dir: Path,
    output_root: Path,
    cifti_dlabel_override: Path | None = None,
    destrieux_cifti_lh_override: Path | None = None,
    destrieux_cifti_rh_override: Path | None = None,
    write_metadata: bool = True,
) -> dict[str, dict[str, Any]]:
    """Prepare and cache MNI/CIFTI atlas artifacts and write per-target ROI metadata TSVs."""
    mod09 = _load_module_09()
    atlas_cache_dir.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    resources: dict[str, dict[str, Any]] = {}

    for target in targets:
        target_out_dir = output_root / target
        target_out_dir.mkdir(parents=True, exist_ok=True)

        if target in MNI_TARGET_TO_ATLAS:
            atlas_name = MNI_TARGET_TO_ATLAS[target]
            atlas_nii, _meta_tsv, meta_df = mod09.build_or_load_combined_atlas(atlas_name, atlas_cache_dir)
            meta_to_save = meta_df.copy()
            meta_to_save["space_type"] = "mni"
            meta_to_save["template_unit_count"] = meta_to_save["template_voxel_count"].astype(int)
            if write_metadata:
                tmp_meta = target_out_dir / f".roi_metadata.{os.getpid()}.tmp.tsv"
                meta_to_save.to_csv(tmp_meta, sep="\t", index=False)
                os.replace(tmp_meta, target_out_dir / "roi_metadata.tsv")

            atlas_img = nib.load(str(atlas_nii))
            resources[target] = {
                "target_name": target,
                "space_type": "mni",
                "atlas_name": atlas_name,
                "atlas_nii_path": atlas_nii,
                "atlas_data": np.asarray(atlas_img.dataobj, dtype=np.int32),
                "atlas_affine": np.asarray(atlas_img.affine, dtype=np.float64),
                "meta_df": meta_to_save,
                "n_rois": int(len(meta_to_save)),
                "roi_names": np.asarray(meta_to_save["roi_name"].astype(str).tolist(), dtype=str),
                "roi_index": meta_to_save["roi_index"].to_numpy(dtype=np.int32),
                "template_unit_counts": meta_to_save["template_unit_count"].to_numpy(dtype=np.int32),
            }
        elif target == "schaefer200_subcort14_cifti":
            # Reuse schaefer200_subcort14_roi_metadata.tsv for exact 214-ROI alignment with MNI
            _atlas_nii, _meta_tsv, base_meta_df = mod09.build_or_load_combined_atlas(
                "schaefer200_subcort14", atlas_cache_dir
            )
            if cifti_dlabel_override is not None:
                dlabel_path = cifti_dlabel_override
            else:
                dlabel_path = _download_if_missing(
                    CBIG_SCHAEFER200_FSLR32K_DLABEL_URL,
                    atlas_cache_dir / "cbig_schaefer_raw" / "Schaefer2018_200Parcels_7Networks_order.dlabel.nii",
                )

            cifti_lut = _build_cifti_schaefer200_dlabel_lut(dlabel_path, base_meta_df)
            meta_to_save = base_meta_df.copy()
            meta_to_save["space_type"] = "cifti_fslr_91k"
            cifti_struct_col = [""] * 200 + [struct for struct, _ in CIFTI_SUBCORTICAL_ORDER]
            meta_to_save["cifti_structure"] = cifti_struct_col
            unit_counts = np.full(len(meta_to_save), np.nan, dtype=np.float64)
            unit_counts[:200] = cifti_lut["cortical_template_counts"].astype(np.float64)
            meta_to_save["dlabel_vertex_count"] = [
                int(c) if i < 200 else np.nan for i, c in enumerate(unit_counts)
            ]
            if write_metadata:
                tmp_meta = target_out_dir / f".roi_metadata.{os.getpid()}.tmp.tsv"
                meta_to_save.to_csv(tmp_meta, sep="\t", index=False)
                os.replace(tmp_meta, target_out_dir / "roi_metadata.tsv")

            resources[target] = {
                "target_name": target,
                "space_type": "cifti_fslr_91k",
                "dlabel_path": dlabel_path,
                "cortex_vertex_to_roi": cifti_lut["cortex_vertex_to_roi"],
                "subcort_struct_to_roi": cifti_lut["subcort_struct_to_roi"],
                "cortical_template_counts": cifti_lut["cortical_template_counts"],
                "n_cortical": int(cifti_lut["n_cortical"]),
                "meta_df": meta_to_save,
                "n_rois": int(len(meta_to_save)),
                "roi_names": np.asarray(meta_to_save["roi_name"].astype(str).tolist(), dtype=str),
                "roi_index": meta_to_save["roi_index"].to_numpy(dtype=np.int32),
            }
        elif target == "destrieux148_subcort14_cifti":
            # Reuse destrieux148_subcort14_roi_metadata.tsv for exact 162-ROI alignment with MNI
            _atlas_nii, _meta_tsv, base_meta_df = mod09.build_or_load_combined_atlas(
                "destrieux148_subcort14", atlas_cache_dir
            )
            raw_dir = atlas_cache_dir / "fslr32k_destrieux_raw"
            lh_gii_path = (
                destrieux_cifti_lh_override
                if destrieux_cifti_lh_override is not None
                else _download_if_missing(
                    DIEDRICHSEN_DESTRIEUX_FSLR32K_L_URL,
                    raw_dir / "Dextrieux.32k.L.label.gii",
                )
            )
            rh_gii_path = (
                destrieux_cifti_rh_override
                if destrieux_cifti_rh_override is not None
                else _download_if_missing(
                    DIEDRICHSEN_DESTRIEUX_FSLR32K_R_URL,
                    raw_dir / "Dextrieux.32k.R.label.gii",
                )
            )

            cifti_lut = _build_cifti_destrieux148_gii_lut(lh_gii_path, rh_gii_path, base_meta_df)
            meta_to_save = base_meta_df.copy()
            meta_to_save["space_type"] = "cifti_fslr_91k"
            cifti_struct_col = [""] * 148 + [struct for struct, _ in CIFTI_SUBCORTICAL_ORDER]
            meta_to_save["cifti_structure"] = cifti_struct_col
            unit_counts = np.full(len(meta_to_save), np.nan, dtype=np.float64)
            unit_counts[:148] = cifti_lut["cortical_template_counts"].astype(np.float64)
            meta_to_save["gii_vertex_count"] = [
                int(c) if i < 148 else np.nan for i, c in enumerate(unit_counts)
            ]
            if write_metadata:
                tmp_meta = target_out_dir / f".roi_metadata.{os.getpid()}.tmp.tsv"
                meta_to_save.to_csv(tmp_meta, sep="\t", index=False)
                os.replace(tmp_meta, target_out_dir / "roi_metadata.tsv")

            resources[target] = {
                "target_name": target,
                "space_type": "cifti_fslr_91k",
                "lh_gii_path": lh_gii_path,
                "rh_gii_path": rh_gii_path,
                "cortex_vertex_to_roi": cifti_lut["cortex_vertex_to_roi"],
                "subcort_struct_to_roi": cifti_lut["subcort_struct_to_roi"],
                "cortical_template_counts": cifti_lut["cortical_template_counts"],
                "n_cortical": int(cifti_lut["n_cortical"]),
                "meta_df": meta_to_save,
                "n_rois": int(len(meta_to_save)),
                "roi_names": np.asarray(meta_to_save["roi_name"].astype(str).tolist(), dtype=str),
                "roi_index": meta_to_save["roi_index"].to_numpy(dtype=np.int32),
            }
        else:
            raise ValueError(f"Unhandled target '{target}'")

    return resources


def _find_func_dir(derivatives_dir: Path, session_tag: str, sub_id: str, ses_id: str) -> Path | None:
    """Locate fMRIPrep func directory under either sub-*_ses-*/sub-*/ses-*/func or sub-*/ses-*/func."""
    candidates = [
        derivatives_dir / session_tag / f"sub-{sub_id}" / f"ses-{ses_id}" / "func",
        derivatives_dir / f"sub-{sub_id}" / f"ses-{ses_id}" / "func",
    ]
    return next((d for d in candidates if d.is_dir()), None)


def find_mni_inputs(func_dir: Path) -> dict[str, Path | None]:
    """Locate MNI res-2 preprocessed BOLD NIfTI, optional brain mask, and optional JSON sidecar."""
    bold_matches = sorted(func_dir.glob("*_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii*"))
    if not bold_matches:
        return {}
    mask_matches = sorted(func_dir.glob("*_space-MNI152NLin2009cAsym_res-2_desc-brain_mask.nii*"))
    json_matches = sorted(func_dir.glob("*_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.json"))
    return {
        "bold_nii": bold_matches[0],
        "mask_nii": mask_matches[0] if mask_matches else None,
        "bold_json": json_matches[0] if json_matches else None,
    }


def find_cifti_inputs(func_dir: Path) -> dict[str, Path | None]:
    """Locate fsLR-91k CIFTI dtseries BOLD file and optional JSON sidecar."""
    dt_matches = sorted(func_dir.glob("*_space-fsLR_den-91k_bold.dtseries.nii*"))
    if not dt_matches:
        return {}
    json_matches = sorted(func_dir.glob("*_space-fsLR_den-91k_bold.json"))
    if not json_matches:
        json_matches = sorted(func_dir.glob("*_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.json"))
    return {
        "dtseries_nii": dt_matches[0],
        "bold_json": json_matches[0] if json_matches else None,
    }


def resolve_tr_from_cifti(dt_img: nib.cifti2.Cifti2Image, bold_json: Path | None) -> float:
    """Resolve TR (seconds) from JSON sidecar or CIFTI SeriesAxis step."""
    if bold_json is not None and bold_json.exists():
        with bold_json.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        tr = meta.get("RepetitionTime")
        if tr is not None and float(tr) > 0:
            return float(tr)
    axis0 = dt_img.header.get_axis(0)
    if isinstance(axis0, nib.cifti2.SeriesAxis) and float(axis0.step) > 0:
        unit = str(getattr(axis0, "unit", "SECOND")).upper()
        step = float(axis0.step)
        if unit == "MILLISECOND":
            return step / 1000.0
        return step
    raise ValueError("Unable to determine positive RepetitionTime (TR) from JSON or CIFTI SeriesAxis.")


def _get_resampled_mni_atlas(
    target_name: str,
    target_shape: tuple[int, int, int],
    target_affine: np.ndarray,
    atlas_data: np.ndarray,
    atlas_affine: np.ndarray,
    resample_cache: dict[tuple[Any, ...], np.ndarray],
) -> np.ndarray:
    """Resample MNI 2mm atlas onto BOLD grid using nearest-neighbor interpolation with worker caching."""
    affine_key = tuple(np.round(np.asarray(target_affine, dtype=np.float64).ravel(), 5).tolist())
    cache_key = (target_name, tuple(target_shape), affine_key)
    cached = resample_cache.get(cache_key)
    if cached is not None:
        return cached
    mod09 = _load_module_09()
    resampled = mod09.resample_labels_nearest(
        src_data=atlas_data,
        src_affine=atlas_affine,
        target_shape=target_shape,
        target_affine=target_affine,
    ).astype(np.int32, copy=False)
    resample_cache[cache_key] = resampled
    return resampled


def _build_mni_target_geometry(
    target_res: dict[str, Any],
    mask_data: np.ndarray,
    bold_shape: tuple[int, int, int],
    bold_affine: np.ndarray,
    resample_cache: dict[tuple[Any, ...], np.ndarray],
    exclude_flat_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Precompute active voxel indices and sparse ROI mean projection matrix for an MNI target."""
    resampled = _get_resampled_mni_atlas(
        target_name=target_res["target_name"],
        target_shape=bold_shape,
        target_affine=bold_affine,
        atlas_data=target_res["atlas_data"],
        atlas_affine=target_res["atlas_affine"],
        resample_cache=resample_cache,
    )
    valid_atlas = np.where(mask_data, resampled, 0).astype(np.int32, copy=False)
    flat_atlas = valid_atlas.ravel()
    if exclude_flat_mask is not None:
        flat_atlas = np.where(exclude_flat_mask, 0, flat_atlas)

    n_rois = int(target_res["n_rois"])
    roi_counts = np.bincount(flat_atlas, minlength=n_rois + 1)[1 : n_rois + 1].astype(np.int32, copy=False)
    voxel_indices = np.flatnonzero((flat_atlas >= 1) & (flat_atlas <= n_rois))
    if voxel_indices.size == 0:
        roi_proj = sparse.csr_matrix((n_rois, 0), dtype=np.float64)
    else:
        voxel_roi_zero = flat_atlas[voxel_indices] - 1
        counts_for_vox = roi_counts[voxel_roi_zero]
        weights = np.where(counts_for_vox > 0, 1.0 / counts_for_vox, 0.0)
        roi_proj = sparse.csr_matrix(
            (weights, (voxel_roi_zero, np.arange(voxel_indices.size))),
            shape=(n_rois, voxel_indices.size),
            dtype=np.float64,
        )
    return {
        "n_rois": n_rois,
        "roi_counts": roi_counts,
        "voxel_indices": voxel_indices,
        "roi_proj": roi_proj,
    }


def extract_mni_targets_single_pass(
    bold_nii: Path,
    mask_nii: Path | None,
    bold_json: Path | None,
    mni_targets: list[dict[str, Any]],
    resample_cache: dict[tuple[Any, ...], np.ndarray],
    chunk_size: int = 128,
) -> dict[str, dict[str, Any]]:
    """Extract raw ROI mean time series for 1+ MNI targets in a single chunked 4D BOLD pass."""
    mod09 = _load_module_09()
    bold_img = nib.load(str(bold_nii))
    if bold_img.ndim != 4:
        raise ValueError(f"Expected 4D MNI BOLD image, got shape {bold_img.shape}.")
    bold_spatial = tuple(int(d) for d in bold_img.shape[:3])
    n_vols = int(bold_img.shape[3])
    tr_s = float(mod09.resolve_tr_seconds(bold_img, bold_json))

    if mask_nii is not None and mask_nii.exists():
        mask_img = nib.load(str(mask_nii))
        mask_raw = np.asarray(mask_img.dataobj) > 0
        if mask_raw.shape != bold_spatial:
            raise ValueError(
                f"Brain mask shape {mask_raw.shape} does not match BOLD spatial shape {bold_spatial}."
            )
    else:
        mask_raw = np.ones(bold_spatial, dtype=bool)

    n_spatial_voxels = int(np.prod(bold_spatial))
    geoms: dict[str, dict[str, Any]] = {}
    ts_buffers: dict[str, np.ndarray] = {}
    union_parts: list[np.ndarray] = []

    for res in mni_targets:
        tname = res["target_name"]
        geom = _build_mni_target_geometry(
            target_res=res,
            mask_data=mask_raw,
            bold_shape=bold_spatial,
            bold_affine=np.asarray(bold_img.affine, dtype=np.float64),
            resample_cache=resample_cache,
        )
        geoms[tname] = geom
        ts_buffers[tname] = np.zeros((n_vols, geom["n_rois"]), dtype=np.float64)
        if geom["voxel_indices"].size > 0:
            union_parts.append(geom["voxel_indices"])

    if union_parts:
        union_vox = np.unique(np.concatenate(union_parts))
    else:
        union_vox = np.empty(0, dtype=np.int64)

    bad_flat_mask = np.zeros(n_spatial_voxels, dtype=bool)
    had_nonfinite = False

    for start in range(0, n_vols, chunk_size):
        stop = min(start + chunk_size, n_vols)
        chunk = np.asarray(bold_img.dataobj[..., start:stop], dtype=np.float32)
        chunk_2d = chunk.reshape(n_spatial_voxels, stop - start)

        if union_vox.size > 0:
            union_sub = chunk_2d[union_vox, :]
            if not np.all(np.isfinite(union_sub)):
                had_nonfinite = True
                bad_local = ~np.all(np.isfinite(union_sub), axis=1)
                bad_flat_mask[union_vox[bad_local]] = True
                continue

        if not had_nonfinite:
            for tname, geom in geoms.items():
                vox_idx = geom["voxel_indices"]
                if vox_idx.size > 0:
                    ts_buffers[tname][start:stop, :] = (geom["roi_proj"] @ chunk_2d[vox_idx, :]).T

    n_dropped_nan_units = int(np.sum(bad_flat_mask))
    if had_nonfinite:
        # Rare fallback for corrupted scans: rebuild projections excluding any voxel
        # that had NaN/Inf at any frame so valid ROI means remain completely unbiased.
        for res in mni_targets:
            tname = res["target_name"]
            geom = _build_mni_target_geometry(
                target_res=res,
                mask_data=mask_raw,
                bold_shape=bold_spatial,
                bold_affine=np.asarray(bold_img.affine, dtype=np.float64),
                resample_cache=resample_cache,
                exclude_flat_mask=bad_flat_mask,
            )
            geoms[tname] = geom
            ts_buffers[tname] = np.zeros((n_vols, geom["n_rois"]), dtype=np.float64)

        for start in range(0, n_vols, chunk_size):
            stop = min(start + chunk_size, n_vols)
            chunk = np.asarray(bold_img.dataobj[..., start:stop], dtype=np.float32)
            chunk_2d = chunk.reshape(n_spatial_voxels, stop - start)
            for tname, geom in geoms.items():
                vox_idx = geom["voxel_indices"]
                if vox_idx.size > 0:
                    ts_buffers[tname][start:stop, :] = (geom["roi_proj"] @ chunk_2d[vox_idx, :]).T

    results: dict[str, dict[str, Any]] = {}
    for res in mni_targets:
        tname = res["target_name"]
        geom = geoms[tname]
        ts_raw = ts_buffers[tname]
        roi_counts = geom["roi_counts"]
        template_counts = res["template_unit_counts"]
        roi_coverage = (roi_counts.astype(np.float32) / np.maximum(template_counts.astype(np.float32), 1.0)).astype(
            np.float32
        )
        roi_std = np.std(ts_raw, axis=0)
        roi_valid = (
            (roi_counts > 0)
            & np.all(np.isfinite(ts_raw), axis=0)
            & (roi_std > 1e-8)
        )
        ts_clean = np.where(roi_valid[np.newaxis, :], ts_raw, 0.0).astype(np.float32)
        results[tname] = {
            "ts_raw": ts_clean,
            "roi_valid": roi_valid.astype(bool),
            "roi_unit_counts": roi_counts.astype(np.int32),
            "roi_coverage": roi_coverage,
            "tr_seconds": float(tr_s),
            "n_timepoints": int(n_vols),
            "n_dropped_nan_units": n_dropped_nan_units,
            "source_file": str(bold_nii),
        }

    return results


def extract_cifti_targets_single_pass(
    dtseries_nii: Path,
    bold_json: Path | None,
    cifti_targets: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Extract raw ROI mean BOLD time series for 1+ CIFTI targets in a single dtseries read."""
    dt_img = _load_cifti_safe(dtseries_nii)
    if dt_img.ndim != 2:
        raise ValueError(f"Expected 2D CIFTI dtseries image, got shape {dt_img.shape}.")
    n_vols, n_gray = (int(dt_img.shape[0]), int(dt_img.shape[1]))
    tr_s = float(resolve_tr_from_cifti(dt_img, bold_json))

    bm_axis = dt_img.header.get_axis(1)
    if not isinstance(bm_axis, nib.cifti2.BrainModelAxis):
        raise ValueError(f"Expected BrainModelAxis on axis 1 of {dtseries_nii}, got {type(bm_axis)}")

    ts_mat = np.asarray(dt_img.dataobj, dtype=np.float32)
    if ts_mat.shape != (n_vols, n_gray):
        raise ValueError(f"Loaded CIFTI data shape {ts_mat.shape} != header shape {(n_vols, n_gray)}.")

    struct_slices = list(bm_axis.iter_structures())
    results: dict[str, dict[str, Any]] = {}

    for cifti_res in cifti_targets:
        tname = str(cifti_res["target_name"])
        n_rois = int(cifti_res["n_rois"])
        n_cortical = int(cifti_res["n_cortical"])
        cortex_lut: dict[str, np.ndarray] = cifti_res["cortex_vertex_to_roi"]
        subcort_map: dict[str, int] = cifti_res["subcort_struct_to_roi"]
        template_counts = np.zeros(n_rois, dtype=np.int32)
        template_counts[:n_cortical] = cifti_res["cortical_template_counts"].astype(np.int32)

        gray_roi_ids = np.zeros(n_gray, dtype=np.int32)
        for struct_name, sl, model in struct_slices:
            if struct_name in cortex_lut:
                vert_lut = cortex_lut[struct_name]
                verts = np.asarray(model.vertex, dtype=np.int64)
                if verts.size > 0 and (int(verts.max()) >= vert_lut.size or int(verts.min()) < 0):
                    raise ValueError(
                        f"Vertex IDs in {dtseries_nii.name} ({struct_name}) exceed atlas vertex count {vert_lut.size}."
                    )
                gray_roi_ids[sl] = vert_lut[verts]
            elif struct_name in subcort_map:
                roi_idx = subcort_map[struct_name]
                gray_roi_ids[sl] = roi_idx
                count_in_struct = int((sl.stop if sl.stop is not None else n_gray) - (sl.start or 0))
                template_counts[roi_idx - 1] += count_in_struct

        active_gray = np.flatnonzero(gray_roi_ids > 0)
        if active_gray.size == 0:
            raise ValueError(
                f"No cortical or target subcortical grayordinates matched for {tname} in {dtseries_nii.name}."
            )

        active_ts = ts_mat[:, active_gray]
        finite_mask = np.all(np.isfinite(active_ts), axis=0)
        n_dropped_nan_units = int(np.sum(~finite_mask))

        # Also drop completely constant/dead grayordinates (std <= 1e-8) computed safely on finite columns
        nonzero_var_mask = np.zeros(active_gray.size, dtype=bool)
        if np.any(finite_mask):
            finite_cols = active_ts[:, finite_mask]
            col_std = np.std(finite_cols, axis=0)
            nonzero_var_mask[finite_mask] = col_std > 1e-8

        usable_mask = finite_mask & nonzero_var_mask
        usable_gray = active_gray[usable_mask]
        usable_rois = gray_roi_ids[usable_gray]

        ts_out = np.zeros((n_vols, n_rois), dtype=np.float32)
        roi_unit_counts = np.zeros(n_rois, dtype=np.int32)
        roi_valid = np.zeros(n_rois, dtype=bool)

        if usable_gray.size > 0:
            roi_unit_counts = np.bincount(usable_rois, minlength=n_rois + 1)[1 : n_rois + 1].astype(np.int32)
            order = np.argsort(usable_rois, kind="mergesort")
            sorted_gray = usable_gray[order]
            sorted_rois = usable_rois[order]
            split_pts = np.flatnonzero(np.diff(sorted_rois)) + 1
            groups_gray = np.split(sorted_gray, split_pts)
            groups_roi = [int(sorted_rois[0])] + [int(sorted_rois[idx]) for idx in split_pts]

            for roi_idx, g_idx in zip(groups_roi, groups_gray):
                roi_mean = np.mean(ts_mat[:, g_idx], axis=1, dtype=np.float64)
                if np.all(np.isfinite(roi_mean)) and float(np.std(roi_mean)) > 1e-8:
                    ts_out[:, roi_idx - 1] = roi_mean.astype(np.float32)
                    roi_valid[roi_idx - 1] = True

        roi_coverage = (
            roi_unit_counts.astype(np.float32) / np.maximum(template_counts.astype(np.float32), 1.0)
        ).astype(np.float32)

        results[tname] = {
            "ts_raw": ts_out,
            "roi_valid": roi_valid,
            "roi_unit_counts": roi_unit_counts,
            "roi_coverage": roi_coverage,
            "tr_seconds": float(tr_s),
            "n_timepoints": int(n_vols),
            "n_dropped_nan_units": n_dropped_nan_units,
            "source_file": str(dtseries_nii),
        }

    return results


def extract_cifti_target(
    dtseries_nii: Path,
    bold_json: Path | None,
    cifti_res: dict[str, Any],
) -> dict[str, Any]:
    """Extract raw ROI mean BOLD time series for a single CIFTI target."""
    return extract_cifti_targets_single_pass(
        dtseries_nii=dtseries_nii,
        bold_json=bold_json,
        cifti_targets=[cifti_res],
    )[str(cifti_res["target_name"])]


def _save_target_npz(
    output_dir: Path,
    session_tag: str,
    sub_id: str,
    ses_id: str,
    target_res: dict[str, Any],
    extracted: dict[str, Any],
) -> Path:
    """Atomically save extracted ROI time series bundle using only non-object dtypes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_npz = output_dir / f"{session_tag}_raw_roi_ts.npz"
    tmp_npz = output_dir / f".{session_tag}.{os.getpid()}.tmp.npz"

    ts_raw = np.asarray(extracted["ts_raw"], dtype=np.float32)
    roi_valid = np.asarray(extracted["roi_valid"], dtype=bool)
    roi_unit_counts = np.asarray(extracted["roi_unit_counts"], dtype=np.int32)
    roi_coverage = np.asarray(extracted["roi_coverage"], dtype=np.float32)

    np.savez_compressed(
        tmp_npz,
        ts_raw=ts_raw,
        roi_valid=roi_valid,
        roi_unit_counts=roi_unit_counts,
        roi_coverage=roi_coverage,
        roi_names=np.asarray(target_res["roi_names"], dtype=str),
        roi_index=np.asarray(target_res["roi_index"], dtype=np.int32),
        tr_seconds=np.float32(extracted["tr_seconds"]),
        n_timepoints=np.int32(extracted["n_timepoints"]),
        n_valid_rois=np.int32(np.sum(roi_valid)),
        space_type=np.array(str(target_res["space_type"]), dtype=str),
        sub_id=np.array(str(sub_id), dtype=str),
        ses_id=np.array(str(ses_id), dtype=str),
        session_tag=np.array(str(session_tag), dtype=str),
        target_name=np.array(str(target_res["target_name"]), dtype=str),
        source_file=np.array(str(extracted["source_file"]), dtype=str),
    )
    os.replace(tmp_npz, out_npz)
    return out_npz


def _make_manifest_row(
    sub_id: str,
    ses_id: str,
    target_name: str,
    status: str,
    n_rois: int,
    npz_path: Path | None = None,
    source_file: str = "",
    n_timepoints: int = 0,
    tr_seconds: float = np.nan,
    n_valid_rois: int = 0,
    min_roi_coverage: float = np.nan,
    median_roi_coverage: float = np.nan,
    n_dropped_nan_units: int = 0,
    error_message: str = "",
) -> dict[str, Any]:
    return {
        "sub_id": sub_id,
        "ses_id": ses_id,
        "session_tag": f"sub-{sub_id}_ses-{ses_id}",
        "target_name": target_name,
        "status": status,
        "n_timepoints": int(n_timepoints),
        "tr_seconds": float(tr_seconds) if np.isfinite(tr_seconds) else np.nan,
        "n_rois": int(n_rois),
        "n_valid_rois": int(n_valid_rois),
        "min_roi_coverage": float(min_roi_coverage) if np.isfinite(min_roi_coverage) else np.nan,
        "median_roi_coverage": float(median_roi_coverage) if np.isfinite(median_roi_coverage) else np.nan,
        "n_dropped_nan_units": int(n_dropped_nan_units),
        "npz_path": str(npz_path) if npz_path is not None else "",
        "source_file": str(source_file),
        "error_message": str(error_message),
    }


def _init_worker(ctx_config: dict[str, Any]) -> None:
    """Initialize process-local atlas resources and resampling cache."""
    global _WORKER_CTX
    resources = prepare_target_resources(
        targets=ctx_config["targets"],
        atlas_cache_dir=Path(ctx_config["atlas_cache_dir"]),
        output_root=Path(ctx_config["output_root"]),
        cifti_dlabel_override=(
            Path(ctx_config["cifti_dlabel_override"])
            if ctx_config.get("cifti_dlabel_override")
            else None
        ),
        destrieux_cifti_lh_override=(
            Path(ctx_config["destrieux_cifti_lh_override"])
            if ctx_config.get("destrieux_cifti_lh_override")
            else None
        ),
        destrieux_cifti_rh_override=(
            Path(ctx_config["destrieux_cifti_rh_override"])
            if ctx_config.get("destrieux_cifti_rh_override")
            else None
        ),
        write_metadata=False,
    )
    _WORKER_CTX = {
        "derivatives_dir": Path(ctx_config["derivatives_dir"]),
        "output_root": Path(ctx_config["output_root"]),
        "targets": list(ctx_config["targets"]),
        "overwrite": bool(ctx_config["overwrite"]),
        "chunk_size": int(ctx_config["chunk_size"]),
        "resources": resources,
        "resample_cache": {},
    }


def _process_one_session(session: tuple[str, str]) -> list[dict[str, Any]]:
    """Process all requested targets for a single (sub_id, ses_id) session."""
    sub_id, ses_id = session
    session_tag = f"sub-{sub_id}_ses-{ses_id}"
    derivatives_dir: Path = _WORKER_CTX["derivatives_dir"]
    output_root: Path = _WORKER_CTX["output_root"]
    targets: list[str] = _WORKER_CTX["targets"]
    overwrite: bool = _WORKER_CTX["overwrite"]
    chunk_size: int = _WORKER_CTX["chunk_size"]
    resources: dict[str, dict[str, Any]] = _WORKER_CTX["resources"]
    resample_cache: dict[tuple[Any, ...], np.ndarray] = _WORKER_CTX["resample_cache"]

    rows: list[dict[str, Any]] = []
    pending_mni: list[dict[str, Any]] = []
    pending_cifti: list[dict[str, Any]] = []

    for target in targets:
        target_res = resources[target]
        out_npz = output_root / target / f"{session_tag}_raw_roi_ts.npz"
        if not overwrite and out_npz.exists():
            try:
                with np.load(out_npz, allow_pickle=False) as d:
                    cov = np.asarray(d["roi_coverage"], dtype=np.float32)
                    rows.append(
                        _make_manifest_row(
                            sub_id=sub_id,
                            ses_id=ses_id,
                            target_name=target,
                            status="skipped_existing",
                            n_rois=int(target_res["n_rois"]),
                            npz_path=out_npz,
                            source_file=str(d["source_file"]) if "source_file" in d else "",
                            n_timepoints=int(d["n_timepoints"]),
                            tr_seconds=float(d["tr_seconds"]),
                            n_valid_rois=int(d["n_valid_rois"]),
                            min_roi_coverage=float(np.min(cov)) if cov.size > 0 else np.nan,
                            median_roi_coverage=float(np.median(cov)) if cov.size > 0 else np.nan,
                        )
                    )
                continue
            except Exception:
                # Corrupted/unreadable existing bundle: fall through and re-extract
                pass

        if target in MNI_TARGET_TO_ATLAS:
            pending_mni.append(target_res)
        else:
            pending_cifti.append(target_res)

    if not pending_mni and not pending_cifti:
        return rows

    func_dir = _find_func_dir(derivatives_dir, session_tag, sub_id, ses_id)
    if func_dir is None:
        for res in pending_mni + pending_cifti:
            rows.append(
                _make_manifest_row(
                    sub_id=sub_id,
                    ses_id=ses_id,
                    target_name=res["target_name"],
                    status="missing_inputs",
                    n_rois=int(res["n_rois"]),
                    error_message=f"func directory not found under {derivatives_dir} for {session_tag}.",
                )
            )
        return rows

    if pending_mni:
        mni_inputs = find_mni_inputs(func_dir)
        if not mni_inputs:
            for res in pending_mni:
                rows.append(
                    _make_manifest_row(
                        sub_id=sub_id,
                        ses_id=ses_id,
                        target_name=res["target_name"],
                        status="missing_inputs",
                        n_rois=int(res["n_rois"]),
                        error_message=f"MNI res-2 preproc_bold not found in {func_dir}.",
                    )
                )
        else:
            try:
                assert mni_inputs["bold_nii"] is not None
                extracted_map = extract_mni_targets_single_pass(
                    bold_nii=mni_inputs["bold_nii"],
                    mask_nii=mni_inputs["mask_nii"],
                    bold_json=mni_inputs["bold_json"],
                    mni_targets=pending_mni,
                    resample_cache=resample_cache,
                    chunk_size=chunk_size,
                )
                for res in pending_mni:
                    tname = res["target_name"]
                    ext = extracted_map[tname]
                    saved_npz = _save_target_npz(
                        output_dir=output_root / tname,
                        session_tag=session_tag,
                        sub_id=sub_id,
                        ses_id=ses_id,
                        target_res=res,
                        extracted=ext,
                    )
                    cov = ext["roi_coverage"]
                    rows.append(
                        _make_manifest_row(
                            sub_id=sub_id,
                            ses_id=ses_id,
                            target_name=tname,
                            status="extracted",
                            n_rois=int(res["n_rois"]),
                            npz_path=saved_npz,
                            source_file=ext["source_file"],
                            n_timepoints=ext["n_timepoints"],
                            tr_seconds=ext["tr_seconds"],
                            n_valid_rois=int(np.sum(ext["roi_valid"])),
                            min_roi_coverage=float(np.min(cov)) if cov.size > 0 else np.nan,
                            median_roi_coverage=float(np.median(cov)) if cov.size > 0 else np.nan,
                            n_dropped_nan_units=int(ext["n_dropped_nan_units"]),
                        )
                    )
            except Exception as exc:
                err_txt = f"{type(exc).__name__}: {exc}"
                for res in pending_mni:
                    rows.append(
                        _make_manifest_row(
                            sub_id=sub_id,
                            ses_id=ses_id,
                            target_name=res["target_name"],
                            status="failed",
                            n_rois=int(res["n_rois"]),
                            source_file=str(mni_inputs.get("bold_nii") or ""),
                            error_message=err_txt,
                        )
                    )

    if pending_cifti:
        cifti_inputs = find_cifti_inputs(func_dir)
        if not cifti_inputs:
            for res in pending_cifti:
                rows.append(
                    _make_manifest_row(
                        sub_id=sub_id,
                        ses_id=ses_id,
                        target_name=res["target_name"],
                        status="missing_inputs",
                        n_rois=int(res["n_rois"]),
                        error_message=f"CIFTI fsLR-91k dtseries.nii not found in {func_dir}.",
                    )
                )
        else:
            try:
                assert cifti_inputs["dtseries_nii"] is not None
                extracted_map = extract_cifti_targets_single_pass(
                    dtseries_nii=cifti_inputs["dtseries_nii"],
                    bold_json=cifti_inputs["bold_json"],
                    cifti_targets=pending_cifti,
                )
                for res in pending_cifti:
                    tname = res["target_name"]
                    ext = extracted_map[tname]
                    saved_npz = _save_target_npz(
                        output_dir=output_root / tname,
                        session_tag=session_tag,
                        sub_id=sub_id,
                        ses_id=ses_id,
                        target_res=res,
                        extracted=ext,
                    )
                    cov = ext["roi_coverage"]
                    rows.append(
                        _make_manifest_row(
                            sub_id=sub_id,
                            ses_id=ses_id,
                            target_name=tname,
                            status="extracted",
                            n_rois=int(res["n_rois"]),
                            npz_path=saved_npz,
                            source_file=ext["source_file"],
                            n_timepoints=ext["n_timepoints"],
                            tr_seconds=ext["tr_seconds"],
                            n_valid_rois=int(np.sum(ext["roi_valid"])),
                            min_roi_coverage=float(np.min(cov)) if cov.size > 0 else np.nan,
                            median_roi_coverage=float(np.median(cov)) if cov.size > 0 else np.nan,
                            n_dropped_nan_units=int(ext["n_dropped_nan_units"]),
                        )
                    )
            except Exception as exc:
                err_txt = f"{type(exc).__name__}: {exc}"
                for res in pending_cifti:
                    rows.append(
                        _make_manifest_row(
                            sub_id=sub_id,
                            ses_id=ses_id,
                            target_name=res["target_name"],
                            status="failed",
                            n_rois=int(res["n_rois"]),
                            source_file=str(cifti_inputs.get("dtseries_nii") or ""),
                            error_message=err_txt,
                        )
                    )

    return rows


def merge_manifests(output_root: Path, targets: list[str]) -> None:
    """Merge per-shard manifest CSVs into <output_root>/<target>/extraction_manifest.csv."""
    for target in targets:
        target_dir = output_root / target
        shard_files = sorted(target_dir.glob("extraction_manifest_shard_*.csv"))
        if not shard_files:
            print(f"[{target}] No shard manifest CSVs found in {target_dir}; skipping merge.")
            continue
        dfs = [pd.read_csv(p, dtype={"sub_id": str, "ses_id": str}) for p in shard_files]
        merged = pd.concat(dfs, ignore_index=True)
        merged = (
            merged.drop_duplicates(subset=["session_tag"], keep="last")
            .sort_values(["sub_id", "ses_id"], kind="mergesort")
            .reset_index(drop=True)
        )
        out_csv = target_dir / "extraction_manifest.csv"
        merged.to_csv(out_csv, index=False)
        counts = merged["status"].value_counts().to_dict()
        print(f"[{target}] Merged {len(shard_files)} shard(s) -> {out_csv} ({len(merged)} rows): {counts}")


def _write_manifests(
    all_rows: list[dict[str, Any]],
    output_root: Path,
    targets: list[str],
    shard_index: int,
    num_shards: int,
) -> None:
    """Write per-target extraction manifests (sharded if num_shards > 1)."""
    df_all = pd.DataFrame(all_rows, columns=MANIFEST_COLUMNS)
    for target in targets:
        target_dir = output_root / target
        target_dir.mkdir(parents=True, exist_ok=True)
        sub_df = df_all[df_all["target_name"] == target].copy()
        if not sub_df.empty:
            sub_df = sub_df.sort_values(["sub_id", "ses_id"], kind="mergesort").reset_index(drop=True)
        fname = (
            f"extraction_manifest_shard_{shard_index:04d}.csv"
            if num_shards > 1
            else "extraction_manifest.csv"
        )
        out_csv = target_dir / fname
        sub_df.to_csv(out_csv, index=False)
        counts = sub_df["status"].value_counts().to_dict() if not sub_df.empty else {}
        print(f"[{target}] Wrote {out_csv} ({len(sub_df)} rows): {counts}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract raw, unfiltered ROI BOLD time series across MNI and CIFTI-91k atlases."
    )
    parser.add_argument(
        "--targets",
        type=str,
        default=",".join(SUPPORTED_TARGETS),
        help=f"Comma-separated list of targets. Default: {','.join(SUPPORTED_TARGETS)}",
    )
    parser.add_argument(
        "--sessions-list",
        type=Path,
        default=DEFAULT_SESSIONS_LIST,
        help="Path to sessions_list.tsv (sub_id<TAB>ses_id).",
    )
    parser.add_argument(
        "--derivatives-dir",
        type=Path,
        default=DEFAULT_DERIVATIVES_DIR,
        help="Root of fMRIPrep derivatives directory on /scratch.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output root directory where <target>/ subdirs are created.",
    )
    parser.add_argument(
        "--atlas-cache-dir",
        type=Path,
        default=DEFAULT_ATLAS_CACHE_DIR,
        help="Local cache directory for MNI and CIFTI atlases.",
    )
    parser.add_argument(
        "--cifti-dlabel-path",
        type=Path,
        default=None,
        help="Optional explicit path to Schaefer2018_200Parcels_7Networks_order.dlabel.nii.",
    )
    parser.add_argument(
        "--destrieux-cifti-lh-label-gii",
        type=Path,
        default=None,
        help="Optional explicit path to fsLR-32k left-hemisphere Destrieux .label.gii.",
    )
    parser.add_argument(
        "--destrieux-cifti-rh-label-gii",
        type=Path,
        default=None,
        help="Optional explicit path to fsLR-32k right-hemisphere Destrieux .label.gii.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(16, os.cpu_count() or 1),
        help="Number of parallel worker processes.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=128,
        help="Temporal chunk size for MNI 4D NIfTI reads.",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=1,
        help="1-based shard index for Slurm array parallelism (1..num-shards).",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of shards.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="If > 0, process only the first N sessions in the selected shard (for pilot testing).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract and overwrite existing *_raw_roi_ts.npz files.",
    )
    parser.add_argument(
        "--prepare-atlas-only",
        action="store_true",
        help="Download/build MNI and CIFTI atlas caches and ROI metadata TSVs, then exit.",
    )
    parser.add_argument(
        "--merge-manifests",
        action="store_true",
        help="Merge extraction_manifest_shard_*.csv into extraction_manifest.csv for each target and exit.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    targets = _parse_targets(args.targets)

    if args.merge_manifests:
        merge_manifests(args.output_root, targets)
        return 0

    t0 = time.perf_counter()
    resources = prepare_target_resources(
        targets=targets,
        atlas_cache_dir=args.atlas_cache_dir,
        output_root=args.output_root,
        cifti_dlabel_override=args.cifti_dlabel_path,
        destrieux_cifti_lh_override=args.destrieux_cifti_lh_label_gii,
        destrieux_cifti_rh_override=args.destrieux_cifti_rh_label_gii,
    )
    for tname, res in resources.items():
        print(f"Prepared atlas [{tname}]: {res['n_rois']} ROIs ({res['space_type']})")

    if args.prepare_atlas_only:
        print("Atlas preparation complete (--prepare-atlas-only).")
        return 0

    mod09 = _load_module_09()
    all_sessions = mod09.load_sessions_list(args.sessions_list)
    shard_sessions = mod09.select_shard(all_sessions, args.shard_index, args.num_shards)
    if args.limit > 0:
        shard_sessions = shard_sessions[: args.limit]

    print(
        f"Starting raw ROI extraction: shard {args.shard_index}/{args.num_shards}, "
        f"{len(shard_sessions)} sessions, targets={targets}, workers={args.workers}"
    )

    ctx_config: dict[str, Any] = {
        "derivatives_dir": str(args.derivatives_dir),
        "output_root": str(args.output_root),
        "atlas_cache_dir": str(args.atlas_cache_dir),
        "cifti_dlabel_override": str(args.cifti_dlabel_path) if args.cifti_dlabel_path else None,
        "destrieux_cifti_lh_override": (
            str(args.destrieux_cifti_lh_label_gii) if args.destrieux_cifti_lh_label_gii else None
        ),
        "destrieux_cifti_rh_override": (
            str(args.destrieux_cifti_rh_label_gii) if args.destrieux_cifti_rh_label_gii else None
        ),
        "targets": targets,
        "overwrite": bool(args.overwrite),
        "chunk_size": int(args.chunk_size),
    }

    all_rows: list[dict[str, Any]] = []
    if args.workers <= 1 or len(shard_sessions) <= 1:
        _init_worker(ctx_config)
        for idx, sess in enumerate(shard_sessions, start=1):
            all_rows.extend(_process_one_session(sess))
            if idx % 100 == 0 or idx == len(shard_sessions):
                elapsed = time.perf_counter() - t0
                print(f"  Progress: {idx}/{len(shard_sessions)} sessions ({elapsed:.1f}s)")
    else:
        import multiprocessing as mp

        mp_ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=int(args.workers),
            mp_context=mp_ctx,
            initializer=_init_worker,
            initargs=(ctx_config,),
        ) as executor:
            futures = {executor.submit(_process_one_session, sess): sess for sess in shard_sessions}
            completed = 0
            for fut in as_completed(futures):
                completed += 1
                try:
                    all_rows.extend(fut.result())
                except Exception as exc:
                    sub_id, ses_id = futures[fut]
                    tb = traceback.format_exc(limit=3)
                    for tname in targets:
                        all_rows.append(
                            _make_manifest_row(
                                sub_id=sub_id,
                                ses_id=ses_id,
                                target_name=tname,
                                status="failed",
                                n_rois=int(resources[tname]["n_rois"]),
                                error_message=f"Worker exception {type(exc).__name__}: {exc} | {tb}",
                            )
                        )
                if completed % 100 == 0 or completed == len(shard_sessions):
                    elapsed = time.perf_counter() - t0
                    print(f"  Progress: {completed}/{len(shard_sessions)} sessions ({elapsed:.1f}s)")

    _write_manifests(
        all_rows=all_rows,
        output_root=args.output_root,
        targets=targets,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )
    elapsed_total = time.perf_counter() - t0
    print(f"Done in {elapsed_total:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
