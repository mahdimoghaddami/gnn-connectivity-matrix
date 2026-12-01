#!/usr/bin/env python3
"""
Extract Segmentation-Based Total Intracranial Volume (`sbTIV`) per visit from raw
BIDS T1w MRI scans using FreeSurfer SAMSEG (`run_samseg` + `sbtiv`) on Matilda HPC.

Why this script is needed
-------------------------
Standard `recon-all` in FreeSurfer 7.3.2 estimates `eTIV` from the determinant of
a linear `talairach_avi` registration (`talairach.xfm`), which can fail or drift
substantially across scanners (especially Philips ADNI2 vs. Siemens ADNI3) and
produce physically impossible ratios (`BrainSegVol > eTIV`). SAMSEG `sbTIV`
computes intracranial volume directly from a full-head probabilistic segmentation
(brain + ventricles + sulcal CSF) without relying on `talairach_avi`, making it
ideal as a time-invariant first-visit normalizer (`sbTIV_{p,1}`) and QC signal.

Per-session outputs (`<output-dir>/`, default `extracted_freesurfer_stats/samseg_sbtiv`)
---------------------------------------------------------------------------------------
- `stats/<session_tag>/sbtiv.stats` and `stats/<session_tag>/samseg.stats`
  (heavy `.mgz` segmentations are written only to node-local temp space and deleted)
  (also synced into `extracted_freesurfer_stats/<session_tag>/stats/` if present)
- `samseg_sbtiv_manifest.csv` (or `samseg_sbtiv_manifest_shard_XXXX.csv` per shard)

Recommended Matilda HPC Workflow
--------------------------------
1. Check whether `fmriprep-25.2.7.sif` includes SAMSEG (or pull FreeSurfer 8.2.0 / 7.4.1):
   cd /projects/adresearch/moghaddami/gnn-connectivity-matrix
   module load Singularity/3.9.6
   uv run src/gnn_connectivity_matrix/10c-extract-samseg-sbtiv.py --check-container

   # If `fmriprep-25.2.7.sif` stripped SAMSEG, pull FreeSurfer 8.2.0 once onto /scratch:
   export SINGULARITY_CACHEDIR="/scratch/users/moghaddami/fmriprep-output/.singularity_cache"
   singularity pull /scratch/users/moghaddami/fmriprep-output/freesurfer-8.2.0.sif docker://freesurfer/freesurfer:8.2.0
   uv run src/gnn_connectivity_matrix/10c-extract-samseg-sbtiv.py --check-container

2. Pilot test on 2 sessions:
   uv run src/gnn_connectivity_matrix/10c-extract-samseg-sbtiv.py --limit 2 --workers 2 --samseg-threads 4

3. Submit full 3,218-session Slurm array (32 shards x 16 CPUs = 4 parallel scans/shard):
   mkdir -p slurm_logs
   sed -i 's/\r$//' scripts/extract-samseg-sbtiv.sh
   chmod +x scripts/extract-samseg-sbtiv.sh
   sbatch scripts/extract-samseg-sbtiv.sh

4. After Slurm completes, merge shard manifests and archive lightweight stats (~20 MB):
   uv run src/gnn_connectivity_matrix/10c-extract-samseg-sbtiv.py --merge-manifests
   tar -cf extracted_freesurfer_samseg_sbtiv.tar extracted_freesurfer_stats/samseg_sbtiv/
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
import time
from typing import Any


for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
):
    os.environ.setdefault(_env_var, "1")


DEFAULT_REPO_DIR = Path(__file__).resolve().parents[2]
DEFAULT_SESSIONS_LIST = DEFAULT_REPO_DIR / "sessions_list.tsv"
DEFAULT_BIDS_DIR = Path("/scratch/users/moghaddami/fmriprep-ready")
DEFAULT_STATS_BACKUP_DIR = DEFAULT_REPO_DIR / "extracted_freesurfer_stats"
DEFAULT_OUTPUT_DIR = DEFAULT_REPO_DIR / "extracted_freesurfer_stats" / "samseg_sbtiv"
DEFAULT_FS_LICENSE = DEFAULT_REPO_DIR / "freesurfer_license.txt"

DEFAULT_SIF_CANDIDATES: tuple[Path, ...] = (
    Path("/scratch/users/moghaddami/fmriprep-output/freesurfer-8.2.0.sif"),
    Path("/scratch/users/moghaddami/fmriprep-output/freesurfer-7.4.1.sif"),
    Path("/scratch/users/moghaddami/fmriprep-output/freesurfer-7.3.2.sif"),
    Path("/scratch/users/moghaddami/fmriprep-output/fmriprep-25.2.7.sif"),
)

SBTIV_MIN_MM3 = 500_000.0
SBTIV_MAX_MM3 = 3_500_000.0

MANIFEST_COLUMNS: tuple[str, ...] = (
    "session_tag",
    "BIDS_Subject",
    "BIDS_Session",
    "status",
    "sbTIV_mm3",
    "elapsed_s",
    "t1w_path",
    "sbtiv_stats_path",
    "samseg_stats_path",
    "error_message",
)

CHECK_SAMSEG_SHELL = r"""
set -euo pipefail
RUN_SAMSEG_BIN="$(command -v run_samseg 2>/dev/null || true)"
if [ -z "${RUN_SAMSEG_BIN}" ] && [ -n "${FREESURFER_HOME:-}" ] && [ -x "${FREESURFER_HOME}/bin/run_samseg" ]; then
  RUN_SAMSEG_BIN="${FREESURFER_HOME}/bin/run_samseg"
fi
if [ -z "${RUN_SAMSEG_BIN}" ] && [ -x "/opt/freesurfer/bin/run_samseg" ]; then
  RUN_SAMSEG_BIN="/opt/freesurfer/bin/run_samseg"
fi
if [ -z "${RUN_SAMSEG_BIN}" ]; then
  echo "MISSING_BIN: run_samseg not found" >&2
  exit 12
fi
FS_HOME="${FREESURFER_HOME:-$(cd "$(dirname "${RUN_SAMSEG_BIN}")/.." && pwd)}"
if [ ! -d "${FS_HOME}/average/samseg" ]; then
  echo "MISSING_ATLAS: ${FS_HOME}/average/samseg not found" >&2
  exit 13
fi
echo "OK: run_samseg=${RUN_SAMSEG_BIN} | atlas=${FS_HOME}/average/samseg"
"""

SAMSEG_RUN_SHELL = r"""
set -euo pipefail
RUN_SAMSEG_BIN="$(command -v run_samseg 2>/dev/null || true)"
if [ -z "${RUN_SAMSEG_BIN}" ] && [ -n "${FREESURFER_HOME:-}" ] && [ -x "${FREESURFER_HOME}/bin/run_samseg" ]; then
  RUN_SAMSEG_BIN="${FREESURFER_HOME}/bin/run_samseg"
fi
if [ -z "${RUN_SAMSEG_BIN}" ] && [ -x "/opt/freesurfer/bin/run_samseg" ]; then
  RUN_SAMSEG_BIN="/opt/freesurfer/bin/run_samseg"
fi
if [ -z "${RUN_SAMSEG_BIN}" ]; then
  echo "run_samseg binary not found inside environment" >&2
  exit 12
fi

export FREESURFER_HOME="${FREESURFER_HOME:-$(cd "$(dirname "${RUN_SAMSEG_BIN}")/.." && pwd)}"
export FS_LICENSE="${FS_LICENSE_PATH}"
export OMP_NUM_THREADS="${SAMSEG_THREADS}"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="${SAMSEG_THREADS}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "${SAMSEG_OUT_DIR}"

"${FREESURFER_HOME}/bin/run_samseg" \
  --input "${T1W_IN}" \
  --output "${SAMSEG_OUT_DIR}" \
  --threads "${SAMSEG_THREADS}" \
  > /dev/null

if [ ! -s "${SAMSEG_OUT_DIR}/sbtiv.stats" ] && [ -x "${FREESURFER_HOME}/bin/sbtiv" ]; then
  "${FREESURFER_HOME}/bin/sbtiv" -i "${SAMSEG_OUT_DIR}/samseg.stats" -o "${SAMSEG_OUT_DIR}/sbtiv.stats" > /dev/null 2>&1 \
    || "${FREESURFER_HOME}/bin/sbtiv" "${SAMSEG_OUT_DIR}/samseg.stats" -o "${SAMSEG_OUT_DIR}/sbtiv.stats" > /dev/null
fi
"""

_WORKER_STATE: dict[str, Any] = {}


def load_sessions_list(sessions_path: Path) -> list[tuple[str, str]]:
    """Read whitespace/tab-delimited (subject, session) pairs from sessions_list.tsv."""
    sessions: list[tuple[str, str]] = []
    with sessions_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) < 2:
                continue
            sub_id = parts[0].removeprefix("sub-")
            ses_id = parts[1].removeprefix("ses-")
            if sub_id.lower() in {"subject", "sub", "participant_id"}:
                continue
            sessions.append((sub_id, ses_id))
    return sessions


def select_shard(
    sessions: list[tuple[str, str]],
    shard_index: int,
    num_shards: int,
) -> list[tuple[str, str]]:
    """Return 1-indexed shard slice of sessions using round-robin striping for load balance."""
    if num_shards < 1:
        raise ValueError("--num-shards must be >= 1.")
    if not (1 <= shard_index <= num_shards):
        raise ValueError(f"--shard-index must be between 1 and {num_shards}, got {shard_index}.")
    return [ses for idx, ses in enumerate(sessions) if (idx % num_shards) == (shard_index - 1)]


def find_session_t1w(bids_dir: Path, sub_id: str, ses_id: str) -> Path | None:
    """Locate the BIDS T1w NIfTI file for a (sub_id, ses_id) session."""
    anat_dir = bids_dir / f"sub-{sub_id}" / f"ses-{ses_id}" / "anat"
    if not anat_dir.is_dir():
        return None
    matches = sorted(anat_dir.glob("*_T1w.nii.gz")) + sorted(anat_dir.glob("*_T1w.nii"))
    return matches[0] if matches else None


def resolve_sif_image(explicit_sif: Path | None) -> Path:
    """Select an explicit Singularity `.sif` path or the first existing candidate."""
    if explicit_sif is not None:
        return explicit_sif
    for candidate in DEFAULT_SIF_CANDIDATES:
        if candidate.is_file():
            return candidate
    return DEFAULT_SIF_CANDIDATES[0]


def detect_execution_backend(
    sif_image: Path,
    fs_license: Path,
    prefer_backend: str = "auto",
) -> tuple[str, str | None]:
    """Detect native FreeSurfer `run_samseg` vs Singularity/Apptainer container."""
    fs_home = Path(os.environ.get("FREESURFER_HOME", "/opt/freesurfer"))
    has_native = (fs_home / "bin" / "run_samseg").is_file() or (
        shutil.which("run_samseg") is not None
    )

    if prefer_backend in ("auto", "native") and has_native:
        return "native", None
    if prefer_backend == "native":
        raise RuntimeError(
            "Requested --backend=native, but FreeSurfer `run_samseg` was not found in "
            "$FREESURFER_HOME/bin or PATH."
        )

    container_bin = shutil.which("singularity") or shutil.which("apptainer")
    if container_bin is None:
        raise RuntimeError(
            "Neither native `run_samseg` nor `singularity`/`apptainer` were found on PATH. "
            "On Matilda HPC, run `module load Singularity/3.9.6` before launching."
        )
    if not sif_image.is_file():
        checked = ", ".join(str(p) for p in DEFAULT_SIF_CANDIDATES)
        raise FileNotFoundError(
            f"Singularity image not found: {sif_image} (checked candidates: {checked})"
        )
    if not fs_license.is_file():
        raise FileNotFoundError(f"FreeSurfer license file not found: {fs_license}")

    return "container", container_bin


def check_samseg_available(
    backend: str,
    container_bin: str | None,
    sif_image: Path,
) -> str:
    """Verify `run_samseg` and `$FREESURFER_HOME/average/samseg` exist in the runtime."""
    if backend == "native":
        proc = subprocess.run(["bash", "-c", CHECK_SAMSEG_SHELL], capture_output=True, text=True)
    else:
        assert container_bin is not None
        cmd = [
            container_bin,
            "exec",
            "--cleanenv",
            str(sif_image.resolve()),
            "bash",
            "-c",
            CHECK_SAMSEG_SHELL,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"SAMSEG preflight check failed for '{sif_image}' ({detail}).\n"
            "Note: fMRIPrep containers often exclude `$FREESURFER_HOME/average/samseg` or `run_samseg` "
            "to save space. Pull an official FreeSurfer image once on the Matilda login node:\n"
            "  export SINGULARITY_CACHEDIR=/scratch/users/moghaddami/fmriprep-output/.singularity_cache\n"
            "  singularity pull /scratch/users/moghaddami/fmriprep-output/freesurfer-8.2.0.sif "
            "docker://freesurfer/freesurfer:8.2.0"
        )
    return proc.stdout.strip()


def run_samseg_session(
    t1w_path: Path,
    tmp_out_dir: Path,
    samseg_threads: int,
    backend: str,
    container_bin: str | None,
    sif_image: Path,
    fs_license: Path,
) -> None:
    """Execute `run_samseg` (+ `sbtiv` if needed) on one T1w NIfTI into `tmp_out_dir`."""
    tmp_out_dir.mkdir(parents=True, exist_ok=True)

    if backend == "native":
        env = os.environ.copy()
        env.update(
            {
                "FS_LICENSE_PATH": str(fs_license.resolve()),
                "T1W_IN": str(t1w_path.resolve()),
                "SAMSEG_OUT_DIR": str(tmp_out_dir.resolve()),
                "SAMSEG_THREADS": str(samseg_threads),
            }
        )
        proc = subprocess.run(["bash", "-c", SAMSEG_RUN_SHELL], env=env, capture_output=True, text=True)
    else:
        assert container_bin is not None
        t1w_resolved = t1w_path.resolve()
        cmd = [
            container_bin,
            "exec",
            "--cleanenv",
            "-B",
            f"{t1w_resolved.parent}:/mnt/in:ro",
            "-B",
            f"{tmp_out_dir.resolve()}:/mnt/out",
            "-B",
            f"{fs_license.resolve()}:/mnt/license.txt:ro",
            "--env",
            "FS_LICENSE_PATH=/mnt/license.txt",
            "--env",
            f"T1W_IN=/mnt/in/{t1w_resolved.name}",
            "--env",
            "SAMSEG_OUT_DIR=/mnt/out",
            "--env",
            f"SAMSEG_THREADS={samseg_threads}",
            str(sif_image.resolve()),
            "bash",
            "-c",
            SAMSEG_RUN_SHELL,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
        raise RuntimeError(f"run_samseg exited with {proc.returncode}: {err_tail}")


def _extract_measure_mm3(stats_path: Path) -> float | None:
    """Parse a FreeSurfer `# Measure ... <value>, mm^3` intracranial volume line."""
    if not stats_path.is_file() or stats_path.stat().st_size == 0:
        return None

    target_keys = ("intra_cranial", "intra-cranial", "sbtiv", "totalintracranial")
    with stats_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line.startswith("# Measure "):
                continue
            low = line.lower()
            if not any(k in low for k in target_keys):
                continue

            parts = [p.strip() for p in line[len("# Measure ") :].split(",")]
            # Prefer field immediately preceding 'mm^3' if present (handles both 3-part and 5-part lines)
            for idx, part in enumerate(parts):
                if part.lower().startswith("mm") and idx > 0:
                    try:
                        val = float(parts[idx - 1])
                        if math.isfinite(val):
                            return val
                    except ValueError:
                        pass

            # Fallback: scan right-to-left for a finite numeric field
            for part in reversed(parts):
                try:
                    val = float(part)
                    if math.isfinite(val):
                        return val
                except ValueError:
                    continue
    return None


def parse_sbtiv_mm3(sbtiv_stats_path: Path, samseg_stats_path: Path | None = None) -> float:
    """Parse `sbTIV` in mm^3 from `sbtiv.stats` (or `samseg.stats` fallback) and validate range."""
    val = _extract_measure_mm3(sbtiv_stats_path)
    if val is None and samseg_stats_path is not None:
        val = _extract_measure_mm3(samseg_stats_path)
    if val is None:
        raise ValueError(
            f"Could not find intracranial volume '# Measure' line in {sbtiv_stats_path.name}"
        )
    if not (SBTIV_MIN_MM3 <= val <= SBTIV_MAX_MM3):
        raise ValueError(
            f"Implausible sbTIV={val:.2f} mm^3 (expected [{SBTIV_MIN_MM3:.0f}, {SBTIV_MAX_MM3:.0f}])"
        )
    return val


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _init_worker(
    bids_dir: str,
    stats_backup_dir: str | None,
    output_dir: str,
    sif_image: str,
    fs_license: str,
    backend: str,
    container_bin: str | None,
    tmp_dir: str | None,
    samseg_threads: int,
    sync_backup_stats: bool,
    overwrite: bool,
) -> None:
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "bids_dir": Path(bids_dir),
            "stats_backup_dir": Path(stats_backup_dir) if stats_backup_dir else None,
            "output_dir": Path(output_dir),
            "sif_image": Path(sif_image),
            "fs_license": Path(fs_license),
            "backend": backend,
            "container_bin": container_bin,
            "tmp_dir": Path(tmp_dir) if tmp_dir else None,
            "samseg_threads": samseg_threads,
            "sync_backup_stats": sync_backup_stats,
            "overwrite": overwrite,
        }
    )


def process_single_session(sub_id: str, ses_id: str) -> dict[str, Any]:
    """Run SAMSEG `sbTIV` extraction for one (sub_id, ses_id) session."""
    t0 = time.monotonic()
    session_tag = f"sub-{sub_id}_ses-{ses_id}"
    output_dir: Path = _WORKER_STATE["output_dir"]
    stats_backup_dir: Path | None = _WORKER_STATE["stats_backup_dir"]
    out_session_dir = output_dir / "stats" / session_tag

    sbtiv_out = out_session_dir / "sbtiv.stats"
    samseg_out = out_session_dir / "samseg.stats"
    t1w_path = find_session_t1w(_WORKER_STATE["bids_dir"], sub_id, ses_id)

    rec: dict[str, Any] = {
        "session_tag": session_tag,
        "BIDS_Subject": f"sub-{sub_id}",
        "BIDS_Session": f"ses-{ses_id}",
        "status": "error",
        "sbTIV_mm3": "",
        "elapsed_s": 0.0,
        "t1w_path": str(t1w_path) if t1w_path else "",
        "sbtiv_stats_path": str(sbtiv_out),
        "samseg_stats_path": str(samseg_out),
        "error_message": "",
    }

    if not _WORKER_STATE["overwrite"] and sbtiv_out.is_file() and samseg_out.is_file():
        try:
            sbtiv_val = parse_sbtiv_mm3(sbtiv_out, samseg_out)
            rec.update(
                status="skipped_existing",
                sbTIV_mm3=round(sbtiv_val, 3),
                elapsed_s=round(time.monotonic() - t0, 2),
            )
            return rec
        except Exception:
            pass

    if t1w_path is None or not t1w_path.is_file():
        rec["status"] = "missing_t1w"
        rec["error_message"] = (
            f"T1w NIfTI not found under {_WORKER_STATE['bids_dir'] / f'sub-{sub_id}' / f'ses-{ses_id}' / 'anat'}."
        )
        rec["elapsed_s"] = round(time.monotonic() - t0, 2)
        return rec

    tmp_base: Path | None = _WORKER_STATE["tmp_dir"]
    if tmp_base is None:
        for env_tmp in ("SLURM_TMPDIR", "TMPDIR"):
            env_val = os.environ.get(env_tmp)
            if env_val and Path(env_val).is_dir():
                tmp_base = Path(env_val)
                break

    tmp_root: Path | None = None
    try:
        if tmp_base is not None:
            tmp_base.mkdir(parents=True, exist_ok=True)
        tmp_root = Path(
            tempfile.mkdtemp(
                prefix=f"samseg_{session_tag}_",
                dir=str(tmp_base) if tmp_base is not None else None,
            )
        )
        run_samseg_session(
            t1w_path=t1w_path,
            tmp_out_dir=tmp_root,
            samseg_threads=_WORKER_STATE["samseg_threads"],
            backend=_WORKER_STATE["backend"],
            container_bin=_WORKER_STATE["container_bin"],
            sif_image=_WORKER_STATE["sif_image"],
            fs_license=_WORKER_STATE["fs_license"],
        )

        gen_sbtiv = tmp_root / "sbtiv.stats"
        gen_samseg = tmp_root / "samseg.stats"
        if not gen_samseg.is_file():
            raise FileNotFoundError(f"samseg.stats not created by run_samseg for {session_tag}.")
        if not gen_sbtiv.is_file():
            raise FileNotFoundError(f"sbtiv.stats not created for {session_tag}.")

        sbtiv_val = parse_sbtiv_mm3(gen_sbtiv, gen_samseg)

        _copy_atomic(gen_sbtiv, sbtiv_out)
        _copy_atomic(gen_samseg, samseg_out)

        if _WORKER_STATE["sync_backup_stats"] and stats_backup_dir is not None:
            backup_stats_subdir = stats_backup_dir / session_tag / "stats"
            if backup_stats_subdir.is_dir():
                for src_file, dest_name in ((gen_sbtiv, "sbtiv.stats"), (gen_samseg, "samseg.stats")):
                    dest_backup = backup_stats_subdir / dest_name
                    if dest_backup.resolve() != (out_session_dir / dest_name).resolve():
                        _copy_atomic(src_file, dest_backup)

        rec.update(
            status="completed",
            sbTIV_mm3=round(sbtiv_val, 3),
            elapsed_s=round(time.monotonic() - t0, 2),
        )
    except Exception as exc:
        rec["status"] = "failed"
        rec["error_message"] = f"{type(exc).__name__}: {exc}"
        rec["elapsed_s"] = round(time.monotonic() - t0, 2)
    finally:
        if tmp_root is not None:
            shutil.rmtree(tmp_root, ignore_errors=True)

    return rec


def merge_shard_manifests(output_dir: Path) -> Path:
    """Merge `samseg_sbtiv_manifest_shard_*.csv` into `samseg_sbtiv_manifest.csv`."""
    shard_paths = sorted(output_dir.glob("samseg_sbtiv_manifest_shard_*.csv"))
    if not shard_paths:
        raise FileNotFoundError(f"No shard manifest CSVs found in {output_dir}")

    status_rank = {
        "completed": 3,
        "skipped_existing": 2,
        "missing_t1w": 1,
        "failed": 0,
        "error": 0,
    }
    by_tag: dict[str, dict[str, str]] = {}

    for shard_csv in shard_paths:
        with shard_csv.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                tag = row["session_tag"]
                prev = by_tag.get(tag)
                if prev is None or status_rank.get(row.get("status", ""), 0) >= status_rank.get(
                    prev.get("status", ""), 0
                ):
                    by_tag[tag] = row

    merged_rows = [by_tag[k] for k in sorted(by_tag)]
    merged_path = output_dir / "samseg_sbtiv_manifest.csv"
    tmp_path = output_dir / f".samseg_sbtiv_manifest.{os.getpid()}.tmp.csv"
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        writer.writerows(merged_rows)
    os.replace(tmp_path, merged_path)

    status_counts: dict[str, int] = {}
    sbtivs: list[float] = []
    for row in merged_rows:
        st = row.get("status", "unknown")
        status_counts[st] = status_counts.get(st, 0) + 1
        raw_val = row.get("sbTIV_mm3", "")
        if raw_val:
            try:
                sbtivs.append(float(raw_val))
            except ValueError:
                pass

    print(f"Merged {len(shard_paths)} shard manifests ({len(merged_rows)} unique sessions) -> {merged_path}")
    print(f"Status counts: {status_counts}")
    if sbtivs:
        print(
            f"sbTIV_mm3 summary (n={len(sbtivs)}): "
            f"min={min(sbtivs):,.1f}, median={statistics.median(sbtivs):,.1f}, "
            f"mean={statistics.mean(sbtivs):,.1f}, max={max(sbtivs):,.1f}"
        )
    return merged_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract SAMSEG sbTIV per visit from BIDS T1w scans on Matilda HPC."
    )
    parser.add_argument(
        "--sessions-list",
        type=Path,
        default=DEFAULT_SESSIONS_LIST,
        help="Path to sessions_list.tsv containing (sub, ses) pairs.",
    )
    parser.add_argument(
        "--bids-dir",
        type=Path,
        default=DEFAULT_BIDS_DIR,
        help="Path to BIDS input dataset containing sub-*/ses-*/anat/*_T1w.nii.gz.",
    )
    parser.add_argument(
        "--stats-backup-dir",
        type=Path,
        default=DEFAULT_STATS_BACKUP_DIR,
        help="Optional backup stats root (`sub-*_ses-*/stats/`) to sync generated files into.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory (defaults to <repo>/extracted_freesurfer_stats/samseg_sbtiv).",
    )
    parser.add_argument(
        "--sif-image",
        type=Path,
        default=None,
        help="Path to Singularity `.sif` containing FreeSurfer SAMSEG (auto-detects 8.2.0 / 7.4.1 / 7.3.2 / fMRIPrep).",
    )
    parser.add_argument(
        "--fs-license",
        type=Path,
        default=DEFAULT_FS_LICENSE,
        help="Path to FreeSurfer license file.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "native", "container"),
        default="auto",
        help="Execution backend for `run_samseg` (default: auto).",
    )
    parser.add_argument(
        "--tmp-dir",
        type=Path,
        default=None,
        help="Temporary directory for SAMSEG intermediates (defaults to $SLURM_TMPDIR, $TMPDIR, or /tmp).",
    )
    parser.add_argument(
        "--no-sync-backup-stats",
        action="store_true",
        help="Do not copy `sbtiv.stats`/`samseg.stats` into --stats-backup-dir/<session>/stats/.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent session workers (default: 4).",
    )
    parser.add_argument(
        "--samseg-threads",
        type=int,
        default=4,
        help="CPU threads passed to each `run_samseg --threads` process (default: 4).",
    )
    parser.add_argument("--shard-index", type=int, default=1, help="1-indexed Slurm array shard ID.")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of Slurm shards.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of sessions to process (for pilot testing).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run `run_samseg` and overwrite existing `sbtiv.stats` / `samseg.stats`.",
    )
    parser.add_argument(
        "--check-container",
        action="store_true",
        help="Verify `run_samseg` and `$FREESURFER_HOME/average/samseg` exist in the runtime and exit.",
    )
    parser.add_argument(
        "--merge-manifests",
        action="store_true",
        help="Merge `samseg_sbtiv_manifest_shard_*.csv` in --output-dir into `samseg_sbtiv_manifest.csv`.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.merge_manifests:
        merge_shard_manifests(args.output_dir)
        return

    sif_image = resolve_sif_image(args.sif_image)
    backend, container_bin = detect_execution_backend(
        sif_image=sif_image,
        fs_license=args.fs_license,
        prefer_backend=args.backend,
    )
    preflight_info = check_samseg_available(
        backend=backend,
        container_bin=container_bin,
        sif_image=sif_image,
    )
    print(f"Backend: {backend} | Container: {sif_image} | {preflight_info}")

    if args.check_container:
        return

    if not args.bids_dir.is_dir():
        raise FileNotFoundError(f"BIDS input directory not found: {args.bids_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_sessions = load_sessions_list(args.sessions_list)
    shard_sessions = select_shard(all_sessions, args.shard_index, args.num_shards)
    if args.limit is not None:
        shard_sessions = shard_sessions[: args.limit]

    print(
        f"Processing {len(shard_sessions)} sessions "
        f"(shard {args.shard_index}/{args.num_shards}, workers={args.workers}, "
        f"samseg_threads={args.samseg_threads}) -> {args.output_dir}"
    )

    init_args = (
        str(args.bids_dir),
        str(args.stats_backup_dir) if args.stats_backup_dir else None,
        str(args.output_dir),
        str(sif_image),
        str(args.fs_license),
        backend,
        container_bin,
        str(args.tmp_dir) if args.tmp_dir else None,
        args.samseg_threads,
        not args.no_sync_backup_stats,
        args.overwrite,
    )

    results: list[dict[str, Any]] = []
    t_start = time.monotonic()

    if args.workers <= 1:
        _init_worker(*init_args)
        for idx, (sub_id, ses_id) in enumerate(shard_sessions, start=1):
            rec = process_single_session(sub_id, ses_id)
            results.append(rec)
            if idx % 10 == 0 or idx == len(shard_sessions) or rec["status"] == "failed":
                err_suffix = f" | {rec['error_message'][:160]}" if rec["error_message"] else ""
                print(
                    f"[{idx}/{len(shard_sessions)}] {rec['session_tag']} -> {rec['status']} "
                    f"(sbTIV={rec['sbTIV_mm3']}, {rec['elapsed_s']:.1f}s){err_suffix}",
                    flush=True,
                )
    else:
        mp_ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp_ctx,
            initializer=_init_worker,
            initargs=init_args,
        ) as executor:
            futures = {
                executor.submit(process_single_session, sub_id, ses_id): (sub_id, ses_id)
                for sub_id, ses_id in shard_sessions
            }
            for idx, fut in enumerate(as_completed(futures), start=1):
                rec = fut.result()
                results.append(rec)
                if idx % 10 == 0 or idx == len(shard_sessions) or rec["status"] == "failed":
                    err_suffix = f" | {rec['error_message'][:160]}" if rec["error_message"] else ""
                    print(
                        f"[{idx}/{len(shard_sessions)}] {rec['session_tag']} -> {rec['status']} "
                        f"(sbTIV={rec['sbTIV_mm3']}, {rec['elapsed_s']:.1f}s){err_suffix}",
                        flush=True,
                    )

    results.sort(key=lambda r: r["session_tag"])
    manifest_name = (
        f"samseg_sbtiv_manifest_shard_{args.shard_index:04d}.csv"
        if args.num_shards > 1
        else "samseg_sbtiv_manifest.csv"
    )
    manifest_path = args.output_dir / manifest_name
    if results:
        with manifest_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(MANIFEST_COLUMNS))
            writer.writeheader()
            writer.writerows(results)

    status_counts: dict[str, int] = {}
    for rec in results:
        status_counts[rec["status"]] = status_counts.get(rec["status"], 0) + 1

    print(
        f"Done in {time.monotonic() - t_start:.1f}s | Status counts: {status_counts} | "
        f"Manifest: {manifest_path}"
    )


if __name__ == "__main__":
    main()
