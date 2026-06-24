#!/usr/bin/env python3
"""
Batch Aorta Phenotype Processing
=================================

Two modes:
    python compute_phenotypes.py process --chunk-id 0 --n-chunks 100
    python compute_phenotypes.py merge
"""

import argparse
import gc
import glob
import logging
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Config (defaults; override on the CLI with --excel / --output-dir) ──
EXCEL_PATH = "manifest.xlsx"
OUTPUT_DIR = "./aorta_phenotypes"

MESH_SMOOTH_ITERATIONS = 250
MESH_STEP_SIZE = 2
CLOSING_RADIUS = 2
N_CENTERLINE_POINTS = 200


def load_manifest(manifest_path: str = EXCEL_PATH,
                  template_col: str = None,
                  template_values: list = None) -> pd.DataFrame:
    logger.info("Loading manifest: %s", manifest_path)
    if str(manifest_path).lower().endswith(".csv"):
        df = pd.read_csv(manifest_path)
    else:
        df = pd.read_excel(manifest_path)
    logger.info("  Total rows: %d", len(df))

    # Optional generic row filter: keep rows where <template_col> is one of
    # <template_values> (e.g. restrict to a scan type). Skipped if not provided.
    if template_col and template_values:
        df = df[df[template_col].isin(template_values)].copy()
        logger.info("  After %s filter %s: %d rows", template_col, template_values, len(df))

    df = df.dropna(subset=["NIFTI_File"])
    logger.info("  With NIFTI paths: %d", len(df))

    if "subject_id" in df.columns:
        df = df.sort_values("subject_id")
    return df.reset_index(drop=True)


def process_single_row(row: pd.Series) -> dict:
    try:  # works whether run as a script (python AGT/compute_phenotypes.py) or imported as AGT.compute_phenotypes
        from AGT.aorta_processor import AortaProcessor
    except ImportError:
        from aorta_processor import AortaProcessor

    subject_id = str(row.get("subject_id", f"unknown_{row.name}"))
    nifti_path = str(row["NIFTI_File"])
    accession = str(row.get("accession_number", ""))

    if not os.path.exists(nifti_path):
        logger.warning("[%s] NIFTI not found: %s", subject_id, nifti_path)
        return {"pid": subject_id, "accession_number": accession, "error": "file_not_found"}

    logger.info("[%s] Processing: %s", subject_id, os.path.basename(nifti_path))

    try:
        seg = sitk.ReadImage(nifti_path)
    except Exception as e:
        logger.error("[%s] Failed to read NIFTI: %s", subject_id, e)
        return {"pid": subject_id, "accession_number": accession, "error": f"read_failed: {e}"}

    try:
        processor = AortaProcessor(
            seg_image=seg,
            pid=subject_id,
            crop_to_thorax=True,
            n_centerline_points=N_CENTERLINE_POINTS,
            smooth_iterations=MESH_SMOOTH_ITERATIONS,
        )
        results = processor.run()
    except Exception as e:
        logger.error("[%s] Pipeline failed: %s", subject_id, e)
        return {"pid": subject_id, "accession_number": accession, "error": f"pipeline_failed: {e}"}
    finally:
        del seg
        gc.collect()

    flat = results.to_flat_dict()
    flat["accession_number"] = accession
    flat["nifti_path"] = nifti_path
    flat["template_id"] = str(row.get("template_id", ""))
    flat["errors"] = "; ".join(results.errors) if results.errors else ""

    del processor, results
    gc.collect()

    return flat


# ═══════════════════════════════════════════════════════════
# PROCESS MODE
# ═══════════════════════════════════════════════════════════

def cmd_process(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "chunks").mkdir(exist_ok=True)

    df = load_manifest(args.excel, args.template_col, args.template_values)
    n_total = len(df)

    chunk_size = int(np.ceil(n_total / args.n_chunks))
    start_idx = args.chunk_id * chunk_size
    end_idx = min(start_idx + chunk_size, n_total)

    if start_idx >= n_total:
        logger.info("Chunk %d has no rows (total=%d). Exiting.", args.chunk_id, n_total)
        sys.exit(0)

    chunk_df = df.iloc[start_idx:end_idx].copy()
    chunk_path = output_dir / "chunks" / f"chunk_{args.chunk_id:04d}.csv"

    # Limit for testing
    if args.max_cases is not None and len(chunk_df) > args.max_cases:
        chunk_df = chunk_df.iloc[:args.max_cases].copy()
        logger.info("  --max-cases=%d: truncated chunk to %d rows", args.max_cases, len(chunk_df))

    logger.info("Chunk %d/%d: rows %d-%d (%d subjects)",
                args.chunk_id, args.n_chunks, start_idx, end_idx - 1, len(chunk_df))

    results = []
    n_ok = 0
    n_err = 0
    t0 = time.time()

    for i, (idx, row) in enumerate(chunk_df.iterrows()):
        t_row = time.time()
        try:
            result = process_single_row(row)
        except Exception as e:
            logger.error("  Unexpected error at row %d: %s", idx, e)
            traceback.print_exc()
            result = {"pid": str(row.get("subject_id", "?")),
                      "accession_number": str(row.get("accession_number", "")),
                      "error": f"unexpected: {e}"}

        results.append(result)
        elapsed = time.time() - t_row
        has_err = bool(result.get("error"))
        if has_err:
            n_err += 1
        else:
            n_ok += 1

        logger.info("  [%d/%d] %s — %.1fs %s",
                    i + 1, len(chunk_df), result.get("pid", "?"), elapsed,
                    f"(ERROR: {result['error']})" if has_err else "OK")

    total_time = time.time() - t0

    if results:
        results_df = pd.DataFrame(results)
        results_df.to_csv(str(chunk_path), index=False)
        logger.info("Saved chunk: %s (%d rows)", chunk_path, len(results_df))

    logger.info("Chunk %d complete: %d OK, %d errors, %.1f min",
                args.chunk_id, n_ok, n_err, total_time / 60)


# ═══════════════════════════════════════════════════════════
# MERGE MODE
# ═══════════════════════════════════════════════════════════

def cmd_merge(args):
    output_dir = Path(args.output_dir)
    chunk_dir = output_dir / "chunks"

    chunk_files = sorted(glob.glob(str(chunk_dir / "chunk_*.csv")))
    logger.info("Found %d chunk files in %s", len(chunk_files), chunk_dir)

    if not chunk_files:
        logger.error("No chunk files found.")
        return

    dfs = []
    for f in chunk_files:
        try:
            dfs.append(pd.read_csv(f))
        except Exception as e:
            logger.warning("Failed to read %s: %s", f, e)

    merged = pd.concat(dfs, ignore_index=True)

    if "pid" in merged.columns and "accession_number" in merged.columns:
        before = len(merged)
        merged = merged.drop_duplicates(subset=["pid", "accession_number"], keep="last") ## update logic to keep row with max volume_cm3 in volume_cm3 column
        if len(merged) < before:
            logger.info("  Deduped: %d → %d rows", before, len(merged))

    logger.info("Merged: %d total rows", len(merged))

    n_ok = (merged["errors"] == "").sum() if "errors" in merged.columns else len(merged)
    n_err = len(merged) - n_ok
    logger.info("  Success: %d, Errors: %d", n_ok, n_err)

    if "pid" in merged.columns:
        logger.info("  Unique subjects: %d", merged["pid"].nunique())

    out_csv = output_dir / "aorta_phenotypes_all.csv"
    merged.to_csv(str(out_csv), index=False)
    logger.info("Saved: %s", out_csv)

    try:
        out_xlsx = output_dir / "aorta_phenotypes_all.xlsx"
        merged.to_excel(str(out_xlsx), index=False)
        logger.info("Saved: %s", out_xlsx)
    except Exception as e:
        logger.warning("Excel export failed: %s", e)

    if n_err > 0 and "errors" in merged.columns:
        err_df = merged[merged["errors"] != ""]
        err_counts = err_df["errors"].value_counts()
        logger.info("\nError breakdown:")
        for err_type, count in err_counts.head(20).items():
            logger.info("  %s: %d", err_type, count)
        err_df.to_csv(str(output_dir / "aorta_phenotypes_errors.csv"), index=False)

    ok_df = merged[merged.get("errors", "") == ""] if "errors" in merged.columns else merged
    pheno_cols = [c for c in ok_df.columns if c.endswith(("_cm", "_cm2", "_cm3", "_deg"))]
    if pheno_cols:
        logger.info("\n=== Phenotype Summary ===")
        for col in pheno_cols[:15]:
            vals = pd.to_numeric(ok_df[col], errors="coerce")
            valid = vals[vals > 0]
            if len(valid) > 0:
                logger.info("  %s: mean=%.3f, std=%.3f, n=%d",
                            col, valid.mean(), valid.std(), len(valid))


# ═══════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Batch Aorta Phenotype Processing")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_proc = sub.add_parser("process", help="Process a chunk of subjects")
    p_proc.add_argument("--chunk-id", type=int, required=True)
    p_proc.add_argument("--n-chunks", type=int, default=100)
    p_proc.add_argument("--max-cases", type=int, default=None, help="Max cases to process per chunk (for testing)")
    p_proc.add_argument("--excel", default=EXCEL_PATH)
    p_proc.add_argument("--output-dir", default=OUTPUT_DIR)
    p_proc.add_argument("--template-col", default=None,
                        help="Optional manifest column to filter on (e.g. a scan-type column)")
    p_proc.add_argument("--template-values", nargs="+", default=None,
                        help="Keep only rows whose --template-col value is one of these (space-separated)")

    p_merge = sub.add_parser("merge", help="Merge all chunk CSVs into final table")
    p_merge.add_argument("--output-dir", default=OUTPUT_DIR)

    args = parser.parse_args()

    if args.mode == "process":
        cmd_process(args)
    elif args.mode == "merge":
        cmd_merge(args)


if __name__ == "__main__":
    main()