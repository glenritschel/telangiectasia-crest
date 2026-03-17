import os, sys, glob
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

PROCESSED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "processed")
RAW_H5_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw", "GSE138669")
os.makedirs(PROCESSED_DIR, exist_ok=True)

QC_MIN_GENES = 200
QC_MIN_CELLS = 3
QC_MAX_MITO_PCT = 20.0
N_HVG = 4000
N_DEV_SAMPLES = None  # None = all 22; set to 2 for dev run

# Endothelial cell and pericyte markers — same as Raynaud's pipeline for consistency
EC_MARKERS      = ["VWF", "PECAM1", "CLDN5", "CDH5", "ENG", "PTPRB"]
PERICYTE_MARKERS = ["PDGFRB", "RGS5", "ACTA2", "NOTCH3", "DES", "CNN1"]
# Telangiectasia-specific: add arteriovenous specification markers
AV_MARKERS      = ["EFNB2", "EPHB4", "GJA4", "GJA5", "ACVRL1", "BMPR2"]
ALL_VASCULAR_MARKERS = list(dict.fromkeys(EC_MARKERS + PERICYTE_MARKERS + AV_MARKERS))
VASCULAR_EXPR_THRESHOLD = 0.5
VASCULAR_MIN_MARKERS = 1

def find_h5_samples(h5_dir, n_samples=None):
    h5_files = sorted(glob.glob(os.path.join(h5_dir, "*_feature_bc_matrix.h5")))
    if not h5_files:
        print("ERROR: No .h5 files found in", h5_dir)
        sys.exit(1)
    samples = [(os.path.basename(f).replace("raw_feature_bc_matrix.h5", "").rstrip("_"), f)
               for f in h5_files]
    if n_samples:
        samples = samples[:n_samples]
    print("  Found", len(samples), ".h5 files")
    return samples

def load_10x_h5(h5_path, sample_id):
    adata = sc.read_10x_h5(h5_path)
    adata.var_names_make_unique()
    sc.pp.filter_cells(adata, min_counts=1)
    adata.obs["sample"] = sample_id
    adata.obs_names = [sample_id + "_" + bc for bc in adata.obs_names]
    return adata

def apply_qc(adata):
    adata.var["mt"] = adata.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    n_before = adata.n_obs
    sc.pp.filter_cells(adata, min_genes=QC_MIN_GENES)
    sc.pp.filter_genes(adata, min_cells=QC_MIN_CELLS)
    adata = adata[adata.obs["pct_counts_mt"] < QC_MAX_MITO_PCT].copy()
    print("  QC:", n_before, "->", adata.n_obs, "cells")
    return adata

def isolate_vascular_cells(adata):
    adata_norm = adata.copy()
    sc.pp.normalize_total(adata_norm, target_sum=1e4)
    sc.pp.log1p(adata_norm)
    present = [m for m in ALL_VASCULAR_MARKERS if m in adata_norm.var_names]
    missing = [m for m in ALL_VASCULAR_MARKERS if m not in adata_norm.var_names]
    if missing:
        print("  Missing markers:", missing)
    print("  Using", len(present), "markers:", present)
    expr = adata_norm[:, present].X
    if hasattr(expr, "toarray"):
        expr = expr.toarray()
    n_expressed = (expr > VASCULAR_EXPR_THRESHOLD).sum(axis=1)
    mask = n_expressed >= VASCULAR_MIN_MARKERS

    def mean_score(markers):
        m2 = [m for m in markers if m in adata_norm.var_names]
        if not m2:
            return np.zeros(adata.n_obs)
        e = adata_norm[:, m2].X
        if hasattr(e, "toarray"):
            e = e.toarray()
        return np.array(e.mean(axis=1)).flatten()

    ec_score  = mean_score(EC_MARKERS)
    pc_score  = mean_score(PERICYTE_MARKERS)
    av_score  = mean_score(AV_MARKERS)

    adata.obs["ec_score"]       = ec_score
    adata.obs["pericyte_score"] = pc_score
    adata.obs["av_score"]       = av_score
    adata.obs["n_vascular_markers"] = n_expressed
    adata.obs["putative_vascular"]  = mask

    scores = np.stack([ec_score, pc_score, av_score], axis=1)
    labels = np.array(["endothelial", "pericyte", "av_ec"])
    prelim = np.where(~np.array(mask), "non-vascular", labels[scores.argmax(axis=1)])
    adata.obs["vascular_subtype_prelim"] = prelim

    adata_vasc = adata[mask].copy()
    n_ec  = (adata_vasc.obs["vascular_subtype_prelim"] == "endothelial").sum()
    n_pc  = (adata_vasc.obs["vascular_subtype_prelim"] == "pericyte").sum()
    n_av  = (adata_vasc.obs["vascular_subtype_prelim"] == "av_ec").sum()
    print("  Vascular cells:", adata_vasc.n_obs,
          "(", n_ec, "EC,", n_pc, "pericyte,", n_av, "AV-EC)")
    print("  Excluded:", adata.n_obs - adata_vasc.n_obs)
    return adata_vasc

def select_hvg(adata):
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.layers["norm_log"] = adata.X.copy()
    sc.pp.highly_variable_genes(adata, n_top_genes=N_HVG, flavor="seurat_v3",
                                 layer="counts", batch_key="sample", subset=False)
    print("  Selected", adata.var["highly_variable"].sum(), "HVGs")
    return adata

def main():
    print("=" * 60)
    print("TELANGIECTASIA CREST PIPELINE")
    print("Script 01: Load, QC, Vascular Cell Isolation")
    print("=" * 60)
    print("\n[1/5] Finding .h5 files...")
    samples = find_h5_samples(RAW_H5_DIR, n_samples=N_DEV_SAMPLES)
    print("\n[2/5] Loading .h5 files...")
    adatas = {}
    for sid, h5_path in samples:
        print("  Loading", sid, "...", end=" ", flush=True)
        try:
            a = load_10x_h5(h5_path, sid)
            adatas[sid] = a
            print(a.n_obs, "cells x", a.n_vars, "genes")
        except Exception as e:
            print("ERROR:", e)
    if not adatas:
        print("ERROR: No samples loaded.")
        sys.exit(1)
    print("\n  Concatenating", len(adatas), "samples...")
    adata = sc.concat(list(adatas.values()), join="outer", fill_value=0)
    adata.layers["counts"] = (sp.csr_matrix(adata.X)
                               if not sp.issparse(adata.X) else adata.X.copy())
    print("  Combined:", adata.n_obs, "cells x", adata.n_vars, "genes")
    print("\n[3/5] QC filtering...")
    adata_qc = apply_qc(adata)
    adata_qc.write_h5ad(os.path.join(PROCESSED_DIR, "telangiectasia_qc.h5ad"))
    pd.DataFrame([{"sample": s, "n_cells": a.n_obs} for s, a in adatas.items()]).to_csv(
        os.path.join(PROCESSED_DIR, "qc_summary.csv"), index=False)
    print("\n[4/5] Isolating vascular cells...")
    adata_vasc = isolate_vascular_cells(adata_qc)
    if adata_vasc.n_obs < 50:
        print("WARNING: Very few vascular cells.")
    print("\n[5/5] Selecting HVGs...")
    adata_vasc = select_hvg(adata_vasc)
    out_path = os.path.join(PROCESSED_DIR, "adata_vascular.h5ad")
    adata_vasc.write_h5ad(out_path)
    print("\n" + "=" * 60)
    print("Script 01 complete.")
    print("  QC:", adata_qc.n_obs, "cells")
    print("  Vascular subset:", adata_vasc.n_obs, "cells ->", out_path)
    print("=" * 60)

if __name__ == "__main__":
    main()
