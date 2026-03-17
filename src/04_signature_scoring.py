import os, sys
import numpy as np
import pandas as pd
import scanpy as sc

PROCESSED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

# Five telangiectasia-relevant gene signatures
TELANGIECTASIA_SIGNATURES = {
    "aberrant_ec_proliferation": [
        "MKI67", "TOP2A", "PCNA", "CDK1", "CCNB1", "CCNA2",
        "E2F1", "MCM2", "MCM6", "BUB1", "AURKA", "PLK1"
    ],
    "impaired_vascular_regression": [
        "VEGFA", "VEGFC", "KDR", "FLT1", "ANGPT2", "TEK",
        "DLL4", "NOTCH1", "NRP1", "THBS1", "THBS2", "SERPINF1"
    ],
    "notch_bmp_dysregulation": [
        "ACVRL1", "ENG", "BMPR2", "GDF2", "SMAD1", "SMAD5",
        "NOTCH1", "NOTCH4", "DLL4", "JAG1", "HEY1", "HEY2"
    ],
    "av_shunting_specification": [
        "EFNB2", "EPHB4", "GJA4", "GJA5", "NRP1", "NRP2",
        "CXCL12", "SEMA3G", "ACKR1", "NR2F2", "LYVE1", "PROX1"
    ],
    "endothelial_activation_inflammation": [
        "ICAM1", "VCAM1", "SELE", "SELP", "CXCL8", "CCL2",
        "IL6", "HMOX1", "NOS3", "NOX4", "HIF1A", "EGLN1"
    ],
}

def score_signatures(adata, signatures, cluster_key="leiden"):
    clusters = sorted(adata.obs[cluster_key].unique(), key=lambda x: int(x))
    cluster_scores = {sig: [] for sig in signatures}
    for sig_name, genes in signatures.items():
        present = [g for g in genes if g in adata.var_names]
        missing = [g for g in genes if g not in adata.var_names]
        if missing:
            print("  " + sig_name + ": " + str(len(present)) + "/" + str(len(genes)) + " genes found")
        else:
            print("  " + sig_name + ": all " + str(len(genes)) + " genes found")
        if not present:
            adata.obs["score_" + sig_name] = 0.0
            for _ in clusters:
                cluster_scores[sig_name].append(0.0)
            continue
        e = adata[:, present].X
        if hasattr(e, "toarray"):
            e = e.toarray()
        cell_scores = np.array(e.mean(axis=1)).flatten()
        adata.obs["score_" + sig_name] = cell_scores
        for cl in clusters:
            mask = adata.obs[cluster_key] == cl
            cluster_scores[sig_name].append(float(cell_scores[mask].mean()))
    df = pd.DataFrame(cluster_scores, index=clusters)
    df.index.name = "cluster"
    return adata, df

def score_by_cell_type(adata, signatures, cell_type_key="cell_type"):
    rows = []
    for ct in adata.obs[cell_type_key].unique():
        mask = adata.obs[cell_type_key] == ct
        row = {"cell_type": ct, "n_cells": int(mask.sum())}
        for sig in signatures:
            col = "score_" + sig
            row[sig] = round(float(adata.obs.loc[mask, col].mean()), 4) \
                       if col in adata.obs.columns else 0.0
        rows.append(row)
    return pd.DataFrame(rows).sort_values("n_cells", ascending=False)

def main():
    print("=" * 60)
    print("TELANGIECTASIA CREST PIPELINE")
    print("Script 04: Telangiectasia Signature Scoring")
    print("=" * 60)
    in_path = os.path.join(PROCESSED_DIR, "adata_annotated.h5ad")
    if not os.path.exists(in_path):
        print("ERROR:", in_path, "not found. Run 03_annotate_clusters.py first.")
        sys.exit(1)
    print("\n[1/4] Loading annotated object...")
    adata = sc.read_h5ad(in_path)
    print("  Loaded:", adata.n_obs, "cells x", adata.n_vars, "genes")
    if "norm_log" in adata.layers:
        adata.X = adata.layers["norm_log"]
    else:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    print("\n[2/4] Scoring telangiectasia signatures...")
    adata, score_df = score_signatures(adata, TELANGIECTASIA_SIGNATURES)
    # Primary score = aberrant EC proliferation + impaired vascular regression
    score_df["telangiectasia_primary_score"] = (
        score_df.get("aberrant_ec_proliferation", 0) +
        score_df.get("impaired_vascular_regression", 0))
    score_df["telangiectasia_composite_score"] = score_df[
        [c for c in TELANGIECTASIA_SIGNATURES if c in score_df.columns]].sum(axis=1)
    top_clusters = score_df.nlargest(3, "telangiectasia_primary_score")
    print("\n  Top 3 pro-telangiectasia clusters:")
    for cl, row in top_clusters.iterrows():
        ct = adata.obs.loc[adata.obs["leiden"] == str(cl), "cell_type"].values[0] \
             if "cell_type" in adata.obs.columns else "unknown"
        print("    Cluster", cl, "(" + ct + "): proliferation=" +
              str(round(row.get("aberrant_ec_proliferation", 0), 4)) +
              ", regression=" + str(round(row.get("impaired_vascular_regression", 0), 4)))
    print("\n[3/4] Scores by EC subtype...")
    if "cell_type" in adata.obs.columns:
        subtype_scores = score_by_cell_type(adata, TELANGIECTASIA_SIGNATURES)
        print(subtype_scores.round(4).to_string(index=False))
    else:
        subtype_scores = pd.DataFrame()
    print("\n[4/4] Saving...")
    adata.uns["pro_telangiectasia_clusters"] = top_clusters.index.tolist()
    out_path = os.path.join(PROCESSED_DIR, "adata_scored.h5ad")
    adata.write_h5ad(out_path)
    score_df.to_csv(os.path.join(PROCESSED_DIR, "signature_scores.csv"))
    if not subtype_scores.empty:
        subtype_scores.to_csv(os.path.join(PROCESSED_DIR, "signature_scores_bytype.csv"), index=False)
    print("\n" + "=" * 60)
    print("Script 04 complete. ->", out_path)
    print("=" * 60)

if __name__ == "__main__":
    main()
