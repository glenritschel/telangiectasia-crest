import os, sys
import numpy as np
import pandas as pd
import scanpy as sc

PROCESSED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

EC_SUBTYPE_MARKERS = {
    "arterial_EC":     ["GJA5", "SEMA3G", "CXCL12", "HEY1", "NOTCH4", "EFNB2"],
    "capillary_EC":    ["PLVAP", "CA4", "BTNL9", "RGCC", "SLC9A3R2"],
    "venous_EC":       ["ACKR1", "NR2F2", "SELP", "SELE", "VCAM1"],
    "lymphatic_EC":    ["LYVE1", "PROX1", "FLT4", "CCL21", "PDPN"],
    "pericyte":        ["RGS5", "PDGFRB", "NOTCH3", "ABCC9", "DES", "MCAM"],
    "av_malformation": ["ACVRL1", "ENG", "BMPR2", "GJA4", "EPHB4", "NRP1"],
    "pan_EC":          ["VWF", "PECAM1", "CLDN5", "CDH5", "ENG"],
}
CONFIDENCE_THRESHOLD = 1.2

def score_clusters(adata, marker_dict, cluster_key="leiden"):
    clusters = sorted(adata.obs[cluster_key].unique(), key=lambda x: int(x))
    scores = {s: [] for s in marker_dict}
    for cl in clusters:
        mask = adata.obs[cluster_key] == cl
        for subtype, markers in marker_dict.items():
            present = [m for m in markers if m in adata.var_names]
            if not present:
                scores[subtype].append(0.0)
                continue
            e = adata[mask, present].X
            if hasattr(e, "toarray"):
                e = e.toarray()
            scores[subtype].append(float(e.mean()))
    df = pd.DataFrame(scores, index=clusters)
    df.index.name = "cluster"
    return df

def assign_annotations(score_df):
    subtype_cols = [c for c in score_df.columns if c != "pan_EC"]
    rows = []
    for cluster in score_df.index:
        row = score_df.loc[cluster, subtype_cols]
        best = row.idxmax()
        best_score = row.max()
        sorted_s = row.sort_values(ascending=False)
        runner_up = sorted_s.iloc[1] if len(sorted_s) > 1 else 0.0
        if best_score == 0.0:
            label, conf = "unknown", "low"
        elif runner_up == 0.0 or best_score >= CONFIDENCE_THRESHOLD * runner_up:
            label, conf = best, "high"
        else:
            label, conf = best + "_mixed", "low"
        rows.append({
            "cluster": cluster,
            "annotation": label,
            "confidence": conf,
            "best_score": round(best_score, 4),
            "runner_up_score": round(runner_up, 4),
            "pan_EC_score": round(score_df.loc[cluster, "pan_EC"], 4)
                            if "pan_EC" in score_df.columns else 0.0,
        })
    return pd.DataFrame(rows)

def main():
    print("=" * 60)
    print("TELANGIECTASIA CREST PIPELINE")
    print("Script 03: EC Subtype Annotation")
    print("=" * 60)
    in_path = os.path.join(PROCESSED_DIR, "adata_scvi.h5ad")
    if not os.path.exists(in_path):
        print("ERROR:", in_path, "not found. Run 02_scvi_embed.py first.")
        sys.exit(1)
    print("\n[1/4] Loading scVI object...")
    adata = sc.read_h5ad(in_path)
    print("  Loaded:", adata.n_obs, "cells,", adata.obs["leiden"].nunique(), "clusters")
    if "norm_log" not in adata.layers:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    print("\n[2/4] Scoring clusters against EC subtype + AVM markers...")
    score_df = score_clusters(adata, EC_SUBTYPE_MARKERS)
    print("  Scored", len(score_df), "clusters")
    print("\n[3/4] Assigning annotations...")
    ann_df = assign_annotations(score_df)
    counts = adata.obs["leiden"].value_counts().rename("n_cells")
    summary = ann_df.set_index("cluster").join(counts).sort_values("n_cells", ascending=False)
    print("\n  Cluster annotations:")
    print("  " + "-" * 70)
    for cl, row in summary.iterrows():
        print("  Cluster", cl, "|", row["annotation"], "|",
              row["confidence"], "|", int(row["n_cells"]), "cells | score:", row["best_score"])
    high = (ann_df["confidence"] == "high").sum()
    print("\n  High confidence:", high, "| Low confidence:", len(ann_df) - high)
    print("\n[4/4] Saving...")
    adata.obs["cell_type"] = adata.obs["leiden"].map(
        dict(zip(ann_df["cluster"].astype(str), ann_df["annotation"])))
    adata.obs["annotation_confidence"] = adata.obs["leiden"].map(
        dict(zip(ann_df["cluster"].astype(str), ann_df["confidence"])))
    adata.uns["ec_subtype_scores"] = score_df.to_dict()
    out_path = os.path.join(PROCESSED_DIR, "adata_annotated.h5ad")
    adata.write_h5ad(out_path)
    ann_df.to_csv(os.path.join(PROCESSED_DIR, "cluster_annotations.csv"), index=False)
    score_df.to_csv(os.path.join(PROCESSED_DIR, "cluster_marker_scores.csv"))
    print("\n" + "=" * 60)
    print("Script 03 complete. ->", out_path)
    print("=" * 60)

if __name__ == "__main__":
    main()
