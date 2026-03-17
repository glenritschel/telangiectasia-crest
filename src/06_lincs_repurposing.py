import os, sys, time, re
import numpy as np
import pandas as pd
import gseapy as gp
import scanpy as sc

PROCESSED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

N_TOP_GENES = 150
TOP_PER_CLUSTER = 15
ENRICHR_DELAY = 1.0
ENRICHR_LIBRARIES = [
    "LINCS_L1000_Chem_Pert_up",
    "LINCS_L1000_Chem_Pert_down",
    "GO_Biological_Process_2023",
    "Reactome_2022",
    "KEGG_2021_Human",
]

def clean_compound_name(term):
    m = re.match(r'^LJP\d+\s+\S+\s+\S+?-(.+)-[\d.]+$', term.strip())
    if m:
        return m.group(1).strip()
    parts = term.split("_")
    return parts[0].strip() if parts else term.strip()

def run_enrichr_for_cluster(cluster_id, up_genes, down_genes):
    results = []
    for direction, genes, reversal_lib in [
        ("up",   up_genes,   "LINCS_L1000_Chem_Pert_down"),
        ("down", down_genes, "LINCS_L1000_Chem_Pert_up"),
    ]:
        if not genes:
            continue
        for lib in ENRICHR_LIBRARIES:
            try:
                enr = gp.enrichr(gene_list=genes, gene_sets=lib, outdir=None, verbose=False)
                df = enr.results.copy()
                if df.empty:
                    continue
                df["cluster"] = cluster_id
                df["query_direction"] = direction
                df["library"] = lib
                if lib in ("LINCS_L1000_Chem_Pert_up", "LINCS_L1000_Chem_Pert_down"):
                    adj_p = df["Adjusted P-value"].clip(lower=1e-300)
                    sign = 1.0 if lib == reversal_lib else -1.0
                    df["reversal_score"] = sign * (-np.log10(adj_p))
                    df["compound"] = df["Term"].apply(clean_compound_name)
                else:
                    df["reversal_score"] = 0.0
                    df["compound"] = df["Term"]
                results.append(df)
                time.sleep(ENRICHR_DELAY)
            except Exception as e:
                print("    WARNING: Enrichr failed for cluster", cluster_id, lib, ":", e)
                time.sleep(ENRICHR_DELAY * 2)
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()

def deduplicate_and_rank(raw_df, adata=None):
    if raw_df.empty:
        return pd.DataFrame()
    lincs_mask = raw_df["library"].str.startswith("LINCS_L1000")
    lincs_df = raw_df[lincs_mask & (raw_df["reversal_score"] > 0)].copy()
    if lincs_df.empty:
        print("  WARNING: No positive LINCS reversal scores.")
        return pd.DataFrame()
    top = lincs_df.sort_values("reversal_score", ascending=False).groupby("cluster").head(TOP_PER_CLUSTER)
    agg = top.groupby("compound").agg(
        max_reversal_score=("reversal_score", "max"),
        n_clusters=("cluster", "nunique"),
        clusters=("cluster", lambda x: ",".join(sorted(set(x.astype(str))))),
        best_cluster=("cluster", lambda x: x.loc[x.index[top.loc[x.index, "reversal_score"].argmax()]]),
    ).reset_index()
    if adata is not None and "cell_type" in adata.obs.columns:
        ct_map = adata.obs[["leiden", "cell_type"]].drop_duplicates().set_index("leiden")["cell_type"].to_dict()
        agg["best_cluster_celltype"] = agg["best_cluster"].apply(lambda x: ct_map.get(str(x), "unknown"))
    return agg.sort_values("max_reversal_score", ascending=False)

def main():
    print("=" * 60)
    print("TELANGIECTASIA CREST PIPELINE")
    print("Script 06: LINCS L1000 Reversal Scoring")
    print("=" * 60)
    de_path = os.path.join(PROCESSED_DIR, "de_top_genes.csv")
    if not os.path.exists(de_path):
        print("ERROR:", de_path, "not found. Run 05_differential_expression.py first.")
        sys.exit(1)
    print("\n[1/4] Loading DE gene lists...")
    top_genes_df = pd.read_csv(de_path)
    n_clusters = top_genes_df["cluster"].nunique()
    print(" ", len(top_genes_df), "gene-cluster pairs across", n_clusters, "clusters")
    adata_path = os.path.join(PROCESSED_DIR, "adata_de.h5ad")
    adata = sc.read_h5ad(adata_path) if os.path.exists(adata_path) else None
    print("\n[2/4] Submitting to Enrichr...")
    all_results = []
    for i, cl in enumerate(top_genes_df["cluster"].unique()):
        print("  Cluster", cl, "(" + str(i+1) + "/" + str(n_clusters) + ")...", end=" ", flush=True)
        up   = top_genes_df.loc[(top_genes_df["cluster"] == cl) & (top_genes_df["direction"] == "up"), "gene"].tolist()
        down = top_genes_df.loc[(top_genes_df["cluster"] == cl) & (top_genes_df["direction"] == "down"), "gene"].tolist()
        res = run_enrichr_for_cluster(cl, up, down)
        if not res.empty:
            all_results.append(res)
            print((res["reversal_score"] > 0).sum(), "reversal hits")
        else:
            print("no results")
    if not all_results:
        print("ERROR: No Enrichr results.")
        sys.exit(1)
    raw_results = pd.concat(all_results, ignore_index=True)
    raw_path = os.path.join(PROCESSED_DIR, "lincs_results_raw.csv")
    raw_results.to_csv(raw_path, index=False)
    print("  Raw results:", len(raw_results), "rows")
    pr_path = os.path.join(PROCESSED_DIR, "de_protel_vs_rest.csv")
    if os.path.exists(pr_path):
        pr_df = pd.read_csv(pr_path)
        pr_up   = pr_df[pr_df["score"] > 0].head(N_TOP_GENES)["gene"].tolist()
        pr_down = pr_df[pr_df["score"] < 0].tail(N_TOP_GENES)["gene"].tolist()
        print("  Running focused pro-telangiectasia query...")
        pr_res = run_enrichr_for_cluster("pro_tel_focused", pr_up, pr_down)
        if not pr_res.empty:
            pr_res.to_csv(os.path.join(PROCESSED_DIR, "lincs_protel_focused.csv"), index=False)
    print("\n[3/4] Deduplicating and ranking...")
    candidates = deduplicate_and_rank(raw_results, adata)
    if not candidates.empty:
        print(" ", len(candidates), "unique compounds identified")
        cols = ["compound", "max_reversal_score", "n_clusters"]
        if "best_cluster_celltype" in candidates.columns:
            cols.append("best_cluster_celltype")
        print(candidates[cols].head(10).round(2).to_string(index=False))
    print("\n[4/4] Saving...")
    cand_path = os.path.join(PROCESSED_DIR, "lincs_candidates.csv")
    candidates.to_csv(cand_path, index=False)
    print("\n" + "=" * 60)
    print("Script 06 complete. ->", cand_path, "(", len(candidates), "compounds )")
    print("=" * 60)

if __name__ == "__main__":
    main()
