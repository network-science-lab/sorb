import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm


sys.path.append(str(Path(__file__).parent.parent))
from infmax_benchmark.data_models.mln_hetero_data import MLNHeteroData
from infmax_benchmark.data_models.mln_info import MLNInfo


DATA_DIR = Path(__file__).parent.parent / '_data_results' / 'demo_experiment' / "2025-12-24/23-12-14"
DOWNSTREAM_CSV = DATA_DIR / "downstream.csv"
CENT_ORIG_CSV = DATA_DIR / "centralities_orig.csv"
GRAPHS_DIR = DATA_DIR / "graphs"
OUTPUT_DIR = DATA_DIR / "analysis_output" / "partial"
FULL_OUTPUT_DIR = DATA_DIR / "analysis_output"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
ORIG_GRAPH_CACHE = {}


def split_im_name(value):
    parts = value.split("_")

    if len(parts) == 1:
        return pd.Series(["0", "Original", parts[0]])

    rate = "_".join(parts[0:2])

    im_name = parts[-1]

    r_model_parts = parts[2:-1]
    r_model = "_".join(r_model_parts) if r_model_parts else "Original"

    return pd.Series([rate, r_model, im_name])


def load_downstream(path=DATA_DIR):
    data_df = pd.read_csv(
        path
        / "evaluation/ranking/partial/comparison_ranking_jaccard_partial.csv"
    )
    data_df[["rate", "reduction_model", "im_name"]] = data_df["im_name"].apply(
        split_im_name
    )
    data_df = data_df.drop("Unnamed: 0", axis=1)
    data_df = data_df.rename(columns={"method": "im_name"})
    df_join = data_df.rename(
        columns={"auc_cutoff": "metric", "rate": "reduction_rate"}
    )

    _df_join = df_join[
        ~df_join["reduction_model"].isin(
            ["AffinityGs", "VariationNeighborhoods"]
        )
    ]

    _df_join = _df_join.groupby(
        ["net_name", "reduction_model", "reduction_rate"], as_index=False
    ).agg(
        {
            "metric": "mean",
        }
    )
    return _df_join


def read_edgelist(path):
    return nx.read_adjlist(path)


def compute_centralities(G):
    deg = dict(G.degree())
    btw = nx.betweenness_centrality(G, normalized=True)
    cl = nx.closeness_centrality(G)
    try:
        core = nx.core_number(G)
    except Exception:
        core = {n: 0 for n in G.nodes()}
    nb_size = {n: len(list(G.neighbors(n))) for n in G.nodes()}
    df = pd.DataFrame(
        {
            "actor": list(G.nodes()),
            "degree": [deg[n] for n in G.nodes()],
            "betweenness": [btw[n] for n in G.nodes()],
            "closeness": [cl[n] for n in G.nodes()],
            "core_number": [core[n] for n in G.nodes()],
            "neighbourhood_size": [nb_size[n] for n in G.nodes()],
        }
    )
    return df


def ensure_centralities_for_graph(
    net_name, reduction_model, reduction_rate, graphs_dir=DATA_DIR
):
    reduced_path = (
        graphs_dir
        / net_name
        / f"{reduction_rate}_{reduction_model}_{net_name}"
        / "full.adjlist"
    )
    G_red = read_edgelist(reduced_path)

    if net_name in ORIG_GRAPH_CACHE.keys():
        original_centrailities = ORIG_GRAPH_CACHE[net_name]
    else:
        mln_info = MLNInfo.from_config(
            mln_name=net_name,
            mln_type=net_name,
            icm_protocol="AND",
            icm_p=-1,
            x_type="zeros",
            y_type=["exposed"],
            base_dir=graphs_dir,
        )
        mln = MLNHeteroData.from_network_info(
            network_info=mln_info,
            input_dim=5,
            output_dim=1,
            mln_path=graphs_dir,
        )
        slim_data = mln.to_merged_slim_data()
        G_orig_flatten = nx.from_scipy_sparse_array(slim_data[1].adj_full)
        nx_mapping = {value: key for key, value in mln.actors_map.items()}
        G_orig_flatten = nx.relabel_nodes(G_orig_flatten, nx_mapping)
        original_centrailities = compute_centralities(G_orig_flatten)

    return original_centrailities, compute_centralities(G_red)


def aggregate_deltas(df_orig, df_red, agg_funcs=None):
    if agg_funcs is None:
        agg_funcs = ["mean", "median", "std"]

    df_red["actor"] = df_red["actor"].astype(str)
    df_orig["actor"] = df_orig["actor"].astype(str)

    df = df_orig.merge(
        df_red, on="actor", suffixes=("_orig", "_red"), how="inner"
    )

    metrics = [
        c.replace("_orig", "") for c in df.columns if c.endswith("_orig")
    ]

    results = {}

    for m in metrics:
        df[f"delta_{m}"] = df[f"{m}_red"] - df[f"{m}_orig"]
        df[f"rel_delta_{m}"] = df[f"delta_{m}"] / (
            df[f"{m}_orig"].replace(0, np.nan).abs() + 1e-9
        )

        agg = {}

        for f in agg_funcs:
            agg[f"delta_{m}_{f}"] = getattr(df[f"delta_{m}"], f)()
            agg[f"rel_delta_{m}_{f}"] = getattr(df[f"rel_delta_{m}"], f)()

        df_sorted = df.sort_values(f"delta_{m}")
        agg[f"delta_{m}_bottom5_nodes"] = df_sorted.head(5)[
            ["actor", f"delta_{m}"]
        ].to_dict(orient="records")
        agg[f"delta_{m}_top5_nodes"] = df_sorted.tail(5)[
            ["actor", f"delta_{m}"]
        ].to_dict(orient="records")

        results[m] = agg

    node_deltas = df[
        ["actor"]
        + [
            c
            for c in df.columns
            if c.startswith("delta_") or c.startswith("rel_delta_")
        ]
    ]

    return results, node_deltas


def correlation_table(agg_df, downstream_df, metric_col="metric"):
    agg_df["metric"] = agg_df["metric"].round(4)
    downstream_df["metric"] = downstream_df["metric"].round(4)
    df = agg_df.merge(
        downstream_df,
        on=["net_name", "reduction_model", "reduction_rate", "metric"],
    )

    delta_cols = [
        c
        for c in df.columns
        if "delta" in c and ("mean" in c or "median" in c)
    ]
    rows = []
    for c in delta_cols:
        x = df[c].fillna(0)
        y = df[metric_col].astype(float)
        # Pearson
        try:
            p_pear = pearsonr(x, y)
            pear_r, pear_p = p_pear.statistic, p_pear.pvalue
        except Exception:
            pear_r, pear_p = np.nan, np.nan
        try:
            s_spe = spearmanr(x, y)
            spe_r, spe_p = s_spe.correlation, s_spe.pvalue
        except Exception:
            spe_r, spe_p = np.nan, np.nan
        rows.append(
            {
                "feature": c,
                "pearson_r": pear_r,
                "pearson_p": pear_p,
                "spearman_r": spe_r,
                "spearman_p": spe_p,
            }
        )
    corr_df = pd.DataFrame(rows).sort_values("pearson_p")
    # test pearson
    pvals = corr_df["pearson_p"].fillna(1.0).values
    reject, pvals_corr, _, _ = multipletests(pvals, method="fdr_bh")
    corr_df["pearson_p_fdr"] = pvals_corr
    corr_df["pearson_signif"] = reject

    corr_df = pd.DataFrame(rows).sort_values("spearman_p")
    # test spearman
    pvals = corr_df["spearman_p"].fillna(1.0).values
    reject, pvals_corr, _, _ = multipletests(pvals, method="fdr_bh")
    corr_df["spearman_p_fdr"] = pvals_corr
    corr_df["spearman_signif"] = reject
    return corr_df


def plot_corrs(
    df,
    target_col,
    output_dir,
    prefix="Delta",
    out_prefix="corr",
):
    df_num = df.select_dtypes(include=["number"]).copy()
    cols = [col for col in df_num.columns if "rel" not in col]
    df_num = df_num[cols]

    if target_col not in df_num.columns:
        raise ValueError(f"'{target_col}' is not numeric")

    delta_cols = [c for c in df_num.columns if prefix in c]

    corr_full = df_num.corr(method="spearman")

    plt.figure(
        figsize=(
            max(8, len(df_num.columns) * 0.5),
            max(8, len(df_num.columns) * 0.5),
        )
    )
    sns.heatmap(corr_full, annot=False, cmap="vlag", center=0)
    plt.title("Spearman Corelation Heatmap")
    plt.ylabel("AUC Cutoff")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{out_prefix}_full_heatmap.png", dpi=250)
    plt.close()

    corr_target = df_num[delta_cols + [target_col]].corr(method="spearman")[
        target_col
    ]
    corr_target = corr_target.drop(target_col)

    plt.figure(figsize=(6, max(6, len(delta_cols) * 0.4)))
    sns.heatmap(
        corr_target.to_frame(), annot=True, fmt=".2f", cmap="vlag", center=0
    )
    plt.title(f"Δ-metrics Heatmap Corelation {target_col}")
    plt.ylabel("AUC Cutoff")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{out_prefix}_delta_vs_target.png", dpi=250)
    plt.close()

    if len(delta_cols) > 1:
        sns.clustermap(
            df_num[delta_cols].corr(method="spearman"),
            cmap="vlag",
            center=0,
            figsize=(10, 10),
        )
        plt.ylabel("AUC Cutoff")
        plt.savefig(f"{output_dir}/{out_prefix}_clustermap.png", dpi=250)
        plt.close()
    else:
        pass


def lasso_on_delta(df, output_dir, target_col="metric", prefix="Delta"):
    df_num = df.select_dtypes(include=[np.number]).copy()
    cols = [col for col in df_num.columns if "rel" not in col]
    df_num = df_num[cols]

    if target_col not in df_num.columns:
        raise ValueError(f"'{target_col}' not numeric/does not exists.")

    delta_cols = [c for c in df_num.columns if prefix in c]
    if len(delta_cols) == 0:
        raise ValueError("Lack of numeric delta_*")

    X = df_num[delta_cols].copy()
    y = df_num[target_col].astype(float)

    nunique = X.nunique(dropna=True)
    keep_cols = nunique[nunique > 1].index.tolist()
    removed = [c for c in X.columns if c not in keep_cols]
    if removed:
        print("Removed", removed)
    X = X[keep_cols]

    X = X.replace([np.inf, -np.inf], np.nan)
    imputer = SimpleImputer(strategy="median")
    X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    cv_folds = min(5, max(2, X.shape[0] // 2))

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lasso",
                LassoCV(
                    cv=cv_folds, random_state=42, n_alphas=50, max_iter=5000
                ),
            ),
        ]
    )

    model.fit(X, y)

    coefs = pd.Series(model.named_steps["lasso"].coef_, index=X.columns)
    coefs = coefs[coefs != 0]
    coefs_sorted = coefs.sort_values()
    coefs_sorted.to_csv(OUTPUT_DIR / "lasso_coefs.sorted.csv", index=False)

    plt.figure(figsize=(10, max(4, len(coefs_sorted) * 0.15)))
    coefs_sorted.plot(kind="barh")
    plt.title("Lasso Feature Ranking (Δ-Graph metrics)")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/lasso.png", dpi=250)
    plt.close()

    return coefs_sorted, model


def main():
    downstream = load_downstream()

    agg_rows = []
    per_node_deltas_all = []
    print(len(downstream))
    for _, row in tqdm(downstream.iterrows()):
        net_name = row["net_name"]
        reduction_model = row["reduction_model"]
        reduction_rate = row["reduction_rate"]

        if reduction_rate == "0":
            continue

        df_orig, df_red = ensure_centralities_for_graph(
            net_name, reduction_model, reduction_rate
        )

        results, node_deltas = aggregate_deltas(df_orig, df_red)

        metric_diff = (
            row["metric"]
            - downstream[
                (downstream["net_name"] == net_name)
                & (downstream["reduction_rate"] == "0")
            ]["metric"]
        )
        agg = {
            "net_name": net_name,
            "reduction_model": reduction_model,
            "reduction_rate": reduction_rate,
            "metric": row["metric"],
            "metric_diff": metric_diff.values[0],
        }

        for v in results.values():
            for k, val in v.items():
                if "nodes" in k:
                    agg[k] = str(val)
                else:
                    agg[k] = val

        agg_rows.append(agg)

        node_deltas["net_name"] = net_name
        node_deltas["reduction_model"] = reduction_model
        node_deltas["reduction_rate"] = reduction_rate
        per_node_deltas_all.append(node_deltas)

    agg_df = pd.DataFrame(agg_rows)
    per_node_deltas_df = pd.concat(per_node_deltas_all, ignore_index=True)
    if agg_df.empty:
        print("empty df")
        return

    per_node_deltas_df.to_csv(
        OUTPUT_DIR / "per_node_deltas_df.csv",
        index=False,
    )

    agg_df.to_csv(
        OUTPUT_DIR / "aggregated_deltas_per_graph.csv",
        index=False,
    )

    agg_df = pd.read_csv(OUTPUT_DIR / "aggregated_deltas_per_graph.csv")

    corr_df = correlation_table(agg_df, downstream, metric_col="metric_diff")
    corr_df.to_csv(
        OUTPUT_DIR / "correlations_features_vs_metric.csv",
        index=False,
    )

    agg_df_plot = agg_df.copy()
    cols = [c for c in agg_df_plot.columns if "rel" not in c]
    agg_df_plot = agg_df_plot[cols]

    agg_df_plot.columns = (
        agg_df_plot.columns.str.replace("_", " ")
        .str.replace("Rel Delta", "Δ (Relative)")
        .str.replace("Delta", "Δ")
        .str.title()
    )

    plot_corrs(df=agg_df_plot, target_col="Metric Diff", output_dir=FULL_OUTPUT_DIR)
    ranking, model = lasso_on_delta(
        agg_df_plot, target_col="Metric Diff", output_dir=FULL_OUTPUT_DIR
    )

    print("promising correlations")
    print(corr_df.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
