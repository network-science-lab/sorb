import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import wilcoxon, spearmanr

sys.path.append(str(Path(__file__).parent.parent))

from infmax_benchmark.data_models.mln_hetero_data import MLNHeteroData
from infmax_benchmark.data_models.mln_info import MLNInfo
from infmax_benchmark.datamodule.loader import load_network


DATA_DIR = Path(__file__).parent.parent / '_data_results' / 'model_outputs' / "2026-03-06/10-56-28"
GRAPHS_DIR = DATA_DIR
OUTPUT_DIR = DATA_DIR / "analysis_output"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)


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
        path / "evaluation/ranking/partial/comparison_ranking_jaccard_partial.csv"
    )

    data_df[["rate", "reduction_model", "im_name"]] = data_df["im_name"].apply(split_im_name)
    data_df = data_df.drop("Unnamed: 0", axis=1)
    data_df = data_df.rename(columns={"method": "im_name"})
    df = data_df.rename(columns={"auc_cutoff": "metric", "rate": "reduction_rate"})

    df = df[
        ~df["reduction_model"].isin(["AffinityGs", "VariationNeighborhoods"])
    ]

    df = df.groupby(
        ["net_name", "reduction_model", "reduction_rate"], as_index=False
    ).agg({"metric": "mean"})
    
    order = ['Original', 'ForestFire', 'GSpar', 'LocalDegree', 'Random', 'TSpanner']
    df["reduction_model"] = pd.Categorical(df["reduction_model"], categories=order, ordered=True)
    df = df.sort_values("reduction_model")

    return df


def load_original_graph(net_name):
    mln_info = MLNInfo.from_config(
        mln_name=net_name,
        mln_type=net_name,
        icm_protocol="AND",
        icm_p=-1,
        x_type="zeros",
        y_type=["exposed"],
        base_dir=GRAPHS_DIR,
    )

    mln = MLNHeteroData.from_network_info(
        network_info=mln_info,
        input_dim=5,
        output_dim=1,
        mln_path=GRAPHS_DIR,
    )

    slim_data = mln.to_merged_slim_data()
    G = nx.from_scipy_sparse_array(slim_data[1].adj_full)

    nx_mapping = {value: key for key, value in mln.actors_map.items()}
    G = nx.relabel_nodes(G, nx_mapping)

    return G


def compute_graph_features(G):
    n = G.number_of_nodes()
    m = G.number_of_edges()

    density = nx.density(G)
    degrees = np.array([d for _, d in G.degree()])

    avg_degree = degrees.mean() if len(degrees) > 0 else 0
    degree_std = degrees.std() if len(degrees) > 0 else 0

    return {
        "num_nodes": n,
        "num_edges": m,
        "density": density,
        "avg_degree": avg_degree,
        "degree_std": degree_std,
    }


def cohens_d(diff):
    return diff.mean() / (diff.std(ddof=1) + 1e-9)


def paired_wilcoxon(diff):
    stat, p = wilcoxon(diff)
    return stat, p


def spearman_test(x, y):
    rho, p = spearmanr(x, y)
    return rho, p


def build_feature_table(downstream):
    rows = []

    orig_graph_cache = {}
    orig_metric_cache = {}

    for _, row in tqdm(downstream.iterrows(), total=len(downstream)):
        net = row["net_name"]
        r_model = row["reduction_model"]
        r_str = row["reduction_rate"]
        r = float(r_str.replace('_','.'))

        if r == 0:
            orig_metric_cache[net] = row["metric"]
            continue

        if net not in orig_graph_cache:
            orig_graph_cache[net] = load_original_graph(net)

        G_orig = orig_graph_cache[net]
        feat_orig = compute_graph_features(G_orig)

        # G_red = load_network(
        #     net_path=GRAPHS_DIR,
        #     n_type=net,
        #     n_name=f"{r_str}_{r_model}_{net}",
        # )['full']

        # feat_red = compute_graph_features(G_red)

        delta_auc = row["metric"] - orig_metric_cache[net]

        rows.append({
            "network": net,
            "reduction_method": r_model,
            "r": r,
            "density": feat_orig["density"],
            "avg_degree": feat_orig["avg_degree"],
            "degree_std": feat_orig["degree_std"],
            "delta_auc": delta_auc,
        })

    return pd.DataFrame(rows)



def main():
    downstream = load_downstream()
    df = build_feature_table(downstream)

    if df.empty:
        print("Empty dataframe!")
        return

    df.to_csv(OUTPUT_DIR / "delta_auc_table.csv", index=False)

    results = []

    for method in df["reduction_method"].unique():
        sub = df[df["reduction_method"] == method]

        diff = sub["delta_auc"].values

        if len(diff) > 5:
            stat, p = paired_wilcoxon(diff)
            d = cohens_d(diff)

            results.append({
                "type": "paired_test",
                "reduction_method": method,
                "wilcoxon_stat": stat,
                "p_value": p,
                "cohens_d": d
            })

    rho, p = spearman_test(df["r"], df["delta_auc"])
    results.append({
        "type": "spearman_r_vs_delta_auc",
        "rho": rho,
        "p_value": p
    })

    for feature in ["density", "avg_degree", "degree_std"]:
        rho, p = spearman_test(df[feature], df["delta_auc"])
        results.append({
            "type": "structural_correlation",
            "feature": feature,
            "rho": rho,
            "p_value": p
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_DIR / "statistical_results.csv", index=False)

    print('-------------------')
    print(results_df)


if __name__ == "__main__":
    main()
