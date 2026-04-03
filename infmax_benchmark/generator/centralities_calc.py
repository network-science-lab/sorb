"""Calculate available centralities for selected multilayer networks."""

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from network_diffusion.mln.functions import remove_selfloop_edges
from network_diffusion.mln.mlnetwork import MLNetworkActor, MultilayerNetwork
from tqdm import tqdm
from tqdm.contrib.concurrent import process_map

from data.tsds_utils.loaders.constants import (
    CENTRALITY_FUNCTIONS,
)
from infmax_benchmark.datamodule.loader import load_network


def save_centralities(
    features_df: pd.DataFrame,
    network_name: str,
    network_type: str,
    save_dir: Path,
) -> None:
    save_path = save_dir / network_type
    save_path.mkdir(exist_ok=True, parents=True)
    features_df.to_csv(save_path / f"{network_name}.csv")


def calculate_centralities(
    mln_network: MultilayerNetwork,
    centrality_functions: list[Callable] | None = None,
) -> np.ndarray:
    centrality_functions = (
        centrality_functions if centrality_functions else CENTRALITY_FUNCTIONS
    )
    mln_centralities: list[dict[MLNetworkActor, float]] = [
        centrality_function(mln_network)
        for centrality_function in tqdm(
            centrality_functions,
            desc="Centralities",
        )
    ]

    features_raw = {}
    for actor in mln_network.get_actors():
        actor_centralities = [
            mln_centrality[actor] if actor in mln_centrality else 0
            for mln_centrality in mln_centralities
        ]
        features_raw[actor.actor_id] = actor_centralities

    features_df = pd.DataFrame(features_raw).T
    features_df = features_df.set_axis(
        [func.__name__ for func in centrality_functions], axis=1
    )

    return features_df


def calculate_and_save(
    data: dict[str, Any],
    net_path: Path,
) -> None:
    mln_network, _ = load_network(
        n_name=data["name"],
        n_type=data["type"],
        net_path=net_path,
    )
    mln_network = remove_selfloop_edges(mln_network)
    features_df = calculate_centralities(mln_network=mln_network)
    save_centralities(
        features_df=features_df,
        network_name=data["name"],
        network_type=data["type"],
        save_dir=net_path / "centrality",
    )


def process_centralities(config: dict[str, Any]) -> None:
    process_map(
        calculate_and_save,
        config["data"]["reduce"],
        [
            Path(config["base"]["output_dir"])
            for _ in range(len(config["data"]["reduce"]))
        ],
        max_workers=1,
        chunksize=1,
    )
