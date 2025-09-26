import json
from pathlib import Path
from typing import Any

import networkx as nx
from graphslim.coarsening import AffinityGs, VariationNeighborhoods
from graphslim.sparsification import GSpar, LocalDegree

from infmax_benchmark.data_models.mln_hetero_data import MLNHeteroData


AVAILABLE_AGENTS = {
    "VariationNeighborhoods": VariationNeighborhoods,
    "AffinityGs": AffinityGs,
    "LocalDegree": LocalDegree,
    "GSpar": GSpar,
}


def save_reduced_graph(
    mln: MLNHeteroData,
    agent_name: str,
    config: dict[str, Any],
    y_relations: dict[str, dict[str, Any]],
) -> None:
    reduction_rate = str(config["graph_slim"].real_reduction_rate).replace(
        ".", "_"
    )
    save_dir = Path(
        f"{config['hydra']['runtime']['output_dir']}/{mln.network_type}/{reduction_rate}_{agent_name}_{mln.network_name}"
    )
    save_dir.mkdir(exist_ok=True, parents=True)

    for layer_key in y_relations.keys():
        _, relation, _ = layer_key
        relation = "-".join(
            [key for key, value in mln.layers_map.items() if value in relation]
        )
        mapping = y_relations[layer_key]["mapping"]
        graph = y_relations[layer_key]["graph"]

        if not mapping:
            nx_mapping = {value: key for key, value in mln.actors_map.items()}
            graph = nx.relabel_nodes(graph, nx_mapping)

        nx.write_adjlist(
            G=graph,
            path=f"{str(save_dir)}/{relation}.adjlist",
        )
        if mapping:
            assert len(mln.actors_map) == len(mapping)

            parsed_mapping = {}
            for key, item in mapping.items():
                parsed_key = [
                    actor_key
                    for actor_key, actor_value in mln.actors_map.items()
                    if actor_value == key
                ]
                assert len(parsed_key) == 1
                parsed_key = parsed_key[0]
                parsed_mapping[parsed_key] = item

            with open(
                file=f"{str(save_dir)}/{relation}_mapping.json",
                mode="w",
                encoding="utf-8",
            ) as f:
                json.dump(parsed_mapping, f, indent=4)
