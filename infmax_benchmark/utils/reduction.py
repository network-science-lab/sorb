import json
from pathlib import Path
from typing import Any

import networkx as nx
from graphslim.coarsening import AffinityGs, VariationNeighborhoods
from graphslim.sparsification import GSpar, LocalDegree, TSpanner

from infmax_benchmark.data_models.mln_hetero_data import MLNHeteroData
from graphslim.sparsification.edge_sparsification_base import EdgeSparsifier
import networkit as nk
from torch_geometric.utils.convert import from_networkit


class Random(EdgeSparsifier):
    def __init__(self, setting, data, args, **kwargs):
        super().__init__(setting, data, args, **kwargs)

    def edge_cutter(self, G):
        args = self.args

        EdgeSparsifier = nk.sparsification.RandomEdgeSparsifier()
        Graph = EdgeSparsifier.getSparsifiedGraphOfSize(G, args.reduction_rate)
        if args.verbose:
            nk.overview(Graph)
        edge_index, edge_attr = from_networkit(Graph)

        return edge_index, edge_attr

class ForestFire(EdgeSparsifier):
    def __init__(self, setting, data, args, **kwargs):
        super().__init__(setting, data, args, **kwargs)

    def edge_cutter(self, G):
        args = self.args

        EdgeSparsifier = nk.sparsification.ForestFireSparsifier(0.5, 0.5)
        Graph = EdgeSparsifier.getSparsifiedGraphOfSize(G, args.reduction_rate)
        if args.verbose:
            nk.overview(Graph)
        edge_index, edge_attr = from_networkit(Graph)

        return edge_index, edge_attr



AVAILABLE_AGENTS = {
    "VariationNeighborhoods": VariationNeighborhoods,
    "AffinityGs": AffinityGs,
    "LocalDegree": LocalDegree,
    "GSpar": GSpar,
    "ForestFire": ForestFire,
    "TSpanner": TSpanner,
    "Random": Random,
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
        f"{config['base']['output_dir']}/{mln.network_type}/{reduction_rate}_{agent_name}_{mln.network_name}"
    )
    save_dir.mkdir(exist_ok=True, parents=True)

    for layer_key in y_relations.keys():
        relation = layer_key[1] if len(list(y_relations)) > 1 else "full"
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

            with open(
                file=f"{str(save_dir)}/{relation}_mapping.json",
                mode="w",
                encoding="utf-8",
            ) as f:
                json.dump(mapping, f, indent=4)
