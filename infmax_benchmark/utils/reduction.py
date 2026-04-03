import json
from pathlib import Path
from typing import Any
import copy

import networkx as nx
from graphslim.coarsening import VariationNeighborhoods
from graphslim.sparsification import GSpar, LocalDegree

from infmax_benchmark.data_models.mln_hetero_data import MLNHeteroData
from graphslim.sparsification.edge_sparsification_base import EdgeSparsifier
import networkit as nk
from torch_geometric.utils.convert import from_networkit
import numpy as np
import scipy as sp
from pygsp import graphs

from graphslim.coarsening.utils import get_proximity_measure, \
    matching_optimal, matching_greedy, get_coarsening_matrix, coarsen_matrix, coarsen_vector, zero_diag

from graphslim.coarsening.coarsening_base import Coarsen


class Identity(EdgeSparsifier):
    """No reduction: returns every edge of the input (r=0 reference point).

    Used with reduction_rate 0.0 to measure the representation alone: the pipeline
    stores the result as a simple nx.Graph (parallel edges collapsed), so the IM model
    sees the flattened union of layers without any edge removed.
    """

    def __init__(self, setting, data, args, **kwargs):
        super().__init__(setting, data, args, **kwargs)

    def edge_cutter(self, G):
        edge_index, edge_attr = from_networkit(G)
        return edge_index, edge_attr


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

class TSpanner(EdgeSparsifier):
    def __init__(self, setting, data, args, **kwargs):
        super(TSpanner, self).__init__(setting, data, args, **kwargs)

    def edge_cutter(self, G):
        """Greedy edge removal with a distance threshold `args.ts`.

        `args.reduction_rate` is the fraction of edges to KEEP (the pipeline passes 1 - r).
        The input is first reduced to a simple graph: edge_index lists every undirected edge
        in both directions, and a duplicate always has a 1-hop alternative, so keeping
        duplicates would spend the budget without removing structure. The output is a simple
        graph anyway. Edges are visited once in random order; an edge is removed only if its
        endpoints stay within `args.ts` hops in the current graph (at removal time, not a global
        stretch bound), otherwise it is kept. Stops at the target size or when every edge was
        visited, so connected components are preserved and the achieved reduction can be
        smaller than requested.
        """
        args = self.args
        H = copy.deepcopy(G)
        H.removeSelfLoops()
        H.removeMultiEdges()
        target = int(round(H.numberOfEdges() * args.reduction_rate))
        edges = list(H.iterEdges())

        case_seed = getattr(args, "case_seed", None)
        rng = np.random.default_rng(case_seed) if case_seed is not None else np.random
        for idx in rng.permutation(len(edges)):
            if H.numberOfEdges() <= target:
                break
            u, v = edges[idx]
            H.removeEdge(u, v)
            dist = nk.distance.BidirectionalBFS(H, u, v).run().getDistance()
            if dist > args.ts:
                H.addEdge(u, v)

        if args.verbose:
            nk.overview(H)
        edge_index, edge_attr = from_networkit(H)
        return edge_index, edge_attr



class AffinityGs(Coarsen):


    def coarsen(self, G):
        K = 10
        r = self.args.reduction_rate if self.args.reduction_rate else 0.5
        max_levels = 10
        Uk = None
        lk = None
        max_level_r = 0.99,
        r = np.clip(r, 0, 0.999)
        G0 = G
        N = G.N

        # Current and target graph sizes
        n, n_target = N, np.ceil((1 - r) * N)

        C = sp.sparse.eye(N, format="csc")
        Gc = G

        Call, Gall = [], []
        Gall.append(G)
        method = "affinity_GS"
        algorithm = self.args.coarsen_strategy  # Default coarsening strategy is 'greedy'

        for level in range(1, max_levels + 1):
            G = Gc

            # How much more we need to reduce the current graph
            r_cur = np.clip(1 - n_target / n, 0.0, max_level_r)

            weights = get_proximity_measure(G, method, K=K)

            if algorithm == "optimal":
                # The edge-weight should be light at proximal edges
                weights = -weights
                if "rss" not in method:
                    weights -= min(weights)
                coarsening_list = matching_optimal(G, weights=weights, r=r_cur)

            elif algorithm == "greedy":
                coarsening_list = matching_greedy(G, weights=weights, r=r_cur)

            iC = get_coarsening_matrix(G, coarsening_list)

            if iC.shape[1] - iC.shape[0] <= 2:
                break  # Avoid too many levels for so few nodes

            C = iC.dot(C)
            Call.append(iC)

            Wc = zero_diag(coarsen_matrix(G.W, iC))  # Coarsen and remove self-loops
            Wc = (Wc + Wc.T) / 2  # This is only needed to avoid pygsp complaining for tiny errors

            if not hasattr(G, "coords"):
                Gc = graphs.Graph(Wc)
            else:
                Gc = graphs.Graph(Wc, coords=coarsen_vector(G.coords, iC))
            Gall.append(Gc)

            n = Gc.N

            if n <= n_target:
                break

        return C, Gc, Call, Gall


AVAILABLE_AGENTS = {
    "VariationNeighborhoods": VariationNeighborhoods,
    "AffinityGs": AffinityGs,
    "LocalDegree": LocalDegree,
    "GSpar": GSpar,
    "ForestFire": ForestFire,
    "TSpanner": TSpanner,
    "Random": Random,
    "Identity": Identity,
}


def reduced_graph_paths(
    output_dir: str,
    network_type: str,
    network_name: str,
    agent_name: str,
    reduction_rate: float | str,
) -> tuple[Path, Path]:
    rr = str(reduction_rate).replace(".", "_")
    save_dir = Path(f"{output_dir}/{network_type}/{rr}_{agent_name}_{network_name}")
    meta_dir = Path(f"{output_dir}/reduction_meta/{network_type}/{rr}_{agent_name}_{network_name}")
    return save_dir, meta_dir


def save_reduced_graph(
    mln: MLNHeteroData,
    agent_name: str,
    config: dict[str, Any],
    y_relations: dict[str, dict[str, Any]],
) -> None:
    save_dir, meta_dir = reduced_graph_paths(
        output_dir=config["base"]["output_dir"],
        network_type=mln.network_type,
        network_name=mln.network_name,
        agent_name=agent_name,
        reduction_rate=config["graph_slim"].real_reduction_rate,
    )
    save_dir.mkdir(exist_ok=True, parents=True)

    for layer_key in y_relations.keys():
        relation = layer_key[1] if len(list(y_relations)) > 1 else "full"
        mapping = y_relations[layer_key]["mapping"]
        graph = y_relations[layer_key]["graph"]
        reduction_meta = y_relations[layer_key].get("reduction_meta")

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

        # Requested vs. achieved reduction rate (they can diverge on a rate fallback,
        # infmax_benchmark/reduction/{coarsening,sparsification}.py) -- one file per layer
        # since `sequential` runs one independent reduction per layer. Written under
        # meta_dir, not save_dir -- see reduced_graph_paths()'s docstring.
        if reduction_meta is not None:
            meta_dir.mkdir(exist_ok=True, parents=True)
            with open(
                file=f"{str(meta_dir)}/{relation}.json",
                mode="w",
                encoding="utf-8",
            ) as f:
                json.dump(reduction_meta, f, indent=4)

    meta_dir.mkdir(exist_ok=True, parents=True)
    (meta_dir / ".complete").touch()
