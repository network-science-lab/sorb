import copy
import logging
from collections.abc import Sequence

import networkx as nx
import numpy as np
import scipy.sparse as sp
from bidict import bidict
from graphslim.coarsening.coarsening_base import Coarsen
from graphslim.dataset.convertor import ei2csr
from graphslim.dataset.loader import TransAndInd
from graphslim.dataset.utils import save_reduced
from graphslim.utils import to_tensor
from networkx.classes.graph import Graph
from pygsp import graphs


def reduce_with_mapping(
    agent: Coarsen,
    data: TransAndInd,
    verbose: bool = True,
    save: bool = False,
) -> tuple[TransAndInd, dict[int, int], Graph]:
    """
    Perform graph coarsening with GraphSlim and return the reduced dataset,
    the mapping from original nodes to super-nodes, and a NetworkX graph.

    Parameters
    ----------
    agent : Coarsen
        A coarsening agent (e.g., LocalDegree, GCond, ...) implementing the
        `coarsening` and `process_coarsened` methods.
    data : TransAndInd
        A GraphSlim dataset object containing the input graph data.
    verbose : bool, default=True
        If True, print information about the coarsening process.
    save : bool, default=False
        If True, save the reduced graph data (adjacency, features, labels).

    Returns
    -------
    reduced_data : TransAndInd
        The dataset updated with coarsened adjacency (`adj_syn`),
        node features (`feat_syn`), and labels (`labels_syn`).
    supernode_mapping : dict[int, int]
        A mapping from each original node index to its assigned super-node index.
    G_nx : networkx.Graph
        The coarsened graph converted into a NetworkX graph object.

    Notes
    -----
    - If the setting is 'trans', only training nodes are retained in the reduced graph.
    - The super-node mapping is derived from the assignment matrices produced
      during coarsening.
    - Useful both for downstream ML tasks and for graph analysis in NetworkX.
    """
    cpu_data = copy.deepcopy(data)

    args = agent.args
    gps_graph = graphs.Graph(W=data.adj_full)
    try:
        candidate, C_list, Gc_list = agent.coarsening(gps_graph)
    except Exception as e:
        agent.args.reduction_rate -= 0.05
        logging.exception(e)
        logging.info(
            f"For {agent}: {agent.args.dataset} increased reduction rate to {agent.args.reduction_rate}"
        )
        return reduce_with_mapping(
            agent=agent,
            data=data,
            verbose=verbose,
            save=save,
        )

    (
        coarsen_features,
        coarsen_train_labels,
        coarsen_train_mask,
        coarsen_edge,
    ) = agent.process_coarsened(cpu_data, candidate, C_list, Gc_list)

    supernode_mapping = extract_node_to_supernode(
        candidate=candidate,
        C_list=C_list,
        Gc_list=Gc_list,
        orig_adj=data.adj_full,
        actors_map=data.actors_map,
    )

    if args.setting == "trans":
        train_idx = np.nonzero(coarsen_train_mask.numpy())[0]
        coarsen_features = coarsen_features[train_idx]
        coarsen_edge = ei2csr(coarsen_edge, coarsen_train_mask.shape[0])[
            np.ix_(train_idx, train_idx)
        ]
        coarsen_train_labels = coarsen_train_labels[train_idx]
    else:
        coarsen_edge = ei2csr(coarsen_edge, coarsen_train_mask.shape[0])

    data.adj_syn = to_tensor(coarsen_edge)
    data.feat_syn = coarsen_features
    data.labels_syn = coarsen_train_labels

    if save:
        save_reduced(data.adj_syn, data.feat_syn, data.labels_syn, args)

    # NetworkX conversion
    G_nx = nx.Graph()

    num_supernodes = data.adj_syn.shape[0]
    G_nx.add_nodes_from(range(num_supernodes))

    if isinstance(coarsen_edge, np.ndarray):
        edge_index = coarsen_edge  # (2, E)
    else:
        edge_index = np.vstack(coarsen_edge.nonzero())

    G_nx.add_edges_from(edge_index.T.tolist())

    return data, supernode_mapping, G_nx


def extract_node_to_supernode(
    candidate: Sequence[Graph],
    C_list: Sequence[np.ndarray],
    Gc_list: Sequence[graphs.Graph],
    actors_map: bidict,
    orig_adj: sp.csr_matrix | None = None,
) -> dict[int, dict[str, int | float]]:
    """
    Build mapping with importance of original nodes in super-nodes.
    """
    supernode_mapping: dict[int, dict[str, int | float]] = {}
    supernode_offset: int = 0

    inverse_actors_map = actors_map.inverse

    degrees = None
    if orig_adj is not None:
        degrees = np.array(orig_adj.sum(axis=1)).flatten()

        for H, C, Gc in zip(candidate, C_list, Gc_list):
            orig_nodes = list(H.info["orig_idx"])

            for orig_local_idx, orig_global_idx in enumerate(orig_nodes):
                super_local = int(np.argmax(C[:, orig_local_idx]))
                super_global = supernode_offset + super_local

                importance = (
                    float(degrees[orig_global_idx]) if degrees is not None else 1.0
                )

                original_key = inverse_actors_map[orig_global_idx]
                supernode_mapping[original_key] = {
                    "supernode": super_global,
                    "importance": importance,
                }

            supernode_offset += Gc.W.shape[0]

    # fallbacke pruned nodes
    if orig_adj is not None:
        orig_to_super = {
            actors_map[key]: val["supernode"]
            for key, val in supernode_mapping.items()
        }

        for map_node, node_id in actors_map.items():

            if map_node in supernode_mapping:
                continue

            neighbors = orig_adj[node_id].indices

            neighbor_supernodes = [
                orig_to_super[n]
                for n in neighbors
                if n in orig_to_super
            ]

            if neighbor_supernodes:
                supernode = int(np.bincount(neighbor_supernodes).argmax())
            else:
                supernode = int(np.bincount(list(orig_to_super.values())).argmax())

            importance = float(degrees[node_id]) if degrees is not None else 0.0

            supernode_mapping[map_node] = {
                "supernode": supernode,
                "importance": importance,
            }

    return supernode_mapping
