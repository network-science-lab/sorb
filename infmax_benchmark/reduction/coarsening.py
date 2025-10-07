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
            f"For {agent}: {args.dataset} increased reduction rate to {agent.args.reduction_rate}"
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
    if not sp.issparse(coarsen_edge):
        coarsen_edge = sp.csr_matrix(coarsen_edge)
    G_nx = nx.from_scipy_sparse_array(coarsen_edge)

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

    # stopnie wierzchołków (opcjonalne)
    degrees = None
    if orig_adj is not None:
        degrees = np.array(orig_adj.sum(axis=1)).flatten()

    for H, C, Gc in zip(candidate, C_list, Gc_list):
        orig_nodes: list[int] = list(H.info["orig_idx"])
        for orig_local_idx, orig_global_idx in enumerate(orig_nodes):
            super_local: int = int(np.argmax(C[:, orig_local_idx]))
            super_global: int = supernode_offset + super_local
            importance = (
                float(degrees[orig_global_idx]) if degrees is not None else 1.0
            )
            original_key = [
                key
                for key, value in actors_map.items()
                if value == orig_global_idx
            ][0]
            supernode_mapping[original_key] = {
                "supernode": super_global,
                "importance": importance,
            }
        supernode_offset += Gc.W.shape[0]

    # Fallback – pruned nodes
    for map_node, node_id in actors_map.items():
        if map_node not in supernode_mapping:
            importance = (
                float(degrees[node_id]) if degrees is not None else 0.0
            )
            supernode_mapping[map_node] = {
                "supernode": supernode_offset,
                "importance": importance,
            }
            supernode_offset += 1

    return supernode_mapping
