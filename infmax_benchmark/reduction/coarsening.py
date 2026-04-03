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

MAX_FALLBACK_ATTEMPTS = 10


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
    - On failure, retries at a lower rate (``agent.args.reduction_rate -= 0.05``), up to
      ``MAX_FALLBACK_ATTEMPTS`` times; ``agent.args.fallback_attempts`` counts how many
      retries this call took, and ``agent.args.reduction_rate`` after return holds the
      *achieved* rate, which callers should compare against the originally requested one
      (see ``infmax_benchmark.reduction.pipeline.reduce_graph``) rather than assume they match.
    """
    cpu_data = copy.deepcopy(data)

    args = agent.args
    gps_graph = graphs.Graph(W=data.adj_full)
    try:
        candidate, C_list, Gc_list = agent.coarsening(gps_graph)
    except Exception as e:
        attempts = getattr(agent.args, "fallback_attempts", 0)
        if attempts >= MAX_FALLBACK_ATTEMPTS:
            raise RuntimeError(
                f"Coarsening did not converge for {agent} ({agent.args.dataset}) after "
                f"{MAX_FALLBACK_ATTEMPTS} rate fallbacks (last attempted rate="
                f"{agent.args.reduction_rate:.3f})"
            ) from e
        agent.args.fallback_attempts = attempts + 1
        agent.args.reduction_rate = max(agent.args.reduction_rate - 0.05, 0.0)
        logging.exception(e)
        logging.info(
            f"For {agent}: {agent.args.dataset} lowered reduction rate to "
            f"{agent.args.reduction_rate} (fallback attempt {agent.args.fallback_attempts}/"
            f"{MAX_FALLBACK_ATTEMPTS})"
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
    # extract_node_to_supernode numbers the actors left out of coarsening from
    # sum(|Gc|) on, which must be the node count of the reduced graph, or those
    # singleton ids would collide with real super-nodes.
    assert num_supernodes == sum(Gc.W.shape[0] for Gc in Gc_list), (
        num_supernodes, sum(Gc.W.shape[0] for Gc in Gc_list))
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

    # Actors left without a super-node: graphslim coarsens only connected components with
    # more than 10 nodes (Coarsen.coarsening), so actors of smaller components (and
    # isolated ones) are not in any C. Each of them becomes its own singleton super-node
    # with a new id after the last coarsened one (supernode_offset == number of nodes of
    # the coarsened graph). Such a super-node is not a node of the reduced graph, so no IM
    # model ranks it, and parse_coarsened_mapping appends these actors at the end of the
    # ranking by importance (degree). Earlier they were sent to the most frequent
    # super-node among neighbours, and since their neighbours are in the same small
    # component, all of them ended in one global super-node (34% of actors on arxiv).
    if orig_adj is not None:
        next_supernode = supernode_offset
        for map_node, node_id in actors_map.items():

            if map_node in supernode_mapping:
                continue

            importance = float(degrees[node_id]) if degrees is not None else 0.0

            supernode_mapping[map_node] = {
                "supernode": next_supernode,
                "importance": importance,
            }
            next_supernode += 1

    return supernode_mapping
