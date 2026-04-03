import logging

import networkit as nk
import networkx as nx
import scipy.sparse as sp
from graphslim.dataset import ei2csr, save_reduced
from graphslim.dataset.convertor import pyg_to_networkit
from graphslim.dataset.loader import TransAndInd
from graphslim.sparsification.edge_sparsification_base import EdgeSparsifier
from graphslim.utils import to_tensor
from networkx.classes.graph import Graph

MAX_FALLBACK_ATTEMPTS = 10


def reduce(
    agent: EdgeSparsifier,
    data: TransAndInd,
    verbose: bool = False,
    save: bool = False,
) -> tuple[TransAndInd, None, Graph]:
    """
    Apply edge sparsification on a graph dataset using a given sparsifier agent.

    This function converts a PyTorch Geometric-style dataset into a NetworKit
    graph, applies edge sparsification on the entire graph (as opposed to
    vertex sparsification, which is local), and updates the dataset with a
    reduced adjacency representation. Optionally, the reduced graph can be
    saved and/or printed with summary statistics.

    Parameters
    ----------
    agent : EdgeSparsifier
        An edge sparsifier instance that implements the `edge_cutter(graph)`
        method and contains configuration in `args`.
    data : TransAndInd
        A dataset object containing graph information, expected to be compatible
        with `pyg_to_networkit`.
    verbose : bool, default=False
        If True, prints a NetworKit overview of the original graph and the number
        of selected edges after sparsification.
    save : bool, default=False
        If True, saves the reduced adjacency matrix using `save_reduced`.

    Returns
    -------
    data : TransAndInd
        The input dataset updated with a new attribute `adj_syn` representing
        the sparsified adjacency matrix (as a PyTorch tensor).
    G_nx : networkx.Graph
        A NetworkX graph representation of the sparsified graph.

    Notes
    -----
    - Edge sparsification is applied globally on the whole graph.
    - The adjacency matrix is stored as both a SciPy CSR matrix (for conversion)
      and a PyTorch tensor (for downstream tasks).
    - The returned NetworkX graph may be useful for visualization or algorithms
      not covered by NetworKit.
    """
    graph = pyg_to_networkit(data)

    if verbose:
        nk.overview(graph)
    # new_edge_list, new_edge_attr = agent.edge_cutter(graph)
    try:
        new_edge_list, new_edge_attr = agent.edge_cutter(graph)
    except Exception as e:
        attempts = getattr(agent.args, "fallback_attempts", 0)
        if attempts >= MAX_FALLBACK_ATTEMPTS:
            raise RuntimeError(
                f"Sparsification did not converge for {agent} ({agent.args.dataset}) after "
                f"{MAX_FALLBACK_ATTEMPTS} rate fallbacks (last attempted keep-rate="
                f"{agent.args.reduction_rate:.3f})"
            ) from e
        agent.args.fallback_attempts = attempts + 1
        agent.args.reduction_rate = min(agent.args.reduction_rate + 0.05, 1.0)
        logging.exception(e)
        logging.info(
            f"For {agent}: {agent.args.dataset} increased reduction rate to "
            f"{agent.args.reduction_rate} (fallback attempt {agent.args.fallback_attempts}/"
            f"{MAX_FALLBACK_ATTEMPTS})"
        )
        return reduce(
            agent=agent,
            data=data,
            verbose=verbose,
            save=save,
        )

    adj_csr = ei2csr(new_edge_list, graph.numberOfNodes())
    data.adj_syn = to_tensor(adj_csr, device="cpu")

    if verbose:
        logging.info(f"selected edges: {adj_csr.nnz}")

    if save:
        args = agent.args
        save_reduced(adj_syn=data.adj_syn, args=args)

    G_nx = nx.Graph()
    G_nx.add_nodes_from(range(data.num_nodes))

    G_nx.add_edges_from(new_edge_list.T.tolist())

    assert G_nx.number_of_nodes() == data.num_nodes

    return data, None, G_nx
