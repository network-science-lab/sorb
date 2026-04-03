import zlib
import logging
import sys
from itertools import product
from typing import Any, Callable

from graphslim.config import cli
from graphslim.dataset.loader import TransAndInd
from networkx.classes.graph import Graph
from tqdm import tqdm

from infmax_benchmark.data_models.mln_hetero_data import MLNHeteroData
from infmax_benchmark.datamodule.loader import get_datasets
from infmax_benchmark.reduction.coarsening import reduce_with_mapping
from infmax_benchmark.reduction.sparsification import reduce
from infmax_benchmark.utils.reduction import reduced_graph_paths, save_reduced_graph
from infmax_benchmark.utils.wraps import log_execution


def reduce_and_save(config: dict[str, Any]) -> None:
    if not config.get("reduction"):
        logging.info(
            "Reducing pipeline can not be started without configuration, aborting"
        )
        return

    logging.info("Reducing pipeline has started")
    dataset = get_datasets(config)["full"]

    iter_product = product(
        config["reduction"]["reduction_model"],
        config["reduction"]["reduction_rate"],
        range(len(dataset)),
    )
    total = (
        len(config["reduction"]["reduction_model"])
        * len(config["reduction"]["reduction_rate"])
        * len(range(len(dataset)))
    )
    p_bar = tqdm(
        iter_product,
        desc="reduce_and_save",
        file=sys.__stdout__,
        total=total,
    )
    for agent_class, reduction_rate, network_idx in p_bar:
        mln = dataset.get(network_idx)

        p_bar.set_description_str(
            f"[{agent_class.__name__}]-r_{reduction_rate}-{mln.network_type}_{mln.network_name}"
        )

        if hasattr(agent_class, "coarsening"):
            reduce_fn = reduce_with_mapping
            reduction_type = "coarsening"
        elif hasattr(agent_class, "edge_cutter"):
            reduce_fn = reduce
            reduction_type = "sparsification"
        else:
            raise ValueError(
                f"{agent_class} does not have any known reduction function"
            )

        gs_config = _setup_graph_slim(
            config=config,
            reduction_rate=reduction_rate,
            reduction_model_type=reduction_type,
        )
        
        _, meta_dir = reduced_graph_paths(
            output_dir=config["base"]["output_dir"],
            network_type=mln.network_type,
            network_name=mln.network_name,
            agent_name=agent_class.__name__,
            reduction_rate=config["graph_slim"].real_reduction_rate,
        )
        if (meta_dir / ".complete").exists():
            continue
        
        logging.info(
            f"Reducing: {mln.network_type}/{mln.network_name}; {agent_class.__name__}; {reduction_rate}"
        )

        y_relations = reduce_graph(
            config=gs_config,
            mln=mln,
            agent_class=agent_class,
            reduce_fn=reduce_fn,
        )

        save_reduced_graph(
            mln=mln,
            agent_name=agent_class.__name__,
            config=config,
            y_relations=y_relations,
        )

    logging.info("Reducing pipeline has ended")


def _setup_graph_slim(
    config: dict[str, Any],
    reduction_rate: float,
    reduction_model_type: str,
) -> dict[str, Any]:
    args = cli(args=[], standalone_mode=False)
    args.reduction_rate = reduction_rate
    args.gpu_id = config["reduction"]["gpu_id"]
    args.device = config["base"]["device"]
    args.epochs = config["reduction"]["epochs"]
    args.save_path = f"{config['base']['output_dir']}/reduction_checkpoints"

    if reduction_model_type == "sparsification":
        import networkit as nk

        # Deliberately pinned to 1, not tied to base.number_of_threads: several networkit
        # sparsifiers (ForestFire/TSpanner in particular) are unstable under multithreading.
        # Do not parallelize this.
        nk.engineering.setNumberOfThreads(1)
        args.reduction_rate = 1 - reduction_rate

    args.fallback_attempts = 0
    config["graph_slim"] = args
    config["graph_slim"].real_reduction_rate = reduction_rate

    return config


@log_execution
def reduce_graph(
    config: dict[str, Any],
    mln: MLNHeteroData,
    agent_class: type,
    reduce_fn: Callable[
        [type, TransAndInd], tuple[TransAndInd, dict[int, int], Graph]
    ],
) -> dict[str, dict[str, Any]]:
    """Core function that handles graph reduction based on the provided configuration.

    `mln_reduction_strategy` controls how the (single-layer) reduction method sees a
    multilayer network -- see README.md's "Multilayer reduction strategies" table:
    `multigraph` flattens all layers into one multigraph, keeping parallel edges from
    different layers (the main paper's default); `merged` flattens and collapses parallel
    edges into one; `sequential` reduces each layer independently, never flattening (the
    only one of the three that is a native multirelational reduction). Diffusion and
    evaluation always run on the original multilayer network regardless of this choice.

    Args:
        config (dict[str, Any]): Reduction configuration. Crucial values include
            `mln_reduction_strategy` and `reduction_rate`.
        mln (MLNHeteroData): Graph object to be reduced.
        agent_class (type): Reduction algorithm class object.
        reduce_fn (Callable[[type, TransAndInd], tuple[TransAndInd, dict[int, int], Graph]]):
            The reduction function to be used. Depending on the algorithm type
            (sparsification or coarsening), the proper function must be provided.

    Raises:
        ValueError: Raised if the reduction strategy is not one of
            'multigraph', 'merged', or 'sequential'.

    Returns:
        dict[str, dict[str, Any]]: Reduced MLN. The outer dictionary is keyed by relation name.
            Each inner dictionary contains:
                - the reduced `nx.Graph`
                - a mapping (for coarsening-based algorithms) that provides information
                about the assignment of original nodes to supernodes, along with
                their importance.
                - `reduction_meta`: requested vs. achieved reduction rate and how many
                rate-fallback retries it took (see the ``sequential`` note below).
    """

    num_relations = (
        len(mln.edge_index_dict)
        if config["reduction"].get("mln_reduction_strategy", "")
        == "sequential"
        else 1
    )

    is_sparsification = hasattr(agent_class, "edge_cutter")
    # `config["graph_slim"]` (== every `agent.args` below) is one object shared across all
    # layers of this call. Under `sequential`, a rate fallback on layer i would otherwise
    # leak its lowered rate into layer i+1's agent -- reset both before each layer so a
    # struggling layer never contaminates the others' requested rate.
    requested_rate_internal = config["graph_slim"].reduction_rate

    y_relations = {}
    for layer_idx in range(num_relations):
        config["graph_slim"].reduction_rate = requested_rate_internal
        config["graph_slim"].fallback_attempts = 0

        if config["reduction"]["mln_reduction_strategy"] == "multigraph":
            layer_name, slim_data = mln.to_merged_slim_data()
        elif config["reduction"]["mln_reduction_strategy"] == "merged":
            layer_name, slim_data = mln.to_merged_slim_data(merge=True)
        elif config["reduction"]["mln_reduction_strategy"] == "sequential":
            layer_name, slim_data = mln.to_slim_data(layer_idx)
        else:
            raise ValueError("Incorrect MLN reduction strategy")

        agent = agent_class(
            setting=config["reduction"]["trans_setting"],
            data=slim_data,
            args=config["graph_slim"],
        )

        mapped_layer_name = "-".join(
            [
                key
                for key, value in mln.layers_map.items()
                if value in layer_name[1]
            ]
        )
        agent.args.dataset = (
            f"{mln.network_type}_{mln.network_name}_{mapped_layer_name}"
        )

        slim_data.actors_map = mln.actors_map
        # Per-case seed for sparsifiers that draw from numpy (TSpanner): the result of one
        # (network, layer, method, rate) case must not depend on how many cases were reduced
        # earlier in the same process, e.g. after a crash-resume skipped finished ones.
        # Node numbering of non-multiplex networks also depends on PYTHONHASHSEED (set order
        # in network_diffusion), so cross-process reproducibility needs a fixed PYTHONHASHSEED.
        agent.args.case_seed = zlib.crc32(
            f"{config['base']['random_seed']}|{config['reduction'].get('mln_reduction_strategy')}|"
            f"{agent.args.dataset}|{agent_class.__name__}|"
            f"{config['graph_slim'].real_reduction_rate}".encode()
        )
        # Simple undirected edges of the input: edge_index lists each edge in both
        # directions (and may carry parallel copies), the reduced graph is a simple graph.
        n_edges_before = len(
            {(min(u, v), max(u, v)) for u, v in slim_data.edge_index.t().tolist() if u != v}
        )

        _, _supernode_mapping, _G_nx = reduce_fn(
            agent=agent,
            data=slim_data,
        )

        # Sparsification: measured share of removed edges (methods such as TSpanner may stop
        # before the requested size). Coarsening: the requested node rate, as before.
        if is_sparsification:
            achieved_rate = (
                1 - _G_nx.number_of_edges() / n_edges_before if n_edges_before else 0.0
            )
        else:
            achieved_rate = config["graph_slim"].reduction_rate
        y_relations[layer_name] = {
            "graph": _G_nx,
            "mapping": _supernode_mapping,
            "reduction_meta": {
                "requested_rate": config["graph_slim"].real_reduction_rate,
                "achieved_rate": achieved_rate,
                "fallback_attempts": config["graph_slim"].fallback_attempts,
                "strategy": config["reduction"].get("mln_reduction_strategy"),
                "method": agent_class.__name__,
                "reduction_type": "sparsification" if is_sparsification else "coarsening",
                "n_actors": len(mln.actors_map),
                "n_edges_before": n_edges_before,
                "n_edges_after": _G_nx.number_of_edges(),
            },
        }

    return y_relations
