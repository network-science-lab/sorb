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
from infmax_benchmark.utils.reduction import save_reduced_graph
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
    args = cli(standalone_mode=False)
    args.reduction_rate = reduction_rate
    args.gpu_id = config["reduction"]["gpu_id"]
    args.device = config["reduction"]["device"]
    args.epochs = config["reduction"]["epochs"]
    args.save_path = (
        f"{config['hydra']['runtime']['output_dir']}/reduction_checkpoints"
    )

    if reduction_model_type == "sparsification":
        import networkit as nk

        nk.engineering.setNumberOfThreads(1)
        args.reduction_rate = 1 - reduction_rate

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
    num_relations = (
        len(mln.edge_index_dict)
        if config["reduction"].get("mln_reduction_strategy", "")
        == "sequential"
        else 1
    )

    y_relations = {}
    for layer_idx in range(num_relations):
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

        _, _supernode_mapping, _G_nx = reduce_fn(
            agent=agent,
            data=slim_data,
        )

        y_relations[layer_name] = {
            "graph": _G_nx,
            "mapping": _supernode_mapping,
        }

    return y_relations
