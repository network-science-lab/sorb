import json
import logging
import sys
from itertools import product
from pathlib import Path
from typing import Any

from tqdm import tqdm

from infmax_benchmark.infmax.loader import load_infmax_models
from infmax_benchmark.infmax.models import BaseChoice
from infmax_benchmark.utils.simulation import Network
from infmax_benchmark.utils.wraps import log_execution


def compute_rankings(
    config: dict[str, Any],
    task: dict[str, Any],
) -> None:
    infmax_models = config["infmax"]["infmax_models"]

    iter_product = product(
        infmax_models.items(),
        config["data"]["reduce"],
    )
    total = len(infmax_models) * len(config["data"]["reduce"])
    p_bar = tqdm(
        iter_product,
        desc="compute_rankings",
        file=sys.__stdout__,
        total=total,
    )
    for (name, model), data in p_bar:
        paths = list(
            (Path(config["base"]["output_dir"]) / data["type"]).iterdir()
        )
        for idx, n_name in enumerate(paths):
            ifm_results = []
            reduction_name = n_name.name.split(f"_{data['type']}")[0]
            ifm_name = f"{reduction_name}_{name}"

            p_bar.set_description_str(
                f"[{ifm_name}]-{data['type']}-{idx}/{len(paths)}"
            )

            net = Network.from_str(
                net_path=config["base"]["output_dir"],
                n_type=data["type"],
                n_name=n_name.name,
            )

            partial_result = process_case(
                repetitions_stochastic=task["stochastic_infmax"],
                ifm_obj=model,
                inv_net=net,
                inv_proto=config["data"]["icm"]["protocol"],
                inv_p=config["data"]["icm"]["p"],
                reduction_name=reduction_name,
            )
            ifm_results.append(partial_result)

            save_path = (
                Path(config["base"]["output_dir"]) / "tasks" / task["name"]
            )
            save_path.mkdir(exist_ok=True, parents=True)
            if (save_path / f"{ifm_name}.json").exists():
                with open(save_path / f"{ifm_name}.json", "r") as file:
                    prev_results = json.load(file)
                    prev_results.extend(ifm_results)
                    ifm_results = prev_results
            with open(save_path / f"{ifm_name}.json", "w") as file:
                json.dump(
                    ifm_results,
                    file,
                    indent=4,
                )


@log_execution
def process_case(
    repetitions_stochastic: Any,
    ifm_obj: BaseChoice,
    inv_net: Any | Network,
    inv_proto: Any,
    inv_p: Any,
    reduction_name: str,
) -> dict[str, Any]:
    inv_seeds = []
    try:
        for _ in range(repetitions_stochastic if ifm_obj.is_stochastic else 1):
            repetition_seeds = ifm_obj(
                network_pt=inv_net.n_graph_pt,
                network_nx=inv_net.n_graph_nx,
                net_type=inv_net.n_type,
                net_name=inv_net.n_name,
                protocol=inv_proto,
                mapping=inv_net.mapping,
                p=inv_p,
                nb_seeds=len(inv_net.n_graph_pt.actors_map),
            )
            inv_seeds.append(repetition_seeds)
    except BaseException as e:
        logging.exception(
            f"\nEvaluation failed for case: {ifm_obj}; {inv_net}; {inv_proto}; {inv_p}"
        )
        raise e

    return {
        "net_type": inv_net.n_type,
        "net_name": inv_net.n_name.replace(f"{reduction_name}_", ""),
        "protocol": inv_proto,
        "p": inv_p,
        "seed_sets": inv_seeds,
    }
