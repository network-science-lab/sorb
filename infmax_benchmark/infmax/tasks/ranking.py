import json
import logging
import re
import sys
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from infmax_benchmark.infmax.models import BaseChoice, GroundTruth
from infmax_benchmark.infmax.tasks import parse_coarsened_mapping
from infmax_benchmark.utils.os import append_json_records
from infmax_benchmark.utils.simulation import Network
from infmax_benchmark.utils.wraps import log_execution


def _ranking_case_computed(
    path: Path, net_type: str, net_name: str, protocol: Any, p: Any
) -> bool:
    """Whether a (net_type, net_name, protocol, p) ranking record already exists in `path`.
    """
    if not path.exists():
        return False
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return any(
        r.get("net_type") == net_type
        and r.get("net_name") == net_name
        and r.get("protocol") == protocol
        and r.get("p") == p
        for r in records
    )


def compute_gt(
    config: dict[str, Any],
    task: dict[str, Any],
) -> None:
    infmax_models = ({"name": "ground_truth", "class": GroundTruth.__name__},)
    infmax_models = {
        "ground_truth": GroundTruth(
            exposed_weight=task["spreading_potential_score"]["exposed_weight"],
            simulation_length_weight=task["spreading_potential_score"][
                "simulation_length_weight"
            ],
            peak_infected_weight=task["spreading_potential_score"][
                "peak_infected_weight"
            ],
            peak_iteration_weight=task["spreading_potential_score"][
                "peak_iteration_weight"
            ],
        )
    }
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
        ifm_results = []
        paths = list(
            (Path(config["base"]["output_dir"]) / data["type"]).iterdir()
        )

        p_bar.set_description_str(f"[{name}]-{data['type']}/{len(paths)}")

        save_path = Path(config["base"]["output_dir"]) / "tasks" / task["name"]
        save_path.mkdir(exist_ok=True, parents=True)
        out_file = save_path / f"{name}.json"
        if _ranking_case_computed(
            out_file,
            net_type=data["type"],
            net_name=data["name"],
            protocol=config["data"]["icm"]["protocol"],
            p=config["data"]["icm"]["p"],
        ):
            continue  # already computed -- lets a crashed run resume

        net = Network.from_str(
            net_path=config["base"]["output_dir"],
            n_type=data["type"],
            n_name=data["name"],
        )

        partial_result = process_case(
            repetitions_stochastic=task["stochastic_infmax"],
            ifm_obj=model,
            inv_net=net,
            inv_proto=config["data"]["icm"]["protocol"],
            inv_p=config["data"]["icm"]["p"],
            reduction_name=None,
            base_net_name="",
        )
        ifm_results.append(partial_result)

        append_json_records(out_file, ifm_results)


def compute_rankings(
    config: dict[str, Any],
    task: dict[str, Any],
) -> None:
    compute_gt(
        config=config,
        task=task,
    )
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
    pattern = (
        "("
        + "|".join(
            sorted(
                map(
                    re.escape,
                    [net["name"] for net in config["data"]["reduce"]],
                ),
                key=len,
                reverse=True,
            )
        )
        + ")"
    )
    for (name, model), data in p_bar:
        paths = list(
            (Path(config["base"]["output_dir"]) / data["type"]).iterdir()
        )
        for idx, n_name in enumerate(paths):
            ifm_results = []
            split = n_name.name.split(f"_{data['type']}")
            reduction_name = split[0]
            ifm_name = f"{reduction_name}_{name}" if len(split) > 1 else name

            p_bar.set_description_str(
                f"[{ifm_name}]-{data['type']}-{idx}/{len(paths)}"
            )

            save_path = (
                Path(config["base"]["output_dir"]) / "tasks" / task["name"]
            )
            save_path.mkdir(exist_ok=True, parents=True)
            out_file = save_path / f"{ifm_name}.json"
            stored_net_name = n_name.name.replace(f"{reduction_name}_", "")
            if _ranking_case_computed(
                out_file,
                net_type=data["type"],
                net_name=stored_net_name,
                protocol=config["data"]["icm"]["protocol"],
                p=config["data"]["icm"]["p"],
            ):
                continue  # already computed -- lets a crashed run resume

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
                base_net_name=re.search(pattern, net.n_name).group(1),
            )
            ifm_results.append(partial_result)

            append_json_records(out_file, ifm_results)


@log_execution
def process_case(
    repetitions_stochastic: Any,
    ifm_obj: BaseChoice,
    inv_net: Any | Network,
    inv_proto: Any,
    inv_p: Any,
    base_net_name: str,
    reduction_name: str | None,
) -> dict[str, Any]:
    inv_seeds = []
    try:
        for _ in range(
            repetitions_stochastic
            if hasattr(ifm_obj, "is_stochastic") and ifm_obj.is_stochastic
            else 1
        ):
            nb_seeds = (
                len(inv_net.mapping)
                if inv_net.mapping
                else len(inv_net.n_graph_pt.actors_map)
            )
            repetition_seeds = ifm_obj(
                network_pt=inv_net.n_graph_pt,
                network_nx=inv_net.n_graph_nx,
                net_type=inv_net.n_type,
                net_name=inv_net.n_name,
                protocol=inv_proto,
                mapping=inv_net.mapping,
                p=inv_p,
                nb_seeds=nb_seeds,
                net_path=inv_net.net_path,
                base_net_name=base_net_name,
            )

            if isinstance(repetition_seeds, pd.DataFrame):
                repetition_seeds = repetition_seeds.index.to_list()
            if inv_net.mapping:
                nb_seeds = len(inv_net.mapping)
                repetition_seeds = parse_coarsened_mapping(
                    result_ranking=repetition_seeds,
                    mapping=inv_net.mapping,
                    nb_seeds=len(inv_net.mapping),
                )
            repetition_seeds = repetition_seeds[:nb_seeds]

            inv_seeds.append(repetition_seeds)
    except BaseException as e:
        logging.exception(
            f"\nEvaluation failed for case: {ifm_obj}; {inv_net}; {inv_proto}; {inv_p}"
        )
        raise e

    return {
        "net_type": inv_net.n_type,
        "net_name": (
            inv_net.n_name.replace(f"{reduction_name}_", "")
            if reduction_name
            else inv_net.n_name
        ),
        "protocol": inv_proto,
        "p": inv_p,
        "seed_sets": inv_seeds,
    }
