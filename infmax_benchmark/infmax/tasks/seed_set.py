import sys
from pathlib import Path
from typing import Any

import re
import pandas as pd
from tqdm import tqdm

from infmax_benchmark.infmax.loader import SeedSet
from infmax_benchmark.infmax.models import BaseChoice
from infmax_benchmark.infmax.tasks import (
    load_cached_ranking,
    parse_coarsened_mapping,
    ranking_ifm_name,
)
from infmax_benchmark.utils.os import export_dataclasses
from infmax_benchmark.utils.simulation import COMBINED_P, Network
from infmax_benchmark.utils.wraps import log_execution


def compute_seed_set(
    config: dict[str, Any],
    task: dict[str, Any],
) -> None:
    p_list = (
        COMBINED_P[config["data"]["icm"]["protocol"]]
        if config["data"]["icm"]["p"] == -1
        else [config["data"]["icm"]["p"]]
    )
    infmax_models = config["infmax"]["infmax_models"]

    p_bar = tqdm(
        config["data"]["reduce"],
        desc="infmax_task_compute_seed_set",
        file=sys.__stdout__,
    )

    for data in p_bar:
        paths = list(
            (Path(config["base"]["output_dir"]) / data["type"]).iterdir()
        )
        _compute_and_export_seed_sets(
            config=config,
            task=task,
            p_list=p_list,
            infmax_models=infmax_models,
            data=data,
            p_bar=p_bar,
            paths=paths,
        )


def _compute_and_export_seed_sets(
    config: dict[str, Any],
    task: dict[str, Any],
    p_list: list[float],
    infmax_models: dict[str, BaseChoice],
    data: dict[str, str],
    p_bar: tqdm,
    paths: list[Path],
) -> None:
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
    ranking_dir = Path(config["base"]["output_dir"]) / "tasks" / "ranking"

    for n_name in paths:
        net = Network.from_str(
            net_path=config["base"]["output_dir"],
            n_type=data["type"],
            n_name=n_name.name,
        )
        base_net_name=re.search(pattern, net.n_name).group(1)
        base_net = Network.from_str(
            net_path=config["base"]["output_dir"],
            n_type=data["type"],
            n_name=base_net_name,
        )
        for percentage_seed in task['net_percentage']:
            save_path = Path(config["base"]["output_dir"]) / "tasks" / task["name"] / str(percentage_seed)
            save_path.mkdir(exist_ok=True, parents=True)
            if (save_path / f"{n_name.name}.csv").exists():
                continue  # already computed -- lets a crashed run resume

            seed_sets = []
            nb_seeds = int(len(base_net.n_graph_pt.actors_map) * percentage_seed / 100)
            for idx, p in enumerate(p_list):
                p_bar.set_description_str(
                    f"[{n_name.name}]-{data['type']}-p-{p}-{idx}/{len(p_list)}"
                )

                seed_set = get_seed_sets(
                    infmax_models=infmax_models,
                    net=net,
                    p=p,
                    nb_seeds=nb_seeds,
                    protocol=config["data"]["icm"]["protocol"],
                    repetitions_diffusion=task["stochastic_infmax"],
                    base_net_name=base_net_name,
                    ranking_dir=ranking_dir,
                )

                seed_sets.extend(seed_set)

            export_dataclasses(seed_sets, save_path / f"{n_name.name}.csv")


def get_seed_sets(
    infmax_models: dict[str, BaseChoice],
    net: Network,
    protocol: str,
    p: float,
    nb_seeds: int,
    base_net_name: str,
    repetitions_diffusion: int = 1,
    ranking_dir: Path | None = None,
) -> list[SeedSet]:
    """Obtain seed sets for a given infmax model on a given network and if needed repeat it."""
    seed_sets = []
    for ifm_name, ifm_obj in infmax_models.items():
        repetitions_infmax = (
            repetitions_diffusion
            if hasattr(ifm_obj, "is_stochastic") and ifm_obj.is_stochastic
            else 1
        )
        partial_seed_sets = obtain_seed_set(
            ifm_obj=ifm_obj,
            net=net,
            protocol=protocol,
            p=p,
            nb_seeds=nb_seeds,
            base_net_name=base_net_name,
            ifm_name=ifm_name,
            repetitions_infmax=repetitions_infmax,
            ranking_dir=ranking_dir,
        )
        # with this bypass we don't distinguish between repetitions, but it works and IMO it's OK
        seed_sets.extend(partial_seed_sets)
    return seed_sets


@log_execution
def obtain_seed_set(
    ifm_obj: BaseChoice,
    net: Network,
    protocol: str,
    p: float,
    nb_seeds: int,
    base_net_name: str,
    ifm_name: str,
    repetitions_infmax: int,
    ranking_dir: Path | None = None,
) -> list[SeedSet]:
    cached = None
    if ranking_dir is not None:
        cached = load_cached_ranking(
            ranking_dir=ranking_dir,
            ifm_name=ranking_ifm_name(net.n_name, base_net_name, ifm_name),
            net_type=net.n_type,
            net_name=base_net_name,
        )

    if cached is not None:
        # Already the full actor ranking, coarsening-expanded if applicable (see
        # ranking.py::process_case) -- just take the prefix this task actually needs.
        seeds = cached[:nb_seeds]
    else:
        seeds = ifm_obj(
            network_pt=net.n_graph_pt,
            network_nx=net.n_graph_nx,
            net_name=net.n_name,
            net_type=net.n_type,
            mapping=net.mapping,
            protocol=protocol,
            p=p,
            nb_seeds=nb_seeds,
            net_path=net.net_path,
            base_net_name=base_net_name,
        )

        if isinstance(seeds, pd.DataFrame):
            seeds = seeds.index.to_list()
        if net.mapping:
            seeds = parse_coarsened_mapping(
                result_ranking=seeds,
                mapping=net.mapping,
                nb_seeds=len(net.mapping),
            )
        seeds = seeds[:nb_seeds]

    partial_seed_sets = [
        SeedSet(
            net_type=net.n_type,
            net_name=net.n_name,
            method_name=ifm_name,
            repetition_nb=i,
            seeds=seeds,
            p=p,
            protocol=protocol,
        )
        for i in range(repetitions_infmax)
    ]

    return partial_seed_sets
