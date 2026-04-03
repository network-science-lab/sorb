import ast
import glob
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from infmax_benchmark.utils.os import export_dataclasses
from infmax_benchmark.utils.simulation import Network
from simulator.src.evaluators.utils import (
    EvaluationResult,
    mean_evaluation_results,
)
from simulator.src.icm.torch_model import TorchMICModel, TorchMICSimulator
from simulator.src.sim_utils import compute_gain
import logging

def _obtain_full_result(
    result_files: list[str],
    config: dict[str, Any],
    data: dict[str, Any],
) -> pd.DataFrame:
    full_result = pd.DataFrame()
    for result_file in result_files:
        partial_result_df = pd.read_csv(result_file)
        reduction = (
            Path(result_file)
            .stem.split("-")[-1]
            .replace(f"_{data['name']}", "")
        )
        reduction_model = (
            [
                i.__name__
                for i in config["reduction"]["reduction_model"]
                if i.__name__ in reduction
            ][0]
            if reduction != data["name"]
            else "Baseline"
        )
        reduction_rate = (
            reduction.replace(f"_{reduction_model}", "")
            if reduction != data["name"]
            else "0"
        )
        partial_result_df["reduction_model"] = reduction_model
        partial_result_df["reduction_rate"] = reduction_rate
        full_result = (
            pd.concat([full_result, partial_result_df])
            .reset_index()
            .drop("index", axis=1)
        )

    return full_result


def aggregate_results(
    config: dict[str, Any],
    result_path: Path,
    key: tuple,
) -> None:
    for data in config["data"]["reduce"]:
        result_files = glob.glob(str(result_path / f"*{data['name']}.csv"))
        result_files = [
            result_file
            for result_file in result_files
            if f"proto-{key[1]}--p-{round(key[0], 3)}--net" in result_file
        ]

        base_result_name = (
            f"proto-{key[1]}--p-{round(key[0], 3)}--net-{data['name']}.csv"
        )
        base_result_df = pd.read_csv(result_path / base_result_name)

        full_result = _obtain_full_result(
            result_files=result_files,
            config=config,
            data=data,
        )

        # infmax_groups = {
        #     k: v for k, v in base_result_df.groupby(["infmax_model"])
        # }
        # for (infmax_key,), infmax_value in infmax_groups.items():
        #     mask = full_result["infmax_model"] == infmax_key
        #     full_result.loc[mask, "gain"] = (
        #         full_result.loc[mask, "gain"] / infmax_value["gain"].iloc[0]
        #     )
        #     full_result.loc[mask, "simulation_length"] = (
        #         full_result.loc[mask, "simulation_length"]
        #         / infmax_value["simulation_length"].iloc[0]
        #     )
        #     full_result.loc[mask, "exposed"] = (
        #         full_result.loc[mask, "exposed"]
        #         / infmax_value["exposed"].iloc[0]
        #     )
        #     full_result.loc[mask, "not_exposed"] = (
        #         full_result.loc[mask, "not_exposed"]
        #         / infmax_value["not_exposed"].iloc[0]
        #     )
        #     full_result.loc[mask, "peak_infected"] = (
        #         full_result.loc[mask, "peak_infected"]
        #         / infmax_value["peak_infected"].iloc[0]
        #     )
        #     full_result.loc[mask, "peak_iteration"] = (
        #         full_result.loc[mask, "peak_iteration"]
        #         / infmax_value["peak_iteration"].iloc[0]
        #     )

        full_result.to_csv(result_path.parent / base_result_name, index=False)


def evaluation_step(
    net_path: str,
    seed_sets: pd.DataFrame,
    repetitions_diffusion: int,
    average_results: bool,
    out_dir: Path,
    device: str,
    seed: int,
) -> None:
    """Run multilayer ICM on given seed set and model's parameters.

    Skips entirely if the output file for this (network variant, p, protocol) already
    exists, so a crashed multi-day evaluation run can resume without recomputing
    already-finished cases.
    """
    if seed_sets.empty:
        return
    first = seed_sets.iloc[0]
    case_name = f"proto-{first['protocol']}--p-{round(first['p'], 3)}--net-{first['net_name']}"
    out_path = out_dir / f"{case_name}.csv"
    if out_path.exists():
        return

    evaluation_results = []

    # iterate through provided seed sets and check their influencial power
    for _, seed_set in seed_sets.iterrows():
        net = Network.from_str(
            net_path=net_path,
            n_type=seed_set["net_type"],
            n_name=seed_set["base_net_name"],
        )

        # repeat the simulation to get mean results
        repeated_results: list[EvaluationResult] = []
        for i in range(repetitions_diffusion):

            _seed = seed + i
            # initialise ICM
            micm = TorchMICModel(
                protocol=seed_set["protocol"],
                probability=seed_set["p"],
                seed=_seed,
                device=device,
            )

            if net.mapping:
                _seed_set = np.unique(
                    [
                        str(net.mapping[seed]["supernode"])
                        for seed in seed_set["seeds"]
                    ]
                )
            else:
                _seed_set = seed_set["seeds"]
            try:
                # run experiment on a deep copy of the network!
                simulator = TorchMICSimulator(
                    model=micm,
                    net=net.n_graph_pt,
                    n_steps=len(net.n_graph_pt.actors_map) * 2,
                    seed_set=_seed_set,
                    device=device,
                )
                logs = simulator.perform_propagation()
                gain = compute_gain(
                    seed_nb=len(seed_set["seeds"]),
                    exposed_nb=logs["exposed"],
                    total_actors=logs["exposed"] + logs["not_exposed"],
                )
            except Exception as e:
                logging.exception(e)
                pass
            # compute boost that current seed set provides
            simulation_result = EvaluationResult(
                infmax_model=seed_set["method_name"],
                seed_set=";".join(seed_set["seeds"]),
                gain=gain,
                simulation_length=logs["simulation_length"],
                exposed=logs["exposed"],
                not_exposed=logs["not_exposed"],
                peak_infected=logs["peak_infected"],
                peak_iteration=logs["peak_iteration"],
                expositions_rec=";".join(
                    [str(_) for _ in logs["expositions_rec"]]
                ),
            )
            repeated_results.append(simulation_result)

        # get mean value for each result
        if average_results:
            evaluation_results.append(
                mean_evaluation_results(repeated_results)
            )
        else:
            evaluation_results.extend(repeated_results)

    # save efficiences obtained for this case
    export_dataclasses(evaluation_results, out_path)


def process_seed_set(
    config: dict[str, Any],
    task: dict[str, Any],
) -> None:
    for nb_seed in task['net_percentage']:
        data_path = Path(config["base"]["output_dir"]) / "tasks" / "seed_set" / str(nb_seed)
        result_path = (
            Path(config["base"]["output_dir"])
            / "evaluation"
            / "seed_set"
            / str(nb_seed)
            / "partial"
        )
        result_path.mkdir(exist_ok=True, parents=True)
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

        keys = []
        for file in data_path.iterdir():
            df = pd.read_csv(file)
            df["seeds"] = df["seeds"].apply(ast.literal_eval)
            df_groups = {k: v for k, v in df.groupby(["p", "protocol"])}
            for key, value in df_groups.items():
                value["base_net_name"] = value["net_name"].str.extract(pattern)
                keys.append(key)
                evaluation_step(
                    net_path=config["base"]["output_dir"],
                    seed_sets=value,
                    repetitions_diffusion=task["repetitions_diffusion"],
                    average_results=task["average_results"],
                    out_dir=result_path,
                    seed=config["base"]["random_seed"],
                    device="cpu",
                )

        keys = list(set(keys))
        for key in keys:
            aggregate_results(
                config=config,
                result_path=result_path,
                key=key,
            )
