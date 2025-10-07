"""Main runner of the simulation pipeline."""

import logging
from pathlib import Path
from typing import Any

from tqdm import tqdm

from infmax_benchmark.generator.step_tensor import experiment_step
from infmax_benchmark.utils.simulation import get_parameter_space
from simulator.src import os_utils, sim_utils


def run_generator(config: dict[str, Any]) -> None:

    # get parameter space and experiment's hyperparams
    p_space = get_parameter_space(
        protocols=config["generator"]["spreading_model"]["parameters"][
            "protocols"
        ],
        p_values=config["generator"]["spreading_model"]["parameters"][
            "p_values"
        ],
        networks=config["data"]["reduce"],
        net_path=config["base"]["output_dir"],
    )
    repetitions = config["generator"]["run"]["nb_repetitions"]["diffusion"]
    device = config["base"]["device"]

    # prepare output directory and deterimne how to store results
    out_dir = Path(config["base"]["output_dir"]) / "sp"
    out_dir.mkdir(exist_ok=True, parents=True)
    compress_to_zip = config["generator"]["logging"]["compress_to_zip"]
    average_results = config["generator"]["run"]["average_results"]

    # get a start time
    start_time = os_utils.get_current_time()
    logging.info(f"Experiments started at {start_time}")

    # main loop
    p_bar = tqdm(list(p_space), desc="", leave=False, colour="green")
    for idx, investigated_case in enumerate(p_bar):
        try:
            _out_dir = (
                out_dir
                / investigated_case[2].n_type
                / investigated_case[2].n_name
            )
            _out_dir.mkdir(exist_ok=True, parents=True)

            experiment_step(
                protocol=investigated_case[0],
                p=investigated_case[1],
                net=investigated_case[2],
                repetitions_nb=repetitions,
                average_results=average_results,
                case_idx=idx,
                p_bar=p_bar,
                out_dir=_out_dir,
                device=device,
            )
        except BaseException as e:
            case_descr = sim_utils.get_case_name_base(
                investigated_case[0],
                investigated_case[1],
                investigated_case[2].n_type,
            )
            logging.error(f"\nExperiment failed for case: {case_descr}")
            raise e

    # save global logs and config
    if compress_to_zip:
        os_utils.zip_detailed_logs([out_dir], rm_logged_dirs=True)

    finish_time = os_utils.get_current_time()
    logging.info(f"Generating finished at {finish_time}")
    logging.info(
        f"Generating lasted {os_utils.get_diff_of_times(start_time, finish_time)} minutes"
    )
