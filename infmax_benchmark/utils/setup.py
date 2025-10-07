import logging
import shutil
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import networkx as nx
import yaml
from omegaconf import DictConfig

from data.tsds_utils.loaders.centrality_loader import (
    load_centralities_path,
)
from data.tsds_utils.loaders.net_loader import load_network
from data.tsds_utils.loaders.sp_loader import load_sp_paths
from infmax_benchmark import CONFIGS_PATH
from infmax_benchmark.infmax.loader import load_infmax_models
from infmax_benchmark.utils.config import get_available_configs, load_config
from infmax_benchmark.utils.logging import TqdmStream, add_tqdm_logger
from infmax_benchmark.utils.misc import set_seed
from infmax_benchmark.utils.reduction import AVAILABLE_AGENTS
from simulator.src import os_utils


def setup(cfg: DictConfig) -> dict[str, Any]:
    add_tqdm_logger()
    sys.stdout = TqdmStream()

    if cfg["experiment-reduction-config"] not in get_available_configs():
        raise ValueError(
            f"Invalid option: {cfg['experiment-reduction-config']}. Choose from {get_available_configs()}"
        )

    config = load_config(
        cfg=cfg,
        cofig_path=CONFIGS_PATH / f"{cfg['experiment-reduction-config']}.yaml",
    )

    if random_seed := config["base"].get("random_seed"):
        logging.info(f"Setting randomness seed as {random_seed}!")
        set_seed(config["base"]["random_seed"])

    config["base"]["output_dir"] = config["hydra"]["runtime"]["output_dir"]

    logging.info(
        "Loaded config: {0}".format(
            {k: v for k, v in config.items() if k != "hydra"}
        )
    )

    # save the config
    config["git_sha"] = os_utils.get_recent_git_sha()
    config_copy = deepcopy(config)
    del config_copy["hydra"]
    with open(
        f"{config['base']['output_dir']}/config.yaml", "w", encoding="utf-8"
    ) as f:
        yaml.dump(config_copy, f)

    config = _setup_reduction_methods(config)
    config = _setup_infmax_methods(config)
    _setup_data(config)

    return config


def _setup_reduction_methods(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("reduction"):
        config["reduction"]["reduction_model"] = [
            AVAILABLE_AGENTS[reduction_model]
            for reduction_model in config["reduction"]["reduction_model"]
            if reduction_model in AVAILABLE_AGENTS
        ]

    return config


def _setup_infmax_methods(config: dict[str, Any]) -> dict[str, Any]:
    if (
        config.get("infmax")
        and type(config["infmax"]["infmax_models"]) == list
    ):
        infmax_models = load_infmax_models(
            config_infmax=[*config["infmax"]["infmax_models"]]
        )
        config["infmax"]["infmax_models"] = infmax_models

    return config


def _setup_data(config: dict[str, Any]) -> None:
    if not config["data"].get("reduce") or not len(config["data"]["reduce"]):
        logging.info("There is no provided data configuration")
        return

    save_dir = Path(config["base"]["output_dir"])

    for network_info in config["data"]["reduce"]:
        mln = load_network(
            net_type=network_info["type"],
            net_name=network_info["name"],
            as_tensor=False,
        )

        mln_save_dir = save_dir / network_info["type"] / network_info["name"]
        mln_save_dir.mkdir(exist_ok=True, parents=True)

        for layer_name, layer in mln.layers.items():
            nx.write_adjlist(
                G=layer,
                path=f"{str(mln_save_dir)}/{layer_name}.adjlist",
            )

        sp_save_dir = (
            save_dir / "sp" / network_info["type"] / network_info["name"]
        )
        sp_save_dir.mkdir(exist_ok=True, parents=True)
        centrality_save_dir = save_dir / "centrality" / network_info["type"]
        centrality_save_dir.mkdir(exist_ok=True, parents=True)

        if not config.get("generator"):
            sp_paths_all = load_sp_paths(
                net_type=network_info["type"],
                net_name=network_info["name"],
            )
            _ = [
                shutil.copy(src=src, dst=sp_save_dir / src.name)
                for src in sp_paths_all
            ]

            src_centralities = load_centralities_path(
                network_type=network_info["type"],
                network_name=network_info["name"],
            )
            shutil.copy(
                src=src_centralities,
                dst=centrality_save_dir / f"{network_info['name']}.csv",
            )
