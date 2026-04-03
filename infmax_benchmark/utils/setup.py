import logging
import shutil
import sys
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
from infmax_benchmark.utils.misc import filter_networks, set_seed
from infmax_benchmark.utils.reduction import AVAILABLE_AGENTS
from simulator.src import os_utils


def _pin_threads(config: dict[str, Any]) -> None:
    """Cap torch/BLAS thread pools to ``base.number_of_threads`` (no-op if unset).

    Exists for running many shards (one process per repetition/network, see
    ``infmax_benchmark.utils.experiment_setup.run_repetitions``) on one shared machine
    without each process defaulting to all cores. Deliberately does not touch
    networkit's thread count -- that is pinned to 1 independently, for stability
    reasons unrelated to oversubscription (see
    ``infmax_benchmark/reduction/pipeline.py::_setup_graph_slim``).
    """
    import os

    import torch

    n = config["base"].get("number_of_threads")
    if not n:
        return
    n = int(n)
    torch.set_num_threads(n)
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    os.environ.setdefault("MKL_NUM_THREADS", str(n))


def _apply_only_networks(config: dict[str, Any]) -> None:
    """Restrict ``data.reduce``/``data.stage_local`` to ``only_networks`` in place.

    Must run before ``stage_dataset_networks`` below -- that call eagerly loads every
    entry in ``data.reduce`` through the (possibly slow, network-fetching)
    ``TopSpreadersDataset`` submodule loader regardless of what's filtered out later, so
    filtering has to happen first to actually skip that work for excluded networks.
    """
    only_networks = config.get("only_networks")
    if not only_networks:
        return
    had_any = bool(config["data"].get("reduce")) or bool(config["data"].get("stage_local"))
    for key in ("reduce", "stage_local"):
        if config["data"].get(key):
            config["data"][key] = filter_networks(config["data"][key], only_networks)
    kept_reduce = [n["name"] for n in config["data"].get("reduce") or []]
    kept_stage_local = [n["name"] for n in config["data"].get("stage_local") or []]
    message = f"only_networks={only_networks} -> reduce={kept_reduce}, stage_local={kept_stage_local}"
    if had_any and not kept_reduce and not kept_stage_local:
        logging.warning(f"{message} (matched nothing -- this run will do nothing)")
    else:
        logging.info(message)


def _yaml_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _yaml_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_yaml_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, type):
        return f"<class {value.__name__}>"
    return f"<{type(value).__name__} instance>"


def shard_suffix(config: dict[str, Any]) -> str:
    only_networks = config.get("only_networks")
    if not only_networks:
        return ""
    return "_" + "_".join(sorted(only_networks))


def dump_config_yaml(config: dict[str, Any]) -> None:
    config_copy = _yaml_safe({k: v for k, v in config.items() if k != "hydra"})
    with open(
        f"{config['base']['output_dir']}/config{shard_suffix(config)}.yaml", "w", encoding="utf-8"
    ) as f:
        yaml.dump(config_copy, f)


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
    # Early seed: without this, network staging/model construction below run unseeded.
    set_seed(int(config["base"].get("random_seed", 0)))
    _pin_threads(config)
    _apply_only_networks(config)

    config["base"]["output_dir"] = config["hydra"]["runtime"]["output_dir"]

    logging.info(
        "Loaded config: {0}".format(
            {k: v for k, v in config.items() if k != "hydra"}
        )
    )

    config["git_sha"] = os_utils.get_recent_git_sha()
    dump_config_yaml(config)

    config = _setup_reduction_methods(config)
    config = _setup_infmax_methods(config)
    stage_dataset_networks(config)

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
            config_infmax=[*config["infmax"]["infmax_models"]],
            device=config['base']['device'],
        )
        config["infmax"]["infmax_models"] = infmax_models

    return config


def stage_dataset_networks(config: dict[str, Any]) -> None:
    """Stage networks listed under ``config["data"]["reduce"]`` into the output dir.

    Networks are loaded through the ``TopSpreadersDataset`` submodule loader and their
    adjacency lists, spreading potentials and centralities are written into
    ``config["base"]["output_dir"]`` (where the downstream dataset loader reads them).
    Safe to call repeatedly with a different output directory, e.g. once per repetition.
    """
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
