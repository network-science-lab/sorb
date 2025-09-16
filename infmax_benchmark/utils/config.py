from pathlib import Path
from typing import Any

import yaml
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from infmax_benchmark import CONFIGS_PATH


def load_config(
    cofig_path: str | Path,
    cfg: DictConfig | None = None,
) -> dict[str, Any]:
    with open(cofig_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if cfg:
        config["default"] = cfg
    config["hydra"] = HydraConfig.get()

    return config


def get_available_configs() -> list[str]:
    return [
        config_path.stem
        for config_path in CONFIGS_PATH.iterdir()
        if config_path.stem != "hydra"
    ]
