from pathlib import Path
from typing import Any

import yaml
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from infmax_benchmark import CONFIGS_PATH

# Keys that belong to Hydra's own bookkeeping / experiment selection, not to the
# experiment config itself -- never merged into the loaded YAML.
_NON_OVERRIDE_KEYS = ("hydra", "experiment-reduction-config")


def load_config(
    cofig_path: str | Path,
    cfg: DictConfig | None = None,
) -> dict[str, Any]:
    with open(cofig_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if cfg:
        overrides = OmegaConf.to_container(cfg, resolve=True)
        for key in _NON_OVERRIDE_KEYS:
            overrides.pop(key, None)
        if overrides:
            merged = OmegaConf.merge(config, overrides)
            config = OmegaConf.to_container(merged, resolve=True)

    config["hydra"] = HydraConfig.get()

    return config


def get_available_configs() -> list[str]:
    return [
        config_path.stem
        for config_path in CONFIGS_PATH.iterdir()
        if config_path.stem != "hydra"
    ]
