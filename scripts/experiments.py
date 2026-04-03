import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent.parent.resolve()))

import hydra
from omegaconf import DictConfig

from infmax_benchmark import CONFIGS_PATH
from infmax_benchmark.infmax.external import build_ts_network
from infmax_benchmark.utils.experiment_setup import run_experiment


@hydra.main(
    version_base=None,
    config_path=str(CONFIGS_PATH),
    config_name="hydra",
)
def main(cfg: DictConfig) -> None:
    run_experiment(cfg, build_extra_models=build_ts_network)


if __name__ == "__main__":
    main()
