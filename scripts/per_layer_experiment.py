import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent.parent.resolve()))

import hydra
from omegaconf import DictConfig

from infmax_benchmark import CONFIGS_PATH
from infmax_benchmark.infmax.external import build_ts_network
from infmax_benchmark.utils.experiment_setup import run_experiment


_CLI_OVERRIDE = any(
    arg.split("=", 1)[0] == "experiment-reduction-config" for arg in sys.argv[1:]
)


@hydra.main(
    version_base=None,
    config_path=str(CONFIGS_PATH),
    config_name="hydra",
)
def main(cfg: DictConfig) -> None:
    run_experiment(
        cfg,
        default_config=None if _CLI_OVERRIDE else "per_layer_experiment",
        build_extra_models=build_ts_network,
    )


if __name__ == "__main__":
    main()
