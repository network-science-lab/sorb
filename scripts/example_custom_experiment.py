import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent.parent.resolve()))

import hydra
from omegaconf import DictConfig

# An existing reduction method and IM model, imported directly and used as custom blocks.
from graphslim.sparsification import LocalDegree

from infmax_benchmark import CONFIGS_PATH
from infmax_benchmark.infmax.models import DegreeCentralityDiscount
from infmax_benchmark.utils.experiment_setup import run_experiment
from infmax_benchmark.utils.reduction import AVAILABLE_AGENTS


# Register a reduction method under the name used in ``reduction.reduction_model``.
# Replace ``LocalDegree`` with your own ``EdgeSparsifier`` / ``Coarsen`` subclass.
AVAILABLE_AGENTS["my-reducer"] = LocalDegree


def build_custom_models(config: dict) -> dict:
    """Add IM models at runtime; replace the value with your own ``BaseChoice``."""
    return {"my-im-model": DegreeCentralityDiscount()}


@hydra.main(
    version_base=None,
    config_path=str(CONFIGS_PATH),
    config_name="hydra",
)
def main(cfg: DictConfig) -> None:
    run_experiment(
        cfg,
        default_config="example_custom",
        build_extra_models=build_custom_models,
    )


if __name__ == "__main__":
    main()
