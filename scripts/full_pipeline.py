"""Main entrypoint to the full benchmark pipeline."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent.parent.resolve()))

import hydra
from omegaconf import DictConfig

from infmax_benchmark import CONFIGS_PATH, setup
from infmax_benchmark.evaluation.pipeline import evaluate_tasks
from infmax_benchmark.generator.pipeline import generate
from infmax_benchmark.infmax.pipeline import process_tasks
from infmax_benchmark.reduction.pipeline import reduce_and_save


@hydra.main(
    version_base=None,
    config_path=str(CONFIGS_PATH),
    config_name="hydra",
)
def main(cfg: DictConfig) -> None:
    config = setup(cfg)

    generate(config)
    reduce_and_save(config)
    process_tasks(config)
    evaluate_tasks(config)


if __name__ == "__main__":
    main()
