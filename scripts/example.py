"""Main entrypoint to the full benchmark pipeline with example data not provided in the TopSpreadersDataset."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent.parent.resolve()))

import hydra
import network_diffusion as nd
import networkx as nx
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
    cfg["experiment-reduction-config"] = "example"
    config = setup(cfg)

    network = nd.mln.functions.get_toy_network_piotr()
    network_name = "toy_network_p"
    network_type = "toy_network_p"

    save_dir = Path(config["base"]["output_dir"])
    mln_save_dir = save_dir / network_type / network_name
    mln_save_dir.mkdir(exist_ok=True, parents=True)

    for layer_name, layer in network.layers.items():
        nx.write_adjlist(
            G=layer,
            path=f"{str(mln_save_dir)}/{layer_name}.adjlist",
        )

    config["data"]["reduce"] = [
        {
            "name": "toy_network_p",
            "type": "toy_network_p",
            "features_type": "zeros",
        }
    ]

    generate(config)
    reduce_and_save(config)
    process_tasks(config)
    evaluate_tasks(config)


if __name__ == "__main__":
    main()
