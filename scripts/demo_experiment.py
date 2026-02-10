"""Main entrypoint to the full benchmark pipeline with example data not provided in the TopSpreadersDataset."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent.parent.resolve()))
sys.path.append("/workspace/dev/infmax-trainer-icm-mln")
sys.path.append("/Users/mateuszstolarski/repos/infmax-trainer-icm-mln")
import shutil
import logging

import hydra
import network_diffusion as nd
import networkx as nx
from omegaconf import DictConfig
from run_evaluation import HeteroGNN_Predictor

from infmax_benchmark import CONFIGS_PATH, setup
from infmax_benchmark.evaluation.pipeline import evaluate_tasks
from infmax_benchmark.generator.pipeline import generate
from infmax_benchmark.infmax.pipeline import process_tasks
from infmax_benchmark.reduction.pipeline import reduce_and_save
from infmax_benchmark.utils.misc import set_seed


DATA_PATH = Path(__file__).parent.parent / "temp/data"

networks = [
    {
        "name": "Freebase",
        "type": "Freebase",
        "features_type": "zeros",
    },
    {
        "name": "wikics",
        "type": "wikics",
        "features_type": "zeros",
    },
    {
        "name": "amazon_computers",
        "type": "amazon_computers",
        "features_type": "zeros",
    },
    {
        "name": "IMDB",
        "type": "IMDB",
        "features_type": "zeros",
    },
    {
        "name": "FinDKG",
        "type": "FinDKG",
        "features_type": "zeros",
    },
]


def _load_network(mln_type: str) -> nd.MultilayerNetwork:
    layers = []
    layer_names = []

    for file in (DATA_PATH / mln_type / "adjlists").iterdir():
        layer_name = file.stem

        if file.suffix == ".adjlist":
            layer_names.append(layer_name)
            layer = nx.read_adjlist(str(file))
            layers.append(layer)
        else:
            raise ValueError(f"Incompatible data file {str(file)}")

    return nd.MultilayerNetwork.from_nx_layers(
        network_list=layers,
        layer_names=layer_names,
    )


def _copy_network_computations(
    save_dir: Path,
    net_name: str,
    net_type: str,
) -> None:
    sp_save_dir = save_dir / "sp" / net_type / net_name
    sp_save_dir.mkdir(exist_ok=True, parents=True)
    _ = [
        shutil.copy(src=src, dst=sp_save_dir / src.name)
        for src in (DATA_PATH / net_type / "sp").iterdir()
    ]

    centrality_save_dir = save_dir / "centrality" / net_type
    centrality_save_dir.mkdir(exist_ok=True, parents=True)
    shutil.copy(
        src=DATA_PATH / net_type / "centrality" / f"{net_name}.csv",
        dst=centrality_save_dir / f"{net_name}.csv",
    )

def _copy_reduced_networks(
    save_dir: Path,
    net_name: str,
    net_type: str,
) -> None:
    sp_save_dir = save_dir / net_type
    sp_save_dir.mkdir(exist_ok=True, parents=True)
    if (DATA_PATH / net_type / "reduced").exists():
        logging.info(f'Copying reduced networks: {net_type}')
        _ = [
            shutil.copytree(src=src, dst=sp_save_dir / src.name, dirs_exist_ok=True)
            for src in (DATA_PATH / net_type / "reduced").iterdir()
        ]



@hydra.main(
    version_base=None,
    config_path=str(CONFIGS_PATH),
    config_name="hydra",
)
def main(cfg: DictConfig) -> None:
    cfg["experiment-reduction-config"] = "demo_experiment"
    # cfg["experiment-reduction-config"] = "demo_experiment_or"
    # cfg["experiment-reduction-config"] = "demo_experiment_coarsening"
    config = setup(cfg)

    for network in networks:
        _network = _load_network(network["type"])

        save_dir = Path(config["base"]["output_dir"])
        mln_save_dir = save_dir / network["type"] / network["name"]
        mln_save_dir.mkdir(exist_ok=True, parents=True)

        for layer_name, layer in _network.layers.items():
            nx.write_adjlist(
                G=layer,
                path=f"{str(mln_save_dir)}/{layer_name}.adjlist",
            )
        _copy_network_computations(
            save_dir=save_dir,
            net_type=network['type'],
            net_name=network['name'],
        )
        # _copy_reduced_networks(
        #     save_dir=save_dir,
        #     net_type=network['type'],
        #     net_name=network['name'],
        # )

    if cfg["experiment-reduction-config"] == "demo_experiment_or":
        config["data"]["reduce"] = [
            {
                "name": "Freebase",
                "type": "Freebase",
                "features_type": "zeros",
            },
            {
                "name": "IMDB",
                "type": "IMDB",
                "features_type": "zeros",
            },
        ]
    elif cfg["experiment-reduction-config"] == "demo_experiment_coarsening":
        config["data"]["reduce"].extend(networks[:-1]) # skip FinDKG
    else:
        config["data"]["reduce"].extend(networks)

    config["infmax"]["infmax_models"]["ts-network"] = HeteroGNN_Predictor(
        {
            "base": {
                "random_seed": config["base"]["random_seed"],
                "neptune": False,
                "project": "infmax/infmax-gnn",
                "run_id": "IN-832",
                "nb_seeds": 1,
                "icm_p": -1,
                "device": config["base"]["device"],
            },
        },
    )

    # generate(config)
    
    if random_seed := config["base"].get("random_seed"):
        logging.info(f"Setting randomness seed as {random_seed}!")
        set_seed(config["base"]["random_seed"])
    
    reduce_and_save(config)
    process_tasks(config)
    
    import torch
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    
    evaluate_tasks(config)


if __name__ == "__main__":
    main()
