import json
import logging
from pathlib import Path
from typing import Any

import network_diffusion as nd
import networkx as nx

from infmax_benchmark.data_models.mln_info import MLNInfo
from infmax_benchmark.dataset.super_spreaders_dataset import (
    SuperSpreadersDataset,
)
from infmax_benchmark.utils.misc import majority_vote_with_importance


def _load_net_names(
    net_type: str,
    base_dir: Path,
) -> list[str]:
    return [
        net_path.name for net_path in (base_dir / "raw" / net_type).iterdir()
    ]


def _load_mln_info_chunk(
    network_type: str,
    labels_type: str,
    features_type: str,
    protocol: str,
    p: float,
    base_dir: Path,
) -> list[MLNInfo]:
    """Load raw networks and target labels for given network type and spreading params."""
    mlni_chunk = [
        MLNInfo.from_config(
            mln_type=network_type,
            mln_name=net_name,
            icm_protocol=protocol,
            icm_p=p,
            x_type=features_type,
            y_type=labels_type,
            base_dir=base_dir,
        )
        for net_name in _load_net_names(
            net_type=network_type,
            base_dir=base_dir,
        )
    ]

    return mlni_chunk


def get_dataset(
    data_name: str,
    networks_config: list[dict[str, Any]],
    labels: list[str],
    protocol: str,
    p: float,
    input_dim: int,
    base_dir: Path,
    transform: str | None = None,
) -> SuperSpreadersDataset:
    if data_name == SuperSpreadersDataset.__name__:
        mlni_nets = []
        for network_config in networks_config:
            mlni_chunk = _load_mln_info_chunk(
                network_type=network_config["name"],
                labels_type=labels,
                features_type=network_config["features_type"],
                protocol=protocol,
                p=p,
                base_dir=base_dir,
            )
            mlni_nets.extend(mlni_chunk)
        return SuperSpreadersDataset(
            networks=mlni_nets,
            input_dim=input_dim,
            mln_path=base_dir / "raw",
            output_dim=len(labels),
            transform=transform,
        )
    raise AttributeError(f"Unknown dataset: {data_name}")


def get_datasets(config: dict[str, Any]) -> dict[str, SuperSpreadersDataset]:
    logging.info(f"Loading dataset (paths).")
    dataset = get_dataset(
        data_name=config["data"]["name"],
        networks_config=config["data"]["reduce"],
        labels=config["data"]["output_label_name"],
        protocol=config["data"]["icm"]["protocol"],
        p=config["data"]["icm"]["p"],
        input_dim=config["data"]["feature_lenght"],
        base_dir=Path(config["base"]["output_dir"]),
        transform=config["data"].get("transform"),
    )

    return {
        "full": dataset,
    }


def load_network(
    net_path: Path,
    n_type: str,
    n_name: str,
) -> tuple[nd.MultilayerNetwork, dict[int, dict[str, float]]]:
    layers = []
    layer_names = []
    mapping = {}

    for file in (net_path / n_type / n_name).iterdir():
        layer_name = file.stem.replace("_mapping", "")

        if file.suffix == ".json":
            with file.open("r", encoding="utf-8") as f:
                layer_mapping = json.load(f)
            mapping[layer_name] = layer_mapping
        elif file.suffix == ".adjlist":
            layer_names.append(layer_name)
            layer = nx.read_adjlist(str(file))
            layers.append(layer)
        else:
            raise ValueError(f"Incompatible data file {str(file)}")

    mapping = majority_vote_with_importance(mapping)

    return (
        nd.MultilayerNetwork.from_nx_layers(
            network_list=layers,
            layer_names=layer_names,
        ),
        mapping,
    )
