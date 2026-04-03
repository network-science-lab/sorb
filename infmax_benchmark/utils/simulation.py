import logging
import warnings
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import network_diffusion as nd

from infmax_benchmark.datamodule.loader import load_network


warnings.filterwarnings(action="ignore", category=FutureWarning)

COMBINED_P = {
    "OR": [0.05, 0.10, 0.15, 0.20],
    "AND": [0.80, 0.85, 0.90, 0.95],
}


@dataclass
class Network:
    n_type: str  # this field has been added after generation of the dataset with spread. potentials!
    n_name: str
    n_graph_pt: nd.MultilayerNetworkTorch
    n_graph_nx: nd.MultilayerNetwork
    mapping: dict[int, dict[str, float]]
    net_path: Path

    @classmethod
    def from_str(cls, net_path: str, n_type: str, n_name: str) -> "Network":
        net_path = Path(net_path)
        graph_nx, mapping = load_network(
            net_path=net_path,
            n_type=n_type,
            n_name=n_name,
        )
        graph_pt = nd.MultilayerNetworkTorch.from_mln(graph_nx)
        return cls(n_type, n_name, graph_pt, graph_nx, mapping, net_path)

    def __repr__(self) -> str:
        return "{0} at {1}; {2}, {3}, {4} at {5}, {6} at {7}".format(
            self.__class__.__name__,
            id(self),
            self.n_type,
            self.n_name,
            self.n_graph_pt.__class__.__name__,
            id(self.n_graph_pt),
            self.n_graph_nx.__class__.__name__,
            id(self.n_graph_nx),
        )


def get_parameter_space(
    protocols: list[str],
    p_values: list[float],
    networks: list[str],
    net_path: str,
) -> product:
    nets = []
    for network in networks:
        logging.info(f"Loading {network['type']} networks")
        nets.append(
            Network.from_str(
                n_type=network["type"],
                n_name=network["name"],
                net_path=net_path,
            )
        )
    return product(protocols, p_values, nets)
