import warnings
from dataclasses import dataclass
from pathlib import Path

import network_diffusion as nd
from bidict import bidict

from infmax_benchmark.datamodule.loader import load_network


warnings.filterwarnings(action="ignore", category=FutureWarning)

COMBINED_P = {
    "OR": [0.05, 0.10, 0.15, 0.20],
    "AND": [0.80, 0.85, 0.90, 0.95],
}


@dataclass(frozen=True)
class Network:
    n_type: str  # this field has been added after generation of the dataset with spread. potentials!
    n_name: str
    n_graph_pt: nd.MultilayerNetworkTorch
    n_graph_nx: nd.MultilayerNetwork
    mapping: dict[int, dict[str, float]]

    @classmethod
    def from_str(cls, net_path: str, n_type: str, n_name: str) -> "Network":
        graph_nx, mapping = load_network(
            net_path=Path(net_path),
            n_type=n_type,
            n_name=n_name,
        )
        graph_pt = nd.MultilayerNetworkTorch.from_mln(graph_nx)
        graph_pt.actors_map = bidict(
            {str(a_id): a_idx for a_id, a_idx in graph_pt.actors_map.items()}
        )
        return cls(n_type, n_name, graph_pt, graph_nx, mapping)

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
