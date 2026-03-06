from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

import network_diffusion as nd
import pandas as pd

from data.tsds_utils.loaders.constants import (
    ACTOR,
    AND,
    EXPOSED,
    NETWORK,
    OR,
    PEAK_INFECTED,
    PEAK_ITERATION,
    PROTOCOL,
    SIMULATION_LENGTH,
    P,
)
from data.tsds_utils.loaders.sp_loader import load_sp
from simulator.src.evaluators.utils import SPScore


from typing import Any

import networkx as nx

from network_diffusion.mln.actor import MLNetworkActor
from network_diffusion.mln.mlnetwork import MultilayerNetwork
from network_diffusion.seeding.base_selector import BaseSeedSelector
from network_diffusion.utils import BOLD_UNDERLINE, THIN_UNDERLINE
from network_diffusion.mln.functions import neighbourhood_size
import torch

def _build_edge_tensors(
    net: MultilayerNetwork,
    actor_to_idx: dict[MLNetworkActor, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build undirected edge index tensors from a multilayer network.

    Each edge (a, b) is represented twice — as (a→b) and (b→a) — so that
    scatter-based aggregation covers both directions without special-casing.

    :param net: multilayer network to extract edges from.
    :param actor_to_idx: mapping from actor to its integer index.
    :param device: torch device to place the resulting tensors on.
    :return: tuple (edge_src, edge_dst), each a 1-D long tensor of length 2E,
        where E is the number of undirected edges in the network.
    """
    links = list(net.get_links())

    if not links:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty

    src = torch.tensor([actor_to_idx[a] for a, _ in links], dtype=torch.long)
    dst = torch.tensor([actor_to_idx[b] for _, b in links], dtype=torch.long)

    edge_src = torch.cat([src, dst]).to(device)
    edge_dst = torch.cat([dst, src]).to(device)

    return edge_src, edge_dst


def _get_device(device: str | None) -> torch.device:
    """
    Resolve device string to torch.device, auto-detecting if not provided.

    :param device: device string (e.g. ``"cuda"``, ``"mps"``, ``"cpu"``,
        ``"cuda:1"``), or ``None`` for auto-detection.
    :return: resolved :class:`torch.device` instance.
    """
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class VoteRankMLNSeedSelector(BaseSeedSelector):
    """Selector for MLTModel based on Vote Rank algorithm."""

    def __init__(self, device: str | None = None, **kwargs: Any) -> None:
        """Initialise the object."""
        super().__init__(**kwargs)
        self.device = device

    def _calculate_ranking_list(self, graph: nx.Graph) -> list[Any]:
        """Create nodewise ranking."""
        raise NotImplementedError(
            "Nodewise ranking list cannot be computed for this class!"
        )

    def __str__(self) -> str:
        """Return seed method's description."""
        return (
            f"{BOLD_UNDERLINE}\nseed selection method\n{THIN_UNDERLINE}\n"
            f"\tVoterank computed actorwise\n{BOLD_UNDERLINE}\n"
        )

    def actorwise(self, net: MultilayerNetwork) -> list[MLNetworkActor]:
        """Compute ranking for actors."""
        elected_nodes = self.torch_voterank_actorwise(net=net, device=self.device)
        unelected_nodes = set(net.get_actors()).difference(set(elected_nodes))
        elected_nodes.extend(unelected_nodes)
        return elected_nodes

    @staticmethod
    def torch_voterank_actorwise(
        net: MultilayerNetwork,
        number_of_actors: int | None = None,
        device: str | None = None,
    ) -> list[MLNetworkActor]:
        """
        Select a list of influential ACTORS in a graph using VoteRank algorithm.

        VoteRank computes a ranking of the actors in a graph based on a voting
        scheme. With VoteRank, all actors vote for each of its neighbours and the
        actor with the highest votes is elected iteratively. The voting ability of
        neighbors of elected actors is decreased in subsequent turns.

        Optimized with PyTorch tensors — supports CUDA, MPS (float32), and CPU.

        :param net: multilayer network.
        :param number_of_actors: number of ranked actors to extract (default all).
        :param device: torch device string e.g. "cuda", "mps", "cpu".
            Auto-detected if not provided (CUDA > MPS > CPU).
        :return: ordered list of computed seeds, only actors with positive number
            of votes are returned.
        """
        if net.is_directed():
            raise NotImplementedError(
                "Voterank for directed networks is not implemented!"
            )
        if len(net) == 0:
            return []

        # Step 1 actors — snapshot once, single source of truth for ordering
        actors: list[MLNetworkActor] = list(net.get_actors())
        n = len(actors)
        actor_to_idx = {a: i for i, a in enumerate(actors)}
        number_of_actors = min(number_of_actors or n, n)
        # Step 2 Build edge tensors
        edge_src, edge_dst = _build_edge_tensors(
            net=net,
            actor_to_idx=actor_to_idx,
            device=_get_device(device),
        )

        inv_avg_nbs = torch.tensor(
            n / sum(neighbourhood_size(net=net).values()),
            dtype=torch.float32,
            device=edge_src.device,
        )
        # Step 3 VoteRank state
        scores = torch.zeros(n, dtype=torch.float32, device=edge_src.device)
        ability = torch.ones(n, dtype=torch.float32, device=edge_src.device)
        elected = torch.zeros(n, dtype=torch.bool, device=edge_src.device)

        influential_actors: list[MLNetworkActor] = []

        for _ in range(number_of_actors):
            scores.zero_()
            scores.scatter_add_(0, edge_dst, ability[edge_src])
            scores[elected] = 0.0

            # Step 4 select top actor
            top_idx = int(scores.argmax().item())
            if scores[top_idx].item() == 0.0:
                break

            influential_actors.append(actors[top_idx])
            elected[top_idx] = True
            ability[top_idx] = 0.0

            # Step 5 weaken neighbours of elected actor
            neighbour_mask = edge_dst[edge_src == top_idx]
            if neighbour_mask.numel() > 0:
                ability[neighbour_mask] -= inv_avg_nbs
                ability.clamp_(min=0.0)

        return influential_actors


class BaseChoice(ABC):

    is_stochastic: bool = None

    @abstractmethod
    def __call__(self, *args, nb_seeds: int, **kwargs) -> list[str]: ...


class GroundTruth(BaseChoice):

    is_stochastic = False
    valid_icm_params = {
        AND: {0.80, 0.85, 0.90, 0.95},
        OR: {0.05, 0.10, 0.15, 0.20},
        "WILDCARDS": {-1.0},
    }

    def __init__(
        self,
        exposed_weight: int,
        simulation_length_weight: int,
        peak_infected_weight: int,
        peak_iteration_weight: int,
    ) -> None:
        self.weights = {
            EXPOSED: exposed_weight,
            SIMULATION_LENGTH: simulation_length_weight,
            PEAK_INFECTED: peak_infected_weight,
            PEAK_ITERATION: peak_iteration_weight,
        }

    @staticmethod
    def get_sp_score(
        sp_raw: pd.DataFrame,
        protocol: list[str],
        p: list[float],
        weights: dict[str, int],
    ) -> pd.Series:
        """
        Get actors that performed the best in given spreading contitions.

        :param sp_raw: DataFrame loaded with `load_sp` with spreading potentials for a given network
        :param protocol: a list of protocols to consider
        :param p: a list of probabilities to consider
        :param nb_seeds: top-k actors to return
        :return: IDs of actors that performed the best in given contidions
        """
        sp_filtered = sp_raw[
            sp_raw[PROTOCOL].isin([protocol]) & sp_raw[P].isin(p)
        ]
        sp_filtered = sp_filtered.drop([P, PROTOCOL, NETWORK], axis=1)
        sp_mean = sp_filtered.groupby(by=[ACTOR]).mean()
        return SPScore(
            exposed_weight=weights[EXPOSED],
            simulation_length_weight=weights[SIMULATION_LENGTH],
            peak_infected_weight=weights[PEAK_INFECTED],
            peak_iteration_weight=weights[PEAK_ITERATION],
        )(sp_mean)

    def __call__(
        self,
        net_type: str,
        net_name: str,
        protocol: Literal["OR", "AND"],
        p: float,  # -1 is a wildcard to get avg SP for all feasible p under a given protocol
        nb_seeds: int | None,
        net_path: Path,
        **kwargs,
    ) -> list[str] | pd.Series:
        assert (
            p in self.valid_icm_params[protocol]
            or p in self.valid_icm_params["WILDCARDS"]
        ), "Evaluation is feasible only for a narrow range of p!"
        sp_paths = [
            path for path in (net_path / "sp" / net_type / net_name).iterdir()
        ]
        raw_sp = load_sp(csv_paths=sp_paths)
        p = (
            [p_val for p_val in self.valid_icm_params[protocol]]
            if p == -1.0
            else [p]
        )
        sp_score = self.get_sp_score(
            sp_raw=raw_sp,
            protocol=protocol,
            p=p,
            weights=self.weights,
        )
        if not nb_seeds:
            return sp_score
        return sp_score.iloc[:nb_seeds].index.tolist()


class NeighbourhoodSizeDiscount(BaseChoice):

    is_stochastic = True

    def __init__(self):
        self.selector = nd.seeding.NeighbourhoodSizeDiscountSelector()

    def __call__(
        self,
        network_nx: nd.MultilayerNetwork,
        nb_seeds: int,
        mapping: dict[int, dict[str, float]],
        **kwargs,
    ) -> list[str]:
        nb_seeds = len(mapping) if mapping else nb_seeds
        ranking = self.selector(network=network_nx, actorwise=True)
        result_ranking = [str(actor.actor_id) for actor in ranking][:nb_seeds]
        return result_ranking


class NeighbourhoodSize(NeighbourhoodSizeDiscount):

    is_stochastic = False

    def __init__(self):
        self.selector = nd.seeding.NeighbourhoodSizeSelector()


class DegreeCentralityDiscount(NeighbourhoodSizeDiscount):

    is_stochastic = True

    def __init__(self):
        self.selector = nd.seeding.DegreeCentralityDiscountSelector()


class DegreeCentrality(NeighbourhoodSizeDiscount):

    is_stochastic = False

    def __init__(self):
        self.selector = nd.seeding.DegreeCentralitySelector()


class VoteRank(NeighbourhoodSizeDiscount):

    is_stochastic = True

    def __init__(self, device: str | None = None):
        self.selector = VoteRankMLNSeedSelector(device)
