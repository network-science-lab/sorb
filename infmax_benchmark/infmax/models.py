from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

import network_diffusion as nd
import numpy as np
import pandas as pd
from network_diffusion.mln.functions import (
    degree,
    neighbourhood_size,
)
from network_diffusion.mln.mlnetwork import MLNetworkActor, MultilayerNetwork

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


class BaseChoice(ABC):

    is_stochastic: bool = None

    @abstractmethod
    def __call__(self, nb_seeds: int, **kwargs) -> list[str]: ...

    def _parse_coarsened_mapping(
        self,
        result_ranking: list[str],
        mapping: dict[int, dict[str, float]],
        nb_seeds: int,
    ) -> list[str]:
        clustered_actors = []
        for rank in result_ranking:
            clustered_rank = [
                (actor, metadata)
                for actor, metadata in mapping.items()
                if str(metadata["supernode"]) == rank
            ]
            clustered_rank = sorted(
                clustered_rank,
                key=lambda x: x[1]["importance"],
                reverse=True,
            )
            clustered_rank = [rank for rank, _ in clustered_rank]
            clustered_actors.extend(clustered_rank)

        # Add pruned actors during coarsening process
        rest_map = [
            (actor, metadata)
            for actor, metadata in mapping.items()
            if str(actor) not in clustered_actors
        ]
        rest_map = sorted(
            rest_map,
            key=lambda x: x[1]["importance"],
            reverse=True,
        )
        rest_map = [rank for rank, _ in rest_map]
        clustered_actors.extend(rest_map)

        result_ranking = clustered_actors[:nb_seeds]
        return result_ranking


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


class CentralityChoice(BaseChoice):

    centralities = [
        "degree",
        "neighbourhood_size",
    ]
    is_stochastic = False

    centrality_functions = {
        "degree": degree,
        "neighbourhood_size": neighbourhood_size,
    }

    def __init__(self, centrality_name: str):
        self.centrality_name = centrality_name
        self.centrality_function = self.centrality_functions[centrality_name]
        if self.centrality_name not in self.centralities:
            raise ValueError("Unknown centrality name {self.centrality_name}!")

    def __call__(
        self,
        network_nx: nd.MultilayerNetwork,
        nb_seeds: int,
        mapping: dict[int, dict[str, float]],
        **kwargs,
    ) -> list[str]:
        nb_seeds = len(mapping) if mapping else nb_seeds
        # nb_seeds = nb_seeds if nb_seeds != -1 else len(mapping)
        centrs_df = self._calculate_centralities(network_nx)
        centr_df = centrs_df[self.centrality_name].sort_values(ascending=False)

        result_ranking = list(centr_df.index)[:nb_seeds]
        if mapping:
            result_ranking = self._parse_coarsened_mapping(
                result_ranking=result_ranking,
                mapping=mapping,
                nb_seeds=nb_seeds,
            )

        return result_ranking

    def _calculate_centralities(
        self, mln_network: MultilayerNetwork
    ) -> np.ndarray:
        mln_centralities: list[dict[MLNetworkActor, float]] = [
            self.centrality_function(mln_network)
        ]

        features_raw = {}
        for actor in mln_network.get_actors():
            actor_centralities = [
                mln_centrality[actor] if actor in mln_centrality else 0
                for mln_centrality in mln_centralities
            ]
            features_raw[actor.actor_id] = actor_centralities

        features_df = pd.DataFrame(features_raw).T
        features_df = features_df.set_axis(
            [self.centrality_function.__name__], axis=1
        )

        return features_df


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

        if mapping:
            result_ranking = self._parse_coarsened_mapping(
                result_ranking=result_ranking,
                mapping=mapping,
                nb_seeds=nb_seeds,
            )

        return result_ranking


class DegreeCentralityDiscount(NeighbourhoodSizeDiscount):

    is_stochastic = True

    def __init__(self):
        self.selector = nd.seeding.DegreeCentralityDiscountSelector()
