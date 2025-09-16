from abc import ABC, abstractmethod

import network_diffusion as nd
import numpy as np
import pandas as pd
from network_diffusion.mln.functions import (
    degree,
    neighbourhood_size,
)
from network_diffusion.mln.mlnetwork import MLNetworkActor, MultilayerNetwork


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
