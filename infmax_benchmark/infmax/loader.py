"""Loader for influence maximisations methods."""

from dataclasses import dataclass
from typing import Any, Literal

from infmax_benchmark.infmax.models import (
    BaseChoice,
    CentralityChoice,
    DegreeCentralityDiscount,
    NeighbourhoodSizeDiscount,
)


@dataclass
class SeedSet:
    """Aux. class to store a seed set and its metadata."""

    net_type: str
    net_name: str
    method_name: str
    repetition_nb: int
    seeds: set[str]
    p: float
    protocol: Literal["OR", "AND"]


def load_infmax_models(
    config_infmax: dict[str, Any],
    config_sp: dict[str, int] | None = None,
    rng_seed: int | None = None,
    device: str | None = None,
) -> dict[str, BaseChoice]:
    return {
        m_config["name"]: load_infmax_model(
            config_infmax=m_config,
            config_sp=config_sp,
            rng_seed=rng_seed,
            device=device,
        )
        for m_config in config_infmax
    }


def load_infmax_model(
    config_infmax: dict[str, Any],
    config_sp: dict[str, int] | None = None,
    rng_seed: int | None = None,
    device: str | None = None,
) -> Any:
    if config_infmax["class"] == "CentralityChoice":
        return CentralityChoice(
            centrality_name=config_infmax["parameters"]["centrality"]
        )
    elif config_infmax["class"] == "NeighbourhoodSizeDiscount":
        return NeighbourhoodSizeDiscount()
    elif config_infmax["class"] == "DegreeCentralityDiscount":
        return DegreeCentralityDiscount()
    raise ValueError(f"Unknown infmax model class: {config_infmax['class']}!")
