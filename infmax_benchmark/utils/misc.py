import random
from collections import Counter, defaultdict
from typing import Any

import networkit as nk
import numpy as np
import torch
import os
from pytorch_lightning import seed_everything


def filter_networks(
    networks: list[dict[str, Any]],
    only: list[str] | None,
) -> list[dict[str, Any]]:
    if not only:
        return networks
    only_set = set(only)
    return [n for n in networks if n["type"] in only_set or n["name"] in only_set]


def set_seed(seed):
    """Fix seeds for reproducable experiments.

    Note on ``PYTHONHASHSEED``: setting it here only affects subprocesses this process
    spawns (it reads the env var at interpreter start), not the current process's own
    hash randomisation -- for that, export it in the shell before launching Python.
    ``CUBLAS_WORKSPACE_CONFIG`` has the same caveat and matters only if a future change
    turns on ``torch.use_deterministic_algorithms`` before any CUDA context exists.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Sparsifiers (Random/ForestFire/TSpanner, infmax_benchmark/utils/reduction.py) draw
    # from networkit's own RNG, which none of the seeding above touches -- without this,
    # repeated runs with the same seed still diverge on every stochastic reduction method.
    nk.setSeed(seed, False)

    seed_everything(seed)

def majority_vote(layers: dict[str, dict[int, int]]) -> dict[int, int]:
    result: dict[int, int] = {}

    actors = set().union(*layers.values())

    for actor in actors:
        votes = []
        for layer in layers.values():
            if actor in layer:
                votes.append(layer[actor])
        if votes:
            most_common, _ = Counter(votes).most_common(1)[0]
            result[actor] = most_common

    return result


def majority_vote_with_importance(
    layers: dict[str, dict[int, dict[str, float]]],
    agg: str = "mean",
) -> dict[int, dict[str, float]]:
    """
    Majority voting across layers with aggregated importance.

    Parameters
    ----------
    layers : dict[str, dict[int, dict]]
        {
            layer_name: {
                node_id: {"supernode": int, "importance": float},
                ...
            }
        }
    agg : {"sum", "mean", "max"}
        How to aggregate importance for the winning supernode.

    Returns
    -------
    result : dict[int, dict[str, float]]
        {
            node_id: {"supernode": int, "importance": float}
        }
    """
    result: dict[int, dict[str, float]] = {}
    actors = set().union(*[layer.keys() for layer in layers.values()])

    for actor in actors:
        votes = defaultdict(list)  # supernode -> [importance values]
        for layer in layers.values():
            if actor in layer:
                sn = layer[actor]["supernode"]
                imp = layer[actor].get("importance", 1.0)
                votes[sn].append(imp)

        if votes:
            # majority vote
            counts = {sn: len(imps) for sn, imps in votes.items()}
            most_common_sn = max(counts.items(), key=lambda x: x[1])[0]

            imps = votes[most_common_sn]
            if agg == "sum":
                agg_imp = float(sum(imps))
            elif agg == "mean":
                agg_imp = float(sum(imps) / len(imps))
            elif agg == "max":
                agg_imp = float(max(imps))
            else:
                raise ValueError(f"Unknown agg method: {agg}")

            result[actor] = {
                "supernode": most_common_sn,
                "importance": agg_imp,
            }

    return result
