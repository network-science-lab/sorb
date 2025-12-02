import random
from collections import Counter, defaultdict

import numpy as np
import torch
import os
from pytorch_lightning import seed_everything


def set_seed(seed):
    """Fix seeds for reproducable experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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
