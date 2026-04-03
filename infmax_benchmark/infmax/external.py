"""Integration of influence-maximisation models that live outside this package."""

import logging
import os
import sys
from pathlib import Path
from typing import Any

from infmax_benchmark import MODULE_PATH


def _ensure_trainer_on_path() -> bool:
    """Add the ``infmax-trainer-icm-mln`` checkout to ``sys.path``.

    Looks at ``$INFMAX_TRAINER_PATH`` first, then a sibling checkout of this repository.
    """
    candidates = []
    if env_path := os.environ.get("INFMAX_TRAINER_PATH"):
        candidates.append(Path(env_path))
    candidates.append(MODULE_PATH.parent / "infmax-trainer-icm-mln")

    for candidate in candidates:
        if candidate.is_dir():
            resolved = str(candidate.resolve())
            if resolved not in sys.path:
                sys.path.append(resolved)
            return True

    logging.warning("infmax-trainer-icm-mln not found; skipping the ts-network model.")
    return False


def build_ts_network(config: dict[str, Any]) -> dict[str, Any]:
    """Return ``{"ts-network": predictor}`` if the trainer repo is available, else ``{}``.

    Usable as a ``build_extra_models`` callback for
    :func:`infmax_benchmark.utils.experiment_setup.run_experiment`.
    """
    if not _ensure_trainer_on_path():
        return {}

    try:
        from run_evaluation import HeteroGNN_Predictor
    except ImportError as exc:
        logging.warning(f"Could not import the ts-network predictor: {exc}")
        return {}

    predictor = HeteroGNN_Predictor(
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
    return {"ts-network": predictor}
