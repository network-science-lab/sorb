import logging
from typing import Any

from infmax_benchmark.infmax.tasks.ranking import compute_rankings
from infmax_benchmark.infmax.tasks.top_spreader import compute_top_spreader
from infmax_benchmark.infmax.tasks.seed_set import compute_seed_set

def process_tasks(config: dict[str, Any]) -> None:
    if not config.get("infmax"):
        logging.info(
            "Infmax pipeline can not be started without configuration, aborting"
        )
        return

    tasks = sorted(config["infmax"]["task"], key=lambda t: t["name"] != "ranking")
    for task in tasks:
        match task["name"]:
            case "top_spreader":
                task["nb_diffusion_seeds"] = 1
                compute_top_spreader(
                    config=config,
                    task=task,
                )
            case "ranking":
                compute_rankings(
                    config=config,
                    task=task,
                )
            case "seed_set":
                compute_seed_set(
                    config=config,
                    task=task,
                )
            case _:
                raise ValueError(
                    f"Task {task['name']} has not been implemented yet!"
                )
