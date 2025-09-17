import logging
from typing import Any

from infmax_benchmark.infmax.tasks.ranking import compute_rankings
from infmax_benchmark.infmax.tasks.top_spreader import compute_top_spreader


def process_tasks(config: dict[str, Any]) -> None:
    if not config.get("infmax"):
        logging.info(
            "Infmax pipeline can not be started without configuration, aborting"
        )
        return

    for task in config["infmax"]["task"]:
        match task["name"]:
            case "top_spreader":
                task["nb_diffusion_seeds"] = 1
                compute_top_spreader(  # TODO: Verify
                    config=config,
                    task=task,
                )
            case "ranking":
                compute_rankings(
                    config=config,
                    task=task,
                )
            case _:
                raise ValueError(
                    f"Task {task['name']} has not been implemented yet!"
                )
