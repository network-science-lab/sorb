import logging
from typing import Any

from infmax_benchmark.evaluation.tasks.top_spreader import process_top_spreader


def evaluate_tasks(config: dict[str, Any]) -> None:
    if not config.get("infmax"):
        logging.info(
            "Infmax pipeline can not be started without configuration, aborting"
        )
        return

    for task in config["evaluation"]["task"]:
        match task["name"]:
            case "top_spreader":
                process_top_spreader(
                    config=config,
                    task=task,
                )
            case "ranking":
                pass
            case _:
                raise ValueError(
                    f"Task {task['name']} has not been implemented yet!"
                )
