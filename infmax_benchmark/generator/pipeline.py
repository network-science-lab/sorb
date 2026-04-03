import sys
from pathlib import Path
from typing import Any


sys.path.append(str(Path(__file__).parent.parent.parent / "simulator"))
from infmax_benchmark.generator import main_generator
from infmax_benchmark.generator.centralities_calc import process_centralities


def generate(config: dict[str, Any]) -> None:
    main_generator.run_generator(config)
    # process_centralities(config)
