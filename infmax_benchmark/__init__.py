from pathlib import Path


MODULE_PATH = Path(__file__).parent.parent.resolve()
CONFIGS_PATH = MODULE_PATH / "configs"

from infmax_benchmark.utils.setup import setup
