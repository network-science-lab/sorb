"""Helpers related with I/O and OS-related operations."""

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


def export_dataclasses(
    marginal_efficiencies: list[dataclass], out_path: Path
) -> None:
    me_dict_all = [asdict(me) for me in marginal_efficiencies]
    pd.DataFrame(me_dict_all).to_csv(out_path, index=False)
