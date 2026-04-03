"""Helpers related with I/O and OS-related operations."""

import fcntl
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd


def export_dataclasses(
    marginal_efficiencies: list[dataclass], out_path: Path
) -> None:
    me_dict_all = [asdict(me) for me in marginal_efficiencies]
    pd.DataFrame(me_dict_all).to_csv(out_path, index=False)


def append_json_records(path: Path, new_records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            raw = f.read()
            existing = json.loads(raw) if raw.strip() else []
            existing.extend(new_records)
            f.seek(0)
            f.truncate()
            json.dump(existing, f, indent=4)
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
