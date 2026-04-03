import logging
import shutil
from pathlib import Path
from typing import Any, Callable

import network_diffusion as nd
import networkx as nx
from omegaconf import DictConfig

from infmax_benchmark import MODULE_PATH
from infmax_benchmark.utils.misc import set_seed
from infmax_benchmark.utils.setup import (
    dump_config_yaml,
    setup,
    shard_suffix,
    stage_dataset_networks,
)

# Default location of the local network cache; overridable per network via a ``path`` key.
DATA_PATH = MODULE_PATH / "temp/data"


def _load_local_network(mln_type: str, data_path: Path) -> nd.MultilayerNetwork:
    layers, layer_names = [], []
    for file in (data_path / mln_type / "adjlists").iterdir():
        if file.suffix != ".adjlist":
            raise ValueError(f"Incompatible data file {file}")
        layer_names.append(file.stem)
        layers.append(nx.read_adjlist(str(file)))
    return nd.MultilayerNetwork.from_nx_layers(
        network_list=layers, layer_names=layer_names
    )


def stage_local_networks(
    config: dict[str, Any],
    networks: list[dict[str, str]],
    copy_reduced: bool = False,
) -> None:
    """Stage locally-cached networks (adjlists, spreading potentials, centralities) into
    ``config["base"]["output_dir"]``.

    Each descriptor gives ``type``/``name`` and an optional ``path`` to the data root
    (defaults to :data:`DATA_PATH`, i.e. ``temp/data``).
    """
    save_dir = Path(config["base"]["output_dir"])

    for network in networks:
        net_type, net_name = network["type"], network["name"]
        data_path = Path(network.get("path", DATA_PATH))

        mln = _load_local_network(net_type, data_path)
        mln_save_dir = save_dir / net_type / net_name
        mln_save_dir.mkdir(parents=True, exist_ok=True)
        for layer_name, layer in mln.layers.items():
            nx.write_adjlist(G=layer, path=f"{mln_save_dir}/{layer_name}.adjlist")

        sp_save_dir = save_dir / "sp" / net_type / net_name
        sp_save_dir.mkdir(parents=True, exist_ok=True)
        for src in (data_path / net_type / "sp").iterdir():
            shutil.copy(src=src, dst=sp_save_dir / src.name)

        centrality_save_dir = save_dir / "centrality" / net_type
        centrality_save_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(
            src=data_path / net_type / "centrality" / f"{net_name}.csv",
            dst=centrality_save_dir / f"{net_name}.csv",
        )

        reduced_src = data_path / net_type / "reduced"
        if copy_reduced and reduced_src.exists():
            dst_root = save_dir / net_type
            for src in reduced_src.iterdir():
                shutil.copytree(src=src, dst=dst_root / src.name, dirs_exist_ok=True)


def _attach_rep_log_handler(rep_dir: Path, suffix: str = "") -> logging.Handler:
    handler = logging.FileHandler(rep_dir / f"run{suffix}.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logging.getLogger().addHandler(handler)
    return handler


def _detach_rep_log_handler(handler: logging.Handler) -> None:
    logging.getLogger().removeHandler(handler)
    handler.close()


def run_pipeline(config: dict[str, Any]) -> None:
    """Run the reduce -> predict -> evaluate stages for the configured output dir."""
    import torch

    from infmax_benchmark.evaluation.pipeline import evaluate_tasks
    from infmax_benchmark.infmax.pipeline import process_tasks
    from infmax_benchmark.reduction.pipeline import reduce_and_save

    reduce_and_save(config)
    process_tasks(config)

    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    evaluate_tasks(config)


def run_repetitions(
    config: dict[str, Any],
    base_reduce: list[dict[str, str]],
    local_networks: list[dict[str, str]],
    run_once: Callable[[dict[str, Any]], None] = run_pipeline,
    copy_reduced: bool = False,
) -> None:
    """Run the pipeline for one or more repetitions.

    By default runs ``base.n_repetitions`` repetitions ``0..n-1``: ``n == 1`` writes to
    the run directory directly, ``n > 1`` uses ``rep_<i>`` sub-directories, seed
    ``random_seed + i``. Two ``base`` config keys (pre-declared in ``configs/hydra.yaml``,
    overridable from the CLI without a ``+``) allow sharding a single logical experiment
    across independent processes instead:

    - ``base.rep_ids``: explicit repetition indices for *this* process (e.g. ``[3]``),
      instead of ``range(n_repetitions)``. Seed is still ``random_seed + rep``, so
      different processes stay independent and reproducible regardless of how the work
      is split across them.
    - ``base.results_dir``: write ``rep_<i>`` directly under this directory instead of
      the timestamped Hydra run directory, so parallel processes converge on the same
      layout (e.g. ``_results/per_layer_experiment/rep_0``, ``.../rep_1``, ...).

    Each repetition re-stages its networks (the downstream loader reads them from the
    output dir) and re-seeds via :func:`set_seed`, which also updates
    ``config["base"]["random_seed"]`` so the per-repetition seed reaches evaluation-time
    MICM calls that read it directly from the config, not just the RNGs seeded in-process.

    ``config.yaml`` and this repetition's log (``run.log``) are (re-)written into
    ``rep_dir`` itself, not just left in Hydra's timestamped run dir -- see
    :func:`infmax_benchmark.utils.setup.dump_config_yaml` and
    :func:`_attach_rep_log_handler` for why that distinction matters.

    Crash recovery (the file-existence guards in ``infmax/tasks``/``evaluation/tasks``)
    only works if ``rep_dir`` is the same path across a crash-and-restart, which requires
    ``base.results_dir`` -- without it, ``base_output_dir`` falls back to Hydra's run dir,
    which is a fresh timestamp on every process start, so a resumed run will find nothing
    to resume and silently redo everything (a warning is logged below when this applies).
    """
    if not config["base"].get("results_dir"):
        logging.warning(
            "base.results_dir is not set: base_output_dir falls back to Hydra's "
            "timestamped run directory, which is different on every process start. If "
            "this run crashes and is restarted, none of the 'skip if output exists' "
            "resumability guards will find this run's prior progress -- set "
            "base.results_dir=<fixed path> for crash-safe multi-day runs."
        )

    base_output_dir = Path(config["base"].get("results_dir") or config["base"]["output_dir"])
    n_repetitions = int(config["base"].get("n_repetitions", 1))
    base_seed = int(config["base"].get("random_seed", 0))
    rep_ids = config["base"].get("rep_ids")
    reps = list(rep_ids) if rep_ids is not None else list(range(n_repetitions))
    write_directly = rep_ids is None and n_repetitions == 1

    for rep in reps:
        rep_dir = base_output_dir if write_directly else base_output_dir / f"rep_{rep}"
        seed = base_seed + rep
        logging.info(f"=== Repetition {rep} (seed={seed}) -> {rep_dir} ===")

        config["base"]["output_dir"] = str(rep_dir)
        config["base"]["random_seed"] = seed
        rep_dir.mkdir(parents=True, exist_ok=True)
        set_seed(seed)

        rep_log_handler = _attach_rep_log_handler(rep_dir, shard_suffix(config))
        try:
            config["data"]["reduce"] = list(base_reduce)
            stage_dataset_networks(config)
            stage_local_networks(config, local_networks, copy_reduced=copy_reduced)
            config["data"]["reduce"] = list(base_reduce) + list(local_networks)
            dump_config_yaml(config)

            run_once(config)
        finally:
            _detach_rep_log_handler(rep_log_handler)


def run_experiment(
    cfg: DictConfig,
    default_config: str | None = None,
    build_extra_models: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> None:
    """Select the config, stage data, add any extra IM models and run the pipeline.

    ``default_config`` is used only when not overridden on the CLI. ``build_extra_models``
    is an optional ``(config) -> {name: im_model}`` callback merged into the IM models,
    used to add models the package does not import itself (e.g. ts-network). ``setup()``
    below already applies ``only_networks`` (pre-declared in ``configs/hydra.yaml``) to
    ``data.reduce``/``data.stage_local`` before this function sees them.
    """
    if default_config is not None:
        cfg["experiment-reduction-config"] = default_config

    config = setup(cfg)

    base_reduce = list(config["data"].get("reduce") or [])
    local_networks = list(config["data"].get("stage_local") or [])

    if build_extra_models is not None:
        config["infmax"]["infmax_models"].update(build_extra_models(config) or {})

    run_repetitions(config, base_reduce=base_reduce, local_networks=local_networks)
