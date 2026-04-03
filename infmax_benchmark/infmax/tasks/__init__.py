import fcntl
import json
from pathlib import Path


def ranking_ifm_name(n_name: str, base_type: str, model_name: str) -> str:
    """Same ``{reduction}_{model}`` (bare ``{model}`` for the unreduced network) filename
    convention ``infmax_benchmark.infmax.tasks.ranking.compute_rankings`` uses for
    ``tasks/ranking/*.json`` -- needed here to look up an already-computed ranking under
    the same key.
    """
    split = n_name.split(f"_{base_type}")
    reduction_name = split[0]
    return f"{reduction_name}_{model_name}" if len(split) > 1 else model_name


def load_cached_ranking(
    ranking_dir: Path,
    ifm_name: str,
    net_type: str,
    net_name: str,
) -> list[str] | None:
    """Full actor ranking already written by the ``ranking`` task for this exact
    (network, model), or ``None`` if it isn't there (yet) -- callers must fall back to
    computing it themselves in that case.

    Every model in this benchmark (network_diffusion's selectors, the local GPU
    VoteRank, ts-network) computes a ranking over ALL actors internally and only
    truncates to ``nb_seeds`` afterward (verified by reading each implementation), so
    ``top_spreader``/``seed_set`` -- which only ever need a short prefix -- can reuse
    whatever ``ranking`` already computed for the same (network, model) instead of
    re-invoking the model. Read under a shared lock: the target file can be an
    accumulator shared across several networks (``ranking_ifm_name`` doesn't encode the
    network), written by a concurrent process -- see
    ``infmax_benchmark.utils.os.append_json_records``.
    """
    path = ranking_dir / f"{ifm_name}.json"
    try:
        with open(path, "r", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            try:
                records = json.load(f)
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    for record in records:
        if record.get("net_type") == net_type and record.get("net_name") == net_name:
            seed_sets = record.get("seed_sets")
            if seed_sets:
                return seed_sets[0]
    return None


def parse_coarsened_mapping(
    result_ranking: list[str],
    mapping: dict[int, dict[str, float]],
    nb_seeds: int,
) -> list[str]:
    clustered_actors = []
    for rank in result_ranking:
        clustered_rank = [
            (actor, metadata)
            for actor, metadata in mapping.items()
            if str(metadata["supernode"]) == rank
        ]
        clustered_rank = sorted(
            clustered_rank,
            key=lambda x: x[1]["importance"],
            reverse=True,
        )
        clustered_rank = [rank for rank, _ in clustered_rank]
        clustered_actors.extend(clustered_rank)

    # Add pruned actors during coarsening process
    rest_map = [
        (actor, metadata)
        for actor, metadata in mapping.items()
        if str(actor) not in clustered_actors
    ]
    rest_map = sorted(
        rest_map,
        key=lambda x: x[1]["importance"],
        reverse=True,
    )
    rest_map = [rank for rank, _ in rest_map]
    clustered_actors.extend(rest_map)

    result_ranking = clustered_actors[:nb_seeds]
    return result_ranking
