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
