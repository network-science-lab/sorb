"""A script to plot properties of actors from networks used ine evaluations."""

import logging
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from data.tsds_utils.loaders.constants import (
    ACTOR,
    EXPOSED,
    NETWORK,
    PEAK_INFECTED,
    PEAK_ITERATION,
    PROTOCOL,
    SIMULATION_LENGTH,
    P,
)
from data.tsds_utils.loaders.sp_loader import load_sp
from simulator.src.evaluators.utils import SPScore


valid_icm_params = {
    "AND": {0.80, 0.85, 0.90, 0.95},
    "OR": {0.05, 0.10, 0.15, 0.20},
    "WILDCARDS": {-1.0},
}


def extract_config(
    config: dict[str, Any], task: dict[str, Any]
) -> tuple[list[tuple[str, str]], tuple[str], tuple[float]]:
    """Read configuration file to obtain networks."""
    parsed_networks = [
        (data["type"], data["name"]) for data in config["data"]["reduce"]
    ]
    return (
        parsed_networks,
        [config["data"]["icm"]["protocol"]],
        [config["data"]["icm"]["p"]],
        task["spreading_potential_score"],
    )


def read_sp(
    data_path: Path,
    net_type: str,
    net_name: str,
    protocol: str,
    p: float,
) -> pd.DataFrame:
    """Read spreading potentials for given conditions."""
    sp_paths = [
        path for path in (data_path / "sp" / net_type / net_name).iterdir()
    ]
    sp_raw = load_sp(csv_paths=sp_paths)
    p = [p_val for p_val in valid_icm_params[protocol]] if p == -1.0 else [p]
    sp_filtered = sp_raw[sp_raw[PROTOCOL].isin([protocol]) & sp_raw[P].isin(p)]
    sp_filtered = sp_filtered.drop([P, PROTOCOL, NETWORK], axis=1)
    sp_mean = sp_filtered.groupby(by=[ACTOR]).mean()
    return sp_mean


def estimate_cutoff(scores: pd.DataFrame) -> dict[str, Any]:
    eightieth_centile = np.percentile(scores, 80)
    border = np.argmin(np.abs(scores - eightieth_centile))
    return {
        "border_actor": scores.index[border],
        "border_score": eightieth_centile.item(),
        "centile_size": (border + 1).item(),
        "centile_nb": (border + 1) / len(scores),
    }


def plot_sp_distributions(
    sp: pd.DataFrame,
    scores: pd.DataFrame,
    cutoff: dict[str, Any],
    max_score: float,
) -> Figure:
    fig, axs = plt.subplots(nrows=1, ncols=5)
    for ax, col, sort_ascending in zip(
        axs,
        [EXPOSED, SIMULATION_LENGTH, PEAK_INFECTED, PEAK_ITERATION],
        [False, True, False, True],
    ):
        distribution = sp[col].sort_values(ascending=sort_ascending).values
        ax.plot(distribution)
        ax.set_xlabel("actor")
        ax.set_xlim(0, len(distribution))
        xticks = (np.array([0.0, 0.5, 1.0]) * len(distribution)).astype(int)
        ax.set_xticks(xticks)
        ax.set_ylabel("value")
        ax.set_ylim(0, max(distribution))
        ax.set_title(col)
    axs[-1].plot(scores)
    axs[-1].hlines(
        y=cutoff["border_score"],
        xmin=0,
        xmax=len(scores),
        linestyles="dashed",
        color="green",
        alpha=0.75,
    )
    axs[-1].vlines(
        x=cutoff["centile_size"],
        ymin=0,
        ymax=max_score,
        linestyles="dashed",
        color="red",
        alpha=0.75,
    )
    axs[-1].set_xlabel("actor")
    axs[-1].set_xlim(0, len(scores))
    axs[-1].set_xticks(
        [cutoff["centile_size"]], labels=[cutoff["centile_size"]]
    )
    axs[-1].set_ylabel("value")
    axs[-1].set_ylim(0, max_score)
    yticks = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]) * max_score
    yticks[np.argmin(np.abs(yticks - cutoff["border_score"]))] = cutoff[
        "border_score"
    ]
    axs[-1].set_yticks(yticks.round(2))
    axs[-1].set_title("score")
    return fig


def distribution_plots(
    sp_path: Path,
    out_path: Path,
    config: dict[str, Any],
    task: dict[str, Any],
) -> None:
    """A main function to produce visualisations."""
    ranking_task_config = [
        conf for conf in config["infmax"]["task"] if conf["name"] == "ranking"
    ][0]
    task["spreading_potential_score"] = ranking_task_config[
        "spreading_potential_score"
    ]
    networks, protocols, ps, score_weights = extract_config(
        config=config,
        task=task,
    )
    pdf = PdfPages(out_path / "distributions.pdf")
    cutoffs = []
    for network in networks:
        if network[0] == network[1]:
            case_name = network[0]
        else:
            case_name = f"{network[0]}-{network[1]}"
        logging.info(network)
        for protocol, p in product(protocols, ps):
            logging.info(f"{protocol}, {p}")
            sp = read_sp(
                data_path=sp_path,
                net_type=network[0],
                net_name=network[1],
                protocol=protocol,
                p=p,
            )
            sp_scores = SPScore(**score_weights)(sp)
            cutoff = estimate_cutoff(sp_scores)
            cutoff["net_type"] = network[0]
            cutoff["net_name"] = network[1]
            cutoff[PROTOCOL] = protocol
            cutoff[P] = p
            cutoffs.append(cutoff)
            max_score = sum([w for w in score_weights.values()])
            fig = plot_sp_distributions(sp, sp_scores, cutoffs[-1], max_score)
            fig.set_size_inches(10, 3)
            fig.suptitle(f"network: {case_name}, protocol: {protocol}, p: {p}")
            fig.tight_layout()
            fig.savefig(pdf, format="pdf")
            plt.close(fig)
    pdf.close()
    pd.DataFrame(cutoffs).to_csv(out_path / "cutoffs.csv")
