# Graph Reduction in Multirelational Networks: A Spreading-Oriented Reduction Benchmark

A repository to evaluate Influence Maximisation ML models for reduced multilayer networks under several scenarios.

### Architecture diagram of SORB
This repository is part of a broader research codebase composed of multiple interrelated components, each addressing a specific aspect of the Influence Maximisation pipeline:

I. [infmax-simulator-icm-mln](https://github.com/network-science-lab/infmax-simulator-icm-mln) -  computing spreading potential and evaluating influence maximisation methods.. <br>
II. [top-spreaders-dataset](https://github.com/network-science-lab/top-spreaders-dataset) - storage and access layer for the `TopSpreadersDataset`. <br>

* Authors: Mateusz Stolarski, Michał Czuba, Piotr Bródka, Piotr Bielak
* Affiliation: WUST, Wrocław, Lower Silesia, Poland

## Runtime configuration

I. First, pull the Git submodule with data loaders:

```bash
git submodule init && git submodule update

```

II. Then, in `env/requirements.txt` choose the CUDA or CPU wheel index for your server, create the conda environment and install the submodules:

```bash
conda env create -f env/conda.yaml
conda activate sorb
pip install -e data
pip install -e simulator
pip install --upgrade -r env/requirements.txt
```

III. The ts-network model lives in the sibling repository `infmax-trainer-icm-mln`. Point `INFMAX_TRAINER_PATH` at your checkout (by default a sibling of this repository) and install its requirements. Without it the pipeline still runs and only skips the ts-network model.

```bash
export INFMAX_TRAINER_PATH=../infmax-trainer-icm-mln
pip install -r "${INFMAX_TRAINER_PATH}/env/requirements.txt"
pip install --upgrade -r env/requirements.txt
```

IV. Run the pipeline from the repository root inside the `sorb` environment, for example:

```bash
python scripts/experiments.py experiment-reduction-config=main_experiment_coarsening
```

Dependencies are managed only through conda and `env/requirements.txt`. `pyproject.toml` declares no dependencies of its own.

## Structure of the repository
```
├── data                    -> evaluated networks
├── env                     -> a definition of the runtime environment
├── model                   -> exported model weights & configuration
├── configs                 -> def. of the training configs
├── scripts                 -> pipeline entries
├── _results                -> experiment results with all raw/procesed data
├── data                    -> submodule with partial raw data
├── simulator               -> submodule required for icm execution
├── scripts                 -> pipeline entries
├── infmax_benchmark        -> a module with main implementation
│   |── data_models         -> an extension of HeteroData from torch_geometric
│   |── datamodule          -> def. of the data loaders
│   |── dataset             -> implemented datasets for preparing HeteroData
│   |── evaluation          -> evaluation steps
│   |── generator           -> icm and centralities execution
│   |── reduction           -> interface for handling reduction process
│   |── infmax              -> a module with tasks implementations
│   │   ├── tasks           -> implemented downstream tasks
│   │   ├── loader.py       -> loading prepared infmax models
│   │   ├── models.py       -> implementation of baseline infmax models
│   │   └── pipeline.py     -> task processing pipeline
│   └── utils               -> the logic for helpers across the whole repository
└── README.md
```

## Source Data Files

The _TopSpreadersDataset_ and _results are managed using DVC. To fetch it, follow the instructions in
[README.md](data/top_spreaders_dataset/README.md). Additionally, most of results obtained with this 
repository is also stored with DVC - below we describe how to fetch them.

### Full Access

To download the result files, you must authenticate with a Google account that has access to the
shared Google Drive storage:
https://drive.google.com/drive/u/1/folders/1pLWobDjds8SF5rh9_HlvSd9B3ja8QdqN and https://drive.google.com/drive/u/1/folders/1u9qCBEOl85Sstcn1zk7MME_7zLQSFF6b. If you
need access, please contact one of the contributors. Then, to fetch the data, run `dvc pull`.

### Paper Version

A public DVC configuration for the result files in a version used in the paper is available at: _results.dvc (https://drive.google.com/drive/u/1/folders/1u9qCBEOl85Sstcn1zk7MME_7zLQSFF6b). To use it, unpack the archive, and move its contents into the `.dvc` directory of this project. Then, execute: `dvc checkout`.

## Using the package

The benchmark is a Hydra app driven by the experiment configs in `configs/`. A single
entrypoint (`scripts/experiments.py`) runs any experiment; the config is selected on the
command line, so no code edits are needed to switch experiments.

### Running the pipeline (`experiments.py`)

Select the experiment via the `experiment-reduction-config` override (a config file in
`configs/`, without the `.yaml` suffix):

```bash
# Main sparsification experiment (default)
python scripts/experiments.py

# Other bundled experiments
python scripts/experiments.py experiment-reduction-config=main_experiment_coarsening
python scripts/experiments.py experiment-reduction-config=main_experiment_or

# Per-layer (sequential) reduction on the multilayer networks
python scripts/per_layer_experiment.py
```

**Overriding config values from the CLI.** `experiment-reduction-config`, `base.rep_ids`,
`base.results_dir` and `only_networks` (see below) are pre-declared in `configs/hydra.yaml`,
so they can be overridden directly (`experiment-reduction-config=main_experiment_coarsening`).
Any *other* key from an experiment YAML (`base.n_repetitions`, `base.device`,
`reduction.reduction_rate`, ...) is new as far as Hydra's own config tree is concerned and
needs a `+`, e.g. `+base.n_repetitions=1` or `'+reduction.reduction_rate=[0.1,0.5]'` — a
bare `base.n_repetitions=1` fails with *"Key ... is not in struct"*.

**Repetitions.** Set `base.n_repetitions` in the config (or override it, e.g.
`+base.n_repetitions=1`). With `n > 1`, results are written to `rep_0 .. rep_{n-1}`
sub-directories (seed `random_seed + i` per repetition), mirroring
`_results/main_experiment_repetitions`.

**Sharding one experiment across processes.** Two `base` keys (pre-declared, no `+` needed)
let several processes compute repetitions of the *same* logical experiment in parallel:
- `base.rep_ids=[0]` — this process computes only the listed repetition indices (seed
  `random_seed + i` per index), instead of looping over `range(n_repetitions)`.
- `base.results_dir=_results/per_layer_experiment` — write `rep_<i>` directly under this
  directory instead of the timestamped Hydra run dir, so parallel processes converge on
  one layout.

`only_networks=[IMDB]` (also pre-declared) restricts `data.reduce`/`data.stage_local` to
the given network `type`/`name` values, so one process can shard a single network. Example,
5 repetitions of `per_layer_experiment` split one-network-per-process:
```bash
for rep in 0 1 2 3 4; do
  for net in timik1q2009 Freebase IMDB arxiv_netscience_coauthorship; do
    python scripts/per_layer_experiment.py \
      base.rep_ids=[$rep] base.results_dir=_results/per_layer_experiment \
      "only_networks=[$net]" &
  done
done
```

**Datasets.** Networks under `data.reduce` are loaded via the `TopSpreadersDataset`
submodule; networks under `data.stage_local` are staged from the local `temp/data` cache.

**ts-network model.** Provided by the sibling `infmax-trainer-icm-mln` repository; set
`$INFMAX_TRAINER_PATH` to your checkout. If it is unavailable the pipeline still runs and
simply skips that model.

To select the device on a remote server, set `export CUDA_VISIBLE_DEVICES=2` and then in
the config file select the list of devices as `[0]`.

### Multilayer reduction strategies (`reduction.mln_reduction_strategy`)

How a multilayer network is handed to a (single-layer) reduction method, set per
experiment config:

| value | what it does | paper terminology |
|---|---|---|
| `multigraph` | flattens all layers into one multigraph over the actor set, keeping parallel edges from different layers (Def. 5) | flattening (the main paper's default) |
| `merged` | flattens all layers into one graph, collapsing parallel edges into one | flattening, edge-count-normalised variant |
| `sequential` | reduces each layer independently; the multilayer structure is never flattened | native per-layer / multirelational reduction |

In every case, seed selection and MICM diffusion are evaluated on the **original**
multilayer network, regardless of which representation was reduced — only the reduction
step itself differs. `reduction_meta.json` written alongside every reduced graph (see
`infmax_benchmark/utils/reduction.py::save_reduced_graph`) records, per layer, the
requested vs. actually achieved reduction rate (they can diverge if a reduction method
falls back to a less aggressive rate after failing to converge) and how many fallback
retries that took.
