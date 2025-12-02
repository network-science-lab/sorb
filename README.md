# Graph Reduction in Multirelational Networks: Spreading-Oriented Benchmark

A repository to evaluate Influence Maximisation ML models for reduced multilayer networks under several scenarios.

### Architecture diagram of TopSpreadersNetwork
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

II. Then, check `requirements.txt` to comment cuda/cpu configuration depends on your server, prepare the environment and install submodule code:

```bash
conda env create -f env/conda.yaml
conda activate infmax-benchmark
pip install -e data
pip install -e simulator
pip install -r /workspace/dev/infmax-trainer-icm-mln/env/requirements.txt
pip install --upgrade -r env/requirements.txt
```



## Structure of the repository
```
├── data                    -> evaluated networks
├── env                     -> a definition of the runtime environment
├── model                   -> exported model weights & configuration
├── configs                 -> def. of the training configs
├── scripts                 -> pipeline entries
├── infmax_benchmark        -> a module with main implementation
│   |── data_models         -> an extension of HeteroData from torch_geometric
│   |── datamodule          -> def. of the data loaders
│   |── dataset             -> implemented datasets for preparing HeteroData
│   |── reduction           -> interface for handling reduction process
│   |── tasks               -> a module with tasks implementations
│   │   ├── tasks           -> implemented downstream tasks
│   │   ├── loader.py       -> loading prepared infmax models
│   │   ├── models.py       -> implementation of baseline infmax models
│   │   └── pipeline.py     -> task processing pipeline
│   └── utils               -> the logic for helpers across the whole repository
└── README.md
```

## Source Data Files

The _TopSpreadersDataset_ is managed using DVC. To fetch it, follow the instructions in
[README.md](data/top_spreaders_dataset/README.md). Additionally, most of results obtained with this 
repository is also stored with DVC - below we describe how to fetch them.

### Full Access

To download the result files, you must authenticate with a Google account that has access to the
shared Google Drive storage:
https://drive.google.com/drive/u/1/folders/1pLWobDjds8SF5rh9_HlvSd9B3ja8QdqN. If you
need access, please contact one of the contributors. Then, to fetch the data, run `dvc pull`.

### Paper Version

A public DVC configuration for the result files in a version used in the paper is available at: TODO. To use it, unpack the archive, and move its contents into the `.dvc` directory of this project. Then, execute: `dvc checkout`.

## Using the package

To run experiments, execute `scripts/full_pipeline.py` or any scripts that handle this benchmark partially and provide the appropriate configuration in `configs` directory. See examples in `configs` for reference.

### Running the training pipeline (`run_experiments.py`)

To run experiments execute: `scripts/full_pipeline.py` and provide proper CLI arguments defined in `scripts/configs/mln_reduction.yaml`, i.e. a name of the mln networks or mln ml models and. You can process your mln network, reduction models or downstream task models, see example in `scripts/toy_network_example.py`

To select device on remote server please set up envitonment variable: `export CUDA_VISIBLE_DEVICES=2` and then in the config file select list of devices as `[0]`.
