"""A script where main data model is implemented."""

import logging
from pathlib import Path
from typing import Iterable
import numpy as np

import network_diffusion as nd
import networkx as nx
import pandas as pd
import torch
from bidict import bidict
from graphslim.dataset.loader import TransAndInd
from torch_geometric.data import Data, HeteroData
from torch_geometric.utils import coalesce, to_undirected
from typing_extensions import Self

from data.tsds_utils.loaders.centrality_loader import load_centralities
from data.tsds_utils.loaders.constants import ACTOR, CENTRALITY_FUNCTIONS
from data.tsds_utils.loaders.net_loader import convert_to_torch
from data.tsds_utils.loaders.sp_loader import load_sp
from infmax_benchmark.data_models.mln_info import MLNInfo


class MLNHeteroData(HeteroData):
    """
    Target class to store multilayer graph data for training.

    Attributes:
    self["actor"].x - tensor of input features for actors of the network
    self["actor"].y - tensor of output labels denoting spreading potential for each actor
    self["actor"].z - tensor of mask with "1"s denoting nodes artificially added on each layer to
        make the netwrork multiplex
    self["actor", "l_<idx>", "actor"] - tensor edges in layer named "l_<idx"
    self.network_type - type of the network
    self.network_name - name of the network
    self.actors_map - map of the actors' original names to their indices in tensors
    self.layers_map - map of the layers' original names to their indices in tensors
    self.y_names - list[str] with names of labels that are stored in `self.y` attribute
    """

    def __iter__(self) -> Iterable:
        for key in self.stores:
            yield key

    @classmethod
    def from_network_info(
        cls,
        network_info: MLNInfo,
        input_dim: int,
        output_dim: int,
        mln_path: Path,
    ) -> Self:
        mln_torch = cls._load_network(
            mln_type=network_info.mln_type,
            mln_name=network_info.mln_name,
            mln_path=mln_path,
            as_tensor=True,
        )

        return cls.from_mln_network(
            mln_torch=mln_torch,
            network_info=network_info,
            input_dim=input_dim,
            output_dim=output_dim,
        )

    @classmethod
    @convert_to_torch
    def _load_network(
        cls,
        mln_type: str,
        mln_name: str,
        mln_path: Path,
    ) -> nd.MultilayerNetwork:
        layers = []
        layer_names = []

        for file in (mln_path / mln_type / mln_name).iterdir():
            layer_name = file.stem.replace("_mapping", "")

            if file.suffix == ".adjlist":
                layer_names.append(layer_name)
                layer = nx.read_adjlist(str(file))
                
                #layer preprocessing
                layer.remove_edges_from(nx.selfloop_edges(layer))
                isolated = list(nx.isolates(layer))
                layer.remove_nodes_from(isolated)
                
                layers.append(layer)
            else:
                raise ValueError(f"Incompatible data file {str(file)}")

        return nd.MultilayerNetwork.from_nx_layers(
            network_list=layers,
            layer_names=layer_names,
        )

    @classmethod
    def from_mln_network(
        cls,
        mln_torch: nd.MultilayerNetworkTorch,
        network_info: MLNInfo,
        input_dim: int,
        output_dim: int,
        sp_df: pd.DataFrame | None = None,
    ) -> Self:
        """Default constructor for this class."""
        data = cls()

        # tensor of input features
        data[ACTOR].x = cls._prepare_features(
            network_info, mln_torch, input_dim
        )

        # tensor of edges; each layer denoted as another relation: [actor, l_<idx>, actor]
        for idx, _ in enumerate(mln_torch.layers_order):
            layer_edge_idx = (
                mln_torch.adjacency_tensor[idx, ...].coalesce().indices()
            )
            data[ACTOR, f"l_{idx}", ACTOR].edge_index = layer_edge_idx

        # tensor of labels to predict
        data[ACTOR].y = cls._prepare_labels(network_info, mln_torch, sp_df)
        data.y_names = network_info.y_type

        # mask of nodes that were added artificially to obtain multiplicity
        data[ACTOR].z = mln_torch.nodes_mask.T

        # auxiliary metadata to preserve original names of network, layers, and actors
        data.network_type = network_info.mln_type
        data.network_name = network_info.mln_name
        data.actors_map = bidict(
            {
                str(actor): actors_map
                for actor, actors_map in mln_torch.actors_map.items()
            }
        )
        data.layers_map = bidict(
            {
                l_name: f"l_{l_idx}"
                for l_idx, l_name in enumerate(mln_torch.layers_order)
            }
        )

        return data

    @staticmethod
    def _prepare_features(
        network_info: MLNInfo,
        network_torch: nd.MultilayerNetworkTorch,
        input_dim: int,
    ) -> torch.Tensor:
        logging.debug(f"Preparing features: {network_info.name}")

        if network_info.x_type == "zeros":
            return torch.zeros((len(network_torch.actors_map), input_dim))

        elif network_info.x_type == "ones":
            return torch.ones((len(network_torch.actors_map), input_dim))

        elif network_info.x_type == "centralities":
            if input_dim > len(CENTRALITY_FUNCTIONS) or input_dim <= 0:
                raise ValueError(
                    f"Input dim({input_dim}) must be > 0 and <= number of implemented centralities "
                    f"({len(CENTRALITY_FUNCTIONS)})"
                )
            features_df = load_centralities(network_info.ft_path)
            actors_order = [
                str(actor_id)
                for actor_id, actor_idx in sorted(
                    network_torch.actors_map.items(),
                    key=lambda id_idx: id_idx[1],
                )
            ]
            features_sorted_df = features_df.loc[actors_order]
            features_np = features_sorted_df.to_numpy()
            features_pt = torch.tensor(data=features_np, dtype=torch.float32)
            return features_pt[:, :input_dim]

        elif network_info.x_type == "scrapped":
            raise NotImplementedError(
                f"{network_info.x_type} has not been implemented yet"
            )

        else:
            raise ValueError("Unknown x_type!")

    @staticmethod
    def _prepare_labels(
        network_info: MLNInfo,
        network_torch: nd.MultilayerNetworkTorch,
        sp_df: pd.DataFrame | None = None,
    ) -> torch.Tensor:
        logging.debug(f"Preparing labels: {network_info.name}")

        # obtain a dataframe from valid paths following the training setting
        if sp_df is None:
            sp_df = load_sp(network_info.sp_paths)

        # aggregate values over actors
        Y_raw = sp_df[[ACTOR, *network_info.y_type]]
        Y_raw = Y_raw.groupby(ACTOR).mean().reset_index()
        Y_raw["actor_idx"] = Y_raw[ACTOR].map(network_torch.actors_map)
        Y_raw = Y_raw.set_index("actor_idx").sort_index()

        labels = torch.tensor(
            Y_raw[network_info.y_type].values, dtype=torch.float32
        )
        return labels

    def to_slim_data(
        self,
        layer_idx: int,
    ) -> tuple[tuple[str, str, str], TransAndInd]:
        # transform MLNHeteroData layer to TransAndInd and return layer_name
        z_mask = 1 - self.z_dict[ACTOR]
        layer_x = self.x_dict[ACTOR] * z_mask[:, layer_idx].unsqueeze(
            dim=1
        ).expand_as(self.x_dict[ACTOR])
        layer_name, layer_edges = list(self.edge_index_dict.items())[layer_idx]

        layer_data = Data(x=layer_x, edge_index=layer_edges)
        slim_data = self._data_to_trans_and_ind(layer_data)

        return layer_name, slim_data

    def to_merged_slim_data(
        self, merge: bool = False
    ) -> tuple[tuple[str, str, str], TransAndInd]:
        # transform full MLNHeteroData to TransAndInd and return layer_name
        # all layers will be merged into single one
        xs = []
        node_slices = {}
        start = 0
        for node_type, x in self.x_dict.items():
            xs.append(x)
            node_slices[node_type] = (start, start + x.size(0))
            start += x.size(0)

        x_all = torch.cat(xs, dim=0)

        edge_indices = []
        for i, (src, rel, dst) in enumerate(self.edge_types):
            src_nodes, dst_nodes = self[rel].edge_index

            src_start, _ = node_slices[src]
            dst_start, _ = node_slices[dst]
            src_nodes = src_nodes + src_start
            dst_nodes = dst_nodes + dst_start

            edge_indices.append(torch.stack([src_nodes, dst_nodes], dim=0))

        edge_index = torch.cat(edge_indices, dim=1)
        data = Data(x=x_all, edge_index=edge_index)

        if merge:
            edge_index = coalesce(
                edge_index=data.edge_index,
                num_nodes=data.num_nodes,
            )
            data.edge_index = to_undirected(edge_index.contiguous())

        slim_data = self._data_to_trans_and_ind(data)

        rel = "-".join([r for _, r, _ in self.edge_types])
        return (ACTOR, rel, ACTOR), slim_data

    def _data_to_trans_and_ind(self, data: Data) -> TransAndInd:
        data.y = torch.zeros(data.num_nodes, dtype=torch.long)
        num_nodes = data.num_nodes
        assert num_nodes is not None
        
        if isinstance(num_nodes, torch.Tensor):
            num_nodes = int(num_nodes.item())
        else:
            num_nodes = int(num_nodes)
        
        train_mask = torch.ones(num_nodes, dtype=torch.bool)
        val_mask = torch.ones(num_nodes, dtype=torch.bool)
        test_mask = torch.ones(num_nodes, dtype=torch.bool)
        
        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask
    
        perm = torch.randperm(data.num_nodes)
        idx_train = perm
        idx_val = perm
        idx_test = perm
        
        class SimpleTransAndInd: # timik fixup TransAndInd raise an exception
            def __init__(self, data):
                self.edge_index = data.edge_index
                self.x = data.x if hasattr(data, 'x') else None
                self.y = data.y
                self.num_nodes = data.num_nodes
                self.train_mask = data.train_mask
                self.val_mask = data.val_mask
                self.test_mask = data.test_mask
       
        # data.idx_train = None
        # data.idx_val = None
        # data.idx_test = None
        # slim_data = SimpleTransAndInd(data)
        
        data.idx_train = idx_train
        data.idx_val = idx_val
        data.idx_test = idx_test
        
        slim_data = TransAndInd(data, dataset="")
        
        return slim_data
