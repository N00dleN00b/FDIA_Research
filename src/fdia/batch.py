"""Data containers shared by every model.

GraphData  : a whole prepared dataset (numpy). Each distinct topology is stored once
             (`A_table`, `Ahat_table`) and samples point to it through `topo_id`: the 118-bus set
             has ~1,000 topologies for 3,000 samples, and hypergraph builders can cache per topology.
GraphBatch : what a model's forward() receives (torch). Models pick what they need:
             graph models use `a_hat`, hypergraph models build hyperedges from raw `a`, and
             `mask` marks buses with valid measurements (False = islanded).
"""
from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class GraphBatch:
    x: torch.Tensor          # (B, N, F) normalized features
    a: torch.Tensor          # (B, N, N) raw adjacency (admittance weights, 0 = no branch)
    a_hat: torch.Tensor      # (B, N, N) Kipf-normalized adjacency with self-loops
    mask: torch.Tensor       # (B, N) bool, True = bus measured (not islanded)
    topo_id: torch.Tensor    # (B,) long, index into the dataset's topology table

    @property
    def shape(self):
        return self.x.shape[:2]


@dataclass
class GraphData:
    X: np.ndarray            # (S, N, F) float32
    Y: np.ndarray            # (S, N) int64
    topo_id: np.ndarray      # (S,) int64
    A_table: np.ndarray      # (T, N, N) float32 raw adjacency
    Ahat_table: np.ndarray   # (T, N, N) float32 normalized adjacency
    node_mask: np.ndarray    # (S, N) bool
    splits: tuple            # (train_idx, val_idx, test_idx)
    n_nan: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def n_nodes(self):
        return self.X.shape[1]

    @property
    def in_dim(self):
        return self.X.shape[-1]

    def batch(self, idx, device="cpu"):
        t = self.topo_id[idx]
        return GraphBatch(
            x=torch.from_numpy(self.X[idx]).to(device),
            a=torch.from_numpy(self.A_table[t]).to(device),
            a_hat=torch.from_numpy(self.Ahat_table[t]).to(device),
            mask=torch.from_numpy(self.node_mask[idx]).to(device),
            topo_id=torch.from_numpy(t).to(device),
        )

    def labels(self, idx, device="cpu"):
        return torch.from_numpy(self.Y[idx]).float().to(device)


def from_arrays(x, a, device="cpu"):
    """Build a GraphBatch straight from tensors (tests, notebooks). a = raw adjacency."""
    from .data import normalize_adjacency
    a = torch.as_tensor(a, dtype=torch.float32)
    a_hat = torch.from_numpy(normalize_adjacency(a.cpu().numpy(), "log"))
    x = torch.as_tensor(x, dtype=torch.float32)
    B, N = x.shape[:2]
    return GraphBatch(x=x.to(device), a=a.to(device), a_hat=a_hat.to(device),
                      mask=torch.ones(B, N, dtype=torch.bool, device=device),
                      topo_id=torch.arange(B, device=device))
