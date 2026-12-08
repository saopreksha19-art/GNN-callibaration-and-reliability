"""2-layer full-batch models (Phase 3, "Models, training and imbalance losses")."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


class MLP(nn.Module):
    """Structure-free control: ignores edge_index."""

    def __init__(self, in_dim, hidden, out_dim, dropout=0.5):
        super().__init__()
        self.lin1, self.lin2, self.dropout = nn.Linear(in_dim, hidden), nn.Linear(hidden, out_dim), dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, self.dropout, self.training)
        return self.lin2(x)


class GCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout=0.5):
        super().__init__()
        self.c1 = GCNConv(in_dim, hidden, cached=True)
        self.c2 = GCNConv(hidden, out_dim, cached=True)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(self.c1(x, edge_index))
        x = F.dropout(x, self.dropout, self.training)
        return self.c2(x, edge_index)


class SAGE(nn.Module):
    """Mean aggregation with a separate root (ego) weight."""

    def __init__(self, in_dim, hidden, out_dim, dropout=0.5):
        super().__init__()
        self.c1 = SAGEConv(in_dim, hidden, aggr="mean", root_weight=True)
        self.c2 = SAGEConv(hidden, out_dim, aggr="mean", root_weight=True)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(self.c1(x, edge_index))
        x = F.dropout(x, self.dropout, self.training)
        return self.c2(x, edge_index)


class GAT(nn.Module):
    """8 heads x 8 hidden (=64), then a single-head output layer (Velickovic et al., 2018)."""

    def __init__(self, in_dim, hidden, out_dim, dropout=0.6, heads=8):
        super().__init__()
        self.c1 = GATConv(in_dim, hidden // heads, heads=heads, dropout=dropout)
        self.c2 = GATConv(hidden, out_dim, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, self.dropout, self.training)
        x = F.elu(self.c1(x, edge_index))
        x = F.dropout(x, self.dropout, self.training)
        return self.c2(x, edge_index)


def build_model(name: str, in_dim: int, out_dim: int, hidden: int = 64) -> nn.Module:
    name = name.lower()
    if name == "mlp":
        return MLP(in_dim, hidden, out_dim, 0.5)
    if name == "gcn":
        return GCN(in_dim, hidden, out_dim, 0.5)
    if name == "sage":
        return SAGE(in_dim, hidden, out_dim, 0.5)
    if name == "gat":
        return GAT(in_dim, hidden, out_dim, 0.6)
    raise ValueError(f"unknown model {name}")
