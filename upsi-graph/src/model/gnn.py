"""
gnn.py
UPSIGraphModel — heterogeneous GNN for insider anomaly detection.
Uses HeteroConv with SAGEConv as the base operator.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import HeteroConv, SAGEConv


class UPSIGraphModel(nn.Module):
    """
    Heterogeneous GNN for node-level binary classification of insider nodes.

    Architecture
    ------------
    1. Per-node-type input projection  →  hidden_dim
    2. N × HeteroConv layers (SAGEConv)  with ReLU + Dropout
    3. Anomaly head on insider embeddings:
         Linear(hidden_dim, hidden_dim//2) → ReLU → Dropout
         → Linear(hidden_dim//2, 2)

    Parameters
    ----------
    in_channels_dict : dict  {node_type: int}  input feature dims
    metadata         : tuple  PyG metadata = (node_types, edge_types)
    hidden_dim       : int   (default 64)
    num_layers       : int   (default 2)
    dropout          : float (default 0.3)
    """

    def __init__(
        self,
        in_channels_dict: dict,
        metadata: tuple,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout    = dropout

        # ── input projections (one linear per node type) ──────────────────
        self.input_proj = nn.ModuleDict({
            node_type: nn.Linear(in_ch, hidden_dim)
            for node_type, in_ch in in_channels_dict.items()
        })

        # ── HeteroConv layers ─────────────────────────────────────────────
        node_types, edge_types = metadata
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            conv_dict = {}
            for edge_type in edge_types:
                conv_dict[edge_type] = SAGEConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    aggr="mean",
                )
            self.convs.append(HeteroConv(conv_dict, aggr="sum"))

        # ── anomaly head (operates on insider embeddings) ─────────────────
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim // 2, 2),
        )

    # ── helpers ───────────────────────────────────────────────────────────
    def encode(self, x_dict: dict, edge_index_dict: dict) -> dict:
        """
        Project inputs → hidden_dim, then apply N HeteroConv layers.

        Returns
        -------
        dict  {node_type: Tensor[N_nodes, hidden_dim]}
        """
        # project each node type
        h = {
            ntype: F.relu(self.input_proj[ntype](x))
            for ntype, x in x_dict.items()
        }

        # message passing
        for conv in self.convs:
            h = conv(h, edge_index_dict)
            h = {ntype: F.dropout(F.relu(feat), p=self.dropout, training=self.training)
                 for ntype, feat in h.items()}

        return h

    def forward(
        self, x_dict: dict, edge_index_dict: dict
    ) -> tuple[Tensor, Tensor]:
        """
        Forward pass.

        Returns
        -------
        logits       : Tensor[N_insiders, 2]
        insider_embs : Tensor[N_insiders, hidden_dim]
        """
        h = self.encode(x_dict, edge_index_dict)
        insider_embs = h["insider"]                    # (N_insiders, hidden_dim)
        logits       = self.head(insider_embs)         # (N_insiders, 2)
        return logits, insider_embs
