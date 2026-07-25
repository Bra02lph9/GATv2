from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv


class GATv2FlowClassifier(nn.Module):

    def __init__(
        self,
        node_input_dim: int,
        message_edge_dim: int,
        numeric_dim: int,
        category_sizes: list[int],
        hidden_dim: int = 96,
        heads: int = 4,
        category_embedding_dim: int = 12,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.dropout = float(dropout)

        self.gat1 = GATv2Conv(
            node_input_dim,
            hidden_dim,
            heads=heads,
            concat=True,
            dropout=dropout,
            edge_dim=message_edge_dim,
            residual=True,
        )
        self.norm1 = nn.LayerNorm(hidden_dim * heads)

        self.gat2 = GATv2Conv(
            hidden_dim * heads,
            hidden_dim,
            heads=1,
            concat=False,
            dropout=dropout,
            edge_dim=message_edge_dim,
            residual=True,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.category_embeddings = nn.ModuleList(
            [nn.Embedding(int(size), category_embedding_dim) for size in category_sizes]
        )
        categorical_dim = len(category_sizes) * category_embedding_dim
        decoder_dim = hidden_dim * 4 + numeric_dim + categorical_dim

        self.decoder = nn.Sequential(
            nn.Linear(decoder_dim, hidden_dim * 3),
            nn.LayerNorm(hidden_dim * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        z = self.gat1(x, edge_index, edge_attr=edge_attr)
        z = self.norm1(z)
        z = F.elu(z)
        z = F.dropout(z, p=self.dropout, training=self.training)
        z = self.gat2(z, edge_index, edge_attr=edge_attr)
        return self.norm2(z)

    def decode(
        self,
        z: torch.Tensor,
        flow_edge_index: torch.Tensor,
        numeric_x: torch.Tensor,
        categorical_x: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = flow_edge_index
        z_src, z_dst = z[src], z[dst]
        pieces = [
            z_src,
            z_dst,
            torch.abs(z_src - z_dst),
            z_src * z_dst,
            numeric_x,
        ]
        for index, embedding in enumerate(self.category_embeddings):
            pieces.append(embedding(categorical_x[:, index]))
        return self.decoder(torch.cat(pieces, dim=1)).squeeze(1)
