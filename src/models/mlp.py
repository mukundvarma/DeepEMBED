# MLP models with/without metadata
# models/mlp.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP_MTM(nn.Module):
    """Masked Taxa Modeling with a plain MLP (no metadata)."""
    def __init__(self, input_dim: int, hidden_dim: int = 256, depth: int = 3, dropout: float = 0.0):
        super().__init__()
        h = []
        last = input_dim
        for _ in range(depth):
            h += [nn.Linear(last, hidden_dim), nn.ReLU(inplace=True)]
            if dropout > 0:
                h += [nn.Dropout(dropout)]
            last = hidden_dim
        self.backbone = nn.Sequential(*h)
        self.head = nn.Linear(hidden_dim, input_dim)  # reconstruct taxa
        self.embed_dim = hidden_dim

    def encode(self, x):
        """Returns sample-level embedding [B, embed_dim]."""
        return self.backbone(x)

    def forward(self, x):
        """Reconstruct taxa [B, T]."""
        z = self.encode(x)
        return self.head(z)


class MLPWithMetadata_MTM(nn.Module):
    """Masked Taxa Modeling with metadata conditioning via a parallel MLP branch."""
    def __init__(self, input_dim_taxa: int, input_dim_meta: int, hidden_dim: int = 256,
                 depth_taxa: int = 3, depth_meta: int = 2, dropout: float = 0.0):
        super().__init__()
        # taxa branch
        taxa_layers = []
        last = input_dim_taxa
        for _ in range(depth_taxa):
            taxa_layers += [nn.Linear(last, hidden_dim), nn.ReLU(inplace=True)]
            if dropout > 0:
                taxa_layers += [nn.Dropout(dropout)]
            last = hidden_dim
        self.taxa_encoder = nn.Sequential(*taxa_layers)

        # metadata branch
        meta_layers = []
        last = input_dim_meta
        for _ in range(depth_meta):
            meta_layers += [nn.Linear(last, hidden_dim), nn.ReLU(inplace=True)]
            if dropout > 0:
                meta_layers += [nn.Dropout(dropout)]
            last = hidden_dim
        self.meta_encoder = nn.Sequential(*meta_layers)

        self.fuse = nn.Linear(2 * hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, input_dim_taxa)
        self.embed_dim = hidden_dim

    def encode(self, x_taxa, x_meta):
        """Returns sample-level embedding [B, embed_dim] using fused taxa+meta features."""
        z_taxa = self.taxa_encoder(x_taxa)
        z_meta = self.meta_encoder(x_meta)
        fused = torch.cat([z_taxa, z_meta], dim=1)
        return F.relu(self.fuse(fused))

    def forward(self, x_taxa, x_meta):
        z = self.encode(x_taxa, x_meta)
        return self.head(z)

