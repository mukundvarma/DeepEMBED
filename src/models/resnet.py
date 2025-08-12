# ResNet models with/without metadata
# models/resnet.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        h = F.relu(self.fc1(x))
        h = self.dropout(h)
        h = self.fc2(h)
        return F.relu(h + x)


class ResNet_MTM(nn.Module):
    """Residual MLP for MTM (no metadata)."""
    def __init__(self, input_dim: int, hidden_dim: int = 256, n_blocks: int = 3, dropout: float = 0.0):
        super().__init__()
        self.stem = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.Sequential(*[_ResBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.head = nn.Linear(hidden_dim, input_dim)
        self.embed_dim = hidden_dim

    def encode(self, x):
        h = F.relu(self.stem(x))
        h = self.blocks(h)
        return h

    def forward(self, x):
        z = self.encode(x)
        return self.head(z)


class ResNetWithMetadata_MTM(nn.Module):
    """Residual MLP for MTM with metadata branch + fusion."""
    def __init__(self, input_dim_taxa: int, input_dim_meta: int,
                 hidden_dim: int = 256, n_blocks_taxa: int = 3, n_blocks_meta: int = 2, dropout: float = 0.0):
        super().__init__()
        # taxa path
        self.taxa_stem = nn.Linear(input_dim_taxa, hidden_dim)
        self.taxa_blocks = nn.Sequential(*[_ResBlock(hidden_dim, dropout) for _ in range(n_blocks_taxa)])
        # meta path
        self.meta_stem = nn.Linear(input_dim_meta, hidden_dim)
        self.meta_blocks = nn.Sequential(*[_ResBlock(hidden_dim, dropout) for _ in range(n_blocks_meta)])
        # fuse + head
        self.fuse = nn.Linear(2 * hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, input_dim_taxa)
        self.embed_dim = hidden_dim

    def encode(self, x_taxa, x_meta):
        t = F.relu(self.taxa_stem(x_taxa))
        t = self.taxa_blocks(t)
        m = F.relu(self.meta_stem(x_meta))
        m = self.meta_blocks(m)
        fused = torch.cat([t, m], dim=1)
        return F.relu(self.fuse(fused))

    def forward(self, x_taxa, x_meta):
        z = self.encode(x_taxa, x_meta)
        return self.head(z)
