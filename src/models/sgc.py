# SGConv models with/without metadata
# models/sgc.py
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import SGConv
except ImportError as e:
    raise ImportError("torch-geometric is required for SGConv models. Install with `pip install torch-geometric`.") from e


def _batch_edge_index(edge_index: torch.Tensor, n_nodes: int, batch_size: int) -> torch.Tensor:
    """
    Repeat edge_index across batch by offsetting node indices per sample.
    edge_index: [2, E] over nodes 0..n_nodes-1
    Returns: [2, E*batch_size] over nodes 0..(batch_size*n_nodes-1)
    """
    device = edge_index.device
    E = edge_index.size(1)
    offsets = torch.arange(batch_size, device=device).repeat_interleave(E) * n_nodes  # [E*B]
    ei0 = edge_index[0].repeat(batch_size) + offsets
    ei1 = edge_index[1].repeat(batch_size) + offsets
    return torch.stack([ei0, ei1], dim=0)


class SGConv_MTM(nn.Module):
    """SGConv graph model for MTM (no metadata). Processes a batch by edge_index batching."""
    def __init__(self, n_taxa: int, hidden_dim: int = 64, k_hops: int = 2, dropout: float = 0.0):
        super().__init__()
        self.n_taxa = n_taxa
        self.sg1 = SGConv(1, hidden_dim, K=k_hops, cached=False)
        self.sg2 = SGConv(hidden_dim, hidden_dim, K=k_hops, cached=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.out_lin = nn.Linear(hidden_dim, 1)  # node-wise reconstruction
        self.embed_dim = hidden_dim

    def _node_encode(self, x_bt, batched_edge_index):
        # x_bt: [B*T, 1]
        h = F.relu(self.sg1(x_bt, batched_edge_index))
        h = self.dropout(h)
        h = self.sg2(h, batched_edge_index)
        return h  # [B*T, hidden_dim]

    def encode(self, x, edge_index):
        """
        Returns sample embedding [B, embed_dim] by mean pooling node embeddings.
        x: [B, T], edge_index: [2, E] over T nodes
        """
        B, T = x.shape
        x_bt = x.reshape(B * T, 1)
        be = _batch_edge_index(edge_index.to(x.device), T, B)
        node_h = self._node_encode(x_bt, be)            # [B*T, H]
        node_h = node_h.view(B, T, -1).mean(dim=1)      # [B, H]
        return node_h

    def forward(self, x, edge_index):
        """
        Reconstruct masked taxa values.
        x: [B, T], edge_index: [2, E]
        """
        B, T = x.shape
        x_bt = x.reshape(B * T, 1)
        be = _batch_edge_index(edge_index.to(x.device), T, B)
        node_h = self._node_encode(x_bt, be)            # [B*T, H]
        out_bt = self.out_lin(node_h)                   # [B*T, 1]
        return out_bt.view(B, T)


class SGConvWithMetadata_MTM(nn.Module):
    """SGConv graph model with metadata conditioning."""
    def __init__(self, n_taxa: int, meta_dim: int, hidden_dim: int = 64, meta_hidden: int = 64,
                 k_hops: int = 2, dropout: float = 0.0):
        super().__init__()
        self.n_taxa = n_taxa
        self.sg1 = SGConv(1, hidden_dim, K=k_hops, cached=False)
        self.sg2 = SGConv(hidden_dim, hidden_dim, K=k_hops, cached=False)
        self.meta_mlp = nn.Sequential(
            nn.Linear(meta_dim, meta_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(meta_hidden, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.out_lin = nn.Linear(hidden_dim + hidden_dim, 1)  # concat node + broadcast meta
        self.embed_dim = hidden_dim

    def _node_encode(self, x_bt, batched_edge_index):
        h = F.relu(self.sg1(x_bt, batched_edge_index))
        h = self.dropout(h)
        h = self.sg2(h, batched_edge_index)
        return h  # [B*T, H]

    def encode(self, x, edge_index, x_meta):
        """
        Returns sample embedding [B, embed_dim] by mean pooling node embeddings fused with metadata.
        """
        B, T = x.shape
        x_bt = x.reshape(B * T, 1)
        be = _batch_edge_index(edge_index.to(x.device), T, B)
        node_h = self._node_encode(x_bt, be).view(B, T, -1)  # [B, T, H]
        meta_h = self.meta_mlp(x_meta).unsqueeze(1).expand(B, T, -1)  # [B, T, H]
        fused = torch.cat([node_h, meta_h], dim=-1)          # [B, T, 2H]
        # Sample embedding: mean over nodes, then project back to H
        samp_h = fused.mean(dim=1)[..., :self.embed_dim]     # keep first H dims (node part)
        return samp_h

    def forward(self, x, edge_index, x_meta):
        B, T = x.shape
        x_bt = x.reshape(B * T, 1)
        be = _batch_edge_index(edge_index.to(x.device), T, B)
        node_h = self._node_encode(x_bt, be).view(B, T, -1)  # [B, T, H]
        meta_h = self.meta_mlp(x_meta).unsqueeze(1).expand(B, T, -1)  # [B, T, H]
        fused = torch.cat([node_h, meta_h], dim=-1)          # [B, T, 2H]
        out_bt = self.out_lin(fused.view(B * T, -1))         # [B*T, 1]
        return out_bt.view(B, T)

