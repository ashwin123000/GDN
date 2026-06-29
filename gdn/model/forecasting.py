"""
Graph Attention-Based Forecasting Module for GDN.
Implements feature extraction with graph attention and output forecasting layer.
Reference: Deng & Hooi, AAAI 2021 - Section 3.3
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class GraphAttentionForecaster(nn.Module):
    """
    Graph Attention-Based Forecasting Module.
    
    Combines:
    1. Feature Extractor: Aggregates node and neighbor features with learned attention
    2. Output Layer: Produces sensor value predictions
    
    Reference: Section 3.3, Deng & Hooi 2021
    
    Key components:
    - W ∈ R^{d×w}: Shared weight matrix applied to every node's features
    - a ∈ R^{4d}: Learnable attention parameter vector
    - α_{i,j}: Attention coefficients computed via softmax
    - Output: Fully connected layers mapping concatenated representations to sensor values
    """
    
    def __init__(
        self,
        n_sensors: int,
        embedding_dim: int,
        window_size: int,
        hidden_dim: int,
    ):
        """
        Initialize the forecasting module.
        
        Args:
            n_sensors: Number of sensors (N)
            embedding_dim: Embedding dimension (d)
            window_size: Sliding window size (w)
            hidden_dim: Hidden layer dimension in FC layers
        """
        super().__init__()
        
        self.n_sensors = n_sensors
        self.embedding_dim = embedding_dim
        self.window_size = window_size
        self.hidden_dim = hidden_dim
        
        # Feature extraction weight matrix
        # W ∈ R^{d×w}: maps window features to embedding dimension
        self.W = nn.Linear(window_size, embedding_dim, bias=True)  # (w) -> (d)
        
        # Attention parameter vector
        # a ∈ R^{4d}: used in attention computation
        # Attention input is concatenation of two 2d vectors: (2d ⊕ 2d) = 4d
        self.attention_param = nn.Parameter(torch.empty(4 * embedding_dim))
        
        # Output layers: from (N*d) to N sensor predictions
        # First concatenate all (v_i ⊙ z_i) vectors: (N*d,)
        # Pass through stacked FC layers with hidden_dim hidden neurons
        
        self.output_layer = nn.Sequential(
            nn.Linear(n_sensors * embedding_dim, hidden_dim),  # (N*d) -> hidden_dim
            nn.ReLU(),
            nn.Linear(hidden_dim, n_sensors),  # hidden_dim -> N
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Initialize structural forecasting weights with Xavier schemes."""
        nn.init.xavier_uniform_(self.W.weight)
        if self.W.bias is not None:
            nn.init.zeros_(self.W.bias)

        nn.init.xavier_uniform_(self.attention_param.view(1, -1))

        for module in self.output_layer:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        x: torch.Tensor,
        embeddings: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """
        Perform graph attention-based forecasting.
        
        Args:
            x: Input features of shape (batch_size, N, w)
               where N=number of sensors, w=window_size
            embeddings: Sensor embeddings of shape (N, d)
            adjacency: Binary adjacency matrix of shape (N, N)
        
        Returns:
            Predicted sensor values of shape (batch_size, N)
        """
        batch_size, N, w = x.shape
        d = self.embedding_dim
        
        # Ensure dimensions match
        assert N == self.n_sensors, f"Expected {self.n_sensors} sensors, got {N}"
        assert w == self.window_size, f"Expected window_size {self.window_size}, got {w}"
        assert embeddings.shape == (N, d), f"Expected embeddings shape ({N}, {d}), got {embeddings.shape}"
        
        device = x.device
        
        # Step 1: Feature extraction for each sensor
        # For each node i at time t, compute aggregated representation z_i^{(t)}
        
        # Extract W * x for all nodes (shared weight across all sensors)
        # x: (batch_size, N, w)
        # W applied to last dimension: (batch_size, N, w) -> (batch_size, N, d)
        Wx = self.W(x)  # (batch_size, N, d)
        
        # Step 2: Compute attention coefficients α_{i,j}
        # For each sensor i, compute attention over neighbors N(i) ∪ {i}
        
        # Build g_i^{(t)} = v_i ⊕ (W * x_i^{(t)})
        # v_i: (d,) -> repeat for batch: (batch_size, 1, d)
        # Wx[i]: (batch_size, d)
        # concatenation: (batch_size, 2d)

        embeddings_expanded = embeddings.unsqueeze(0).expand(batch_size, -1, -1)  # (batch_size, N, d)
        g = torch.cat([embeddings_expanded, Wx], dim=-1)  # (batch_size, N, 2d)
        assert g.shape[-1] == 2 * d, f"Expected g_i shape 2d, got {g.shape[-1]}"
        assert self.attention_param.shape[0] == 4 * d, f"Expected attention vector shape 4d, got {self.attention_param.shape[0]}"
        
        # Compute attention scores π(i, j) = LeakyReLU( a^T * (g_i^{(t)} ⊕ g_j^{(t)}) )
        # For each pair (i, j):
        # π(i, j) requires concatenation of g_i and g_j: (4d,)
        # Then compute a^T * (g_i ⊕ g_j): scalar
        
        # Build pairwise concatenations: (batch_size, N, N, 4d)
        g_i = g.unsqueeze(2).expand(-1, -1, N, -1)  # (batch_size, N, N, 2d)
        g_j = g.unsqueeze(1).expand(-1, N, -1, -1)  # (batch_size, N, N, 2d)
        g_concat = torch.cat([g_i, g_j], dim=-1)  # (batch_size, N, N, 4d)
        
        # Compute π(i, j) = a^T * g_concat
        # Reshape for batch matrix multiplication
        g_concat_flat = g_concat.view(-1, 4 * d)  # (batch_size*N*N, 4d)
        pi = F.leaky_relu(torch.matmul(g_concat_flat, self.attention_param), negative_slope=0.2)  # (batch_size*N*N,)
        pi = pi.view(batch_size, N, N)  # (batch_size, N, N)
        
        # Compute attention weights α_{i,j} = softmax over neighbors N(i) ∪ {i}
        # For each sensor i, softmax over j where A[i,j]=1 or j=i
        
        # Mask: Set π(i,j) to -inf where A[i,j]=0 and j != i
        # Create mask: 1 where we want to compute attention (self + neighbors), 0 elsewhere
        self_mask = torch.eye(N, device=device)  # (N, N)
        valid_mask = adjacency + self_mask  # (N, N): 1 if neighbor or self-loop
        valid_mask = valid_mask.unsqueeze(0).expand(batch_size, -1, -1)  # (batch_size, N, N)
        
        # Apply mask: set invalid positions to very negative value
        pi_masked = pi.clone()
        pi_masked[valid_mask == 0] = -1e9
        
        # Softmax over j for each i
        alpha = F.softmax(pi_masked, dim=2)  # (batch_size, N, N)
        
        # Step 3: Aggregate features with attention
        # z_i^{(t)} = ReLU( α_{i,i} * W * x_i^{(t)} + Σ_{j ∈ N(i)} α_{i,j} * W * x_j^{(t)} )
        
        # Expand Wx for batch multiplication
        # Wx: (batch_size, N, d)
        # alpha: (batch_size, N, N)
        # We need: Σ_j α_{i,j} * Wx_j
        # This is: alpha @ Wx where alpha acts as a weighted adjacency matrix
        
        Wx_weighted = torch.bmm(alpha, Wx)  # (batch_size, N, d)
        z = F.relu(Wx_weighted)  # (batch_size, N, d)
        
        # Step 4: Output computation
        # For each sensor i: multiply representation with its embedding
        # z_i^{(t)} ⊙ v_i (element-wise multiply)
        
        output_features = z * embeddings_expanded  # (batch_size, N, d)
        
        # Concatenate all N sensors' representations
        output_concat = output_features.view(batch_size, -1)  # (batch_size, N*d)
        
        # Pass through output FC layers
        # Targets are scaled to [0, 1], so bound the outputs to the same domain.
        predictions = torch.sigmoid(self.output_layer(output_concat))  # (batch_size, N)
        
        return predictions  # (batch_size, N)
