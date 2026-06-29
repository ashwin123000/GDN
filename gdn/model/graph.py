"""
Graph Structure Learning Module for GDN.
Learns a directed sparse adjacency matrix from sensor embeddings.
Reference: Deng & Hooi, AAAI 2021 - Section 3.2
"""

import torch
import torch.nn as nn
from typing import Tuple


class GraphStructureLearner(nn.Module):
    r"""
    Graph Structure Learning Module.
    
    Learns a directed sparse adjacency matrix A ∈ {0,1}^{N×N} from sensor embeddings.
    
    Algorithm:
    1. For each sensor i, define candidate relations C_i = {1,...,N} \ {i}
    2. Compute normalized dot-product similarity: e_{ji} = (v_i^T v_j) / (||v_i|| * ||v_j||)
    3. Select top-k most similar candidates per sensor
    4. A_{ji} = 1 if j ∈ TopK({e_{ki} : k ∈ C_i}), else 0
    5. Self-loops excluded (A_{ii} = 0)
    
    Eq. reference: Section 3.2, Deng & Hooi 2021
    """
    
    def __init__(self, n_sensors: int, topk: int):
        """
        Initialize the graph structure learner.
        
        Args:
            n_sensors: Number of sensors (N)
            topk: Number of top-k neighbors to select (k)
        """
        super().__init__()
        self.n_sensors = n_sensors
        self.topk = topk
        
        # Ensure topk < n_sensors (since we exclude self-loops)
        if self.topk >= self.n_sensors:
            raise ValueError(f"topk ({self.topk}) must be < n_sensors ({self.n_sensors})")
    
    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Compute the adjacency matrix from sensor embeddings.
        
        Args:
            embeddings: Sensor embeddings of shape (N, d)
        
        Returns:
            Binary adjacency matrix A of shape (N, N) where A[i,j] = 1 if j is in top-k neighbors of i
        """
        # embeddings: (N, d)
        N, d = embeddings.shape
        device = embeddings.device
        
        # Normalize embeddings for cosine similarity
        embeddings_norm = torch.norm(embeddings, p=2, dim=1, keepdim=True) + 1e-8  # (N, 1)
        embeddings_normalized = embeddings / embeddings_norm  # (N, d)
        
        # Compute pairwise dot-product similarities (cosine similarity after normalization)
        # e[i, j] = v_i^T v_j (already normalized)
        similarity = torch.mm(embeddings_normalized, embeddings_normalized.t())  # (N, N)
        
        # Zero out self-loops (diagonal)
        similarity = similarity * (1 - torch.eye(N, device=device))
        
        # For each sensor i, select top-k neighbors
        # We want A[i, j] = 1 if j is in top-k neighbors of i
        # This means: for each row i, select top-k non-zero values
        
        A = torch.zeros((N, N), device=device, dtype=torch.float32)
        
        for i in range(N):
            # Get similarities for sensor i (row i): shape (N,)
            row_sim = similarity[i]
            
            # Get indices of top-k values (excluding self-loop which is already zero)
            # torch.topk: returns (values, indices)
            _, top_indices = torch.topk(row_sim, k=self.topk, largest=True, sorted=False)
            
            # Set adjacency: A[i, top_k_indices] = 1
            A[i, top_indices] = 1.0
        
        # Note: A[i,j] = 1 means sensor i receives information from sensor j
        # A is a directed adjacency matrix
        
        return A  # (N, N)
