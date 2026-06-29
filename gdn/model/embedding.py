"""
Sensor Embedding Module for GDN.
Implements trainable sensor embeddings.
Reference: Deng & Hooi, AAAI 2021 - Section 3.1
"""

import torch
import torch.nn as nn
from typing import Tuple


class SensorEmbedding(nn.Module):
    """
    Sensor Embedding Module.
    
    Holds N trainable embedding vectors, each of dimension d.
    These embeddings are updated during backpropagation and used by:
    1. GraphStructureLearner: to compute similarity and learn adjacency matrix
    2. GraphAttentionForecaster: to compute attention and combine with features
    
    Eq. reference: Implicit in Sections 3.1-3.3 of the paper
    """
    
    def __init__(self, n_sensors: int, embedding_dim: int):
        """
        Initialize the sensor embedding module.
        
        Args:
            n_sensors: Number of sensors (N)
            embedding_dim: Embedding dimension (d)
        """
        super().__init__()
        self.n_sensors = n_sensors
        self.embedding_dim = embedding_dim
        
        # Create embedding matrix: (N, d)
        # Initialize with Xavier Uniform for consistent gradient flow during backpropagation
        self.embeddings = nn.Embedding(n_sensors, embedding_dim)
        nn.init.xavier_uniform_(self.embeddings.weight)
    
    def forward(self) -> torch.Tensor:
        """
        Return the full embedding matrix.
        
        Returns:
            Embedding matrix of shape (N, d) where N=number of sensors, d=embedding_dim
        """
        # Get indices for all sensors
        sensor_indices = torch.arange(self.n_sensors, device=self.embeddings.weight.device)
        
        # (N, d)
        embeddings = self.embeddings(sensor_indices)
        
        return embeddings
