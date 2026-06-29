"""
Full Graph Deviation Network (GDN) Model.
Composes Sensor Embedding, Graph Structure Learning, and Graph Attention Forecasting.
Reference: Deng & Hooi, AAAI 2021
"""

import torch
import torch.nn as nn
from typing import Tuple

from .embedding import SensorEmbedding
from .graph import GraphStructureLearner
from .forecasting import GraphAttentionForecaster


class GDN(nn.Module):
    """
    Graph Deviation Network (GDN).
    
    End-to-end model for multivariate time series anomaly detection.
    
    Architecture:
    1. SensorEmbedding: Learns N embedding vectors of dimension d
    2. GraphStructureLearner: Learns directed adjacency matrix A from embeddings
    3. GraphAttentionForecaster: Forecasts sensor values using attention-based aggregation
    
    Training objective: MSE loss on forecasted vs actual sensor values
    Inference: Graph Deviation Score based on prediction error distribution
    
    Reference: Deng & Hooi, AAAI 2021
    """
    
    def __init__(
        self,
        n_sensors: int,
        embedding_dim: int,
        topk: int,
        hidden_dim: int,
        window_size: int,
    ):
        """
        Initialize the GDN model.
        
        Args:
            n_sensors: Number of sensors (N)
            embedding_dim: Embedding dimension (d)
            topk: Number of top-k neighbors in graph (k)
            hidden_dim: Hidden dimension in FC layers
            window_size: Sliding window size (w)
        """
        super().__init__()
        
        self.n_sensors = n_sensors
        self.embedding_dim = embedding_dim
        self.topk = topk
        self.hidden_dim = hidden_dim
        self.window_size = window_size
        
        # Component 1: Sensor Embedding
        self.embedding = SensorEmbedding(n_sensors, embedding_dim)
        
        # Component 2: Graph Structure Learning
        self.graph_learner = GraphStructureLearner(n_sensors, topk)
        
        # Component 3: Graph Attention-Based Forecasting
        self.forecaster = GraphAttentionForecaster(
            n_sensors, embedding_dim, window_size, hidden_dim
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Apply Xavier initialization to structural layers."""
        nn.init.xavier_uniform_(self.embedding.embeddings.weight)
        self.forecaster._reset_parameters()
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the GDN model.
        
        Args:
            x: Input features of shape (batch_size, N, w)
               where N=number of sensors, w=window_size
        
        Returns:
            Tuple of:
            - predictions: Predicted sensor values of shape (batch_size, N)
            - adjacency: Learned adjacency matrix of shape (N, N)
        """
        batch_size = x.shape[0]
        
        # Step 1: Get sensor embeddings
        embeddings = self.embedding()  # (N, d)
        
        # Step 2: Learn graph structure
        adjacency = self.graph_learner(embeddings)  # (N, N)
        
        # Step 3: Forecast sensor values with graph attention
        predictions = self.forecaster(x, embeddings, adjacency)  # (batch_size, N)
        
        return predictions, adjacency
    
    def get_embeddings(self) -> torch.Tensor:
        """
        Get current sensor embeddings (for interpretability).
        
        Returns:
            Embedding matrix of shape (N, d)
        """
        return self.embedding()
    
    def get_adjacency(self, embeddings: torch.Tensor = None) -> torch.Tensor:
        """
        Get the learned adjacency matrix.
        
        Args:
            embeddings: Optional precomputed embeddings. If None, computed from self.embedding()
        
        Returns:
            Adjacency matrix of shape (N, N)
        """
        if embeddings is None:
            embeddings = self.embedding()
        return self.graph_learner(embeddings)
