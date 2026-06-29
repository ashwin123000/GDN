"""
Training Module for GDN.
Implements the training loop with early stopping and checkpoint management.
Reference: Deng & Hooi, AAAI 2021
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Tuple, Optional
import numpy as np


class Trainer:
    """
    Trainer for GDN model.
    
    Handles:
    - Training loop with configurable epochs
    - Validation monitoring
    - Early stopping with patience
    - Model checkpointing (saves best model)
    - Device management (CPU/CUDA)
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: torch.device,
        max_epochs: int = 50,
        patience: int = 10,
        checkpoint_dir: str = "./checkpoints",
    ):
        """
        Initialize the trainer.
        
        Args:
            model: GDN model instance
            optimizer: PyTorch optimizer (Adam with lr=1e-3, betas=(0.9, 0.99))
            criterion: Loss function (MSELoss)
            device: torch.device (CPU or CUDA)
            max_epochs: Maximum number of training epochs
            patience: Early stopping patience (stop if validation loss doesn't improve for N epochs)
            checkpoint_dir: Directory to save model checkpoints
        """
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.max_epochs = max_epochs
        self.patience = patience
        self.checkpoint_dir = checkpoint_dir
        
        # Create checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Tracking variables
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.epochs_without_improvement = 0
        self.train_losses = []
        self.val_losses = []
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        verbose: bool = True,
    ) -> str:
        """
        Execute the training loop.
        
        Algorithm:
        1. For each epoch:
           a. Training: compute MSE loss on training data
           b. Validation: evaluate on validation data
           c. Early stopping: check if validation loss improved
           d. Save checkpoint if best model found
        2. Load best checkpoint after training completes
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            verbose: Whether to print training progress
        
        Returns:
            Path to best checkpoint
        """
        best_checkpoint_path = None
        
        if verbose:
            print(f"\n[Trainer] Starting training for {self.max_epochs} epochs (patience={self.patience})")
        
        # Minimum training floor: allow at least 15 epochs before early stopping can trigger
        # This ensures the graph topology has time to stabilize
        min_training_epochs = 15
        
        for epoch in range(self.max_epochs):
            # Training phase
            train_loss = self._train_epoch(train_loader)
            self.train_losses.append(train_loss)
            
            # Validation phase
            val_loss = self._validate_epoch(val_loader)
            self.val_losses.append(val_loss)
            
            if verbose and (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  Epoch {epoch + 1}/{self.max_epochs} | "
                      f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
            
            # Early stopping check (but only after min_training_epochs)
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch + 1
                self.epochs_without_improvement = 0
                
                # Save checkpoint
                best_checkpoint_path = self._save_checkpoint(epoch)
                if verbose:
                    print(f"    * Best model saved (val_loss={val_loss:.6f})")
            else:
                self.epochs_without_improvement += 1
                
                # Early stopping: only trigger after minimum training floor
                if self.epochs_without_improvement >= self.patience and epoch + 1 >= min_training_epochs:
                    if verbose:
                        print(f"\n[Trainer] Early stopping triggered at epoch {epoch + 1}")
                        print(f"  Best epoch: {self.best_epoch} with val_loss: {self.best_val_loss:.6f}")
                    break
        
        if verbose:
            print(f"\n[Trainer] Training completed.")
            print(f"  Best epoch: {self.best_epoch}")
            print(f"  Best validation loss: {self.best_val_loss:.6f}")
        
        # Load best checkpoint
        if best_checkpoint_path:
            self._load_checkpoint(best_checkpoint_path, verbose=verbose)
        
        return best_checkpoint_path
    
    def _train_epoch(self, train_loader: DataLoader) -> float:
        """
        Execute a single training epoch.
        
        Args:
            train_loader: Training data loader
        
        Returns:
            Average training loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (x, target, _) in enumerate(train_loader):
            # Move to device
            x = x.to(self.device)          # (batch_size, N, w)
            target = target.to(self.device)  # (batch_size, N)
            
            # Forward pass
            predictions, _ = self.model(x)  # (batch_size, N), (N, N)
            
            # Compute loss
            loss = self.criterion(predictions, target)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping: stabilize embedding updates and prevent explosion
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return avg_loss
    
    def _validate_epoch(self, val_loader: DataLoader) -> float:
        """
        Execute validation for one epoch.
        
        Args:
            val_loader: Validation data loader
        
        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch_idx, (x, target, _) in enumerate(val_loader):
                # Move to device
                x = x.to(self.device)
                target = target.to(self.device)
                
                # Forward pass
                predictions, _ = self.model(x)
                
                # Compute loss
                loss = self.criterion(predictions, target)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return avg_loss
    
    def _save_checkpoint(self, epoch: int) -> str:
        """
        Save model checkpoint.
        
        Args:
            epoch: Current epoch number
        
        Returns:
            Path to saved checkpoint
        """
        checkpoint_path = os.path.join(self.checkpoint_dir, f"best_model_epoch{epoch + 1}.pt")
        torch.save(self.model.state_dict(), checkpoint_path)
        return checkpoint_path
    
    def _load_checkpoint(self, checkpoint_path: str, verbose: bool = False) -> None:
        """
        Load model from checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
            verbose: Whether to print loading message
        """
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
        if verbose:
            print(f"[Trainer] Loaded best model from {checkpoint_path}")
    
    def get_training_history(self) -> Tuple[list, list]:
        """
        Get training and validation loss history.
        
        Returns:
            Tuple of (train_losses, val_losses)
        """
        return self.train_losses, self.val_losses
