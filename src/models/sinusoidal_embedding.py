"""
SinusoidalPositionalEmbedding replacement for compatibility with newer diffusers versions
"""

import torch
import torch.nn as nn
import math


class SinusoidalPositionalEmbedding(nn.Module):
    """
    Sinusoidal positional embedding for compatibility with older diffusers versions
    """
    
    def __init__(self, num_positions: int, embedding_dim: int, padding_idx: int = None):
        super().__init__()
        self.num_positions = num_positions
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        
        # Create the embedding weights
        self.weight = nn.Parameter(torch.zeros(num_positions, embedding_dim))
        self.reset_parameters()
    
    def reset_parameters(self):
        """Initialize the embedding weights"""
        nn.init.normal_(self.weight, mean=0, std=0.02)
        if self.padding_idx is not None:
            self.weight.data[self.padding_idx].fill_(0)
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for sinusoidal positional embedding
        
        Args:
            input_ids: Input tensor of shape (batch_size, seq_len)
            
        Returns:
            Positional embeddings of shape (batch_size, seq_len, embedding_dim)
        """
        # Create sinusoidal embeddings
        batch_size, seq_len = input_ids.shape
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        
        # Create sinusoidal embeddings
        embeddings = self._get_sinusoidal_embeddings(position_ids, self.embedding_dim)
        
        return embeddings
    
    def _get_sinusoidal_embeddings(self, position_ids: torch.Tensor, embedding_dim: int) -> torch.Tensor:
        """Create sinusoidal embeddings"""
        batch_size, seq_len = position_ids.shape
        
        # Create position matrix
        position = position_ids.unsqueeze(-1).float()  # (batch_size, seq_len, 1)
        
        # Create dimension indices
        div_term = torch.exp(torch.arange(0, embedding_dim, 2).float() * 
                           -(math.log(10000.0) / embedding_dim))
        div_term = div_term.to(position.device)
        
        # Calculate sinusoidal embeddings
        embeddings = torch.zeros(batch_size, seq_len, embedding_dim, device=position.device)
        embeddings[:, :, 0::2] = torch.sin(position * div_term)
        embeddings[:, :, 1::2] = torch.cos(position * div_term)
        
        return embeddings
