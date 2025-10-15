"""
Attention-based particle weighting module
Based on "Using Attention to Weight Particles in Particle Filters" (ICLR 2024)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ParticleAttention(nn.Module):
    """
    Self-attention module for particle weighting.
    Replaces traditional Gaussian likelihood with learned attention scores.
    """
    
    def __init__(self, feature_dim=8, hidden_dim=16, num_heads=2):
        """
        Initialize attention module.
        
        Args:
            feature_dim: Dimension of particle features
            hidden_dim: Hidden dimension for Q, K, V projections
            num_heads: Number of attention heads
        """
        super().__init__()
        
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        # Projection layers
        self.query_proj = nn.Linear(feature_dim, hidden_dim)
        self.key_proj = nn.Linear(feature_dim, hidden_dim)
        self.value_proj = nn.Linear(feature_dim, hidden_dim)
        
        # Output projection
        self.out_proj = nn.Linear(hidden_dim, 1)
        
        # Layer norm
        self.norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, particle_features):
        """
        Compute attention-based weights for particles.
        
        Args:
            particle_features: (N, feature_dim) tensor
            
        Returns:
            weights: (N,) tensor of normalized weights
        """
        N = particle_features.shape[0]
        
        # Project to Q, K, V
        Q = self.query_proj(particle_features)  # (N, hidden_dim)
        K = self.key_proj(particle_features)
        V = self.value_proj(particle_features)
        
        # Reshape for multi-head attention
        Q = Q.view(N, self.num_heads, self.head_dim).transpose(0, 1)  # (H, N, D)
        K = K.view(N, self.num_heads, self.head_dim).transpose(0, 1)
        V = V.view(N, self.num_heads, self.head_dim).transpose(0, 1)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)  # (H, N, N)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V)  # (H, N, D)
        
        # Concatenate heads
        attn_output = attn_output.transpose(0, 1).contiguous().view(N, self.hidden_dim)
        
        # Layer norm and output projection
        attn_output = self.norm(attn_output)
        logits = self.out_proj(attn_output).squeeze(-1)  # (N,)
        
        # Softmax to get normalized weights
        weights = F.softmax(logits, dim=0)
        
        return weights
    
    def compute_weights_numpy(self, particle_features_np):
        """
        Numpy interface for computing weights.
        
        Args:
            particle_features_np: (N, feature_dim) numpy array
            
        Returns:
            weights: (N,) numpy array
        """
        self.eval()
        with torch.no_grad():
            features = torch.tensor(particle_features_np, dtype=torch.float32)
            weights = self.forward(features)
            return weights.numpy()


class SimpleAttention(nn.Module):
    """
    Simplified attention for faster inference.
    Uses single-layer projection without multi-head.
    """
    
    def __init__(self, feature_dim=8, hidden_dim=16):
        super().__init__()
        
        self.fc1 = nn.Linear(feature_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        self.relu = nn.ReLU()
        
    def forward(self, particle_features):
        """
        Args:
            particle_features: (N, feature_dim) tensor
            
        Returns:
            weights: (N,) normalized weights
        """
        h = self.relu(self.fc1(particle_features))
        logits = self.fc2(h).squeeze(-1)
        weights = F.softmax(logits, dim=0)
        return weights


def extract_particle_features(particles, observation, map_model=None):
    """
    Extract features from particles for attention module.
    
    Args:
        particles: (N, 3) array of poses
        observation: Dict with 'ranges', 'angles' (LiDAR scan)
        map_model: Optional sensor model for likelihood features
        
    Returns:
        features: (N, D) array
    """
    N = particles.shape[0]
    features = []
    
    # Feature 1-3: Position and orientation
    features.append(particles[:, 0:1])  # x
    features.append(particles[:, 1:2])  # y
    features.append(np.cos(particles[:, 2:3]))  # cos(theta)
    features.append(np.sin(particles[:, 2:3]))  # sin(theta)
    
    # Feature 4: Distance to mean
    mean_pos = np.mean(particles[:, :2], axis=0)
    dist_to_mean = np.linalg.norm(particles[:, :2] - mean_pos, axis=1, keepdims=True)
    features.append(dist_to_mean)
    
    # Feature 5-7: Simple scan statistics
    if observation is not None:
        ranges = observation.get('ranges', [])
        if len(ranges) > 0:
            valid_ranges = ranges[(ranges > 0) & (ranges < 100)]
            if len(valid_ranges) > 0:
                scan_mean = np.full((N, 1), np.mean(valid_ranges))
                scan_std = np.full((N, 1), np.std(valid_ranges))
                scan_min = np.full((N, 1), np.min(valid_ranges))
                features.extend([scan_mean, scan_std, scan_min])
    
    # Concatenate all features
    feature_array = np.hstack(features)
    
    # Normalize
    feature_array = (feature_array - feature_array.mean(axis=0)) / (feature_array.std(axis=0) + 1e-8)
    
    return feature_array
