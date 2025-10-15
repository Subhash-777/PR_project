"""
Anchor Bank for storing and retrieving keyframe poses
"""

import numpy as np
import json
from sklearn.neighbors import NearestNeighbors


class AnchorBank:
    """
    Storage and retrieval system for anchor keyframes.
    Each anchor consists of (pose, descriptor, optional_data).
    """
    
    def __init__(self, descriptor_dim=36):
        """
        Initialize anchor bank.
        
        Args:
            descriptor_dim: Dimension of descriptors
        """
        self.anchors = []  # List of dicts with keys: pose, descriptor, metadata
        self.descriptor_dim = descriptor_dim
        self.nn_index = None  # Nearest neighbor index
        
    def add_anchor(self, pose, descriptor, metadata=None):
        """
        Add a keyframe anchor.
        
        Args:
            pose: (3,) array [x, y, theta]
            descriptor: (D,) feature vector
            metadata: Optional dict with additional info
        """
        anchor = {
            'pose': np.array(pose),
            'descriptor': np.array(descriptor),
            'metadata': metadata or {}
        }
        self.anchors.append(anchor)
        
        # Invalidate index (will be rebuilt on next query)
        self.nn_index = None
        
    def retrieve_nearest(self, query_descriptor, k=1, distance_threshold=None):
        """
        Retrieve k nearest anchors to query.
        
        Args:
            query_descriptor: (D,) query feature vector
            k: Number of neighbors to return
            distance_threshold: Maximum distance for match
            
        Returns:
            List of (anchor, distance) tuples
        """
        if len(self.anchors) == 0:
            return []
        
        # Build index if needed
        if self.nn_index is None:
            self._build_index()
        
        # Query nearest neighbors
        query = query_descriptor.reshape(1, -1)
        distances, indices = self.nn_index.kneighbors(query, n_neighbors=k)
        
        # Filter by threshold
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if distance_threshold is None or dist <= distance_threshold:
                results.append((self.anchors[idx], dist))
        
        return results
    
    def retrieve_by_pose(self, query_pose, radius=1.0):
        """
        Retrieve anchors near a given pose.
        
        Args:
            query_pose: (3,) array [x, y, theta]
            radius: Search radius in meters
            
        Returns:
            List of matching anchors
        """
        matches = []
        for anchor in self.anchors:
            dist = np.linalg.norm(anchor['pose'][:2] - query_pose[:2])
            if dist <= radius:
                matches.append(anchor)
        
        return matches
    
    def _build_index(self):
        """Build nearest neighbor index for fast retrieval"""
        if len(self.anchors) == 0:
            return
        
        # Stack all descriptors
        descriptors = np.array([a['descriptor'] for a in self.anchors])
        
        # Build k-NN index
        self.nn_index = NearestNeighbors(
            n_neighbors=min(5, len(self.anchors)),
            algorithm='ball_tree',
            metric='euclidean'
        )
        self.nn_index.fit(descriptors)
    
    def save(self, filepath):
        """Save anchor bank to JSON file"""
        data = {
            'descriptor_dim': self.descriptor_dim,
            'anchors': []
        }
        
        for anchor in self.anchors:
            data['anchors'].append({
                'pose': anchor['pose'].tolist(),
                'descriptor': anchor['descriptor'].tolist(),
                'metadata': anchor['metadata']
            })
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self, filepath):
        """Load anchor bank from JSON file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.descriptor_dim = data['descriptor_dim']
        self.anchors = []
        
        for a in data['anchors']:
            self.anchors.append({
                'pose': np.array(a['pose']),
                'descriptor': np.array(a['descriptor']),
                'metadata': a['metadata']
            })
        
        self.nn_index = None  # Rebuild on next query
    
    def __len__(self):
        return len(self.anchors)
    
    def clear(self):
        """Remove all anchors"""
        self.anchors = []
        self.nn_index = None
