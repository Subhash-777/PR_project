"""
Likelihood Field Sensor Model for LiDAR
Based on Probabilistic Robotics (Thrun et al.)
"""

import numpy as np
from scipy.ndimage import distance_transform_edt


class LikelihoodFieldModel:
    """
    Likelihood field model for range sensors (LiDAR).
    Precomputes distance to nearest obstacle for all free cells.
    """
    
    def __init__(self, occupancy_map, z_hit=0.9, z_random=0.1, 
                 sigma_hit=0.2, max_range=10.0):
        """
        Initialize likelihood field from occupancy grid.
        
        Args:
            occupancy_map: (H, W) binary array (1=occupied, 0=free)
            z_hit: Weight for correct measurements
            z_random: Weight for random measurements
            sigma_hit: Std dev for measurement noise (meters)
            max_range: Maximum sensor range (meters)
        """
        self.map = occupancy_map
        self.z_hit = z_hit
        self.z_random = z_random
        self.sigma_hit = sigma_hit
        self.max_range = max_range
        
        # Precompute likelihood field (distance transform)
        # Distance to nearest obstacle for each free cell
        self.likelihood_field = distance_transform_edt(1 - occupancy_map)
        
        self.map_height, self.map_width = occupancy_map.shape
        self.map_resolution = 0.1  # meters per pixel (default)
        self.map_origin = np.array([0.0, 0.0])  # bottom-left corner
        
    def set_map_properties(self, resolution, origin):
        """Set map resolution and origin for coordinate transforms"""
        self.map_resolution = resolution
        self.map_origin = np.array(origin)
        
    def compute_likelihood(self, pose, scan_ranges, scan_angles):
        """
        Compute likelihood of sensor measurement given pose.
        
        Args:
            pose: (x, y, theta) robot pose in world frame
            scan_ranges: (K,) array of range measurements
            scan_angles: (K,) array of scan angles relative to robot
            
        Returns:
            likelihood: scalar probability
        """
        x, y, theta = pose
        
        # Skip invalid poses (out of map or in obstacle)
        if not self._is_valid_pose(x, y):
            return 1e-10
        
        q = 1.0  # Product of individual beam likelihoods
        
        for r, angle in zip(scan_ranges, scan_angles):
            # Skip invalid measurements
            if r >= self.max_range or r <= 0:
                continue
                
            # Compute expected endpoint in world frame
            beam_angle = theta + angle
            x_z = x + r * np.cos(beam_angle)
            y_z = y + r * np.sin(beam_angle)
            
            # Convert to map coordinates
            mx, my = self._world_to_map(x_z, y_z)
            
            # Check if endpoint is in map
            if not self._is_in_map(mx, my):
                continue
            
            # Get distance to nearest obstacle
            dist = self.likelihood_field[my, mx] * self.map_resolution
            
            # Compute probability using Gaussian + uniform mixture
            prob_hit = self._gaussian(dist, self.sigma_hit)
            prob_random = 1.0 / self.max_range
            prob = self.z_hit * prob_hit + self.z_random * prob_random
            
            q *= prob
            
        return q
    
    def compute_likelihood_batch(self, poses, scan_ranges, scan_angles, 
                                   num_beams=20):
        """
        Vectorized likelihood computation for multiple particles.
        
        Args:
            poses: (N, 3) array of poses
            scan_ranges: (K,) scan ranges
            scan_angles: (K,) scan angles
            num_beams: Number of beams to use (subsample for speed)
            
        Returns:
            likelihoods: (N,) array of probabilities
        """
        N = poses.shape[0]
        K = len(scan_ranges)
        
        # Subsample scan for efficiency
        if K > num_beams:
            indices = np.linspace(0, K-1, num_beams, dtype=int)
            scan_ranges = scan_ranges[indices]
            scan_angles = scan_angles[indices]
        
        likelihoods = np.zeros(N)
        for i in range(N):
            likelihoods[i] = self.compute_likelihood(
                poses[i], scan_ranges, scan_angles
            )
        
        # Avoid zero likelihoods
        likelihoods = np.clip(likelihoods, 1e-50, None)
        
        # Normalize to avoid numerical issues
        likelihoods = likelihoods / (likelihoods.max() + 1e-100)
        
        return likelihoods
    
    def _world_to_map(self, x, y):
        """Convert world coordinates to map pixel coordinates"""
        mx = int((x - self.map_origin[0]) / self.map_resolution)
        my = int((y - self.map_origin[1]) / self.map_resolution)
        return mx, my
    
    def _is_in_map(self, mx, my):
        """Check if map coordinates are within bounds"""
        return 0 <= mx < self.map_width and 0 <= my < self.map_height
    
    def _is_valid_pose(self, x, y):
        """Check if world pose is in free space"""
        mx, my = self._world_to_map(x, y)
        if not self._is_in_map(mx, my):
            return False
        return self.map[my, mx] == 0  # Free space
    
    @staticmethod
    def _gaussian(x, sigma):
        """Gaussian probability density"""
        return np.exp(-0.5 * (x / sigma)**2) / (sigma * np.sqrt(2 * np.pi))
