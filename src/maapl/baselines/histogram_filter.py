"""
Grid-based Histogram Filter (Discrete Bayes Filter)
Represents belief as discrete probability distribution over grid cells
"""

import numpy as np


class HistogramFilter:
    """
    Histogram filter for localization.
    Maintains discrete probability distribution over grid cells.
    """
    
    def __init__(self, map_obj, resolution=0.2):
        """
        Initialize histogram filter.
        
        Args:
            map_obj: OccupancyGridMap
            resolution: Grid cell size (meters)
        """
        self.map = map_obj
        self.resolution = resolution
        
        # Create belief grid
        self.grid_width = int(map_obj.width / resolution)
        self.grid_height = int(map_obj.height / resolution)
        self.num_theta_bins = 36  # 10 degree bins
        
        # Belief: (H, W, Theta) probability distribution
        self.belief = np.ones((self.grid_height, self.grid_width, 
                              self.num_theta_bins))
        
        # Normalize and mask out obstacles
        self._initialize_belief()
        
    def _initialize_belief(self):
        """Initialize uniform belief in free space"""
        for i in range(self.grid_height):
            for j in range(self.grid_width):
                # Check if cell is in obstacle
                x = j * self.resolution + self.map.origin[0]
                y = i * self.resolution + self.map.origin[1]
                
                if self.map.is_occupied(x, y):
                    self.belief[i, j, :] = 0
        
        # Normalize
        self.belief /= (self.belief.sum() + 1e-10)
        
    def predict(self, odometry):
        """
        Prediction step: convolve belief with motion model.
        
        Args:
            odometry: (3,) [dx, dy, dtheta]
        """
        dx, dy, dtheta = odometry
        
        # Convert to grid coordinates
        dx_grid = int(dx / self.resolution)
        dy_grid = int(dy / self.resolution)
        dtheta_bins = int(dtheta / (2 * np.pi / self.num_theta_bins))
        
        # Shift belief (simplified convolution)
        new_belief = np.zeros_like(self.belief)
        
        for i in range(self.grid_height):
            for j in range(self.grid_width):
                for k in range(self.num_theta_bins):
                    # Source cell after motion
                    src_i = i - dy_grid
                    src_j = j - dx_grid
                    src_k = (k - dtheta_bins) % self.num_theta_bins
                    
                    if 0 <= src_i < self.grid_height and 0 <= src_j < self.grid_width:
                        new_belief[i, j, k] = self.belief[src_i, src_j, src_k]
        
        # Add noise (spread belief)
        self.belief = self._add_motion_noise(new_belief)
        
        # Normalize
        self.belief /= (self.belief.sum() + 1e-10)
        
    def _add_motion_noise(self, belief):
        """Add Gaussian noise to belief (simplified)"""
        # Simple box filter for noise
        from scipy.ndimage import uniform_filter
        return uniform_filter(belief, size=(3, 3, 1), mode='constant')
        
    def update(self, scan_ranges, scan_angles, sensor_model):
        """
        Update step: multiply belief by sensor likelihood.
        
        Args:
            scan_ranges: (K,) range measurements
            scan_angles: (K,) scan angles
            sensor_model: LikelihoodFieldModel
        """
        # Compute likelihood for each grid cell
        for i in range(self.grid_height):
            for j in range(self.grid_width):
                for k in range(self.num_theta_bins):
                    if self.belief[i, j, k] < 1e-10:
                        continue
                    
                    # Convert to world coordinates
                    x = j * self.resolution + self.map.origin[0]
                    y = i * self.resolution + self.map.origin[1]
                    theta = k * (2 * np.pi / self.num_theta_bins)
                    
                    pose = np.array([x, y, theta])
                    
                    # Compute likelihood
                    likelihood = sensor_model.compute_likelihood(
                        pose, scan_ranges, scan_angles
                    )
                    
                    # Bayes rule: posterior = prior * likelihood
                    self.belief[i, j, k] *= likelihood
        
        # Normalize
        self.belief /= (self.belief.sum() + 1e-10)
        
    def get_estimate(self):
        """
        Get pose estimate as maximum a posteriori (MAP).
        
        Returns:
            pose: (3,) array [x, y, theta]
            covariance: (3, 3) matrix (approximated)
        """
        # Find MAP estimate
        max_idx = np.unravel_index(np.argmax(self.belief), self.belief.shape)
        i, j, k = max_idx
        
        # Convert to world coordinates
        x = j * self.resolution + self.map.origin[0]
        y = i * self.resolution + self.map.origin[1]
        theta = k * (2 * np.pi / self.num_theta_bins)
        
        pose = np.array([x, y, theta])
        
        # Approximate covariance from belief spread
        cov = np.diag([self.resolution, self.resolution, 0.1])**2
        
        return pose, cov
