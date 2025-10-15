"""
Extended Kalman Filter Localization
Classic parametric approach to robot localization
"""

import numpy as np


class EKFLocalizer:
    """
    Extended Kalman Filter for robot localization.
    Parametric Gaussian belief representation.
    """
    
    def __init__(self, initial_pose, initial_cov, motion_noise, sensor_noise):
        """
        Initialize EKF.
        
        Args:
            initial_pose: (3,) [x, y, theta]
            initial_cov: (3, 3) covariance matrix
            motion_noise: (3, 3) process noise Q
            sensor_noise: Sensor noise parameter
        """
        self.pose = np.array(initial_pose)
        self.cov = np.array(initial_cov)
        self.Q = np.array(motion_noise)  # Process noise
        self.sensor_noise = sensor_noise
        
    def predict(self, odometry):
        """
        EKF prediction step.
        
        Args:
            odometry: (3,) [dx, dy, dtheta]
        """
        dx, dy, dtheta = odometry
        x, y, theta = self.pose
        
        # State transition
        self.pose[0] += dx * np.cos(theta) - dy * np.sin(theta)
        self.pose[1] += dx * np.sin(theta) + dy * np.cos(theta)
        self.pose[2] += dtheta
        self.pose[2] = np.arctan2(np.sin(self.pose[2]), np.cos(self.pose[2]))
        
        # Jacobian of motion model
        G = np.eye(3)
        G[0, 2] = -dx * np.sin(theta) - dy * np.cos(theta)
        G[1, 2] = dx * np.cos(theta) - dy * np.sin(theta)
        
        # Covariance update
        self.cov = G @ self.cov @ G.T + self.Q
        
    def update(self, scan_ranges, scan_angles, sensor_model):
        """
        EKF update step using sensor measurements.
        
        Args:
            scan_ranges: (K,) range measurements
            scan_angles: (K,) scan angles
            sensor_model: LikelihoodFieldModel for computing innovation
        """
        # Simplified update: use likelihood as innovation
        likelihood = sensor_model.compute_likelihood(
            self.pose, scan_ranges, scan_angles
        )
        
        # Innovation (measurement residual)
        # Use negative log-likelihood as measurement
        if likelihood > 1e-10:
            innovation = -np.log(likelihood + 1e-10)
        else:
            innovation = 10.0  # Large error
        
        # Measurement Jacobian (simplified)
        H = np.array([[1, 0, 0]])  # Observe position
        
        # Kalman gain
        R = np.array([[self.sensor_noise**2]])  # Measurement noise
        S = H @ self.cov @ H.T + R
        K = self.cov @ H.T / (S + 1e-6)
        
        # State update (simplified)
        # In practice, you'd compute proper innovation from landmarks
        self.cov = (np.eye(3) - K @ H) @ self.cov
        
    def get_estimate(self):
        """
        Get current pose estimate.
        
        Returns:
            pose: (3,) array
            covariance: (3, 3) matrix
        """
        return self.pose.copy(), self.cov.copy()
