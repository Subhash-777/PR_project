"""
Odometry Motion Model for Particle Filter
Based on Probabilistic Robotics (Thrun et al.)
"""

import numpy as np


class OdometryMotionModel:
    """
    Sample-based motion model using odometry information.
    
    Motion parameters (alpha1-4) control noise levels:
    - alpha1, alpha2: Rotation noise
    - alpha3, alpha4: Translation noise
    """
    
    def __init__(self, alpha1=0.1, alpha2=0.1, alpha3=0.05, alpha4=0.05):
        """
        Initialize motion model with noise parameters.
        
        Args:
            alpha1: Rotation noise from rotation
            alpha2: Rotation noise from translation
            alpha3: Translation noise from translation
            alpha4: Translation noise from rotation
        """
        self.alpha = np.array([alpha1, alpha2, alpha3, alpha4])
        
    def sample(self, prev_pose, odometry):
        """
        Sample new pose given previous pose and odometry.
        
        Args:
            prev_pose: (x, y, theta) current pose
            odometry: (dx, dy, dtheta) odometry reading
            
        Returns:
            new_pose: (x, y, theta) sampled next pose
        """
        x_prev, y_prev, theta_prev = prev_pose
        dx, dy, dtheta = odometry
        
        # Compute relative motion in polar coordinates
        delta_trans = np.sqrt(dx**2 + dy**2)
        delta_rot1 = np.arctan2(dy, dx) - theta_prev
        delta_rot2 = dtheta - delta_rot1
        
        # Normalize angles to [-pi, pi]
        delta_rot1 = self._normalize_angle(delta_rot1)
        delta_rot2 = self._normalize_angle(delta_rot2)
        
        # Add noise to motion parameters
        delta_rot1_noisy = delta_rot1 - self._sample_noise(
            self.alpha[0] * delta_rot1**2 + self.alpha[1] * delta_trans**2
        )
        delta_trans_noisy = delta_trans - self._sample_noise(
            self.alpha[2] * delta_trans**2 + 
            self.alpha[3] * (delta_rot1**2 + delta_rot2**2)
        )
        delta_rot2_noisy = delta_rot2 - self._sample_noise(
            self.alpha[0] * delta_rot2**2 + self.alpha[1] * delta_trans**2
        )
        
        # Compute new pose
        x_new = x_prev + delta_trans_noisy * np.cos(theta_prev + delta_rot1_noisy)
        y_new = y_prev + delta_trans_noisy * np.sin(theta_prev + delta_rot1_noisy)
        theta_new = theta_prev + delta_rot1_noisy + delta_rot2_noisy
        theta_new = self._normalize_angle(theta_new)
        
        return np.array([x_new, y_new, theta_new])
    
    def sample_batch(self, prev_poses, odometry):
        """
        Vectorized sampling for multiple particles.
        
        Args:
            prev_poses: (N, 3) array of poses
            odometry: (3,) odometry reading
            
        Returns:
            new_poses: (N, 3) array of sampled poses
        """
        N = prev_poses.shape[0]
        new_poses = np.zeros_like(prev_poses)
        
        for i in range(N):
            new_poses[i] = self.sample(prev_poses[i], odometry)
            
        return new_poses
    
    @staticmethod
    def _normalize_angle(angle):
        """Normalize angle to [-pi, pi]"""
        return np.arctan2(np.sin(angle), np.cos(angle))
    
    @staticmethod
    def _sample_noise(variance):
        """Sample from zero-mean Gaussian with given variance"""
        return np.random.normal(0, np.sqrt(np.abs(variance)))
