"""
Evaluation metrics for localization
"""

import numpy as np


def compute_rmse(estimated_poses, true_poses):
    """
    Compute root mean square error.
    
    Args:
        estimated_poses: (T, 3) array
        true_poses: (T, 3) array
        
    Returns:
        rmse: Scalar RMSE in meters
    """
    position_errors = np.linalg.norm(
        estimated_poses[:, :2] - true_poses[:, :2], axis=1
    )
    rmse = np.sqrt(np.mean(position_errors**2))
    return rmse


def compute_position_errors(estimated_poses, true_poses):
    """Compute position error at each timestep"""
    return np.linalg.norm(estimated_poses[:, :2] - true_poses[:, :2], axis=1)


def compute_orientation_errors(estimated_poses, true_poses):
    """Compute orientation error at each timestep"""
    angle_diff = estimated_poses[:, 2] - true_poses[:, 2]
    # Normalize to [-pi, pi]
    angle_diff = np.arctan2(np.sin(angle_diff), np.cos(angle_diff))
    return np.abs(angle_diff)


def compute_ate(estimated_poses, true_poses):
    """
    Absolute Trajectory Error.
    
    Returns:
        Dict with mean, std, median, max errors
    """
    errors = compute_position_errors(estimated_poses, true_poses)
    
    return {
        'mean': np.mean(errors),
        'std': np.std(errors),
        'median': np.median(errors),
        'max': np.max(errors),
        'rmse': np.sqrt(np.mean(errors**2))
    }


def compute_convergence_time(errors, threshold=0.5, dt=0.1):
    """
    Compute time to converge below threshold.
    
    Args:
        errors: (T,) position errors over time
        threshold: Convergence threshold in meters
        dt: Time step
        
    Returns:
        convergence_time: Time in seconds, or None if never converges
    """
    converged_indices = np.where(errors < threshold)[0]
    
    if len(converged_indices) == 0:
        return None
    
    # Find first sustained convergence (stays below threshold for 10 steps)
    for i in converged_indices:
        if i + 10 < len(errors) and np.all(errors[i:i+10] < threshold):
            return i * dt
    
    return None


def compute_ess(weights):
    """
    Effective Sample Size.
    
    Args:
        weights: (N,) normalized weights
        
    Returns:
        ess: Effective sample size
    """
    return 1.0 / np.sum(weights**2)


def compute_nees(estimated_pose, true_pose, covariance):
    """
    Normalized Estimation Error Squared (consistency check).
    
    Args:
        estimated_pose: (3,) estimated pose
        true_pose: (3,) ground truth
        covariance: (3, 3) covariance matrix
        
    Returns:
        nees: Scalar NEES value
    """
    error = estimated_pose - true_pose
    error[2] = np.arctan2(np.sin(error[2]), np.cos(error[2]))
    
    cov_inv = np.linalg.inv(covariance + 1e-6 * np.eye(3))
    nees = error.T @ cov_inv @ error
    
    return nees


def compute_success_rate(errors, threshold=0.5):
    """
    Fraction of time steps with error below threshold.
    
    Args:
        errors: (T,) position errors
        threshold: Success threshold in meters
        
    Returns:
        success_rate: Fraction in [0, 1]
    """
    return np.mean(errors < threshold)


def compute_recovery_metrics(kidnap_times, convergence_times, max_time=10.0):
    """
    Analyze kidnapped robot recovery performance.
    
    Args:
        kidnap_times: List of kidnapping timestamps
        convergence_times: List of convergence times after kidnapping
        max_time: Maximum allowed recovery time
        
    Returns:
        Dict with recovery statistics
    """
    successful = [t for t in convergence_times if t is not None and t < max_time]
    
    return {
        'success_rate': len(successful) / len(convergence_times),
        'mean_recovery_time': np.mean(successful) if successful else None,
        'median_recovery_time': np.median(successful) if successful else None,
        'num_trials': len(convergence_times),
        'num_successful': len(successful)
    }


class MetricsTracker:
    """Track metrics over time during localization"""
    
    def __init__(self):
        self.time = []
        self.position_errors = []
        self.orientation_errors = []
        self.ess = []
        self.update_times = []
        self.estimates = []
        self.true_poses = []
        
    def update(self, t, estimated_pose, true_pose, ess_value, update_time):
        """Add metrics for current timestep"""
        self.time.append(t)
        self.estimates.append(estimated_pose)
        self.true_poses.append(true_pose)
        
        pos_error = np.linalg.norm(estimated_pose[:2] - true_pose[:2])
        self.position_errors.append(pos_error)
        
        angle_diff = estimated_pose[2] - true_pose[2]
        angle_diff = np.arctan2(np.sin(angle_diff), np.cos(angle_diff))
        self.orientation_errors.append(np.abs(angle_diff))
        
        self.ess.append(ess_value)
        self.update_times.append(update_time * 1000)  # Convert to ms
        
    def get_summary(self):
        """Get summary statistics"""
        return {
            'time': np.array(self.time),
            'rmse': compute_rmse(np.array(self.estimates), np.array(self.true_poses)),
            'mean_position_error': np.mean(self.position_errors),
            'mean_orientation_error': np.mean(self.orientation_errors),
            'mean_ess': np.mean(self.ess),
            'mean_update_time': np.mean(self.update_times),
            'position_errors': np.array(self.position_errors),
            'orientation_errors': np.array(self.orientation_errors),
            'ess': np.array(self.ess),
            'update_times': np.array(self.update_times)
        }
