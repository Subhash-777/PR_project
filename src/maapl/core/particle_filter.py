"""
Main Particle Filter with MAAPL enhancements
"""

import numpy as np
from .motion_model import OdometryMotionModel
from .sensor_model import LikelihoodFieldModel
from .resampler import Resampler, SinkhornResampler


class ParticleFilter:
    """
    Monte Carlo Localization particle filter with optional:
    - Memory anchor injection
    - Attention-based weighting
    - Sinkhorn resampling
    """
    
    def __init__(self, num_particles=500, map_data=None, 
                 motion_model=None, sensor_model=None,
                 use_attention=False, use_sinkhorn=False):
        """
        Initialize particle filter.
        
        Args:
            num_particles: Number of particles
            map_data: Occupancy grid map
            motion_model: OdometryMotionModel instance
            sensor_model: LikelihoodFieldModel instance
            use_attention: Enable attention weighting
            use_sinkhorn: Use Sinkhorn resampling
        """
        self.num_particles = num_particles
        self.particles = None  # (N, 3) array [x, y, theta]
        self.weights = np.ones(num_particles) / num_particles
        
        # Models
        self.motion_model = motion_model or OdometryMotionModel()
        self.sensor_model = sensor_model
        
        # MAAPL components
        self.use_attention = use_attention
        self.use_sinkhorn = use_sinkhorn
        self.attention_module = None
        self.anchor_bank = None
        
        # Resampler
        if use_sinkhorn:
            try:
                self.resampler = SinkhornResampler(reg=0.1, numItermax=50, fallback_to_low_variance=True)
            except (ImportError, Exception):
                print("Warning: Sinkhorn not available, using low-variance resampling")
                self.resampler = Resampler()
        else:
            self.resampler = Resampler()
        
        # Statistics
        self.ess_history = []
        
    def initialize_particles(self, mean, cov):
        """
        Initialize particles around a mean pose.
        
        Args:
            mean: (3,) array [x, y, theta]
            cov: (3, 3) covariance matrix
        """
        self.particles = np.random.multivariate_normal(
            mean, cov, self.num_particles
        )
        self.weights = np.ones(self.num_particles) / self.num_particles
        
    def initialize_uniform(self, x_range, y_range, theta_range=(-np.pi, np.pi)):
        """Initialize particles uniformly over map"""
        self.particles = np.zeros((self.num_particles, 3))
        self.particles[:, 0] = np.random.uniform(*x_range, self.num_particles)
        self.particles[:, 1] = np.random.uniform(*y_range, self.num_particles)
        self.particles[:, 2] = np.random.uniform(*theta_range, self.num_particles)
        self.weights = np.ones(self.num_particles) / self.num_particles
        
    def predict(self, odometry):
        """
        Motion update: propagate particles using odometry.
        
        Args:
            odometry: (3,) array [dx, dy, dtheta]
        """
        self.particles = self.motion_model.sample_batch(
            self.particles, odometry
        )
        
    def update(self, scan_ranges, scan_angles):
        """
        Measurement update: weight particles by sensor likelihood.
        
        Args:
            scan_ranges: (K,) array of LiDAR ranges
            scan_angles: (K,) array of scan angles
        """
        if self.sensor_model is None:
            return
        
        # Compute likelihoods
        likelihoods = self.sensor_model.compute_likelihood_batch(
            self.particles, scan_ranges, scan_angles, num_beams=20
        )
        
        # Update weights
        self.weights *= likelihoods
        self.weights += 1e-300  # Avoid zeros
        self.weights /= self.weights.sum()  # Normalize
        
        # Track effective sample size
        ess = 1.0 / np.sum(self.weights**2)
        self.ess_history.append(ess)
        
    def resample(self):
        """Resample particles based on weights"""
        # Check if resampling needed (ESS threshold)
        ess = 1.0 / np.sum(self.weights**2)
        threshold = self.num_particles / 2.0
        
        if ess < threshold:
            try:
                if self.use_sinkhorn and hasattr(self.resampler, 'resample'):
                    self.particles, self.weights = self.resampler.resample(
                        self.particles, self.weights
                    )
                else:
                    self.particles, self.weights = Resampler.low_variance(
                        self.particles, self.weights
                    )
            except Exception as e:
                # Fallback to simple resampling if any error
                self.particles, self.weights = Resampler.low_variance(
                    self.particles, self.weights
                )
    
    def inject_anchors(self, anchor_poses, injection_ratio=0.1):
        """
        Inject particles around anchor poses for global recovery.
        
        Args:
            anchor_poses: List of (x, y, theta) poses
            injection_ratio: Fraction of particles to inject
        """
        num_inject = int(self.num_particles * injection_ratio)
        
        if num_inject == 0 or len(anchor_poses) == 0:
            return
        
        # Sample particles around each anchor with small noise
        particles_per_anchor = max(1, num_inject // len(anchor_poses))
        injected = []
        
        for anchor in anchor_poses:
            # Gaussian noise around anchor
            noise = np.random.randn(particles_per_anchor, 3)
            noise[:, :2] *= 0.2  # 20cm position noise
            noise[:, 2] *= 0.1   # 0.1 rad orientation noise
            
            new_particles = anchor + noise
            injected.append(new_particles)
        
        if len(injected) > 0:
            injected = np.vstack(injected)[:num_inject]
            
            # Replace worst particles with injected ones
            worst_indices = np.argsort(self.weights)[:num_inject]
            self.particles[worst_indices] = injected
            self.weights[worst_indices] = np.mean(self.weights)
            self.weights /= self.weights.sum()
        
    def get_estimate(self):
        """
        Get pose estimate as weighted mean.
        
        Returns:
            pose: (3,) array [x, y, theta]
            covariance: (3, 3) covariance matrix
        """
        # Weighted mean position
        x = np.sum(self.weights * self.particles[:, 0])
        y = np.sum(self.weights * self.particles[:, 1])
        
        # Weighted circular mean for orientation
        sin_theta = np.sum(self.weights * np.sin(self.particles[:, 2]))
        cos_theta = np.sum(self.weights * np.cos(self.particles[:, 2]))
        theta = np.arctan2(sin_theta, cos_theta)
        
        pose = np.array([x, y, theta])
        
        # Compute covariance
        diff = self.particles - pose
        diff[:, 2] = np.arctan2(np.sin(diff[:, 2]), np.cos(diff[:, 2]))
        cov = np.cov(diff.T, aweights=self.weights)
        
        return pose, cov
    
    def get_effective_sample_size(self):
        """Return current ESS"""
        return 1.0 / np.sum(self.weights**2)
