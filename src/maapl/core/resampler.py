"""
Resampling strategies including Sinkhorn optimal transport
"""

import numpy as np
try:
    import ot  # Python Optimal Transport library
    HAS_OT = True
except ImportError:
    HAS_OT = False
    print("Warning: POT library not available. Sinkhorn resampling disabled.")


class Resampler:
    """Base resampler class with standard methods"""
    
    @staticmethod
    def multinomial(particles, weights):
        """Standard multinomial resampling"""
        N = len(weights)
        indices = np.random.choice(N, size=N, p=weights, replace=True)
        return particles[indices], np.ones(N) / N
    
    @staticmethod
    def low_variance(particles, weights):
        """Low variance resampling (systematic resampling)"""
        N = len(weights)
        indices = []
        
        r = np.random.uniform(0, 1.0/N)
        c = weights[0]
        i = 0
        
        for m in range(N):
            u = r + m / N
            while u > c:
                i += 1
                if i >= N:
                    i = N - 1
                    break
                c += weights[i]
            indices.append(i)
            
        return particles[indices], np.ones(N) / N


class SinkhornResampler:
    """
    Optimal transport resampling using Sinkhorn algorithm.
    Provides smoother, differentiable resampling with numerical stability.
    """
    
    def __init__(self, reg=0.1, numItermax=50, fallback_to_low_variance=True):
        """
        Initialize Sinkhorn resampler.
        
        Args:
            reg: Entropic regularization parameter (increased for stability)
            numItermax: Maximum Sinkhorn iterations (reduced for speed)
            fallback_to_low_variance: Use low-variance if Sinkhorn fails
        """
        if not HAS_OT:
            raise ImportError("POT library required for Sinkhorn resampling")
        
        self.reg = reg  # Increased from 0.01 to 0.1 for numerical stability
        self.numItermax = numItermax
        self.fallback_to_low_variance = fallback_to_low_variance
        self.sinkhorn_failures = 0
        
    def resample(self, particles, weights):
        """
        Resample particles using entropic optimal transport.
        Falls back to low-variance resampling if numerical issues occur.
        
        Args:
            particles: (N, 3) array of particles
            weights: (N,) array of normalized weights
            
        Returns:
            new_particles: (N, 3) resampled particles
            new_weights: (N,) uniform weights
        """
        N = particles.shape[0]
        
        try:
            # Compute pairwise cost matrix (Euclidean distance)
            M = self._cost_matrix(particles)
            
            # Normalize cost matrix to avoid numerical issues
            M = M / (M.max() + 1e-8)
            
            # Target distribution (uniform)
            target_weights = np.ones(N) / N
            
            # Ensure weights are valid
            weights = np.clip(weights, 1e-10, 1.0)
            weights = weights / weights.sum()
            
            # Solve entropic OT problem with error handling
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings('error')
                
                transport_plan = ot.sinkhorn(
                    weights, target_weights, M, 
                    self.reg, numItermax=self.numItermax,
                    stopThr=1e-6, warn=False  # Disable warnings
                )
            
            # Check if transport plan is valid
            if np.isnan(transport_plan).any() or np.isinf(transport_plan).any():
                raise ValueError("Invalid transport plan")
            
            # Sample from transport plan
            new_indices = self._sample_from_plan(transport_plan)
            new_particles = particles[new_indices]
            new_weights = np.ones(N) / N
            
            return new_particles, new_weights
            
        except (ValueError, RuntimeWarning, UserWarning) as e:
            # Fallback to low-variance resampling
            self.sinkhorn_failures += 1
            if self.sinkhorn_failures == 1:  # Only print once
                print(f"   Note: Using low-variance resampling (Sinkhorn numerical issue)")
            
            if self.fallback_to_low_variance:
                return Resampler.low_variance(particles, weights)
            else:
                # Simple multinomial fallback
                return Resampler.multinomial(particles, weights)
    
    @staticmethod
    def _cost_matrix(particles):
        """Compute pairwise squared Euclidean distance"""
        N = particles.shape[0]
        M = np.zeros((N, N))
        
        # Only use x, y positions for cost (ignore theta)
        pos = particles[:, :2]
        
        for i in range(N):
            diff = pos - pos[i]
            M[i] = np.sum(diff**2, axis=1)
        
        return M
    
    @staticmethod
    def _sample_from_plan(plan):
        """Sample particle indices from transport plan"""
        N = plan.shape[0]
        
        # Normalize transport plan
        plan_flat = plan.flatten()
        plan_flat = np.clip(plan_flat, 0, None)
        plan_sum = plan_flat.sum()
        
        if plan_sum < 1e-10:
            # Degenerate case: uniform sampling
            return np.random.choice(N, size=N, replace=True)
        
        plan_flat = plan_flat / plan_sum
        
        # Sample N indices according to plan
        try:
            indices = np.random.choice(N*N, size=N, p=plan_flat)
            source_indices = indices % N
        except ValueError:
            # Fallback: uniform sampling
            source_indices = np.random.choice(N, size=N, replace=True)
        
        return source_indices
