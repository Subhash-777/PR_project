"""
Adaptive Monte Carlo Localization (AMCL)
MCL with KLD-sampling for adaptive particle count
"""

import numpy as np
from ..core.particle_filter import ParticleFilter


class AdaptiveMCL(ParticleFilter):
    """
    Adaptive MCL with KLD-sampling.
    Dynamically adjusts particle count based on uncertainty.
    """
    
    def __init__(self, min_particles=100, max_particles=1000, 
                 kld_error=0.01, kld_z=3.0, **kwargs):
        """
        Initialize AMCL.
        
        Args:
            min_particles: Minimum number of particles
            max_particles: Maximum number of particles
            kld_error: KLD error bound
            kld_z: Standard normal quantile for KLD
            **kwargs: Additional args for ParticleFilter
        """
        super().__init__(num_particles=max_particles, **kwargs)
        
        self.min_particles = min_particles
        self.max_particles = max_particles
        self.kld_error = kld_error
        self.kld_z = kld_z
        
        self.current_particle_count = max_particles
        
    def resample(self):
        """
        Adaptive resampling with KLD-sampling.
        Adjusts particle count based on distribution complexity.
        """
        # Compute required particle count using KLD-sampling
        required_particles = self._compute_kld_particles()
        
        # Adjust particle count
        if required_particles < self.current_particle_count:
            # Reduce particles
            indices = np.random.choice(
                self.current_particle_count, 
                size=required_particles, 
                p=self.weights, 
                replace=False
            )
            self.particles = self.particles[indices]
            self.weights = np.ones(required_particles) / required_particles
            self.current_particle_count = required_particles
            
        elif required_particles > self.current_particle_count:
            # Increase particles
            additional = min(required_particles - self.current_particle_count,
                           self.max_particles - self.current_particle_count)
            
            if additional > 0:
                # Sample new particles around existing ones
                indices = np.random.choice(
                    self.current_particle_count,
                    size=additional,
                    p=self.weights
                )
                new_particles = self.particles[indices] + np.random.randn(additional, 3) * 0.1
                
                self.particles = np.vstack([self.particles, new_particles])
                self.current_particle_count += additional
                self.weights = np.ones(self.current_particle_count) / self.current_particle_count
        else:
            # Standard resampling
            super().resample()
    
    def _compute_kld_particles(self):
        """
        Compute required particle count using KLD-sampling.
        Based on Kullback-Leibler Distance bound.
        
        Returns:
            required_particles: Number of particles needed
        """
        # Discretize particle distribution into bins
        bin_size = 0.5  # meters
        bins = {}
        
        for particle in self.particles:
            bin_key = (
                int(particle[0] / bin_size),
                int(particle[1] / bin_size),
                int(particle[2] / (np.pi / 8))  # 8 angular bins
            )
            bins[bin_key] = bins.get(bin_key, 0) + 1
        
        k = len(bins)  # Number of occupied bins
        
        if k <= 1:
            return self.max_particles
        
        # KLD-sampling formula
        numerator = (k - 1) * (1 - 2.0 / (9.0 * (k - 1)) + 
                               np.sqrt(2.0 / (9.0 * (k - 1))) * self.kld_z)**3
        denominator = 2.0 * self.kld_error
        
        required = int(numerator / denominator)
        
        # Clamp to bounds
        return np.clip(required, self.min_particles, self.max_particles)
