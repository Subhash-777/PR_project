"""MAAPL: Memory-Augmented Attention Particle Localization"""

__version__ = "1.0.0"

# Import core components
from .core.particle_filter import ParticleFilter
from .core.motion_model import OdometryMotionModel
from .core.sensor_model import LikelihoodFieldModel
from .memory.anchor_bank import AnchorBank
from .attention.particle_attention import ParticleAttention

__all__ = [
    "ParticleFilter",
    "OdometryMotionModel",
    "LikelihoodFieldModel",
    "AnchorBank",
    "ParticleAttention",
]
