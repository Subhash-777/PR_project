"""
Descriptor extraction for LiDAR scans and images
"""

import numpy as np
from scipy.spatial.distance import cosine


class ScanDescriptor:
    """
    Extract global descriptors from 2D LiDAR scans.
    Uses histogram-based features for simplicity and speed.
    """
    
    def __init__(self, num_bins=36):
        """
        Initialize descriptor extractor.
        
        Args:
            num_bins: Number of angular bins for histogram
        """
        self.num_bins = num_bins
        
    def extract(self, scan_ranges, scan_angles=None):
        """
        Extract descriptor from LiDAR scan.
        
        Args:
            scan_ranges: (K,) array of range measurements
            scan_angles: (K,) array of angles (optional, assumes uniform)
            
        Returns:
            descriptor: (D,) feature vector
        """
        if scan_angles is None:
            scan_angles = np.linspace(-np.pi, np.pi, len(scan_ranges))
        
        # Filter invalid measurements
        valid_mask = (scan_ranges > 0) & (scan_ranges < 100)
        ranges = scan_ranges[valid_mask]
        angles = scan_angles[valid_mask]
        
        if len(ranges) == 0:
            return np.zeros(self.num_bins)
        
        # Compute angular histogram of ranges
        angle_bins = np.linspace(-np.pi, np.pi, self.num_bins + 1)
        hist, _ = np.histogram(angles, bins=angle_bins, weights=ranges)
        
        # Normalize
        descriptor = hist / (np.linalg.norm(hist) + 1e-10)
        
        return descriptor
    
    def extract_advanced(self, scan_ranges, scan_angles=None):
        """
        Extract richer descriptor with multiple features.
        
        Returns:
            descriptor: (D,) concatenated feature vector
        """
        if scan_angles is None:
            scan_angles = np.linspace(-np.pi, np.pi, len(scan_ranges))
        
        valid_mask = (scan_ranges > 0) & (scan_ranges < 100)
        ranges = scan_ranges[valid_mask]
        
        if len(ranges) == 0:
            return np.zeros(self.num_bins + 4)
        
        # 1. Angular histogram
        hist = self.extract(scan_ranges, scan_angles)
        
        # 2. Statistical features
        mean_range = np.mean(ranges)
        std_range = np.std(ranges)
        min_range = np.min(ranges)
        max_range = np.max(ranges)
        
        stats = np.array([mean_range, std_range, min_range, max_range])
        stats /= (np.linalg.norm(stats) + 1e-10)
        
        # Concatenate
        descriptor = np.concatenate([hist, stats])
        
        return descriptor
    
    @staticmethod
    def distance(desc1, desc2, metric='cosine'):
        """
        Compute distance between two descriptors.
        
        Args:
            desc1, desc2: Feature vectors
            metric: 'cosine' or 'euclidean'
            
        Returns:
            distance: Scalar similarity score
        """
        if metric == 'cosine':
            return cosine(desc1, desc2)
        elif metric == 'euclidean':
            return np.linalg.norm(desc1 - desc2)
        else:
            raise ValueError(f"Unknown metric: {metric}")


class ImageDescriptor:
    """
    Image descriptor for visual place recognition.
    Uses simple feature aggregation (can be extended to NetVLAD, etc.)
    """
    
    def __init__(self):
        try:
            import cv2
            self.cv2 = cv2
            self.has_cv2 = True
        except ImportError:
            self.has_cv2 = False
            print("Warning: OpenCV not available for image descriptors")
    
    def extract(self, image):
        """
        Extract descriptor from RGB image.
        
        Args:
            image: (H, W, 3) numpy array
            
        Returns:
            descriptor: (D,) feature vector
        """
        if not self.has_cv2:
            # Fallback: simple histogram
            return self._extract_histogram(image)
        
        # Convert to grayscale
        gray = self.cv2.cvtColor(image, self.cv2.COLOR_RGB2GRAY)
        
        # Extract ORB features
        orb = self.cv2.ORB_create(nfeatures=100)
        keypoints, descriptors = orb.detectAndCompute(gray, None)
        
        if descriptors is None or len(descriptors) == 0:
            return np.zeros(128)
        
        # Aggregate to fixed-length descriptor (mean pooling)
        descriptor = np.mean(descriptors, axis=0)
        descriptor /= (np.linalg.norm(descriptor) + 1e-10)
        
        return descriptor
    
    @staticmethod
    def _extract_histogram(image):
        """Fallback color histogram descriptor"""
        hist_r, _ = np.histogram(image[:,:,0], bins=16, range=(0, 256))
        hist_g, _ = np.histogram(image[:,:,1], bins=16, range=(0, 256))
        hist_b, _ = np.histogram(image[:,:,2], bins=16, range=(0, 256))
        
        descriptor = np.concatenate([hist_r, hist_g, hist_b]).astype(float)
        descriptor /= (np.linalg.norm(descriptor) + 1e-10)
        
        return descriptor
