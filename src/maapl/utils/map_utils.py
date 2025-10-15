"""
Occupancy grid map utilities
"""

import numpy as np
import matplotlib.pyplot as plt


class OccupancyGridMap:
    """
    2D occupancy grid map representation.
    Values: 0 = free, 1 = occupied, -1 = unknown
    """
    
    def __init__(self, width, height, resolution=0.1, origin=(0, 0)):
        """
        Initialize map.
        
        Args:
            width: Map width in meters
            height: Map height in meters
            resolution: Meters per pixel
            origin: (x, y) world coordinates of bottom-left corner
        """
        self.width = width
        self.height = height
        self.resolution = resolution
        self.origin = np.array(origin)
        
        # Create grid
        self.grid_width = int(width / resolution)
        self.grid_height = int(height / resolution)
        self.data = np.zeros((self.grid_height, self.grid_width), dtype=np.int8)
        
    def world_to_grid(self, x, y):
        """Convert world coordinates to grid indices"""
        gx = int((x - self.origin[0]) / self.resolution)
        gy = int((y - self.origin[1]) / self.resolution)
        return gx, gy
    
    def grid_to_world(self, gx, gy):
        """Convert grid indices to world coordinates"""
        x = gx * self.resolution + self.origin[0]
        y = gy * self.resolution + self.origin[1]
        return x, y
    
    def is_occupied(self, x, y):
        """Check if world position is occupied"""
        gx, gy = self.world_to_grid(x, y)
        if not self.is_in_bounds(gx, gy):
            return True  # Out of bounds treated as occupied
        return self.data[gy, gx] == 1
    
    def is_in_bounds(self, gx, gy):
        """Check if grid indices are within map"""
        return 0 <= gx < self.grid_width and 0 <= gy < self.grid_height
    
    def set_occupied(self, x, y):
        """Mark world position as occupied"""
        gx, gy = self.world_to_grid(x, y)
        if self.is_in_bounds(gx, gy):
            self.data[gy, gx] = 1
    
    def set_free(self, x, y):
        """Mark world position as free"""
        gx, gy = self.world_to_grid(x, y)
        if self.is_in_bounds(gx, gy):
            self.data[gy, gx] = 0
    
    def add_obstacle(self, x, y, width, height):
        """Add rectangular obstacle"""
        x_start, y_start = self.world_to_grid(x, y)
        x_end = x_start + int(width / self.resolution)
        y_end = y_start + int(height / self.resolution)
        
        x_start = max(0, x_start)
        y_start = max(0, y_start)
        x_end = min(self.grid_width, x_end)
        y_end = min(self.grid_height, y_end)
        
        self.data[y_start:y_end, x_start:x_end] = 1
    
    def add_walls(self, thickness=0.1):
        """Add boundary walls around map"""
        # Bottom and top walls
        self.add_obstacle(self.origin[0], self.origin[1], self.width, thickness)
        self.add_obstacle(self.origin[0], self.origin[1] + self.height - thickness, 
                         self.width, thickness)
        
        # Left and right walls
        self.add_obstacle(self.origin[0], self.origin[1], thickness, self.height)
        self.add_obstacle(self.origin[0] + self.width - thickness, self.origin[1], 
                         thickness, self.height)
    
    def visualize(self, ax=None):
        """Plot the map"""
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 10))
        
        ax.imshow(self.data, cmap='gray_r', origin='lower',
                 extent=[self.origin[0], self.origin[0] + self.width,
                        self.origin[1], self.origin[1] + self.height])
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title('Occupancy Grid Map')
        
        return ax
    
    def save(self, filepath):
        """Save map to file"""
        np.savez(filepath,
                data=self.data,
                width=self.width,
                height=self.height,
                resolution=self.resolution,
                origin=self.origin)
    
    @classmethod
    def load(cls, filepath):
        """Load map from file"""
        data = np.load(filepath)
        map_obj = cls(data['width'], data['height'], 
                     data['resolution'], data['origin'])
        map_obj.data = data['data']
        return map_obj


def generate_simple_map(map_type='corridor'):
    """
    Generate simple test maps.
    
    Args:
        map_type: 'corridor', 'rooms', 'maze', or 'open'
        
    Returns:
        OccupancyGridMap instance
    """
    if map_type == 'corridor':
        # Long corridor with obstacles
        map_obj = OccupancyGridMap(width=20, height=5, resolution=0.05)
        map_obj.add_walls()
        
        # Add pillars
        for x in [5, 10, 15]:
            map_obj.add_obstacle(x, 2, 0.5, 0.5)
        
    elif map_type == 'rooms':
        # Multi-room environment
        map_obj = OccupancyGridMap(width=15, height=15, resolution=0.05)
        map_obj.add_walls()
        
        # Vertical walls
        map_obj.add_obstacle(5, 0, 0.1, 7)
        map_obj.add_obstacle(10, 8, 0.1, 7)
        
        # Horizontal walls
        map_obj.add_obstacle(0, 7.5, 5, 0.1)
        map_obj.add_obstacle(10, 7.5, 5, 0.1)
        
    elif map_type == 'maze':
        # Maze-like structure
        map_obj = OccupancyGridMap(width=12, height=12, resolution=0.05)
        map_obj.add_walls()
        
        # Create maze walls
        walls = [
            (2, 0, 0.1, 6), (4, 6, 0.1, 6), (6, 0, 0.1, 8),
            (8, 4, 0.1, 8), (0, 4, 6, 0.1), (6, 8, 6, 0.1)
        ]
        for x, y, w, h in walls:
            map_obj.add_obstacle(x, y, w, h)
        
    else:  # 'open'
        # Open space with few obstacles
        map_obj = OccupancyGridMap(width=20, height=20, resolution=0.1)
        map_obj.add_walls()
        
        # Few scattered obstacles
        obstacles = [(5, 5, 1, 1), (10, 8, 1.5, 1), (15, 15, 1, 1.5)]
        for x, y, w, h in obstacles:
            map_obj.add_obstacle(x, y, w, h)
    
    return map_obj
