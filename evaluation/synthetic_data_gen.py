"""
Generate synthetic test data for evaluation
"""

import numpy as np
from src.maapl.utils.map_utils import generate_simple_map


def generate_circular_trajectory(radius=5.0, center=(10, 10), 
                                num_steps=200, dt=0.1):
    """
    Generate circular trajectory.
    
    Args:
        radius: Circle radius in meters
        center: (x, y) center position
        num_steps: Number of timesteps
        dt: Time step
        
    Returns:
        poses: (T, 3) array of [x, y, theta]
        odometry: (T, 3) array of [dx, dy, dtheta]
    """
    t = np.linspace(0, 2*np.pi, num_steps)
    
    # Generate positions
    x = center[0] + radius * np.cos(t)
    y = center[1] + radius * np.sin(t)
    theta = t + np.pi/2  # Tangent to circle
    
    poses = np.column_stack([x, y, theta])
    
    # Compute odometry
    odometry = np.zeros((num_steps, 3))
    for i in range(1, num_steps):
        dx = poses[i, 0] - poses[i-1, 0]
        dy = poses[i, 1] - poses[i-1, 1]
        dtheta = poses[i, 2] - poses[i-1, 2]
        dtheta = np.arctan2(np.sin(dtheta), np.cos(dtheta))
        odometry[i] = [dx, dy, dtheta]
    
    return poses, odometry


def generate_square_trajectory(side_length=10.0, corner=(5, 5), 
                               num_steps=400, dt=0.1):
    """Generate square trajectory"""
    poses = []
    
    # Four corners
    corners = [
        corner,
        (corner[0] + side_length, corner[1]),
        (corner[0] + side_length, corner[1] + side_length),
        (corner[0], corner[1] + side_length)
    ]
    
    steps_per_side = num_steps // 4
    
    for i in range(4):
        start = corners[i]
        end = corners[(i+1) % 4]
        
        # Linear interpolation
        for j in range(steps_per_side):
            alpha = j / steps_per_side
            x = start[0] + alpha * (end[0] - start[0])
            y = start[1] + alpha * (end[1] - start[1])
            theta = np.arctan2(end[1] - start[1], end[0] - start[0])
            poses.append([x, y, theta])
    
    poses = np.array(poses)
    
    # Compute odometry
    odometry = np.zeros_like(poses)
    for i in range(1, len(poses)):
        odometry[i] = poses[i] - poses[i-1]
        odometry[i, 2] = np.arctan2(np.sin(odometry[i, 2]), np.cos(odometry[i, 2]))
    
    return poses, odometry


def simulate_lidar_scan(pose, map_obj, num_beams=180, max_range=10.0, 
                       fov=np.pi, noise_std=0.02):
    """
    Simulate LiDAR scan from a pose in a map.
    
    Args:
        pose: (3,) [x, y, theta]
        map_obj: OccupancyGridMap
        num_beams: Number of laser beams
        max_range: Maximum sensing range
        fov: Field of view in radians
        noise_std: Gaussian noise std dev
        
    Returns:
        ranges: (num_beams,) range measurements
        angles: (num_beams,) beam angles relative to robot
    """
    x, y, theta = pose
    
    # Generate beam angles
    angles = np.linspace(-fov/2, fov/2, num_beams)
    ranges = np.zeros(num_beams)
    
    for i, angle in enumerate(angles):
        beam_angle = theta + angle
        
        # Ray casting
        for r in np.linspace(0, max_range, 100):
            x_test = x + r * np.cos(beam_angle)
            y_test = y + r * np.sin(beam_angle)
            
            if map_obj.is_occupied(x_test, y_test):
                ranges[i] = r
                break
        else:
            ranges[i] = max_range
    
    # Add noise
    ranges += np.random.normal(0, noise_std, num_beams)
    ranges = np.clip(ranges, 0, max_range)
    
    return ranges, angles


def add_noisy_odometry(true_odometry, alpha=[0.05, 0.05, 0.02, 0.02]):
    """
    Add realistic noise to odometry measurements.
    
    Args:
        true_odometry: (T, 3) clean odometry
        alpha: Motion noise parameters
        
    Returns:
        noisy_odometry: (T, 3) with added noise
    """
    noisy = true_odometry.copy()
    
    for i in range(len(noisy)):
        dx, dy, dtheta = noisy[i]
        
        delta_trans = np.sqrt(dx**2 + dy**2)
        
        if delta_trans < 1e-6:
            continue
            
        delta_rot1 = np.arctan2(dy, dx)
        delta_rot2 = dtheta - delta_rot1
        
        # Add noise
        var_rot1 = alpha[0] * delta_rot1**2 + alpha[1] * delta_trans**2
        var_trans = alpha[2] * delta_trans**2 + alpha[3] * (delta_rot1**2 + delta_rot2**2)
        var_rot2 = alpha[0] * delta_rot2**2 + alpha[1] * delta_trans**2
        
        delta_rot1 += np.random.normal(0, np.sqrt(abs(var_rot1)))
        delta_trans += np.random.normal(0, np.sqrt(abs(var_trans)))
        delta_rot2 += np.random.normal(0, np.sqrt(abs(var_rot2)))
        
        # Convert back
        noisy[i, 0] = delta_trans * np.cos(delta_rot1)
        noisy[i, 1] = delta_trans * np.sin(delta_rot1)
        noisy[i, 2] = delta_rot1 + delta_rot2
    
    return noisy


def generate_test_scenario(scenario_type='normal', map_type='corridor'):
    """
    Generate complete test scenario.
    
    Args:
        scenario_type: 'normal', 'kidnapped', 'loop_closure'
        map_type: Map to use
        
    Returns:
        Dict with map, poses, odometry, scans
    """
    # Generate map
    map_obj = generate_simple_map(map_type)
    
    # Generate trajectory
    if scenario_type == 'normal':
        poses, odometry = generate_circular_trajectory(
            radius=4.0, center=(10, 2.5), num_steps=300
        )
    elif scenario_type == 'kidnapped':
        poses, odometry = generate_square_trajectory(
            side_length=8.0, corner=(5, 5), num_steps=400
        )
    else:  # loop_closure
        poses, odometry = generate_circular_trajectory(
            radius=5.0, center=(10, 10), num_steps=500
        )
    
    # Add odometry noise with REDUCED noise levels
    noisy_odometry = add_noisy_odometry(odometry, alpha=[0.05, 0.05, 0.02, 0.02])
    
    # Simulate scans with REDUCED noise
    scans = []
    for pose in poses:
        ranges, angles = simulate_lidar_scan(pose, map_obj, noise_std=0.02)
        scans.append({'ranges': ranges, 'angles': angles})
    
    return {
        'map': map_obj,
        'true_poses': poses,
        'clean_odometry': odometry,
        'noisy_odometry': noisy_odometry,
        'scans': scans,
        'dt': 0.1
    }
