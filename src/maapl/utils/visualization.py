"""
Visualization utilities for particle filter
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import matplotlib.animation as animation


def plot_particles(particles, weights, true_pose=None, estimated_pose=None, 
                   map_obj=None, ax=None, title='Particle Filter State'):
    """
    Visualize particle cloud with map.
    
    Args:
        particles: (N, 3) array of particle poses
        weights: (N,) array of weights
        true_pose: Optional ground truth pose
        estimated_pose: Optional estimated pose
        map_obj: Optional OccupancyGridMap
        ax: Matplotlib axis
        title: Plot title
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 10))
    
    # Plot map if available
    if map_obj is not None:
        map_obj.visualize(ax)
    
    # Normalize weights for visualization
    weights_norm = weights / weights.max()
    
    # Plot particles
    colors = plt.cm.Blues(weights_norm)
    ax.scatter(particles[:, 0], particles[:, 1], 
              c=colors, s=20, alpha=0.6, edgecolors='none', label='Particles')
    
    # Plot particle orientations (subsample for clarity)
    n_arrows = min(50, len(particles))
    indices = np.random.choice(len(particles), n_arrows, replace=False)
    for idx in indices:
        x, y, theta = particles[idx]
        dx = 0.3 * np.cos(theta) * weights_norm[idx]
        dy = 0.3 * np.sin(theta) * weights_norm[idx]
        ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, 
                fc=colors[idx], ec=colors[idx], alpha=0.5)
    
    # Plot true pose
    if true_pose is not None:
        ax.plot(true_pose[0], true_pose[1], 'r*', markersize=15, 
               label='True Pose', zorder=10)
        dx = 0.5 * np.cos(true_pose[2])
        dy = 0.5 * np.sin(true_pose[2])
        ax.arrow(true_pose[0], true_pose[1], dx, dy, 
                head_width=0.2, head_length=0.2, fc='red', ec='red', linewidth=2)
    
    # Plot estimated pose
    if estimated_pose is not None:
        ax.plot(estimated_pose[0], estimated_pose[1], 'g^', markersize=12, 
               label='Estimate', zorder=9)
        dx = 0.5 * np.cos(estimated_pose[2])
        dy = 0.5 * np.sin(estimated_pose[2])
        ax.arrow(estimated_pose[0], estimated_pose[1], dx, dy, 
                head_width=0.2, head_length=0.2, fc='green', ec='green', linewidth=2)
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    
    return ax


def plot_trajectory(true_trajectory, estimated_trajectory, map_obj=None, 
                   anchors=None, ax=None):
    """
    Plot ground truth and estimated trajectories.
    
    Args:
        true_trajectory: (T, 3) array of true poses
        estimated_trajectory: (T, 3) array of estimated poses
        map_obj: Optional map
        anchors: Optional list of anchor poses
        ax: Matplotlib axis
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 10))
    
    # Plot map
    if map_obj is not None:
        map_obj.visualize(ax)
    
    # Plot trajectories
    ax.plot(true_trajectory[:, 0], true_trajectory[:, 1], 
           'r-', linewidth=2, label='Ground Truth', alpha=0.7)
    ax.plot(estimated_trajectory[:, 0], estimated_trajectory[:, 1], 
           'g--', linewidth=2, label='Estimated', alpha=0.7)
    
    # Mark start and end
    ax.plot(true_trajectory[0, 0], true_trajectory[0, 1], 
           'go', markersize=12, label='Start')
    ax.plot(true_trajectory[-1, 0], true_trajectory[-1, 1], 
           'ro', markersize=12, label='End')
    
    # Plot anchors if available
    if anchors is not None:
        anchor_poses = np.array([a['pose'] for a in anchors])
        ax.scatter(anchor_poses[:, 0], anchor_poses[:, 1], 
                  c='orange', s=100, marker='*', 
                  edgecolors='black', linewidths=1.5,
                  label='Anchors', zorder=10)
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title('Trajectory Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    
    return ax


def plot_metrics(metrics_dict, save_path=None):
    """
    Plot evaluation metrics over time.
    
    Args:
        metrics_dict: Dict with keys 'rmse', 'ess', 'time', etc.
        save_path: Optional path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # RMSE over time
    if 'rmse' in metrics_dict:
        axes[0, 0].plot(metrics_dict['time'], metrics_dict['rmse'], 'b-', linewidth=2)
        axes[0, 0].set_xlabel('Time (s)')
        axes[0, 0].set_ylabel('RMSE (m)')
        axes[0, 0].set_title('Position Error Over Time')
        axes[0, 0].grid(True, alpha=0.3)
    
    # ESS over time
    if 'ess' in metrics_dict:
        axes[0, 1].plot(metrics_dict['time'], metrics_dict['ess'], 'g-', linewidth=2)
        axes[0, 1].axhline(y=len(metrics_dict['ess'])/2, color='r', 
                          linestyle='--', label='Resample Threshold')
        axes[0, 1].set_xlabel('Time (s)')
        axes[0, 1].set_ylabel('Effective Sample Size')
        axes[0, 1].set_title('Particle Diversity (ESS)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # Error distribution
    if 'position_errors' in metrics_dict:
        axes[1, 0].hist(metrics_dict['position_errors'], bins=30, 
                       color='purple', alpha=0.7, edgecolor='black')
        axes[1, 0].set_xlabel('Position Error (m)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Error Distribution')
        axes[1, 0].grid(True, alpha=0.3)
    
    # Computation time
    if 'update_times' in metrics_dict:
        axes[1, 1].plot(metrics_dict['time'], metrics_dict['update_times'], 
                       'orange', linewidth=2)
        axes[1, 1].set_xlabel('Time (s)')
        axes[1, 1].set_ylabel('Update Time (ms)')
        axes[1, 1].set_title('Computational Performance')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_comparison(results_dict, metric='rmse', save_path=None):
    """
    Compare multiple methods on a single metric.
    
    Args:
        results_dict: Dict of {method_name: metrics_dict}
        metric: Which metric to plot ('rmse', 'ess', etc.)
        save_path: Optional save path
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = ['blue', 'green', 'red', 'purple', 'orange']
    
    for i, (method_name, metrics) in enumerate(results_dict.items()):
        if metric in metrics:
            color = colors[i % len(colors)]
            ax.plot(metrics['time'], metrics[metric], 
                   color=color, linewidth=2, label=method_name)
    
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel(metric.upper(), fontsize=12)
    ax.set_title(f'{metric.upper()} Comparison Across Methods', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def create_animation(particle_history, weight_history, true_trajectory, 
                    map_obj, save_path='particle_animation.gif'):
    """
    Create animated GIF of particle filter evolution.
    
    Args:
        particle_history: List of (N, 3) particle arrays
        weight_history: List of (N,) weight arrays
        true_trajectory: (T, 3) true poses
        map_obj: OccupancyGridMap
        save_path: Output file path
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    
    def update(frame):
        ax.clear()
        plot_particles(particle_history[frame], weight_history[frame],
                      true_pose=true_trajectory[frame], 
                      map_obj=map_obj, ax=ax,
                      title=f'Particle Filter - Step {frame}')
        return ax,
    
    anim = animation.FuncAnimation(fig, update, frames=len(particle_history),
                                  interval=100, blit=True)
    
    anim.save(save_path, writer='pillow', fps=10)
    print(f"Animation saved to {save_path}")
