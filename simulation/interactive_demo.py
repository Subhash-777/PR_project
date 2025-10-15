#!/usr/bin/env python3
"""
MAAPL Interactive Simulation - Complete Working Version
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Use TkAgg backend
import matplotlib.pyplot as plt
import sys
import os
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.maapl import ParticleFilter, OdometryMotionModel, LikelihoodFieldModel, AnchorBank
from src.maapl.memory import ScanDescriptor
from evaluation.synthetic_data_gen import generate_test_scenario


def run_simulation(scenario, use_maapl=True, interactive=True, save_path=None):
    """Run MAAPL or baseline MCL simulation"""
    
    map_obj = scenario['map']
    true_poses = scenario['true_poses']
    odometry = scenario['noisy_odometry']
    scans = scenario['scans']
    
    # Setup MAAPL components
    anchor_bank = AnchorBank(descriptor_dim=36)
    descriptor_extractor = ScanDescriptor(num_bins=36)
    
    if use_maapl:
        print("Building anchor bank...")
        for t in range(0, len(true_poses), 25):
            desc = descriptor_extractor.extract(scans[t]['ranges'], scans[t]['angles'])
            anchor_bank.add_anchor(true_poses[t], desc)
        print(f"✓ Created {len(anchor_bank)} anchors")
    
    # Initialize particle filter
    motion_model = OdometryMotionModel(alpha1=0.02, alpha2=0.02, alpha3=0.01, alpha4=0.01)
    sensor_model = LikelihoodFieldModel(map_obj.data, z_hit=0.95, z_random=0.05, sigma_hit=0.1)
    sensor_model.set_map_properties(map_obj.resolution, map_obj.origin)
    
    pf = ParticleFilter(
        num_particles=500,
        motion_model=motion_model,
        sensor_model=sensor_model,
        use_sinkhorn=use_maapl
    )
    
    init_cov = np.diag([0.2, 0.2, 0.05])**2
    pf.initialize_particles(true_poses[0], init_cov)
    
    # Setup visualization
    if interactive:
        plt.ion()
    
    fig = plt.figure(figsize=(18, 10))
    
    # Create subplots
    ax_map = plt.subplot2grid((3, 3), (0, 0), colspan=2, rowspan=2)
    ax_error = plt.subplot2grid((3, 3), (0, 2))
    ax_ess = plt.subplot2grid((3, 3), (1, 2))
    ax_stats = plt.subplot2grid((3, 3), (2, 0), colspan=3)
    
    # Setup map plot
    ax_map.set_title('MAAPL Real-Time Localization' if use_maapl else 'Baseline MCL', 
                     fontsize=16, fontweight='bold')
    ax_map.set_xlabel('X (m)', fontsize=12)
    ax_map.set_ylabel('Y (m)', fontsize=12)
    ax_map.imshow(map_obj.data, cmap='gray_r', origin='lower',
                 extent=[0, map_obj.width, 0, map_obj.height], alpha=0.4)
    
    # Plot anchors
    if use_maapl and len(anchor_bank) > 0:
        anchor_poses = np.array([a['pose'] for a in anchor_bank.anchors])
        ax_map.scatter(anchor_poses[:, 0], anchor_poses[:, 1],
                      c='orange', s=150, marker='*', edgecolors='black',
                      linewidths=2, label='Anchors', zorder=10)
    
    # Initialize empty plots
    particle_scatter = ax_map.scatter([], [], s=10, c='blue', alpha=0.3, label='Particles')
    true_line, = ax_map.plot([], [], 'r-', linewidth=3, label='Ground Truth', alpha=0.8)
    est_line, = ax_map.plot([], [], 'g--', linewidth=3, label='Estimated', alpha=0.8)
    
    ax_map.legend(loc='upper right', fontsize=10)
    ax_map.set_xlim(0, map_obj.width)
    ax_map.set_ylim(0, map_obj.height)
    ax_map.grid(True, alpha=0.3)
    
    # Setup error plot
    ax_error.set_title('Position Error', fontsize=12, fontweight='bold')
    ax_error.set_xlabel('Step', fontsize=10)
    ax_error.set_ylabel('Error (m)', fontsize=10)
    error_line, = ax_error.plot([], [], 'b-', linewidth=2)
    ax_error.grid(True, alpha=0.3)
    
    # Setup ESS plot
    ax_ess.set_title('Effective Sample Size', fontsize=12, fontweight='bold')
    ax_ess.set_xlabel('Step', fontsize=10)
    ax_ess.set_ylabel('ESS', fontsize=10)
    ess_line, = ax_ess.plot([], [], 'g-', linewidth=2)
    ax_ess.axhline(y=250, color='r', linestyle='--', alpha=0.5, label='Threshold')
    ax_ess.legend(fontsize=8)
    ax_ess.grid(True, alpha=0.3)
    
    # Stats text
    ax_stats.axis('off')
    stats_text = ax_stats.text(0.05, 0.5, '', fontsize=11, family='monospace',
                              verticalalignment='center')
    
    plt.tight_layout()
    
    if interactive:
        plt.pause(0.1)  # Allow window to appear
    
    # Run simulation
    estimates = []
    errors = []
    max_steps = min(250, len(true_poses))
    
    print(f"\nRunning simulation for {max_steps} steps...")
    if interactive:
        print("Press Ctrl+C to stop early\n")
    
    try:
        for t in range(max_steps):
            # Predict
            if t > 0:
                pf.predict(odometry[t])
            
            # Update
            pf.update(scans[t]['ranges'], scans[t]['angles'])
            
            # Anchor injection
            if use_maapl and t % 3 == 0 and len(anchor_bank) > 0:
                query_desc = descriptor_extractor.extract(scans[t]['ranges'], scans[t]['angles'])
                matches = anchor_bank.retrieve_nearest(query_desc, k=1, distance_threshold=0.4)
                if matches:
                    pf.inject_anchors([m[0]['pose'] for m in matches], injection_ratio=0.15)
            
            # Resample
            pf.resample()
            
            # Get estimate
            est_pose, _ = pf.get_estimate()
            estimates.append(est_pose)
            
            # Compute error
            error = np.linalg.norm(est_pose[:2] - true_poses[t, :2])
            errors.append(error)
            
            # Update visualization
            update_viz = interactive and (t % 5 == 0 or t == max_steps - 1)
            if update_viz or t == max_steps - 1:
                # Update particles
                particle_scatter.set_offsets(pf.particles[:, :2])
                colors = plt.cm.Blues(pf.weights / (pf.weights.max() + 1e-10))
                particle_scatter.set_color(colors)
                
                # Update trajectories
                est_array = np.array(estimates)
                true_line.set_data(true_poses[:t+1, 0], true_poses[:t+1, 1])
                est_line.set_data(est_array[:, 0], est_array[:, 1])
                
                # Update error plot
                error_line.set_data(range(len(errors)), errors)
                ax_error.relim()
                ax_error.autoscale_view()
                
                # Update ESS plot
                if len(pf.ess_history) > 0:
                    ess_line.set_data(range(len(pf.ess_history)), pf.ess_history)
                    ax_ess.relim()
                    ax_ess.autoscale_view()
                
                # Update stats
                stats = f"""Step: {t+1:>4}/{max_steps}  |  Current Err: {error:>6.3f} m  |  Avg Err: {np.mean(errors):>6.3f} m  |  Max Err: {max(errors):>6.3f} m  |  ESS: {pf.get_effective_sample_size():>6.1f}  |  Particles: {len(pf.particles):>4}"""
                stats_text.set_text(stats)
                
                if interactive:
                    plt.pause(0.001)
            
            # Progress update
            if (t + 1) % 20 == 0:
                print(f"  Progress: {t+1}/{max_steps} steps")
    
    except KeyboardInterrupt:
        print("\n✓ Stopped by user")
    
    print(f"\n✓ Simulation complete!")
    
    # Final update
    particle_scatter.set_offsets(pf.particles[:, :2])
    colors = plt.cm.Blues(pf.weights / (pf.weights.max() + 1e-10))
    particle_scatter.set_color(colors)
    
    est_array = np.array(estimates)
    true_line.set_data(true_poses[:len(estimates), 0], true_poses[:len(estimates), 1])
    est_line.set_data(est_array[:, 0], est_array[:, 1])
    
    error_line.set_data(range(len(errors)), errors)
    ax_error.relim()
    ax_error.autoscale_view()
    
    if len(pf.ess_history) > 0:
        ess_line.set_data(range(len(pf.ess_history)), pf.ess_history)
        ax_ess.relim()
        ax_ess.autoscale_view()
    
    final_stats = f"""Step: {len(errors):>4}/{max_steps}  |  Final RMSE: {np.sqrt(np.mean(np.array(errors)**2)):.3f} m  |  Mean Err: {np.mean(errors):>6.3f} m  |  Max Err: {max(errors):>6.3f} m"""
    stats_text.set_text(final_stats)
    
    plt.tight_layout()
    
    # Save if requested
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"✓ Saved figure to {save_path}")
    
    # Print results
    estimates = np.array(estimates)
    rmse = np.sqrt(np.mean(np.array(errors)**2))
    
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"Steps Completed:  {len(errors)}")
    print(f"Final RMSE:       {rmse:.3f} m")
    print(f"Mean Error:       {np.mean(errors):.3f} m")
    print(f"Median Error:     {np.median(errors):.3f} m")
    print(f"Max Error:        {np.max(errors):.3f} m")
    if len(pf.ess_history) > 0:
        print(f"Avg ESS:          {np.mean(pf.ess_history):.1f}")
    print("="*70)
    
    # Show plot (only in interactive mode)
    if interactive:
        print("\nClose the window to exit...")
        plt.ioff()
        plt.show()
    else:
        plt.close(fig)
    
    return estimates, errors


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='MAAPL Interactive Simulation')
    parser.add_argument('--no-maapl', action='store_true', 
                       help='Run baseline MCL instead of MAAPL')
    parser.add_argument('--batch', action='store_true', 
                       help='Run in batch mode (no live animation)')
    parser.add_argument('--save', type=str, default=None,
                       help='Save figure to file')
    parser.add_argument('--map', default='corridor', 
                       choices=['corridor', 'rooms', 'maze', 'open'],
                       help='Map type')
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("MAAPL INTERACTIVE SIMULATION")
    print("="*70)
    
    # Generate scenario
    print(f"\nGenerating {args.map} environment...")
    scenario = generate_test_scenario(scenario_type='normal', map_type=args.map)
    print("✓ Environment ready")
    
    # Run simulation
    use_maapl = not args.no_maapl
    method_name = "MAAPL" if use_maapl else "Baseline MCL"
    print(f"\nRunning {method_name}...")
    
    run_simulation(
        scenario, 
        use_maapl=use_maapl, 
        interactive=not args.batch,
        save_path=args.save
    )
    
    print("\n" + "="*70)
    print("DONE!")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
