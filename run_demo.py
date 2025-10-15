#!/usr/bin/env python3
"""
Interactive MAAPL Simulation - Simplified Version
Real-time visualization without animation framework issues
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import sys
import os
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.maapl import ParticleFilter, OdometryMotionModel, LikelihoodFieldModel, AnchorBank
from src.maapl.memory import ScanDescriptor
from evaluation.synthetic_data_gen import generate_test_scenario


class MAAplSimulation:
    """Interactive MAAPL simulation with real-time visualization"""
    
    def __init__(self, scenario, use_maapl=True):
        self.scenario = scenario
        self.map_obj = scenario['map']
        self.true_poses = scenario['true_poses']
        self.odometry = scenario['noisy_odometry']
        self.scans = scenario['scans']
        self.use_maapl = use_maapl
        
        # Initialize MAAPL
        self._setup_maapl()
        
        # Animation state
        self.current_step = 0
        self.max_steps = min(250, len(self.true_poses))
        self.estimates = []
        self.errors = []
        
        # Setup figure
        plt.ion()  # Interactive mode
        self.fig = plt.figure(figsize=(18, 10))
        self._setup_plots()
        
    def _setup_maapl(self):
        """Initialize MAAPL components"""
        # Build anchor bank
        self.anchor_bank = AnchorBank(descriptor_dim=36)
        self.descriptor_extractor = ScanDescriptor(num_bins=36)
        
        if self.use_maapl:
            print("Building anchor bank...")
            for t in range(0, len(self.true_poses), 25):
                desc = self.descriptor_extractor.extract(
                    self.scans[t]['ranges'], self.scans[t]['angles']
                )
                self.anchor_bank.add_anchor(self.true_poses[t], desc)
            print(f"✓ Created {len(self.anchor_bank)} anchors")
        
        # Initialize particle filter
        motion_model = OdometryMotionModel(alpha1=0.02, alpha2=0.02, alpha3=0.01, alpha4=0.01)
        sensor_model = LikelihoodFieldModel(self.map_obj.data, z_hit=0.95, z_random=0.05, sigma_hit=0.1)
        sensor_model.set_map_properties(self.map_obj.resolution, self.map_obj.origin)
        
        self.pf = ParticleFilter(
            num_particles=500,
            motion_model=motion_model,
            sensor_model=sensor_model,
            use_sinkhorn=self.use_maapl
        )
        
        init_cov = np.diag([0.2, 0.2, 0.05])**2
        self.pf.initialize_particles(self.true_poses[0], init_cov)
        
    def _setup_plots(self):
        """Setup matplotlib subplots"""
        # Main map view
        self.ax_map = plt.subplot2grid((3, 3), (0, 0), colspan=2, rowspan=2)
        self.ax_map.set_title('MAAPL Real-Time Localization', fontsize=16, fontweight='bold')
        self.ax_map.set_xlabel('X (m)', fontsize=12)
        self.ax_map.set_ylabel('Y (m)', fontsize=12)
        
        # Plot map
        self.ax_map.imshow(self.map_obj.data, cmap='gray_r', origin='lower',
                          extent=[0, self.map_obj.width, 0, self.map_obj.height], alpha=0.4)
        
        # Plot anchors
        if self.use_maapl and len(self.anchor_bank) > 0:
            anchor_poses = np.array([a['pose'] for a in self.anchor_bank.anchors])
            self.ax_map.scatter(anchor_poses[:, 0], anchor_poses[:, 1],
                              c='orange', s=150, marker='*', edgecolors='black',
                              linewidths=2, label='Anchors', zorder=10)
        
        # Initialize plot elements
        self.particle_scatter = self.ax_map.scatter([], [], s=10, c='blue', alpha=0.3, label='Particles')
        self.true_line, = self.ax_map.plot([], [], 'r-', linewidth=3, label='Ground Truth', alpha=0.8)
        self.est_line, = self.ax_map.plot([], [], 'g--', linewidth=3, label='Estimated', alpha=0.8)
        
        self.ax_map.legend(loc='upper right', fontsize=10)
        self.ax_map.set_xlim(0, self.map_obj.width)
        self.ax_map.set_ylim(0, self.map_obj.height)
        self.ax_map.grid(True, alpha=0.3)
        
        # Error plot
        self.ax_error = plt.subplot2grid((3, 3), (0, 2))
        self.ax_error.set_title('Position Error', fontsize=12, fontweight='bold')
        self.ax_error.set_xlabel('Step', fontsize=10)
        self.ax_error.set_ylabel('Error (m)', fontsize=10)
        self.error_line, = self.ax_error.plot([], [], 'b-', linewidth=2)
        self.ax_error.grid(True, alpha=0.3)
        
        # ESS plot
        self.ax_ess = plt.subplot2grid((3, 3), (1, 2))
        self.ax_ess.set_title('Effective Sample Size', fontsize=12, fontweight='bold')
        self.ax_ess.set_xlabel('Step', fontsize=10)
        self.ax_ess.set_ylabel('ESS', fontsize=10)
        self.ess_line, = self.ax_ess.plot([], [], 'g-', linewidth=2)
        self.ax_ess.axhline(y=250, color='r', linestyle='--', alpha=0.5, label='Threshold')
        self.ax_ess.legend(fontsize=8)
        self.ax_ess.grid(True, alpha=0.3)
        
        # Stats text
        self.ax_stats = plt.subplot2grid((3, 3), (2, 0), colspan=3)
        self.ax_stats.axis('off')
        self.stats_text = self.ax_stats.text(0.05, 0.5, '', fontsize=11, family='monospace',
                                             verticalalignment='center')
        
        plt.tight_layout()
        plt.draw()
        
    def update_step(self):
        """Perform one localization step"""
        t = self.current_step
        
        # Predict
        if t > 0:
            self.pf.predict(self.odometry[t])
        
        # Update
        self.pf.update(self.scans[t]['ranges'], self.scans[t]['angles'])
        
        # Anchor injection (MAAPL)
        if self.use_maapl and t % 3 == 0 and len(self.anchor_bank) > 0:
            query_desc = self.descriptor_extractor.extract(
                self.scans[t]['ranges'], self.scans[t]['angles']
            )
            matches = self.anchor_bank.retrieve_nearest(query_desc, k=1, distance_threshold=0.4)
            if matches:
                self.pf.inject_anchors([m[0]['pose'] for m in matches], injection_ratio=0.15)
        
        # Resample
        self.pf.resample()
        
        # Get estimate
        est_pose, _ = self.pf.get_estimate()
        self.estimates.append(est_pose)
        
        # Compute error
        error = np.linalg.norm(est_pose[:2] - self.true_poses[t, :2])
        self.errors.append(error)
        
    def update_visualization(self):
        """Update all visualization elements"""
        t = self.current_step
        
        # Update particles
        self.particle_scatter.set_offsets(self.pf.particles[:, :2])
        colors = plt.cm.Blues(self.pf.weights / (self.pf.weights.max() + 1e-10))
        self.particle_scatter.set_color(colors)
        
        # Update trajectories
        est_array = np.array(self.estimates)
        self.true_line.set_data(self.true_poses[:t+1, 0], self.true_poses[:t+1, 1])
        if len(est_array) > 0:
            self.est_line.set_data(est_array[:, 0], est_array[:, 1])
        
        # Update error plot
        self.error_line.set_data(range(len(self.errors)), self.errors)
        self.ax_error.relim()
        self.ax_error.autoscale_view()
        
        # Update ESS plot
        if len(self.pf.ess_history) > 0:
            self.ess_line.set_data(range(len(self.pf.ess_history)), self.pf.ess_history)
            self.ax_ess.relim()
            self.ax_ess.autoscale_view()
        
        # Update stats text
        current_error = self.errors[-1]
        avg_error = np.mean(self.errors)
        current_ess = self.pf.get_effective_sample_size()
        
        stats = f"""
Step:        {t+1:>4} / {self.max_steps}
Current Err: {current_error:>6.3f} m
Avg Error:   {avg_error:>6.3f} m
Max Error:   {max(self.errors):>6.3f} m
ESS:         {current_ess:>6.1f}
Particles:   {len(self.pf.particles):>4}
        """
        self.stats_text.set_text(stats)
        
        # Redraw
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        
    def run_interactive(self):
        """Run the interactive simulation with manual update loop"""
        print("\nStarting interactive simulation...")
        print("Press Ctrl+C to stop early")
        
        try:
            while self.current_step < self.max_steps:
                # Update one step
                self.update_step()
                
                # Update visualization every frame
                self.update_visualization()
                
                self.current_step += 1
                
                # Small delay for visibility
                time.sleep(0.05)  # 50ms = 20 FPS
                
                # Print progress
                if (self.current_step) % 20 == 0:
                    print(f"  Progress: {self.current_step}/{self.max_steps} steps")
        
        except KeyboardInterrupt:
            print("\nStopped by user")
        
        # Keep window open
        plt.ioff()
        plt.show()
        
        # Print final stats
        if len(self.errors) > 0:
            print("\n" + "="*60)
            print("SIMULATION COMPLETE")
            print("="*60)
            print(f"Steps Completed: {len(self.errors)}")
            print(f"Final RMSE:      {np.sqrt(np.mean(np.array(self.errors)**2)):.3f} m")
            print(f"Mean Error:      {np.mean(self.errors):.3f} m")
            print(f"Max Error:       {np.max(self.errors):.3f} m")
            if len(self.pf.ess_history) > 0:
                print(f"Avg ESS:         {np.mean(self.pf.ess_history):.1f}")
            print("="*60)
    
    def run_batch(self, save_figure=True, filename='maapl_result.png'):
        """Run simulation in batch mode and save final figure"""
        print("\nRunning simulation in batch mode...")
        
        for t in range(self.max_steps):
            self.update_step()
            self.current_step += 1
            
            if (t + 1) % 50 == 0:
                print(f"  Progress: {t+1}/{self.max_steps} steps")
        
        # Final update
        self.update_visualization()
        
        if save_figure:
            self.fig.savefig(filename, dpi=200, bbox_inches='tight')
            print(f"\n✓ Saved result to {filename}")
        
        plt.show()
        
        # Print final stats
        print("\n" + "="*60)
        print("SIMULATION COMPLETE")
        print("="*60)
        print(f"Steps Completed: {len(self.errors)}")
        print(f"Final RMSE:      {np.sqrt(np.mean(np.array(self.errors)**2)):.3f} m")
        print(f"Mean Error:      {np.mean(self.errors):.3f} m")
        print(f"Max Error:       {np.max(self.errors):.3f} m")
        if len(self.pf.ess_history) > 0:
            print(f"Avg ESS:         {np.mean(self.pf.ess_history):.1f}")
        print("="*60)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='MAAPL Interactive Simulation')
    parser.add_argument('--no-maapl', action='store_true', help='Run baseline MCL instead of MAAPL')
    parser.add_argument('--batch', action='store_true', help='Run in batch mode (faster)')
    parser.add_argument('--output', default='maapl_result.png', help='Output filename')
    parser.add_argument('--map', default='corridor', choices=['corridor', 'rooms', 'maze', 'open'],
                       help='Map type')
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("MAAPL INTERACTIVE SIMULATION")
    print("="*60)
    
    # Generate scenario
    print(f"\nGenerating {args.map} environment...")
    scenario = generate_test_scenario(scenario_type='normal', map_type=args.map)
    print("✓ Environment ready")
    
    # Create and run simulation
    use_maapl = not args.no_maapl
    method_name = "MAAPL" if use_maapl else "Baseline MCL"
    print(f"\nRunning {method_name}...")
    
    sim = MAAplSimulation(scenario, use_maapl=use_maapl)
    
    if args.batch:
        sim.run_batch(save_figure=True, filename=args.output)
    else:
        sim.run_interactive()


if __name__ == '__main__':
    main()
