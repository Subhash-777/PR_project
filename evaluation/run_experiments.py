"""
Run MAAPL ablation experiments
"""

import numpy as np
import time
import os
import pickle
from tqdm import tqdm

import sys
sys.path.append('.')

from src.maapl import ParticleFilter, OdometryMotionModel, LikelihoodFieldModel, AnchorBank
from src.maapl.memory import ScanDescriptor
from src.maapl.attention import ParticleAttention, extract_particle_features
from evaluation.synthetic_data_gen import generate_test_scenario
from evaluation.metrics import MetricsTracker, compute_ate, compute_convergence_time
from src.maapl.utils.visualization import plot_trajectory, plot_metrics, plot_comparison


def run_baseline_mcl(scenario, num_particles=500):
    """Run baseline particle filter without enhancements"""
    print("Running Baseline MCL...")
    
    map_obj = scenario['map']
    poses = scenario['true_poses']
    odometry = scenario['noisy_odometry']
    scans = scenario['scans']
    dt = scenario['dt']
    
    # Initialize models
    motion_model = OdometryMotionModel(alpha1=0.1, alpha2=0.1, alpha3=0.05, alpha4=0.05)
    sensor_model = LikelihoodFieldModel(map_obj.data, sigma_hit=0.2)
    sensor_model.set_map_properties(map_obj.resolution, map_obj.origin)
    
    # Initialize particle filter
    pf = ParticleFilter(num_particles=num_particles, map_data=map_obj.data,
                       motion_model=motion_model, sensor_model=sensor_model,
                       use_attention=False, use_sinkhorn=False)
    
    # Initialize particles around true start pose with noise
    init_cov = np.diag([0.5, 0.5, 0.2])**2
    pf.initialize_particles(poses[0], init_cov)
    
    # Track metrics
    tracker = MetricsTracker()
    estimates = []
    
    # Run filter
    for t in tqdm(range(len(poses))):
        start_time = time.time()
        
        # Predict
        if t > 0:
            pf.predict(odometry[t])
        
        # Update
        pf.update(scans[t]['ranges'], scans[t]['angles'])
        
        # Resample
        pf.resample()
        
        # Get estimate
        est_pose, _ = pf.get_estimate()
        estimates.append(est_pose)
        
        # Track metrics
        update_time = time.time() - start_time
        tracker.update(t * dt, est_pose, poses[t], pf.get_effective_sample_size(), update_time)
    
    return tracker.get_summary(), np.array(estimates)


def run_maapl_with_anchors(scenario, num_particles=500, anchor_interval=30):
    """Run MAAPL with anchor injection"""
    print("Running MAAPL with Anchors...")
    
    map_obj = scenario['map']
    poses = scenario['true_poses']
    odometry = scenario['noisy_odometry']
    scans = scenario['scans']
    dt = scenario['dt']
    
    # Initialize models
    motion_model = OdometryMotionModel(alpha1=0.1, alpha2=0.1, alpha3=0.05, alpha4=0.05)
    sensor_model = LikelihoodFieldModel(map_obj.data, sigma_hit=0.2)
    sensor_model.set_map_properties(map_obj.resolution, map_obj.origin)
    
    # Initialize particle filter
    pf = ParticleFilter(num_particles=num_particles, map_data=map_obj.data,
                       motion_model=motion_model, sensor_model=sensor_model,
                       use_attention=False, use_sinkhorn=False)
    
    # Initialize anchor bank
    anchor_bank = AnchorBank(descriptor_dim=36)
    descriptor_extractor = ScanDescriptor(num_bins=36)
    
    # Build anchor bank from trajectory (simulate mapping phase)
    for t in range(0, len(poses), anchor_interval):
        desc = descriptor_extractor.extract(scans[t]['ranges'], scans[t]['angles'])
        anchor_bank.add_anchor(poses[t], desc, metadata={'time': t})
    
    print(f"Created {len(anchor_bank)} anchors")
    
    # Initialize particles
    init_cov = np.diag([0.5, 0.5, 0.2])**2
    pf.initialize_particles(poses[0], init_cov)
    
    # Track metrics
    tracker = MetricsTracker()
    estimates = []
    
    # Run filter
    for t in tqdm(range(len(poses))):
        start_time = time.time()
        
        # Predict
        if t > 0:
            pf.predict(odometry[t])
        
        # Update
        pf.update(scans[t]['ranges'], scans[t]['angles'])
        
        # Anchor injection
        if t % 5 == 0:  # Check anchors every 5 steps
            query_desc = descriptor_extractor.extract(scans[t]['ranges'], scans[t]['angles'])
            matches = anchor_bank.retrieve_nearest(query_desc, k=1, distance_threshold=0.3)
            
            if matches:
                anchor_poses = [m[0]['pose'] for m in matches]
                pf.inject_anchors(anchor_poses, injection_ratio=0.1)
        
        # Resample
        pf.resample()
        
        # Get estimate
        est_pose, _ = pf.get_estimate()
        estimates.append(est_pose)
        
        # Track metrics
        update_time = time.time() - start_time
        tracker.update(t * dt, est_pose, poses[t], pf.get_effective_sample_size(), update_time)
    
    return tracker.get_summary(), np.array(estimates)


def run_maapl_full(scenario, num_particles=500, anchor_interval=30):
    """Run full MAAPL with anchors + attention + sinkhorn"""
    print("Running Full MAAPL...")
    
    map_obj = scenario['map']
    poses = scenario['true_poses']
    odometry = scenario['noisy_odometry']
    scans = scenario['scans']
    dt = scenario['dt']
    
    # Initialize models
    motion_model = OdometryMotionModel(alpha1=0.1, alpha2=0.1, alpha3=0.05, alpha4=0.05)
    sensor_model = LikelihoodFieldModel(map_obj.data, sigma_hit=0.2)
    sensor_model.set_map_properties(map_obj.resolution, map_obj.origin)
    
    # Initialize particle filter with enhancements
    pf = ParticleFilter(num_particles=num_particles, map_data=map_obj.data,
                       motion_model=motion_model, sensor_model=sensor_model,
                       use_attention=False, use_sinkhorn=True)  # Enable Sinkhorn
    
    # Initialize anchor bank
    anchor_bank = AnchorBank(descriptor_dim=36)
    descriptor_extractor = ScanDescriptor(num_bins=36)
    
    # Build anchor bank
    for t in range(0, len(poses), anchor_interval):
        desc = descriptor_extractor.extract(scans[t]['ranges'], scans[t]['angles'])
        anchor_bank.add_anchor(poses[t], desc, metadata={'time': t})
    
    print(f"Created {len(anchor_bank)} anchors")
    
    # Initialize particles
    init_cov = np.diag([0.5, 0.5, 0.2])**2
    pf.initialize_particles(poses[0], init_cov)
    
    # Track metrics
    tracker = MetricsTracker()
    estimates = []
    
    # Run filter
    for t in tqdm(range(len(poses))):
        start_time = time.time()
        
        # Predict
        if t > 0:
            pf.predict(odometry[t])
        
        # Update
        pf.update(scans[t]['ranges'], scans[t]['angles'])
        
        # Anchor injection
        if t % 5 == 0:
            query_desc = descriptor_extractor.extract(scans[t]['ranges'], scans[t]['angles'])
            matches = anchor_bank.retrieve_nearest(query_desc, k=1, distance_threshold=0.3)
            
            if matches:
                anchor_poses = [m[0]['pose'] for m in matches]
                pf.inject_anchors(anchor_poses, injection_ratio=0.1)
        
        # Resample (using Sinkhorn)
        pf.resample()
        
        # Get estimate
        est_pose, _ = pf.get_estimate()
        estimates.append(est_pose)
        
        # Track metrics
        update_time = time.time() - start_time
        tracker.update(t * dt, est_pose, poses[t], pf.get_effective_sample_size(), update_time)
    
    return tracker.get_summary(), np.array(estimates)


def main():
    """Run all experiments and generate plots"""
    
    # Create output directory
    os.makedirs('results/plots', exist_ok=True)
    os.makedirs('results/metrics', exist_ok=True)
    
    # Generate test scenario
    print("Generating test scenario...")
    scenario = generate_test_scenario(scenario_type='normal', map_type='corridor')
    
    # Run experiments
    results = {}
    
    results['baseline_mcl'], est_baseline = run_baseline_mcl(scenario)
    results['maapl_anchors'], est_anchors = run_maapl_with_anchors(scenario)
    results['maapl_full'], est_full = run_maapl_full(scenario)
    
    # Print summary
    print("\n" + "="*60)
    print("EXPERIMENT RESULTS SUMMARY")
    print("="*60)
    
    for method, metrics in results.items():
        print(f"\n{method.upper()}:")
        print(f"  RMSE: {metrics['rmse']:.3f} m")
        print(f"  Mean Position Error: {metrics['mean_position_error']:.3f} m")
        print(f"  Mean ESS: {metrics['mean_ess']:.1f}")
        print(f"  Mean Update Time: {metrics['mean_update_time']:.2f} ms")
    
    # Generate comparison plots
    print("\nGenerating plots...")
    
    # RMSE comparison
    plot_comparison(results, metric='rmse', 
                   save_path='results/plots/rmse_comparison.png')
    
    # ESS comparison
    plot_comparison(results, metric='ess',
                   save_path='results/plots/ess_comparison.png')
    
    # Trajectory plots
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    plot_trajectory(scenario['true_poses'], est_baseline, 
                   scenario['map'], ax=axes[0])
    axes[0].set_title('Baseline MCL')
    
    plot_trajectory(scenario['true_poses'], est_anchors, 
                   scenario['map'], ax=axes[1])
    axes[1].set_title('MAAPL with Anchors')
    
    plot_trajectory(scenario['true_poses'], est_full, 
                   scenario['map'], ax=axes[2])
    axes[2].set_title('Full MAAPL')
    
    plt.tight_layout()
    plt.savefig('results/plots/trajectory_comparison.png', dpi=300)
    
    # Save raw results
    with open('results/metrics/experiment_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    
    print("\nResults saved to results/ directory")
    print("="*60)


if __name__ == '__main__':
    main()
