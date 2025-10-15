#!/usr/bin/env python3
"""
Comprehensive comparison of all localization methods
Run from project root: python3 evaluation/run_all_experiments.py
"""

import numpy as np
import time
import warnings
import sys
import os

# Add parent directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=UserWarning, module='ot.bregman')

# Direct imports
import src.maapl.core.particle_filter as pf_module
import src.maapl.core.motion_model as motion_module
import src.maapl.core.sensor_model as sensor_module
import src.maapl.memory.anchor_bank as anchor_module
import src.maapl.memory.descriptor_extractor as desc_module
import src.maapl.baselines.ekf_localizer as ekf_module
import src.maapl.baselines.amcl as amcl_module
import src.maapl.baselines.histogram_filter as hist_module
import evaluation.synthetic_data_gen as datagen_module
import evaluation.metrics as metrics_module

ParticleFilter = pf_module.ParticleFilter
OdometryMotionModel = motion_module.OdometryMotionModel
LikelihoodFieldModel = sensor_module.LikelihoodFieldModel
AnchorBank = anchor_module.AnchorBank
ScanDescriptor = desc_module.ScanDescriptor
EKFLocalizer = ekf_module.EKFLocalizer
AdaptiveMCL = amcl_module.AdaptiveMCL
HistogramFilter = hist_module.HistogramFilter
generate_test_scenario = datagen_module.generate_test_scenario
compute_ate = metrics_module.compute_ate

def run_baseline_mcl(scenario, num_particles=500):
    """Baseline Monte Carlo Localization"""
    print("   Running Baseline MCL...")
    
    map_obj = scenario['map']
    poses = scenario['true_poses']
    odometry = scenario['noisy_odometry']
    scans = scenario['scans']
    
    motion_model = OdometryMotionModel(alpha1=0.05, alpha2=0.05, alpha3=0.02, alpha4=0.02)
    sensor_model = LikelihoodFieldModel(map_obj.data, sigma_hit=0.15)
    sensor_model.set_map_properties(map_obj.resolution, map_obj.origin)
    
    pf = ParticleFilter(
        num_particles=num_particles,
        motion_model=motion_model,
        sensor_model=sensor_model,
        use_sinkhorn=False
    )
    
    init_cov = np.diag([0.3, 0.3, 0.1])**2
    pf.initialize_particles(poses[0], init_cov)
    
    estimates = []
    num_steps = min(200, len(poses))
    
    start_time = time.time()
    for t in range(num_steps):
        if t > 0:
            pf.predict(odometry[t])
        pf.update(scans[t]['ranges'], scans[t]['angles'])
        pf.resample()
        
        est_pose, _ = pf.get_estimate()
        estimates.append(est_pose)
    
    elapsed = time.time() - start_time
    
    estimates = np.array(estimates)
    metrics = compute_ate(estimates, poses[:num_steps])
    metrics['time'] = elapsed
    metrics['hz'] = num_steps / elapsed
    
    return estimates, metrics


def run_amcl(scenario):
    """Adaptive Monte Carlo Localization"""
    print("   Running AMCL (Adaptive)...")
    
    map_obj = scenario['map']
    poses = scenario['true_poses']
    odometry = scenario['noisy_odometry']
    scans = scenario['scans']
    
    motion_model = OdometryMotionModel(alpha1=0.05, alpha2=0.05, alpha3=0.02, alpha4=0.02)
    sensor_model = LikelihoodFieldModel(map_obj.data, sigma_hit=0.15)
    sensor_model.set_map_properties(map_obj.resolution, map_obj.origin)
    
    pf = AdaptiveMCL(
        min_particles=100,
        max_particles=1000,
        motion_model=motion_model,
        sensor_model=sensor_model
    )
    
    init_cov = np.diag([0.3, 0.3, 0.1])**2
    pf.initialize_particles(poses[0], init_cov)
    
    estimates = []
    num_steps = min(200, len(poses))
    
    start_time = time.time()
    for t in range(num_steps):
        if t > 0:
            pf.predict(odometry[t])
        pf.update(scans[t]['ranges'], scans[t]['angles'])
        pf.resample()
        
        est_pose, _ = pf.get_estimate()
        estimates.append(est_pose)
    
    elapsed = time.time() - start_time
    
    estimates = np.array(estimates)
    metrics = compute_ate(estimates, poses[:num_steps])
    metrics['time'] = elapsed
    metrics['hz'] = num_steps / elapsed
    
    return estimates, metrics


def run_ekf(scenario):
    """Extended Kalman Filter"""
    print("   Running EKF...")
    
    map_obj = scenario['map']
    poses = scenario['true_poses']
    odometry = scenario['noisy_odometry']
    scans = scenario['scans']
    
    sensor_model = LikelihoodFieldModel(map_obj.data, sigma_hit=0.15)
    sensor_model.set_map_properties(map_obj.resolution, map_obj.origin)
    
    init_cov = np.diag([0.3, 0.3, 0.1])**2
    motion_noise = np.diag([0.05, 0.05, 0.02])**2
    
    ekf = EKFLocalizer(poses[0], init_cov, motion_noise, sensor_noise=0.15)
    
    estimates = []
    num_steps = min(200, len(poses))
    
    start_time = time.time()
    for t in range(num_steps):
        if t > 0:
            ekf.predict(odometry[t])
        ekf.update(scans[t]['ranges'], scans[t]['angles'], sensor_model)
        
        est_pose, _ = ekf.get_estimate()
        estimates.append(est_pose)
    
    elapsed = time.time() - start_time
    
    estimates = np.array(estimates)
    metrics = compute_ate(estimates, poses[:num_steps])
    metrics['time'] = elapsed
    metrics['hz'] = num_steps / elapsed
    
    return estimates, metrics


def run_histogram_filter(scenario):
    """Grid-based Histogram Filter"""
    print("   Running Histogram Filter...")
    
    map_obj = scenario['map']
    poses = scenario['true_poses']
    odometry = scenario['noisy_odometry']
    scans = scenario['scans']
    
    sensor_model = LikelihoodFieldModel(map_obj.data, sigma_hit=0.15)
    sensor_model.set_map_properties(map_obj.resolution, map_obj.origin)
    
    hf = HistogramFilter(map_obj, resolution=0.3)
    
    estimates = []
    num_steps = min(200, len(poses))
    
    start_time = time.time()
    for t in range(num_steps):
        if t > 0:
            hf.predict(odometry[t])
        
        if t % 5 == 0:  # Update less frequently (computational cost)
            hf.update(scans[t]['ranges'], scans[t]['angles'], sensor_model)
            
        est_pose, _ = hf.get_estimate()
        estimates.append(est_pose)
    
    elapsed = time.time() - start_time
    
    estimates = np.array(estimates)
    metrics = compute_ate(estimates, poses[:num_steps])
    metrics['time'] = elapsed
    metrics['hz'] = num_steps / elapsed
    
    return estimates, metrics


def run_maapl(scenario, num_particles=500):
    """MAAPL: Memory-Augmented Attention Particle Localization"""
    print("   Running MAAPL (Ours)...")
    
    map_obj = scenario['map']
    poses = scenario['true_poses']
    odometry = scenario['noisy_odometry']
    scans = scenario['scans']
    
    # Build anchor bank
    anchor_bank = AnchorBank(descriptor_dim=36)
    descriptor_extractor = ScanDescriptor(num_bins=36)
    
    for t in range(0, len(poses), 30):
        desc = descriptor_extractor.extract(scans[t]['ranges'], scans[t]['angles'])
        anchor_bank.add_anchor(poses[t], desc)
    
    motion_model = OdometryMotionModel(alpha1=0.05, alpha2=0.05, alpha3=0.02, alpha4=0.02)
    sensor_model = LikelihoodFieldModel(map_obj.data, sigma_hit=0.15)
    sensor_model.set_map_properties(map_obj.resolution, map_obj.origin)
    
    pf = ParticleFilter(
        num_particles=num_particles,
        motion_model=motion_model,
        sensor_model=sensor_model,
        use_sinkhorn=True
    )
    
    init_cov = np.diag([0.3, 0.3, 0.1])**2
    pf.initialize_particles(poses[0], init_cov)
    
    estimates = []
    num_steps = min(200, len(poses))
    
    start_time = time.time()
    for t in range(num_steps):
        if t > 0:
            pf.predict(odometry[t])
        
        pf.update(scans[t]['ranges'], scans[t]['angles'])
        
        # Anchor injection
        if t % 5 == 0:
            query_desc = descriptor_extractor.extract(scans[t]['ranges'], scans[t]['angles'])
            matches = anchor_bank.retrieve_nearest(query_desc, k=1, distance_threshold=0.3)
            if matches:
                pf.inject_anchors([m[0]['pose'] for m in matches], injection_ratio=0.1)
        
        pf.resample()
        
        est_pose, _ = pf.get_estimate()
        estimates.append(est_pose)
    
    elapsed = time.time() - start_time
    
    estimates = np.array(estimates)
    metrics = compute_ate(estimates, poses[:num_steps])
    metrics['time'] = elapsed
    metrics['hz'] = num_steps / elapsed
    
    return estimates, metrics, anchor_bank


def main():
    print("\n" + "="*80)
    print("COMPREHENSIVE LOCALIZATION METHOD COMPARISON")
    print("="*80 + "\n")
    
    # Generate scenario
    print("1. Generating test environment...")
    scenario = generate_test_scenario(scenario_type='normal', map_type='corridor')
    
    map_obj = scenario['map']
    true_poses = scenario['true_poses']
    
    print(f"   ✓ Generated {len(true_poses)} poses")
    print(f"   ✓ Map: {map_obj.width}m x {map_obj.height}m corridor")
    
    # Run all methods
    print("\n2. Running all localization methods...")
    
    results = {}
    
    # Baseline MCL
    est_mcl, metrics_mcl = run_baseline_mcl(scenario)
    results['MCL (Baseline)'] = {'estimates': est_mcl, 'metrics': metrics_mcl}
    
    # Adaptive MCL
    est_amcl, metrics_amcl = run_amcl(scenario)
    results['AMCL'] = {'estimates': est_amcl, 'metrics': metrics_amcl}
    
    # EKF
    est_ekf, metrics_ekf = run_ekf(scenario)
    results['EKF'] = {'estimates': est_ekf, 'metrics': metrics_ekf}
    
    # Histogram Filter
    est_hist, metrics_hist = run_histogram_filter(scenario)
    results['Histogram Filter'] = {'estimates': est_hist, 'metrics': metrics_hist}
    
    # MAAPL (Ours)
    est_maapl, metrics_maapl, anchor_bank = run_maapl(scenario)
    results['MAAPL (Ours)'] = {'estimates': est_maapl, 'metrics': metrics_maapl}
    
    # Display results table
    print("\n" + "="*80)
    print("RESULTS COMPARISON")
    print("="*80)
    
    print(f"\n{'Method':<25} {'RMSE (m)':<12} {'Mean (m)':<12} {'Max (m)':<12} {'Hz':<10}")
    print("-" * 80)
    
    for method, data in results.items():
        m = data['metrics']
        print(f"{method:<25} {m['rmse']:<12.3f} {m['mean']:<12.3f} {m['max']:<12.3f} {m['hz']:<10.1f}")
    
    print("="*80)
    
    # Calculate improvements
    baseline_rmse = results['MCL (Baseline)']['metrics']['rmse']
    maapl_rmse = results['MAAPL (Ours)']['metrics']['rmse']
    improvement = (1 - maapl_rmse / baseline_rmse) * 100
    
    print(f"\n✓ MAAPL improves over baseline MCL by {improvement:.1f}%")
    
    # Rank methods
    sorted_methods = sorted(results.items(), key=lambda x: x[1]['metrics']['rmse'])
    print(f"✓ Best method: {sorted_methods[0][0]} (RMSE: {sorted_methods[0][1]['metrics']['rmse']:.3f}m)")
    
    print("\n3. Generating comparison visualizations...")
    
    # Create comprehensive comparison figure
    fig = plt.figure(figsize=(20, 12))
    
    # Subplot layout
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # Row 1: Trajectory plots for each method
    methods_to_plot = ['MCL (Baseline)', 'AMCL', 'MAAPL (Ours)']
    for idx, method in enumerate(methods_to_plot):
        ax = fig.add_subplot(gs[0, idx])
        
        est = results[method]['estimates']
        rmse = results[method]['metrics']['rmse']
        
        # Plot map
        ax.imshow(map_obj.data, cmap='gray_r', origin='lower',
                 extent=[0, map_obj.width, 0, map_obj.height], alpha=0.3)
        
        # Plot trajectories
        ax.plot(true_poses[:200, 0], true_poses[:200, 1], 'r-', linewidth=2, 
               label='Ground Truth', alpha=0.7)
        ax.plot(est[:, 0], est[:, 1], 'b--', linewidth=2, 
               label=f'Estimated (RMSE: {rmse:.2f}m)', alpha=0.7)
        
        ax.set_xlabel('X (m)', fontsize=10)
        ax.set_ylabel('Y (m)', fontsize=10)
        ax.set_title(method, fontsize=12, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, map_obj.width)
        ax.set_ylim(0, map_obj.height)
    
    # Row 2: Error comparison over time
    ax_error = fig.add_subplot(gs[1, :])
    
    for method, data in results.items():
        est = data['estimates']
        errors = np.linalg.norm(est[:, :2] - true_poses[:200, :2], axis=1)
        ax_error.plot(errors, linewidth=2, label=method, alpha=0.7)
    
    ax_error.set_xlabel('Time Step', fontsize=12)
    ax_error.set_ylabel('Position Error (m)', fontsize=12)
    ax_error.set_title('Localization Error Over Time', fontsize=14, fontweight='bold')
    ax_error.legend(fontsize=10)
    ax_error.grid(True, alpha=0.3)
    
    # Row 3: Bar charts for metrics
    ax_rmse = fig.add_subplot(gs[2, 0])
    methods = list(results.keys())
    rmses = [results[m]['metrics']['rmse'] for m in methods]
    colors = ['red', 'orange', 'blue', 'purple', 'green']
    
    bars = ax_rmse.bar(range(len(methods)), rmses, color=colors, alpha=0.7, edgecolor='black')
    ax_rmse.set_xticks(range(len(methods)))
    ax_rmse.set_xticklabels(methods, rotation=45, ha='right', fontsize=9)
    ax_rmse.set_ylabel('RMSE (m)', fontsize=11)
    ax_rmse.set_title('RMSE Comparison', fontsize=12, fontweight='bold')
    ax_rmse.grid(True, axis='y', alpha=0.3)
    
    # Highlight best
    best_idx = np.argmin(rmses)
    bars[best_idx].set_edgecolor('gold')
    bars[best_idx].set_linewidth(3)
    
    # Computation time
    ax_time = fig.add_subplot(gs[2, 1])
    hzs = [results[m]['metrics']['hz'] for m in methods]
    
    bars = ax_time.bar(range(len(methods)), hzs, color=colors, alpha=0.7, edgecolor='black')
    ax_time.set_xticks(range(len(methods)))
    ax_time.set_xticklabels(methods, rotation=45, ha='right', fontsize=9)
    ax_time.set_ylabel('Update Rate (Hz)', fontsize=11)
    ax_time.set_title('Computational Performance', fontsize=12, fontweight='bold')
    ax_time.grid(True, axis='y', alpha=0.3)
    
    # Max error
    ax_max = fig.add_subplot(gs[2, 2])
    maxs = [results[m]['metrics']['max'] for m in methods]
    
    bars = ax_max.bar(range(len(methods)), maxs, color=colors, alpha=0.7, edgecolor='black')
    ax_max.set_xticks(range(len(methods)))
    ax_max.set_xticklabels(methods, rotation=45, ha='right', fontsize=9)
    ax_max.set_ylabel('Max Error (m)', fontsize=11)
    ax_max.set_title('Maximum Error', fontsize=12, fontweight='bold')
    ax_max.grid(True, axis='y', alpha=0.3)
    
    plt.suptitle('Comprehensive Localization Method Comparison', 
                fontsize=16, fontweight='bold', y=0.98)
    
    plt.savefig('comprehensive_comparison.png', dpi=200, bbox_inches='tight')
    print("   ✓ Saved comprehensive_comparison.png")
    
    print("\n" + "="*80)
    print("EXPERIMENT COMPLETE!")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
