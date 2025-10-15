#!/usr/bin/env python3
"""
Quick demo comparing MAAPL with multiple baselines
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

from src.maapl import ParticleFilter, OdometryMotionModel, LikelihoodFieldModel, AnchorBank
from src.maapl.memory import ScanDescriptor
from src.maapl.baselines import EKFLocalizer, AdaptiveMCL
from src.maapl.utils import plot_trajectory
from evaluation.synthetic_data_gen import generate_test_scenario
from evaluation.metrics import compute_ate


def run_method(method_name, scenario, **kwargs):
    """Generic runner for any method"""
    map_obj = scenario['map']
    poses = scenario['true_poses']
    odometry = scenario['noisy_odometry']
    scans = scenario['scans']
    num_steps = min(200, len(poses))
    
    motion_model = OdometryMotionModel(alpha1=0.05, alpha2=0.05, alpha3=0.02, alpha4=0.02)
    sensor_model = LikelihoodFieldModel(map_obj.data, sigma_hit=0.15)
    sensor_model.set_map_properties(map_obj.resolution, map_obj.origin)
    
    if method_name == 'MCL':
        localizer = ParticleFilter(num_particles=500, motion_model=motion_model, 
                                   sensor_model=sensor_model, use_sinkhorn=False)
        init_cov = np.diag([0.3, 0.3, 0.1])**2
        localizer.initialize_particles(poses[0], init_cov)
        
    elif method_name == 'AMCL':
        localizer = AdaptiveMCL(min_particles=100, max_particles=1000,
                               motion_model=motion_model, sensor_model=sensor_model)
        init_cov = np.diag([0.3, 0.3, 0.1])**2
        localizer.initialize_particles(poses[0], init_cov)
        
    elif method_name == 'EKF':
        init_cov = np.diag([0.3, 0.3, 0.1])**2
        motion_noise = np.diag([0.05, 0.05, 0.02])**2
        localizer = EKFLocalizer(poses[0], init_cov, motion_noise, sensor_noise=0.15)
        
    elif method_name == 'MAAPL':
        # Build anchors
        anchor_bank = AnchorBank(descriptor_dim=36)
        descriptor_extractor = ScanDescriptor(num_bins=36)
        for t in range(0, len(poses), 30):
            desc = descriptor_extractor.extract(scans[t]['ranges'], scans[t]['angles'])
            anchor_bank.add_anchor(poses[t], desc)
        
        localizer = ParticleFilter(num_particles=500, motion_model=motion_model,
                                   sensor_model=sensor_model, use_sinkhorn=True)
        init_cov = np.diag([0.3, 0.3, 0.1])**2
        localizer.initialize_particles(poses[0], init_cov)
    
    # Run localization
    estimates = []
    for t in range(num_steps):
        if t > 0:
            localizer.predict(odometry[t])
        
        if method_name == 'EKF':
            localizer.update(scans[t]['ranges'], scans[t]['angles'], sensor_model)
        else:
            localizer.update(scans[t]['ranges'], scans[t]['angles'])
            
            if method_name == 'MAAPL' and t % 5 == 0:
                query_desc = descriptor_extractor.extract(scans[t]['ranges'], scans[t]['angles'])
                matches = anchor_bank.retrieve_nearest(query_desc, k=1, distance_threshold=0.3)
                if matches:
                    localizer.inject_anchors([m[0]['pose'] for m in matches], injection_ratio=0.1)
            
            if hasattr(localizer, 'resample'):
                localizer.resample()
        
        est_pose, _ = localizer.get_estimate()
        estimates.append(est_pose)
    
    estimates = np.array(estimates)
    metrics = compute_ate(estimates, poses[:num_steps])
    
    return estimates, metrics


def main():
    print("\n" + "="*70)
    print("MAAPL QUICK DEMO - Multi-Method Comparison")
    print("="*70 + "\n")
    
    print("1. Generating environment...")
    scenario = generate_test_scenario(scenario_type='normal', map_type='corridor')
    print("   ✓ Environment ready")
    
    print("\n2. Running comparisons...")
    methods = ['MCL', 'AMCL', 'EKF', 'MAAPL']
    results = {}
    
    for method in methods:
        print(f"   Running {method}...")
        est, metrics = run_method(method, scenario)
        results[method] = {'estimates': est, 'metrics': metrics}
    
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"{'Method':<15} {'RMSE (m)':<15} {'Mean (m)':<15} {'Improvement':<15}")
    print("-" * 70)
    
    baseline_rmse = results['MCL']['metrics']['rmse']
    for method in methods:
        m = results[method]['metrics']
        imp = ((1 - m['rmse']/baseline_rmse) * 100) if method != 'MCL' else 0
        print(f"{method:<15} {m['rmse']:<15.3f} {m['mean']:<15.3f} {imp:>13.1f}%")
    
    print("="*70 + "\n")
    
    print("3. Generating plot...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    for idx, method in enumerate(methods):
        ax = axes[idx // 2, idx % 2]
        plot_trajectory(scenario['true_poses'][:200], results[method]['estimates'],
                       scenario['map'], ax=ax)
        ax.set_title(f"{method} (RMSE: {results[method]['metrics']['rmse']:.2f}m)", 
                    fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('quick_comparison.png', dpi=200)
    print("   ✓ Saved quick_comparison.png\n")
    
    print("="*70)
    print("DONE!")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
