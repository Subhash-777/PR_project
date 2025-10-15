# MAAPL: Memory-Augmented Attention Particle Localization

A novel particle filter localization system combining:
- Memory-based anchor keyframes for global recovery
- Attention-weighted particle updates
- Sinkhorn optimal transport resampling

## Installation

pip install -r requirements.txt
pip install -e .

text

## Quick Start

Run baseline comparison

python evaluation/run_experiments.py
View results

jupyter notebook notebooks/02_maapl_demo.ipynb

text

## Project Structure
- `src/maapl/core/`: Core particle filter implementation
- `src/maapl/memory/`: Anchor bank and descriptors
- `src/maapl/attention/`: Attention module
- `evaluation/`: Experiments and metrics
- `data/`: Maps and test trajectories