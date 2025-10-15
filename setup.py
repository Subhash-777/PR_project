from setuptools import setup, find_packages

setup(
    name="maapl",
    version="1.0.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy>=1.21.0",
        "scipy>=1.7.0",
        "matplotlib>=3.5.0",
        "torch>=2.0.0",
        "POT>=0.9.0",
        "scikit-learn>=1.0.0",
        "pyyaml>=6.0",
        "tqdm>=4.60.0",
    ],
    python_requires=">=3.8",
    author="Your Name",
    description="Memory-Augmented Attention Particle Localization",
)
