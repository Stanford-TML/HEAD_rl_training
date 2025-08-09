#!/usr/bin/env python3
"""

# Install tml_humanoid:
pip install -e .
"""

from setuptools import setup, find_packages

setup(
    name="tml_humanoid",
    version="0.1.0",
    description="A versatile package for different machine setups",
    author="Zi-ang Cao",
    author_email="ziangcao@stanford.edu",
    url="https://github.com/Zi-ang-Cao/mobi-dex",
    packages=find_packages(),
    install_requires=[
        # Add common dependencies here
        "click",
        "matplotlib",
        "tqdm",
        "ipykernel",
        "mujoco>=3.2.0",
        "pyserial",
        "loop_rate_limiters",
        "h5py",
        "termcolor",
        "redis",
        "pynput",
        "joblib",
        "logbook",
        "tensorboard",
        "black",
        "gpustat",
    ],
)
