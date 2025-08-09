#!/usr/bin/env python3
"""
Pytorch utility functions for memory management.

Author: @Zi-ang-Cao
Date: Aug 2024

"""

import os
import torch
import GPUtil
import time

def reset_cuda_memory():
    """Function to reset CUDA memory."""
    torch.cuda.empty_cache()
    torch.cuda.reset_max_memory_allocated()
    torch.cuda.reset_max_memory_cached()

def get_cuda_memory_usage():
    """Function to get current CUDA memory usage."""
    gpu = GPUtil.getGPUs()[0]
    return gpu.memoryUsed / 1024  # Convert to GB

def get_max_gpu_memory():
    """Function to get the maximum GPU memory size."""
    gpu = GPUtil.getGPUs()[0]
    return gpu.memoryTotal / 1024  # Convert to GB

def whether_to_reset_based_on_gpu_usage(cuda_memory_threshold=0.9):
    """Function to determine whether to reset CUDA memory."""
    if get_cuda_memory_usage() > cuda_memory_threshold * get_max_gpu_memory():
        return True
    else:
        return False
    