import os
import psutil
import shutil
import json
import time
from pathlib import Path
import argparse

import torch
import ctypes, ctypes.util
import gc
import pynvml

def get_curr_process_gpu_memory(silent=False):
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        cached = torch.cuda.memory_reserved() / 1024**3      # GB
        if not silent:
            print(f"Triggering cleanup at {allocated:.1f}GB/{cached:.1f}GB used")

        return allocated, cached
    return 0, 0

def malloc_trim(small_buffer_size=0):
    """
    Call malloc_trim to release free memory back to the system.
    Refer to https://stackoverflow.com/questions/51938963/python-memory-not-being-released-on-linux for more details.
    """
    ctypes.CDLL(ctypes.util.find_library('c')).malloc_trim(small_buffer_size) 

def cleanup_memory():
    # GPU memory cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # CPU memory cleanup
    gc.collect()
    malloc_trim()

def check_if_need_to_cleanup(gpu_threshold=10, silent=False, device_id=0):
    if torch.cuda.is_available():
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)

        used_memory = mem_info.used / 1024 ** 3
        total_memory = mem_info.total / 1024 ** 3   
        if not silent:
            print(f"[Whole Machine] Memory usage: {used_memory:.2f} GB / {total_memory:.2f} GB")
            print(f"[Whole Machine] GPU Utilization: {utilization.gpu}%")
        whether_to_clean = False
        if (used_memory) > gpu_threshold:
            whether_to_clean = True
        pynvml.nvmlShutdown()
        return whether_to_clean
    return False


def save_config_to_json(source_config, save_folder, description=""):
    def serialize_value(v):
        """Convert non-serializable objects to JSON-friendly formats."""
        if isinstance(v, Path):
            return str(v)
        elif isinstance(v, (set, tuple)):
            return list(v)
        elif isinstance(v, argparse.Namespace):  # Convert Namespace to dict
            return vars(v)
        elif isinstance(v, (int, float, str, bool, list, dict, type(None))):
            return v
        else:
            return str(v)  # Convert unknown types to string

    config_dict = {k: serialize_value(v) for k, v in source_config.__dict__.items() if not k.startswith("__")} # Ensure all values are serializable
    # Save as JSON
    config_path = os.path.join(save_folder, f"{description}_{time.time()}.json")
    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=4)


def filtered_copy_folder(source_folder, target_folder):
    """
    Recursively copy the structure from source_folder into target_folder,
    copying only files that end with .py, .xml, or .urdf.
    """
    # Get absolute paths
    source_path = os.path.abspath(source_folder)
    target_path = os.path.abspath(target_folder)

    # A helper to check file extensions
    def file_filter(file_name):
        # Include only .py, .xml, and .urdf (case-sensitive)
        return file_name.endswith(('.py', '.xml', '.urdf'))

    # Walk the source directory tree
    for root, dirs, files in os.walk(source_path):
        # Figure out the relative path (subpath) from source_folder
        rel_path = os.path.relpath(root, source_path)
        # Construct the corresponding path in the target
        dest_dir = os.path.join(target_path, rel_path)
        # Create that directory in the target if needed
        os.makedirs(dest_dir, exist_ok=True)

        # Copy all matching files
        for f in files:
            if file_filter(f):
                src_file  = os.path.join(root, f)
                dest_file = os.path.join(dest_dir, f)
                shutil.copy2(src_file, dest_file)

    print(f"Filtered copy from {source_path} --> {target_path} completed.")

def is_last_process():
    """
    Check if the current process is the last process with a command line starting with target_cmd.

    Args:
    - target_cmd (str): The command line to search for.

    Returns:
    - bool: True if the current process is the last one with the specified command line, False otherwise.
    """
    # Get the current process ID
    target_cmd = "python -m tml_humanoid.real_execute.real_eval_mp"
    current_pid = os.getpid()

    # Find all processes that match the target command
    matching_processes = []
    for proc in psutil.process_iter(['pid', 'cmdline']):
        try:
            cmdline = " ".join(proc.info['cmdline'])
            if cmdline.startswith(target_cmd):
                matching_processes.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass

    # Check if current process is the last one
    print(f"Currently {len(matching_processes)} processes are running.")
    is_last = (len(matching_processes) == 1 and matching_processes[0].pid == current_pid)
    return is_last