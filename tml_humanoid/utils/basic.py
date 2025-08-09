#!/usr/bin/env python3
"""
Common utility functions

Author: @Zi-ang-Cao
Date: July 2024

[1] Wrap angle to [wrap_angle-pi, wrap_angle+pi] (wrap_angle=0.0 by default)
[2] Color print in terminal (color_print, bcolors)
"""

import numpy as np
import os
import re
import cv2


# ====== [1] Wrap angle to [wrap_angle-pi, wrap_angle+pi] (wrap_angle=0.0 by default) ======
def wrap_angle(x, ref=0.0):  # wrap to range [-pi, pi]
    x = np.array(x)
    return ref + np.mod(x - ref + np.pi, np.pi * 2) - np.pi


# ====== [2] Color print in terminal (color_print, bcolors) ======
class bcolors:
    HEADER = "\033[95m"
    OKBLUE = "\033[94m"
    OKCYAN = "\033[96m"
    OKGREEN = "\033[92m"
    WARNING = "\033[93m"
    FAIL = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"


def color_print(msg, color=bcolors.OKGREEN):
    print(f"{color}{msg}{bcolors.ENDC}")


def save_mp4(array_list, output_path, fps=30):
    """
    Save a list of HWC shaped numpy arrays into an MP4 video.

    Parameters:
        array_list (list of np.ndarray): List of HWC shaped numpy arrays.
        output_path (str): Path to save the MP4 video.
        fps (int): Frames per second of the output video.
    """
    if not array_list:
        raise ValueError("The array list is empty.")

    # Get the shape of the first frame
    height, width, channels = array_list[0].shape

    # Initialize the video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # Codec for .mp4
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for frame in array_list:
        # Ensure each frame is the same shape
        if frame.shape != (height, width, channels):
            raise ValueError("All frames must have the same shape.")
        video_writer.write(frame.astype(np.uint8))

    # Release the video writer
    video_writer.release()
    print(f"Video saved to {output_path}")
