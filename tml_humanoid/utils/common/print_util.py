#!/usr/bin/env python3
"""
Colorful Print & Print dictionary as table

Author: @Zi-ang-Cao
Date: Jan 2025

Import:
    from tml_humanoid.utils.common.print_util import print_dict_as_table
    > python -m tml_humanoid.utils.common.print_util

    from termcolor import colored, cprint
    > cprint("Hello, World!", "green", attrs=["bold"]) 
"""

import os
import re
import time
import numpy as np
import random
from termcolor import colored, cprint

################ Print Dictionary as Table ################

# Function to colorize dictionary values
def colorize_value(value):
    if isinstance(value, int):
        return colored(value, "red", attrs=["bold"])  # Red for integers
    elif isinstance(value, float):
        return colored(f"{value:.3f}", "yellow")  # Yellow for floats
    elif isinstance(value, str):
        return colored(value, "green", attrs=["bold"])  # Green for strings
    elif isinstance(value, list):
        formatted_list = "[" + ", ".join([f"{v:.3f}" for v in value]) + "]"
        return colored(formatted_list, "blue")  # Blue for lists
    else:
        return colored(str(value), "white")  # Default to white

# Function to calculate the visible length of a string without ANSI codes
ansi_escape = re.compile(r'\x1B[@-_][0-?]*[ -/]*[@-~]')
def visible_len(s):
    return len(ansi_escape.sub('', s))

# Function to truncate strings to a maximum length
def truncate_str(s, max_len):
    clean_len = visible_len(s)
    if clean_len > max_len - 3:
        return ansi_escape.sub('', s)[:max_len - 3] + "..."
    return s

# Function to center text considering visible length only
def center_text(s, width):
    left_padding = (width - visible_len(s)) // 2
    right_padding = (width - visible_len(s)) - left_padding
    return ' ' * left_padding + s + ' ' * right_padding

# Function to print dictionary in a colorful ASCII table
def print_dict_as_table(data, key_max_len=20, value_max_len=30):
    os.system('clear')  # Clear terminal screen

    key_col_width = key_max_len + 2
    value_col_width = value_max_len + 2

    cprint(f"+{'-'*key_col_width}+{'-'*value_col_width}+", "white")
    cprint(f"|{center_text(colored('Key', 'white', attrs=['bold']), key_col_width)}"
           f"|{center_text(colored('Value', 'white', attrs=['bold']), value_col_width)}|", "white")
    cprint(f"+{'-'*key_col_width}+{'-'*value_col_width}+", "white")

    for key, value in data.items():
        colorized_value = colorize_value(value)
        key_str = truncate_str(str(key), key_max_len)
        value_str = truncate_str(str(colorized_value), value_max_len)

        print(f"|{center_text(colored(key_str, 'cyan', attrs=['bold']), key_col_width)}"
              f"|{center_text(value_str, value_col_width)}|")
        cprint(f"+{'-'*key_col_width}+{'-'*value_col_width}+", "white")

# Function to refresh the table dynamically
def refreshable_dict_display(data, key_max_len=20, value_max_len=30):
    print_dict_as_table(data, key_max_len, value_max_len)

# Test the function
if __name__ == "__main__":
    sample_data = {
        "name": "Alice",
        "age": 25,
        "balance": 1023.50123,
        "city": "Wonderland",
        "id": 1234,
        "grades": [89.9999, 92.4567, 87.12345],
        "additional_info": "This is some long text to test truncation of dictionary keys and values.",
    }

    # Adjust the key and value lengths as desired
    key_max_len = 20
    value_max_len = 30

    while True:
        refreshable_dict_display(sample_data, key_max_len, value_max_len)
        cprint("Hello, World!", "green", attrs=["bold"]) 
        time.sleep(1)
