from copy import deepcopy
import os
import sys
import cv2
import time
import hydra
import torch
import pybullet
import logging
import atexit
import numpy as np
from tqdm import tqdm
from threading import Thread
from collections import deque
from multiprocessing import shared_memory, Process, Lock
from multiprocessing.shared_memory import SharedMemory as SM
from multiprocessing.connection import Client
from omegaconf import OmegaConf

import omegaconf
import getpass as gt
import pprint

from tml_humanoid.utils.common.os_util import HUMANOID_HOME_DIR


def get_real_eval_info_from_cfg(cfg, disable_logging=False):
    pc_offset = cfg.task_info.get("pc_offset", np.zeros((1, 3)))
    if np.all(pc_offset == np.zeros((1, 3))):
        use_pc_offset = False
    else:
        use_pc_offset = True     # (x, y, z)

    obs_offset = cfg.task_info.get("obs_offset", np.zeros((1, 3)))
    if np.all(obs_offset == np.zeros((1, 3))):
        use_obs_offset = False
    else:
        use_obs_offset = True   # (x, y, theta)

    consider_obs_latency_in_eval = cfg.task_info.get("consider_obs_latency_in_eval", False)

    pc_num_points = cfg.data.dataset.pc_num_points
    state_dim = cfg.env.obs_eef_dim
    num_robot = cfg.env.num_eef
    ac_dof = cfg.env.ac_dof
    obs_horizon = cfg.model.obs_horizon
    pred_horizon = cfg.model.pred_horizon
    ac_horizon = cfg.model.ac_horizon


    info_dict = dict(
        disable_logging=disable_logging,
        
        use_pc_offset=use_pc_offset,
        pc_offset=pc_offset,
        use_obs_offset=use_obs_offset,
        obs_offset=obs_offset,

        freq=cfg.task_info.freq,

        num_robot=num_robot,
        ac_dof=ac_dof,
        obs_horizon=obs_horizon,
        pred_horizon=pred_horizon,
        ac_horizon=ac_horizon,

        consider_obs_latency_in_eval=consider_obs_latency_in_eval,

        pc_num_points=pc_num_points,
        task_name=cfg.task_info.task_name,
        cam_ids=cfg.task_info.cam_ids,
        zed_calib_dir=cfg.task_info.zed_calib_dir,
        prompt_lists={k: v for k, v in cfg.env.args.prompt_lists.items()},
        log_dir=HUMANOID_HOME_DIR,
        
        SHM_TOPIC_LIST = [
            "log_dir",
            "record_flag",
            "get_bed_corner_flag",
            "pc_processor_should_reset",
            "obs_state",
            "obs_pc",
            "obs_pc_bg",
            "policy_acs",
            "policy_ac_ref_state",
            "policy_obs_time",
            "acs_ready_time",
            "policy_obs_latency",
        ],
        shm=dict(
            # Log directory
            log_dir=dict(
                shape=(256,),
                dtype=np.uint8
            ),

            # Boolean flags
            record_flag=dict(
                shape=(1,),
                dtype=bool,
            ),
            get_bed_corner_flag=dict(
                shape=(1,),
                dtype=bool,
            ),
            pc_processor_should_reset=dict(
                shape=(1,),
                dtype=bool,
            ),

            # Observation
            obs_state=dict(
                shape=(num_robot, state_dim),
                dtype=np.float32,
            ),
            obs_pc=dict(
                shape=(pc_num_points, 3),
                dtype=np.float32,
            ),
            obs_pc_bg=dict(
                shape=(pc_num_points * 2, 3),
                dtype=np.float32,
            ),

            # Action
            policy_acs=dict(
                shape=(pred_horizon, num_robot, ac_dof),
                dtype=np.float32,
            ),
            policy_ac_ref_state=dict(
                shape=(num_robot, state_dim),
                dtype=np.float32,
            ),

            # TIMESTEP
            policy_obs_time=dict(
                shape=(1,),
                dtype=np.float64,   # time must be float64
            ),
            acs_ready_time=dict(
                shape=(1,),
                dtype=np.float64,
            ),
            policy_obs_latency=dict(
                shape=(1,),
                dtype=np.float64,
            ),
        )
    )

    # When print info_dict, I want each key-value pair to be printed in a new line
    info_dict_str = pprint.pformat(info_dict, indent=4)
    print(f"[Debug] info_dict = {info_dict_str}")
    # input("Press Enter to continue ...")
    time.sleep(1)

    return info_dict

