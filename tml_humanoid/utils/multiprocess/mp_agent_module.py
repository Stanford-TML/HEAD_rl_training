#!/usr/bin/env python3
"""
Multi-process agent module for the tml_humanoid environment.

Includes:
- MoCapMPAgent
- RealMPAgent

Authors: @Zi-ang-Cao
Date: Aug 2024
"""
# Python
from termcolor import cprint

# SHM + Network communication
from tml_humanoid.utils.multiprocess.shared_memory import register_SHM

# MoCapMPAgent
from tml_humanoid.utils.mocap.mocap_agent import MocapAgent


class MoCapMPAgent(object):
    def __init__(self, rigid_body_name="G1", shm_topic_name="base_mocap_pose"):
        # Get base name
        self.rigid_body_name = rigid_body_name

        self.shm_topic_name = shm_topic_name

        self._init_SHM_to_local()

        self.mocap_agent = MocapAgent(
            focus_bot_name=self.rigid_body_name,
            shared_memory=self.rigid_body_mocap_pose,
            shared_memory_shm=self.rigid_body_mocap_pose_shm,
            optimize_for_single_robot=True,
        )

        cprint(f"For {self.rigid_body_name}, rigid_body_mocap_pose={self.rigid_body_mocap_pose};\n[MoCapMPAgent] init done;\n", "cyan", attrs=["bold"])

    def _init_SHM_to_local(self):
        self.rigid_body_mocap_pose_shm, self.rigid_body_mocap_pose = register_SHM(
            self.shm_topic_name
        )  # x, y, theta(radians from -pi to pi)
        pass
