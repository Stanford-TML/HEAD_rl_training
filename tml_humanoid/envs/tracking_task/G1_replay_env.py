#!/usr/bin/env python3
"""
The HumanoidTrackingTaskReplayEnv env for dataset preview or replay.

Author: @Zi-ang-Cao, @Ericcsr, @xupei0610
Date: Feb 2025

Note: 
1. You may want to adjust self.pos_tracking_links to the links you want to track for visualization purpose!
"""
from isaacgym import gymtorch
from isaacgym.torch_utils import torch_rand_float
import torch
import numpy as np

from tml_humanoid.utils.transformations.isaac_related import (
    heading_zup,
    axang2quat,
    rotatepoint,
    quatconj,
    quatmultiply,
    quat2axang,
)
from tml_humanoid.envs.base.ICCGANHumanoid_env import (
    observe_iccgan,
    ICCGANHumanoid,
)
from tml_humanoid.utils.ref_motion.amass_ref_motion import ReferenceMotion


class HumanoidTrackingTaskReplayEnv(ICCGANHumanoid):
    OB_HORIZON = 1
    CAMERA_POS = 0, 4.5, 2.0

    def __init__(self, *args, **kwargs):
        # considering the feet tracking
        self.enable_feet_related_tracking = kwargs.get(
            "enable_feet_related_tracking", False
        )
        self.feet_track_activation_z_threshold = kwargs.get("feet_track_activation_z_threshold", 0.1)
        self.feet_standing_z_threshold = kwargs.get("feet_standing_z_threshold", 0.1)

        self.pos_tracking_links = [18, 26, 34, 5, 12]
        if not self.enable_feet_related_tracking:
            self.pos_tracking_links = self.pos_tracking_links[:-2]
            self.pos_tracking_links = [i - 2 for i in self.pos_tracking_links]
        
        self.controllable = True
        self.n_dof = kwargs.get("n_dof", 27)
        if not self.controllable:
            if len(args) > 4:
                args = [_ for _ in args]
                args[4] = "free"
            else:
                kwargs["control_mode"] = "free"
        self.cnt = 0   # key motions can be 20, 29, ...
        self.saved_motions = []
        super().__init__(*args, **kwargs)

    def reward(self):
        return torch.zeros((len(self.envs), 1), device=self.device)

    def termination_check(self):
        return torch.from_numpy(self.finished).type(torch.bool).to(self.device)

    def create_envs(self, n):
        return super()._create_envs(
            n, asset_options=dict(fix_base_link=True, disable_gravity=True)
        )

    def reset(self):
        super().reset()
        self.motion_ids = (
            torch.zeros(len(self.envs), dtype=torch.int32, device=self.device)
            + self.cnt
        )
        self.motion_times = (
            torch.zeros(len(self.envs), dtype=torch.float32, device=self.device)
            - self.step_time
        )

    def _replay_motion_from_dataset(self):
        """
        Replay the motion from dataset.
        """
        env_ids = torch.arange(len(self.envs), dtype=torch.int64)
        ref_root_tensor, ref_link_tensor, ref_joint_tensor = self.init_state(env_ids)

        # remove velocity
        ref_root_tensor[..., 7:12] = 0
        ref_joint_tensor[..., 1] = 0
        ref_link_tensor[..., 7:12] = 0

        self.root_tensor[env_ids] = ref_root_tensor
        self.joint_tensor[env_ids] = ref_joint_tensor
        self.link_tensor[env_ids] = ref_link_tensor

        self.gym.set_actor_root_state_tensor(
            self.sim, gymtorch.unwrap_tensor(self.root_tensor)
        )
        self.gym.set_dof_state_tensor(
            self.sim,
            gymtorch.unwrap_tensor(
                self.joint_tensor.view(self.joint_tensor.size(0), -1)
            ),
        )

    def _apply_actions(self, actions):
        """
        In this replay env, the _apply_actions function will not use the input actions, but replay the motion from dataset.
        """
        self._replay_motion_from_dataset()

    def reset_done(self):
        obs, info = super().reset_done()
        if self.done[0]:
            self.motion_ids = (
                torch.zeros(len(self.envs), dtype=torch.int32, device=self.device)
                + self.cnt
            )
            print("traj:", self.cnt)
            if self.cnt != 0:
                x = input("s to save c to continue")
                if x == "s":
                    self.saved_motions.append(self.cnt - 1)
                    print("saved motion:", self.saved_motions)
            self.cnt += 1
            self.motion_times = (
                torch.zeros(len(self.envs), dtype=torch.float32, device=self.device)
                - self.step_time
            )
            self.finished = torch.zeros(
                len(self.envs), dtype=torch.bool, device=self.device
            )
        return obs, info

    def step(self, actions):
        """
        In this replay env, the step function will call self._apply_actions() under the hook.
        And as this self._apply_actions() does not use the input actions, any input with right action_dim will be accepts and leads to the same motion -- replay the motion from dataset.
        """
        obs, rews, dones, info = super().step(actions)
        self.done = torch.from_numpy(self.finished).to(self.device)
        return obs, rews, self.finished, info

    def init_state(self, env_ids):
        self.motion_times[env_ids] += self.step_time
        self.motion_times[env_ids].clip_(min=0)
        motion_ids = self.motion_ids[env_ids].cpu().numpy()
        motion_times = self.motion_times[env_ids].cpu().numpy()
        self.finished = motion_times > self.ref_motion.motion_length[motion_ids]
        motion_times[self.finished] = 0
        self.motion_times = torch.from_numpy(motion_times).to(self.device)
        ref_link_tensor, ref_joint_tensor = self.ref_motion.state(
            motion_ids, motion_times
        )
        self.ref_link_tensor = ref_link_tensor
        return ref_link_tensor[:, self.root_links], ref_link_tensor, ref_joint_tensor

    def update_viewer(self):
        super().update_viewer()

        self.tracking_target = self.link_tensor[:, self.pos_tracking_links, :3]

        target = self.tracking_target.cpu().numpy()

        phi = np.linspace(0, 2 * np.pi, 20)
        theta = np.linspace(0, np.pi, 10)
        sin_phi = np.sin(phi)
        cos_phi = np.cos(phi)
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)
        dx = 0.05 * (sin_phi[:, None] * cos_theta[None, :])
        dy = 0.05 * (sin_phi[:, None] * sin_theta[None, :])
        dz = 0.05 * cos_phi
        dx.shape = (-1,)
        dy.shape = (-1,)
        n_lines = len(dx)

        for e, pp in zip(self.envs, target):
            for p in pp:
                l = np.stack(
                    [
                        np.stack(
                            (
                                p[0],
                                p[1],
                                p[2],
                                p[0] + x,
                                p[1] + y,
                                p[2] + dz[i % len(dz)],
                            )
                        )
                        for i, (x, y) in enumerate(zip(dx, dy))
                    ]
                )

                # Based on the mode, change the color of the target tracking signal
                if self.enable_feet_related_tracking:
                    color = (
                        [0.0, 0.0, 1.0]
                        if p[2] < self.feet_track_activation_z_threshold
                        else [1.0, 0.0, 0.0]
                    )
                    for point in target[0, -2:]:
                        if point[2] > self.feet_standing_z_threshold:
                            print(f"Feet floating with z: {point[2]} | with {point[2]-self.feet_standing_z_threshold}")
                else:
                    color = [1.0, 0.0, 0.0]

                self.gym.add_lines(
                    self.viewer,
                    e,
                    n_lines,
                    np.float32(l),
                    np.float32([color for _ in range(n_lines)]),
                )
