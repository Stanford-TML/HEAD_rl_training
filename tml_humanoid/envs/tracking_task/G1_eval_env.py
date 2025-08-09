#!/usr/bin/env python3
"""
The HumanoidTrackingTaskEvaluationEnv env for Mujoco Evaluation or Real Robot Experiment.

Author: @Zi-ang-Cao, @Ericcsr, @xupei0610
Date: Jan 2025
"""
import isaacgym
import torch
import numpy as np
from tml_humanoid.utils.transformations.isaac_related import (
    heading_zup,
    axang2quat,
    rotatepoint,
    quatconj,
    quatmultiply,
)
from tml_humanoid.envs.base.ICCGANHumanoid_env import (
    observe_iccgan,
)
from tml_humanoid.envs.tracking_task.G1_train_env import HumanoidTrackingTaskTrainingEnv


class ObsQueue:
    def __init__(self, max_size, stride=2):
        self.max_size = max_size * stride
        self.stride = stride
        self._queue = []

    def push(self, obs):
        if len(self._queue) == 0:
            self._queue = self._queue + [obs] * self.max_size
        elif len(self._queue) == self.max_size:
            self._queue.pop(0)
            self._queue.append(obs)

    def __getitem__(self, idx):
        return self._queue[idx * self.stride]

    def __len__(self):
        return len(self._queue // self.stride)


class HumanoidTrackingTaskEvaluationEnv(HumanoidTrackingTaskTrainingEnv):
    CAMERA_POS = 0, 4.5, 2.0
    ENABLE_GOAL_TIMER = True

    feet_link_names = ["left_ankle_roll_link", "right_ankle_roll_link"]

    def __init__(self, *args, **kwargs):
        # Obs Noise
        self.noise_level = kwargs.get("noise_level", 0.0)
        self.wrist_perturb_noise = kwargs.get("wrist_perturb_noise", 0.0)
        # real target
        self.real_target = None
        self.obs_horizon = kwargs.get("obs_horizon", 1)
        self.obs_queue = ObsQueue(max_size=self.obs_horizon)
        self.force_motion = False
        super().__init__(*args, **kwargs)

    def force_init_state(self, motion_ids, motion_times):
        self.forced_motion_id = motion_ids
        self.forced_motion_time = motion_times
        self.force_motion = True

    def init_state(self, env_ids):
        if self.force_motion == False:
            motion_ids, motion_times, _ = self.ref_motion.sample(
                len(env_ids), truncate_time=1.0
            )
        else:
            motion_ids, motion_times = self.forced_motion_id, self.forced_motion_time
        # if not self.training or not self.random_init:
        #     motion_times[:] = 0
        ref_link_tensor, ref_joint_tensor = self.ref_motion.state(
            motion_ids, motion_times
        )
        self._reset_goal(env_ids, motion_ids, motion_times)
        # the reference motion space is the character's current space
        # no need to convert coordinate system
        self.tracking_root_pos_offset0[env_ids] = 0
        self.tracking_root_pos_offset1[env_ids] = 0
        self.tracking_root_orient_offset[env_ids, :, :3] = 0
        self.tracking_root_orient_offset[env_ids, :, 3] = 1
        self.feet_air_time[env_ids] = 0.0
        self.last_contacts[env_ids] = False
        return ref_link_tensor[:, self.root_links], ref_link_tensor, ref_joint_tensor

    def set_real_target(self, real_target, state_hist=None):
        self.real_target = real_target
        self.received_state_hist = state_hist

    def get_api_state(self):
        q = self.joint_pos.detach().cpu().numpy()[0]
        # dq = self.joint_vel.detach().cpu().numpy()[0]
        root_pose = np.hstack(
            [
                self.root_pos.detach().cpu().numpy(),
                self.root_orient.detach().cpu().numpy(),
            ]
        )[0]
        # root_vel = np.hstack([self.root_lin_vel.detach().cpu().numpy(),self.root_ang_vel.detach().cpu().numpy()])[0]
        return q, root_pose

    def observe(self, env_ids=None):
        self.ob_seq_lens = (
            self.lifetime + 1
        )  # (self.lifetime+1).clip(max=self.state_hist.size(0)-1)
        n_envs = len(self.envs)
        if env_ids is None or len(env_ids) == n_envs:
            self.state_hist[:-1] = self.state_hist[1:].clone()
            self.state_hist[-1] = self.char_link_tensor.view(n_envs, -1)
            env_ids = None
        else:
            n_envs = len(env_ids)
            self.state_hist[:-1, env_ids] = self.state_hist[1:, env_ids].clone()
            self.state_hist[-1, env_ids] = self.char_link_tensor[env_ids].view(
                n_envs, -1
            )
        if self.real_target is None:
            return self._observe(env_ids)
        else:
            return self._observe_real(
                self.real_target, state_hist=self.received_state_hist
            )

    # TODO: Should add orientation in new target
    def _observe_real(self, real_target, state_hist=None):
        """
        real_target: [1, 3, 7]
        """
        if state_hist is not None:  # override state history for real robot experiment
            self.state_hist[-1] = state_hist.clone()
        link_tensor = self.link_tensor
        n_envs = link_tensor.size(0)
        self.obs_queue.push(
            real_target
        )  # If self.obs_track_quat, real target has orientation
        tracking_target = []
        if self.obs_tracking_quat:
            tracking_orientation = []
        for i in range(self.obs_horizon):
            tracking_target_ = self.obs_queue[i].clone()  # Must clone or BUG.
            tracking_target_ = tracking_target_[..., :3]
            if self.obs_tracking_quat:
                tracking_orientation_ = self.obs_queue[i][..., 3:7]
                tracking_orientation.append(tracking_orientation_)
            tracking_target.append(tracking_target_)
        self.motion_tracking_times += self.step_time
        self._immediate_single_frame_tracking_target = tracking_target[
            0
        ]  # actual tracking target for compute reward
        if self.obs_tracking_quat:
            self._immediate_single_frame_tracking_orientation = tracking_orientation[0]
        ob = observe_iccgan(
            self.state_hist[-self.ob_horizon :],
            self.ob_seq_lens,
            self.key_links,
            self.parent_link,
            include_velocity=self.obs_vel,
        )
        if state_hist is not None:
            sh = self.state_hist.view(self.ob_horizon + 1, n_envs, -1, 13)
            orient = sh[-1, :, :1, 3:7]
            origin = sh[-1, :, :1, :3].clone()
        else:
            orient = link_tensor[..., :1, 3:7]
            origin = link_tensor[:, :1, :3].clone()
        origin[..., 2] = 0
        heading = heading_zup(orient)

        orient_inv = axang2quat(self.up_dir_tensor[: link_tensor.size(0)], -heading)
        p = rotatepoint(orient_inv, torch.cat(tracking_target, dim=1) - origin)
        if self.obs_tracking_quat:
            q_dists = []
            for i in range(self.obs_horizon):
                r = quatmultiply(orient_inv, tracking_orientation[i])
                dq = quatmultiply(
                    link_tensor[:, self.pos_tracking_links, 3:7], quatconj(r)
                )
                q_dists.append(dq)
            q_dist = torch.cat(q_dists, dim=1)
        dist = p.square().sum(-1, keepdim=True).sqrt_()
        p = torch.where(dist > 5, p / dist * 5, p)
        if self.obs_tracking_quat:
            return torch.cat(
                (ob.flatten(start_dim=1), p.view(n_envs, -1), q_dist.view(n_envs, -1)),
                -1,
            )
        else:
            return torch.cat((ob.flatten(start_dim=1), p.view(n_envs, -1)), -1)

    def process_real_observation(self, target, state_hist):
        self.state_hist[:-1] = self.state_hist[1:].clone()
        self.ob_seq_lens += 1
        obs = self._observe_real(target, state_hist)
        return obs, self.ob_seq_lens
