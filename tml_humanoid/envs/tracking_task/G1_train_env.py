#!/usr/bin/env python3
"""
The HumanoidTrackingTaskTrainingEnv env for RL training 

Author: @Zi-ang-Cao, @Ericcsr, @xupei0610
Date: Jan 2025
"""

from isaacgym import gymtorch
import torch
import numpy as np

from tml_humanoid.utils.transformations.isaac_related import (
    heading_zup,
    axang2quat,
    rotatepoint,
    quatconj,
    quatmultiply,
    quat2axang,
    extract_z_axis_from_quats,
    z_direction_loss,
    torch_rand_float
)
from tml_humanoid.envs.base.ICCGANHumanoid_env import (
    observe_iccgan,
    ICCGANHumanoid,
)
from tml_humanoid.utils.ref_motion.amass_ref_motion import ReferenceMotion

G1_INDEX_MIRROR = [6,7,8,9,10,11,
                   0,1,2,3,4,5,
                   12,
                   20,21,22,23,24,25,26,
                   13,14,15,16,17,18,19]

class HumanoidTrackingTaskTrainingEnv(ICCGANHumanoid):
    CAMERA_POS = 0, 4.5, 2.0
    ENABLE_GOAL_TIMER = True

    feet_link_names = ["left_ankle_roll_link", "right_ankle_roll_link"]

    def __init__(self, *args, **kwargs):
        self.test1 = kwargs["test1"] if "test1" in kwargs else False
        self.test2 = kwargs["test2"] if "test2" in kwargs else False

        # perturbation and domain randomization related
        self.max_push_vel = kwargs.get("max_push_vel", 0)
        self.push_interval = kwargs.get("push_interval", 200)
        self.obs_tracking_quat = kwargs.get("obs_tracking_quat", False)

        self.random_init = kwargs.get("random_init", False)
        self.loop_motion = kwargs.get("loop_motion", False)
        self.rew_weights = kwargs.get("reward_weights", None)
        self.noise_level = kwargs.get("noise_level", 0.0)
        self.eef_idx = kwargs.get("eef_index", None)
        self.eef_mass_range = kwargs.get("eef_mass_range", None)
        self.wrist_perturb_noise = kwargs.get("wrist_perturb_noise", 0.0)
        self.actor_obs_index = kwargs.get("actor_obs_index", None)
        self.tracking_exp = kwargs.get("tracking_exp", -5.0)
        self.pos_tracking_weights = kwargs["pos_tracking_weights"]
        self.reg_joints = kwargs["reg_joints"]
        self.reg_q = torch.tensor(kwargs["reg_q"])
        # EEF perturbation related
        self.push_eef_interval = kwargs.get("push_eef_interval", 200)   # 45
        self.max_eef_push_force = kwargs.get("max_eef_push_force", 0)   # 20
        self.eef_gravity_perturba_interval = kwargs.get("eef_gravity_perturba_interval", 200)    # 25
        self.eef_gravity_perturba_duration = kwargs.get("eef_gravity_perturba_duration", 0)    # 25
        self.eef_gravity_expected_mass = kwargs.get("eef_gravity_expected_mass", 0) # 1
        self.eef_gravity_variance_mass = kwargs.get("eef_gravity_variance_mass", 0)  # 3
        self.local_obs = kwargs.get("local_obs", False)
        self.use_dq = kwargs.get("use_dq", False)
        self.vel_noise = kwargs.get("vel_noise", 1.0)
        self.omega_noise = kwargs.get("omega_noise", 0.1)
        self.obs_omega_scale = kwargs.get("obs_omega_scale", 0.25)
        self.use_omega = kwargs.get("use_omega", False)
        self.tracking_hands = kwargs.get("track_hands", True)
        self.obs_vel_scale = kwargs.get("obs_vel_scale", 0.05)
        self.obs_frame_skip = kwargs.get("obs_frame_skip", 2)
        self.action_noise = kwargs.get("action_noise", 0.0)
        self.w_hand_interval = kwargs.get("w_hand_interval", 100)
        self.wo_hand_interval = kwargs.get("wo_hand_interval", 0)
        self.orn_weight = kwargs.get("orn_weight", 2.0)
        assert all([_ >= 0 for _ in self.pos_tracking_weights.values()])

        # considering the feet tracking
        self.feet_track_activation_z_threshold = kwargs.get("feet_track_activation_z_threshold", 0.1)
        self.feet_standing_z_threshold = kwargs.get("feet_standing_z_threshold", 0.08)

        self.feet_obs_type = kwargs.get("feet_obs_type", "none")
        self.feet_obs_dim = kwargs.get("feet_obs_dim", 0)
        self.too_far_thresh = kwargs.get("too_far_thresh", 5.0)
        if self.feet_obs_type == "binary":
            assert self.feet_obs_dim == 1
        elif self.feet_obs_type == "precise":
            assert self.feet_obs_dim == 6
        else:
            assert self.feet_obs_dim == 0

        self.obs_horizon = kwargs.get("obs_horizon", 1)
        goal_shape = 7 if self.obs_tracking_quat else 3
        
        self.GOAL_DIM = goal_shape * len(self.pos_tracking_weights) * self.obs_horizon
        if not self.tracking_hands:
            self.GOAL_DIM -= 8 * self.obs_horizon
        self.n_dof = kwargs.get("n_dof", 27)
        if self.use_dq:
            self.GOAL_DIM += self.n_dof + (3 if self.use_omega else 0)

        self.feet_links = None
        self.mask_cnt = 0
        super().__init__(*args, **kwargs)

    def create_tensors(self):
        super().create_tensors()
        self.motion_tracking_ids = np.zeros((len(self.envs)), dtype=int)
        self.motion_tracking_times = np.zeros((len(self.envs)), dtype=float)
        self.start_tracking_times = np.zeros(len(self.envs), dtype=float)
        self.rand_rot = torch.zeros(
            (len(self.envs), 2, 4), dtype=torch.float, device=self.device
        )
        self.up_dir_tensor = torch.zeros(
            ((len(self.envs), 1, 3)), dtype=torch.float, device=self.device
        )
        self.up_dir_tensor[..., 2] = 1
        self.reg_q = self.reg_q.to(self.device)
        links, n_links = dict(), 0
        rigid_body = self.gym.get_actor_rigid_body_dict(self.envs[0], 0)
        for n, id in rigid_body.items():
            handle = id + n_links
            if n in links:
                links[n].append(handle)
            else:
                links[n] = [handle]

        # ID of pos tracking links, sum is to flatten the list
        pos_tracking_links = sum(
            [links[k] for k, v in self.pos_tracking_weights.items()], []
        )
        # Feet links
        self.feet_links = [
            links[k][0] for k in HumanoidTrackingTaskTrainingEnv.feet_link_names
        ]
        # Weights of pos tracking links, sum is to flatten the list
        pos_tracking_weights = sum(
            [[v] * len(links[k]) for k, v in self.pos_tracking_weights.items()], []
        )
        self.pos_tracking_links = sorted(pos_tracking_links)
        
        pos_tracking_weights = np.array(
            [v for _, v in sorted(zip(pos_tracking_links, pos_tracking_weights))],
            dtype=float,
        )
        pos_tracking_weights /= np.sum(pos_tracking_weights)
        
        self.pos_tracking_weights = torch.tensor(
            pos_tracking_weights, dtype=torch.float, device=self.device
        )


        self.tracking_root_pos_offset0 = torch.zeros(
            (len(self.envs), 1, 2), dtype=torch.float, device=self.device
        )  # root position in the source reference motion (horizontally)
        self.tracking_root_pos_offset1 = torch.zeros(
            (len(self.envs), 1, 2), dtype=torch.float, device=self.device
        )  # root position in the target space (horizontally)
        self.tracking_root_orient_offset = torch.zeros(
            (len(self.envs), 1, 4), dtype=torch.float, device=self.device
        )  # root rotation from the source reference motion to the target space
        # the target tracking pos = rotatepoint(self.tracking_root_orient_offset, tracking pos in the refernce motion - self.tracking_root_pos_offset0) + self.tracking_root_pos_offset1
        self.feet_air_time = torch.zeros(len(self.envs), len(self.feet_links)).to(
            self.device
        )
        self.last_contacts = torch.zeros(
            len(self.envs), len(self.feet_links), dtype=torch.bool
        ).to(self.device)
        # dummy reference motion for observe function calling during __init__
        self.env_enum = torch.arange(len(self.envs)).to(self.device)

        class DummyRefMotion:
            def __init__(self, n_links, device):
                self.n_links = n_links
                self.device = device

            def state(self, _, __, start_times=None, with_joint_tensor=False, key_links=None,use_rand_rot=False):
                if with_joint_tensor:
                    return torch.empty((_.shape[0], self.n_links, 13), device=self.device), torch.empty((_.shape[0], 29, 2), device=self.device)
                return torch.empty((_.shape[0], self.n_links, 13), device=self.device)

        self.ref_motion_tracking = DummyRefMotion(
            len(self.pos_tracking_links), self.device
        )

    def build_motion_lib(self, motion_file):
        ref_motion, root_links = super().build_motion_lib(motion_file)
        # For providing 3 point tracking positions
        self.ref_motion_tracking = ref_motion

        # For providing initial heading to re orient the 3 points
        self.root_link_tracking = [root_links[0]]
        # self.ref_motion_tracking_root = ReferenceMotion(
        #     motion_file=motion_file,
        #     character_model=self.character_model,
        #     key_links=[root_links[0]],
        #     load_joint_data=False,
        #     device=self.device,
        # )
        return ref_motion, root_links

    def init_state(self, env_ids):
        motion_ids, motion_times, rand_rot = self.ref_motion.sample(
            len(env_ids), truncate_time=1.0, rand_rot_noise=0.0
        )
        # if not self.training or not self.random_init:
        #     motion_times[:] = 0
        ref_link_tensor, ref_joint_tensor = self.ref_motion.state(
            motion_ids, motion_times
        )
        #ref_link_tensor[...,2] += 0.05 # Add small offset to avoid penetration
        self._reset_goal(env_ids, motion_ids, motion_times, rand_rot)
        # the reference motion space is the character's current space
        # no need to convert coordinate system
        self.tracking_root_pos_offset0[env_ids] = 0
        self.tracking_root_pos_offset1[env_ids] = 0
        self.tracking_root_orient_offset[env_ids, :, :3] = 0
        self.tracking_root_orient_offset[env_ids, :, 3] = 1
        self.feet_air_time[env_ids] = 0.0
        self.last_contacts[env_ids] = False
        return ref_link_tensor[:, self.root_links], ref_link_tensor, ref_joint_tensor

    def reset_goal(self, env_ids):
        if self.has_init_goal:
            self.has_init_goal = False
        else:
            motion_ids, motion_times, rand_rot = self.ref_motion_tracking.sample(
                len(env_ids), truncate_time=1, rand_rot_noise=self.wrist_perturb_noise
            )  # Should also sample a random rotation applied to wrist
            self._reset_goal(env_ids, motion_ids, motion_times, rand_rot)
            ref_root_pose = self.ref_motion_tracking.state(
                motion_ids, motion_times, with_joint_tensor=False, key_links=self.root_link_tracking
            )
            root_pose = self.root_tensor[env_ids, self.root_links[0]]
            heading0 = heading_zup(ref_root_pose[..., 3:7])
            heading1 = heading_zup(root_pose[..., 3:7]).unsqueeze_(1)
            self.tracking_root_pos_offset0[env_ids] = -ref_root_pose[..., :2]
            self.tracking_root_orient_offset[env_ids] = axang2quat(
                self.up_dir_tensor[: ref_root_pose.size(0)], heading1 - heading0
            )
            self.tracking_root_pos_offset1[env_ids] = root_pose[..., :2]

    def _reset_goal(self, env_ids, motion_ids, motion_times, rand_rot=None):
        env_ids_ = env_ids.cpu().numpy()
        self.motion_tracking_ids[env_ids_] = motion_ids
        self.motion_tracking_times[env_ids_] = motion_times
        self.start_tracking_times[env_ids_] = motion_times
        nframes = torch.tensor(
            (self.ref_motion_tracking.motion_length[motion_ids] - motion_times)
            // self.step_time,
            dtype=torch.int,
            device=self.device,
        )
        if len(env_ids) == len(self.envs):
            self.goal_timer.copy_(nframes)
        else:
            self.goal_timer[env_ids] = nframes
        self.has_init_goal = True

    def _observe(self, env_ids, mirror=False):
        # Masking hand tracking
        self.mask_cnt += 1
        if self.tracking_hands and self.mask_cnt == self.w_hand_interval:
            self.mask_cnt = 0
            self.tracking_hands = False
        if not self.tracking_hands and self.mask_cnt == self.wo_hand_interval:
            self.mask_cnt = 0
            self.tracking_hands = True
        if env_ids is None:
            # First iteration, observe the tracking target
            link_tensor = self.link_tensor
            n_envs = link_tensor.size(0)
            motion_ids = self.motion_tracking_ids
            motion_times = self.motion_tracking_times
            tracking_target = []
            joint_tracking_targets = []
            if self.obs_tracking_quat:
                tracking_orientation = []
            
            # The tracking_target is a list of tensors
            # [self.obs_horizon, N_env, num_of_track_site, 3] --> [3, 1024, 5, 3] (if considering two hands, head, and two feet)
            for i in range(self.obs_horizon):
                tracking_target_, joint_target_ = self.ref_motion_tracking.state(
                    motion_ids,
                    motion_times + self.obs_frame_skip * i * self.step_time, start_times = self.start_tracking_times,
                    with_joint_tensor=True,
                    key_links = self.pos_tracking_links,
                    use_rand_rot=True
                )
                joint_tracking_targets.append(joint_target_[...,0])
                if self.obs_tracking_quat:
                    tracking_orientation_ = tracking_target_[..., 3:7]
                    tracking_orientation_ = quatmultiply(
                        self.tracking_root_orient_offset, tracking_orientation_
                    )
                    tracking_orientation.append(tracking_orientation_)
                tracking_target_ = tracking_target_[..., :3]
                tracking_target_[..., :2] += self.tracking_root_pos_offset0
                tracking_target_ = rotatepoint(
                    self.tracking_root_orient_offset, tracking_target_
                )
                tracking_target_[..., :2] += self.tracking_root_pos_offset1
                tracking_target.append(tracking_target_)
            # tracking_target = self.ref_motion_tracking.state(motion_ids, motion_times, with_joint_tensor=False)
            if not mirror:
                self.motion_tracking_times += self.step_time
                # self.head_vel_omg = torch.zeros(
                #     (n_envs, 2), dtype=torch.float, device=self.device
                # )
                # self.head_vel_omg[:, 0] = (
                #     tracking_target[1][:, 0, :2] - tracking_target[0][:, 0, :2]
                # ).norm(dim=-1) / self.step_time
                # torch.Size([1024, 5, 3]) -- imediately next time step tracking_target
                # The imediately next tracking_target (called self._immediate_single_frame_tracking_target) will be used in the reward function
                # However, the entire tracking_target will be used in the observation
                self._immediate_single_frame_tracking_target = tracking_target[
                    0
                ]  # torch.cat(tracking_target, dim=1)
                self._immediate_single_frame_joint_tracking_target = joint_tracking_targets[0]
            
            # if self.obs_tracking_quat:
            #     self.head_vel_omg[:, 1] = (
            #         heading_zup(tracking_orientation[1][:, 0])
            #         - heading_zup(tracking_orientation[0][:, 0])
            #     ) / self.step_time
            
            
            
            if self.obs_tracking_quat:
                self._immediate_single_frame_tracking_orientation = tracking_orientation[0]
            
            ob = observe_iccgan(
                self.state_hist[-self.ob_horizon :len(self.state_hist)],    # torch.Size([2, 1024, 455])
                self.ob_seq_lens,   # torch.Size([1024])
                self.key_links, # None
                self.parent_link,    # None
                include_velocity=self.obs_vel,  # False
                noise_level=self.noise_level,   # 0.0
                mirror = mirror,
                force_local=self.local_obs,
            )
        else:
            link_tensor = self.link_tensor[env_ids]
            n_envs = link_tensor.size(0)
            env_ids_ = env_ids.cpu().numpy()
            motion_ids = self.motion_tracking_ids[env_ids_]
            motion_times = self.motion_tracking_times[env_ids_]
            start_times = self.start_tracking_times[env_ids_]
            tracking_target = []
            joint_tracking_targets = []
            if self.obs_tracking_quat:
                tracking_orientation = []
            for i in range(self.obs_horizon):
                tracking_target_, joint_target_ = self.ref_motion_tracking.state(
                    motion_ids,
                    motion_times + self.obs_frame_skip * i * self.step_time, start_times=start_times,
                    with_joint_tensor=True,
                    key_links = self.pos_tracking_links,
                    use_rand_rot = True
                )
                joint_tracking_targets.append(joint_target_[...,0])
                if self.obs_tracking_quat:
                    tracking_orientation_ = tracking_target_[..., 3:7]
                    tracking_orientation_ = quatmultiply(
                        self.tracking_root_orient_offset[env_ids], tracking_orientation_
                    )
                    tracking_orientation.append(tracking_orientation_)
                tracking_target_ = tracking_target_[..., :3]
                tracking_target_[..., :2] += self.tracking_root_pos_offset0[env_ids]
                tracking_target_ = rotatepoint(
                    self.tracking_root_orient_offset[env_ids], tracking_target_
                )
                tracking_target_[..., :2] += self.tracking_root_pos_offset1[env_ids]
                tracking_target.append(tracking_target_)
            if not mirror:
                self.motion_tracking_times[env_ids_] += self.step_time
                # self.head_vel_omg[env_ids] = torch.zeros(
                #     (n_envs, 2), dtype=torch.float, device=self.device
                # )
                # self.head_vel_omg[env_ids, 0] = (
                #     tracking_target[1][:, 0, :2] - tracking_target[0][:, 0, :2]
                # ).norm(dim=-1) / self.step_time
                self._immediate_single_frame_tracking_target[env_ids] = tracking_target[
                    0
                ]  # torch.cat(tracking_target, dim=1)
                self._immediate_single_frame_joint_tracking_target[env_ids] = joint_tracking_targets[0]
            # if self.obs_tracking_quat:
            #     self.head_vel_omg[env_ids, 1] = (
            #         heading_zup(tracking_orientation[1][:, 0])
            #         - heading_zup(tracking_orientation[0][:, 0])
            #     ) / self.step_time
            
            if self.obs_tracking_quat:
                self._immediate_single_frame_tracking_orientation[env_ids] = tracking_orientation[0]
            ob = observe_iccgan(
                self.state_hist[-self.ob_horizon :len(self.state_hist), env_ids],
                self.ob_seq_lens[env_ids],
                self.key_links,
                self.parent_link,
                include_velocity=self.obs_vel,
                noise_level=self.noise_level,
                mirror = mirror,
                force_local=self.local_obs,
            )
        # orient: torch.Size([1024, 1, 3])
        orient = link_tensor[:, [self.pos_tracking_links[0]], 3:7]
        origin = link_tensor[:, [self.pos_tracking_links[0]], :3].clone()
        if not self.local_obs:
            origin[..., 2] = 0  # set z to 0
        # heading: torch.Size([1024, 1])
        heading = heading_zup(orient)

        body_tracking_target = tracking_target
        
        orient_inv = axang2quat(self.up_dir_tensor[: link_tensor.size(0)], -heading)
        p_ = torch.stack(body_tracking_target, dim=1)
        if not self.tracking_hands:
            p_[:,:,1:] = origin.unsqueeze(1).clone()
        p = rotatepoint(orient_inv, p_.view(n_envs, -1,3) - origin)
        if mirror:
            p[...,1] *= -1
        dist = p.square().sum(-1, keepdim=True).sqrt_()
        p = torch.where(dist > 5, p / dist * 5, p)  # clip the distance to 5
         
        if self.obs_tracking_quat:
            assert mirror == False
            body_tracking_orientation = tracking_orientation

            q_dists = []
            for i in range(self.obs_horizon):
                r = quatmultiply(orient_inv, body_tracking_orientation[i]) # target quaternion in root frame
                if not self.tracking_hands:
                    r[:,1:] *= 0
                    q_dists.append(r)
                else:
                    q_dists.append(r)
            q_dist = torch.cat(q_dists, dim=1)

            assembled_obs =  torch.cat(
                (ob.flatten(start_dim=1), p.view(n_envs, -1), q_dist.view(n_envs, -1)),
                -1,
            )
        else:
            assembled_obs = torch.cat((ob.flatten(start_dim=1), p.view(n_envs, -1)), -1)
    
        if self.use_dq:
            if env_ids is None:
                obs_vel = self.joint_vel
                obs_ang_vel = rotatepoint(quatconj(self.root_orient), self.root_ang_vel)
            else:
                obs_vel = self.joint_vel[env_ids]
                obs_ang_vel = rotatepoint(quatconj(self.root_orient[env_ids]), self.root_ang_vel[env_ids])
            if mirror:
                obs_vel = obs_vel[:,G1_INDEX_MIRROR]
            obs_vel += torch_rand_float(-self.vel_noise, self.vel_noise, obs_vel.shape, device=self.device.type)
            if self.use_omega:
                obs_ang_vel += torch_rand_float(-self.omega_noise, self.omega_noise, obs_ang_vel.shape, device=self.device.type)
                assembled_obs = torch.cat([assembled_obs, obs_vel * self.obs_vel_scale, obs_ang_vel * self.obs_omega_scale], dim=-1)
            else:
                assembled_obs = torch.cat([assembled_obs, obs_vel * self.obs_vel_scale], dim=-1)
        return assembled_obs

    def get_mirror_obs(self):
        return self._observe(env_ids=None,mirror=True)

    def apply_perturbation(self):
        self._add_random_gravity_to_eefs()
        self._add_random_pulling_to_eefs()
        if self.max_push_vel > 0:
            self._push_robots()

    # Random perturbations
    def _push_robots(self):
        max_vel = self.max_push_vel
        mask = (self.lifetime % self.push_interval == 0) * (self.lifetime > 0)
        # convert mask to env_id
        env_id = self.env_enum[mask]
        self.root_tensor[env_id, 0, 7:9] = torch_rand_float(
            -max_vel, max_vel, (len(env_id), 2), device=self.device.type
        )
        # self.gym.set_actor_root_state_tensor(
        #     self.sim, gymtorch.unwrap_tensor(self.root_tensor)
        # )
        self.root_updated_actors.append(self.actor_ids[env_id].flatten())

    def _add_random_pulling_to_eefs(self):
        if abs(self.max_eef_push_force) > 0:
            self._add_disturbance_to_eefs(
                upper_bound_force = self.max_eef_push_force,
                lower_bound_force = -1 * self.max_eef_push_force,
                invertal = self.push_eef_interval,
                xyz_focus_ids = [0, 1, 2]   # apply the disturbance to all axis
            )

    def _add_random_gravity_to_eefs(self):
        if abs(self.eef_gravity_expected_mass) > 0:
            self._add_disturbance_to_eefs(
                upper_bound_force = 9.8 * (-abs(self.eef_gravity_expected_mass) + self.eef_gravity_variance_mass),
                lower_bound_force = 9.8 * (-abs(self.eef_gravity_expected_mass) - self.eef_gravity_variance_mass),
                invertal = self.eef_gravity_perturba_interval,
                duration = self.eef_gravity_perturba_duration,
                xyz_focus_ids = [2]   # Only apply the disturbance on the z-axis
            )

    def _add_disturbance_to_eefs(
            self, 
            upper_bound_force=0.1, lower_bound_force=-0.1, 
            invertal=200, 
            duration=0,
            xyz_focus_ids=[2]
        ):
        # https://docs.robotsfan.com/isaacgym/programming/tensors.html#body-forces
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        mask_update = (self.lifetime % invertal == 0) * (self.lifetime > 0)
        env_id = self.env_enum[mask_update]
        #forces_on_links = self.forces_on_links.clone()
        link_tensor_xyz = self.link_tensor[...,:3].clone()
        if len(env_id) > 0:
            for xyz_focus_id in xyz_focus_ids:
                try:
                    env_id_expanded = env_id.unsqueeze(1)
                    eef_idx_tensor = torch.tensor(self.eef_idx)  # shape: [2]
                    self.forces_on_links[env_id_expanded, eef_idx_tensor, xyz_focus_id] = torch_rand_float(
                        lower_bound_force, upper_bound_force, (len(env_id), len(self.eef_idx)),
                        device=self.device.type
                    ) * (0.0 if np.random.rand() > 0.5 else 1.0)
                    self.forces_on_links = self.forces_on_links.view(len(self.envs), -1, 3)
                    link_tensor_xyz = link_tensor_xyz.view(len(self.envs), -1, 3)
                except:
                    import pdb; pdb.set_trace()
        self.gym.apply_rigid_body_force_at_pos_tensors(self.sim, gymtorch.unwrap_tensor(self.forces_on_links), gymtorch.unwrap_tensor(link_tensor_xyz), self.gym_ENV_SPACE)

    # Start of reward functions
    def _energy_reward(self):
        rew = 0
        if self.last_action is not None:
            last_action = self.last_action
            # Compute torque
            torque = (last_action - self.joint_tensor[..., 0]) * self.joint_stiffness
            last_qvel = self.joint_tensor[..., 1]  # 0: position, 1: velocity
            energy_cost = 0.1 * torch.sum(
                torch.abs(torque * last_qvel), dim=-1
            ) + 0.005 * torch.sum(torque**2, dim=-1)
            rew -= energy_cost
        return rew

    def _eef_tracking_reward(self):
        e_p = self.link_tensor[:, self.pos_tracking_links, :3] - self._immediate_single_frame_tracking_target
        v_p = self.link_lin_vel[:,self.pos_tracking_links]
        if self.obs_tracking_quat:
            if self.tracking_hands:
                e_q = quatmultiply(
                    self.link_tensor[:, self.pos_tracking_links, 3:7],
                    quatconj(self._immediate_single_frame_tracking_orientation),
                )  # only consider wrist
            else:
                #breakpoint()
                e_q = quatmultiply(
                    self.link_tensor[:, self.pos_tracking_links[:1], 3:7],
                    quatconj(self._immediate_single_frame_tracking_orientation[:,:1]),
                )
            
            # NOTE: Changed!!!!!!!!!!!!!!!!!!!!!!
            #e_p = e_p.square_().sum(-1)
            #e_r = (quat2axang(e_q)[1]).square_()  # sum over all trackpoints
            e_r = (quat2axang(e_q)[1]).abs_()  # sum over all trackpoints
            if self.tracking_hands:
                e_p = e_p.abs_().sum(-1)
            else:
                e_p = e_p.abs_().sum(-1)[:, [0]]
            self.tracking_error = e_p  # only consider position tracking error
            if not self.training:
                print(
                    "Tracking Error:",
                    e_p.sqrt().mean().item(),
                    e_r.sqrt().mean().item(),
                )
                print("Motion Id:", self.motion_tracking_ids[0].item())
            rew = torch.exp(-5 * (e_p * self.pos_tracking_weights).sum(-1)) 
            if self.orn_weight > 0:
                rew += 0.5*torch.exp(-self.orn_weight * e_r.sum(-1))  # assume weight of orientation is 0.2
        else:
            # NOTE: Changed!!!!!!!!!!!!!!!!!!!!!!
            #e_p = e_p.square_().sum(-1)
            e_p = e_p.abs_().sum(-1)
            self.tracking_error = e_p
            # if not self.training:
            #     print("Tracking Error:", e_p.sqrt().mean().item())
            vf_p = e_p #+ 0.2 * v_p.norm(dim=-1) # virtual force include damping
            rew = torch.exp(self.tracking_exp * (vf_p * self.pos_tracking_weights).sum(-1))

        return rew

    def _joint_tracking_reward(self):
        q = self.joint_tensor[:, :, 0]  # 0: position, 1: velocity
        e_q = (q - self._immediate_single_frame_joint_tracking_target).norm(dim=-1)
        return torch.exp(-5.0 * e_q)

    def _joint_deviation_reward(self):
        # Penalize joint deviation
        # breakpoint()
        diff_q = (self.joint_tensor[:, self.reg_joints, 0] - self.reg_q).norm(dim=-1)
        return -diff_q

    def _feet_contact_force_reward(self, max_contact_force=450.0):
        # Reward gentle contact, penalize hard contact
        if self.feet_links is not None:
            contact_forces = self.char_contact_force_tensor[:, self.feet_links]
            contact_force_norm = contact_forces.norm(dim=-1)
            return -torch.sum(
                (contact_force_norm - max_contact_force).clamp(min=0.0), dim=1
            )
        else:
            return 0

    def _feet_in_air_reward(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        if self.feet_links is not None:
            contact = (
                self.char_contact_force_tensor[:, self.feet_links, 2] > 1.0
            ).squeeze(dim=-1)
            contact_filt = torch.logical_or(contact, self.last_contacts)
            self.last_contacts = contact
            first_contact = (self.feet_air_time > 0.0) * contact_filt
            self.feet_air_time += self.step_time
            rew_airTime = torch.sum(
                (self.feet_air_time - 0.7).clamp(max=0.0) * first_contact, dim=1
            )  # reward only on first contact with the ground
            # rew_airTime *= (
            #     torch.max(self.head_vel_omg, dim=-1)[0] > 0.1
            # )  # no reward for zero velocity # Should based on head pose
            #rew_airTime *= (torch.max(self.head_vel_omg, dim=-1)[0] > 0.1)
            self.feet_air_time *= ~contact_filt
            return rew_airTime
        else:
            return 0

    def _feet_sliding_reward(self):
        # Assume last contact has been updated
        # self.last_contacts [N, 2]
        if self.feet_links is not None:
            # Get feet speed
            feet_speed = self.link_lin_vel[:, self.feet_links, :2].norm(dim=-1)
            # if in contact, penalize linear velocity
            rew = -feet_speed * self.last_contacts
            return rew.sum(dim=-1)
        else:
            return 0

    def _alive_reward(self):
        return torch.ones(len(self.envs), device=self.device)

    def _slow_motion_reward(self):
        return -self.joint_tensor[:, :, 1].norm(dim=-1, p=2)

    def _feet_height_reward(self):
        """penalize raise feet too high
        """
        feet_height = self.link_pos[:, self.feet_links, 2]
        too_high_mask = (feet_height > 0.3).any(dim=-1)
        return -feet_height.max(dim=-1)[0] * too_high_mask

    def _feet_orientation_while_contact_reward(self):
        # Penalize feet orientation while in contact
        
        angle_reward = 0
        for feet_idx in range(len(self.feet_links)):
            # extract the orientation of the feet
            feet_quats = self.link_orient[:, self.feet_links[feet_idx], :]
            # Get z axis directions
            feet_z_axis = extract_z_axis_from_quats(feet_quats)

            angle_loss = z_direction_loss(feet_z_axis, expected_z=torch.tensor([0.0, 0.0, 1.0]))
            angle_reward += angle_loss
        
        self.info["reward_terms"]["_feet_orientation_while_contact_reward"] = -angle_reward

        return -angle_reward   # Penalize the orientation while in contact

    def _stumble_reward(self):
        rew = torch.any(torch.norm(self.char_contact_force_tensor[:,self.feet_links,:2],dim=2) >\
                        4*torch.abs(self.char_contact_force_tensor[:,self.feet_links,2]),dim=1)
        return -rew.float()

    def _action_rate_reward(self):
        if self.delta_action is not None:
            return -self.delta_action.norm(dim=-1)
        else:
            return 0

    def reward(self):
        """
        reward of tracking target link position
        """
        eef_tracking_rew = self._eef_tracking_reward() * self.rew_weights["eef_tracking"]
        energy_rew = self._energy_reward() * self.rew_weights["energy"]
        feet_in_air_rew = self._feet_in_air_reward() * self.rew_weights["feet_in_air"]
        feet_sliding_rew = self._feet_sliding_reward() * self.rew_weights["feet_sliding"]
        joint_deviation_rew = self._joint_deviation_reward() * self.rew_weights["joint_deviation"]
        slow_motion_rew = self._slow_motion_reward() * self.rew_weights["slow_motion"]
        alive_rew = self._alive_reward() * self.rew_weights["alive"]
        feet_height_rew = self._feet_height_reward() * self.rew_weights["feet_height"]
        action_rate_rew = self._action_rate_reward() * self.rew_weights["action_rate"]
        joint_tracking_rew = self._joint_tracking_reward() * self.rew_weights["joint_tracking"]
        feet_stumble_rew = self._stumble_reward() * self.rew_weights["feet_stumble"]
        # feet_contact_force_rew = self._feet_contact_force_reward() * self.rew_weights["feet_contact_force"]
        rew = eef_tracking_rew + energy_rew + feet_in_air_rew + feet_sliding_rew + joint_deviation_rew + slow_motion_rew + alive_rew + feet_height_rew + action_rate_rew + joint_tracking_rew + feet_stumble_rew
        self.info["reward_terms"] = {
            "scaled_eef_tracking_reward": eef_tracking_rew,
            "scaled_energy_reward": energy_rew,
            "scaled_feet_in_air_reward": feet_in_air_rew,
            "scaled_feet_sliding_reward": feet_sliding_rew,
            "scaled_joint_deviation_reward": joint_deviation_rew,
            "scaled_slow_motion_reward": slow_motion_rew,
            "scaled_alive_reward": alive_rew,
            "scaled_feet_height_reward": feet_height_rew,
            "scaled_feet_stumble_reward": feet_stumble_rew,
            # "scaled_feet_contact_force_reward": feet_contact
        }
        # rew = self._eef_tracking_reward() * self.rew_weights["eef_tracking"]
        # rew += self._energy_reward() * self.rew_weights["energy"]
        # rew += (
        #     self._feet_in_air_reward() * self.rew_weights["feet_in_air"]
        # )  # seems to be important
        # rew += self._feet_sliding_reward() * self.rew_weights["feet_sliding"]
        # rew += self._joint_deviation_reward() * self.rew_weights["joint_deviation"]
        # rew += self._slow_motion_reward() * self.rew_weights["slow_motion"]
        # rew += self._alive_reward() * self.rew_weights["alive"]
        # rew += self._feet_height_reward() * self.rew_weights["feet_height"]
        # rew += self._feet_contact_force_reward() * self.rew_weights["feet_contact_force"]
        return rew.unsqueeze_(-1)  # N x 1

    def termination_check(self):
        term = super().termination_check()
        too_far = torch.any(self.tracking_error > self.too_far_thresh, -1)
        return term.logical_or_(too_far)

    def step(self, actions):
        actions += torch.randn_like(actions) * self.action_noise
        return super().step(actions)

    # NOTE: Old
    def update_viewer(self):
        super().update_viewer()
        target = self._immediate_single_frame_tracking_target.cpu().numpy()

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
                if self.tracking_hands:
                    color = [0.0, 1.0, 0.0]
                else:
                    color = [1.0, 0.0, 0.0]
                
                
                self.gym.add_lines(
                    self.viewer,
                    e,
                    n_lines,
                    np.float32(l),
                    np.float32([color for _ in range(n_lines)]),
                )

    def update_viewer_(self):
        super().update_viewer()
        target_pos = self._immediate_single_frame_tracking_target.cpu().numpy()
        target_orn = self._immediate_single_frame_tracking_orientation.cpu()

        x_axis = torch.tensor([0.1, 0.0, 0.0])
        y_axis = torch.tensor([0.0, 0.1, 0.0])
        z_axis = torch.tensor([0.0, 0.0, 0.1])
        n_lines = 3

        repeat = 2
        delta = np.stack(
            np.meshgrid(
                np.linspace(-0.005, 0.005, repeat),
                np.linspace(-0.005, 0.005, repeat),
                np.linspace(-0.005, 0.005, repeat),
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, 3)
        n_lines = len(delta) * 3
        for e, pp, oo in zip(self.envs, target_pos, target_orn):
            for p, o in zip(pp, oo):
                l = []
                c = []
                for d in delta:
                    pd = p + d
                    l.extend(
                        [
                            np.stack((pd, pd + rotatepoint(o, x_axis).numpy())),
                            np.stack((pd, pd + rotatepoint(o, y_axis).numpy())),
                            np.stack((pd, pd + rotatepoint(o, z_axis).numpy())),
                        ]
                    )
                    c.extend([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
                l = np.stack(l).astype(np.float32)
                c = np.stack(c).astype(np.float32)
                self.gym.add_lines(self.viewer, e, n_lines, l, c)
