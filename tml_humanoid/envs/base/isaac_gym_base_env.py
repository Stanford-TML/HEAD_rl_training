#!/usr/bin/env python3
"""
The Isaac Gym wrapper (IsaacEnvWrapper) 

The code is mainly considering the following aspects:
1. Built mainly from the code for sim RL training
2. Remove hard-coded values
3. Make sure it is also compatible with the sim2sim code

Author: @Zi-ang-Cao, @Ericcsr, @xupei0610
Date: Jan 2025

TODO:
    [] Re-consider the value in setup_sim_params()
    [] Understand the PD control mode
"""


from typing import Callable, Optional, Union, List, Dict, Any
import os
from isaacgym import gymapi, gymtorch
import torch
from isaacgym.torch_utils import torch_rand_float

from isaacgym.terrain_utils import (
    SubTerrain,
    random_uniform_terrain,
    convert_heightfield_to_trimesh,
)
from tml_humanoid.utils.common.os_util import cleanup_memory
import numpy as np

MAX_SIM_FREQ = 500


class IsaacEnvWrapper(object):
    UP_AXIS = 2
    CHARACTER_MODEL = None
    CAMERA_POS = 0, -4.5, 2.0
    CAMERA_FOLLOWING = True

    def __init__(
        self,
        n_envs: int,
        fps: int = 30,
        frameskip: int = 2,
        episode_length: Optional[Union[Callable, int]] = 300,
        control_mode: str = "position",
        substeps: int = 2,
        compute_device: int = 0,
        graphics_device: Optional[int] = None,
        character_model: Optional[str] = None,
        render_to: Optional[str] = None,
        **kwargs
    ):
        self.viewer = None
        self.render_to = render_to

        assert control_mode in ["position", "torque", "free", "pd"]
        self.frameskip = frameskip if control_mode != "pd" else (MAX_SIM_FREQ // fps)
        self.fps = fps
        self.step_time = 1.0 / self.fps
        self.substeps = substeps
        self.control_mode = control_mode
        self.episode_length = episode_length
        self.device = torch.device(compute_device)
        self.camera_pos = self.CAMERA_POS
        self.camera_following = self.CAMERA_FOLLOWING
        if graphics_device is None:
            graphics_device = compute_device
        self.character_model = (
            self.CHARACTER_MODEL if character_model is None else character_model
        )
        if type(self.character_model) == str:
            self.character_model = [self.character_model]

        self.use_domain_rand = kwargs.get("use_domain_rand", False)
        self.friction_range = kwargs.get("friction_range", (0.5, 1.25))
        self.mass_range = kwargs.get("mass_range", (-0.5, 0.5))
        self.stiffness_range = kwargs.get("stiffness_range", (0.8, 1.1))
        self.damping_range = kwargs.get("damping_range", (0.7, 1.3))
        self.torque_limit = kwargs.get("torque_limit", None)
        self.obs_vel = kwargs.get("obs_vel", True)
        self.delay_prob = kwargs.get("delay_prob", 0.5)
        self.delay_steps = kwargs.get("delay_steps", 1)
        sim_params = self.setup_sim_params()
        self.gym = gymapi.acquire_gym()
        self.gym_ENV_SPACE = gymapi.ENV_SPACE
        self.sim = self.gym.create_sim(
            compute_device, graphics_device, gymapi.SIM_PHYSX, sim_params
        )
        self.add_ground()
        self.envs, self.actors, self.actuated_dofs = self._create_envs(n_envs)
        n_actors_per_env = self.gym.get_actor_count(self.envs[0])
        self.actor_ids = torch.arange(
            n_actors_per_env * len(self.envs), dtype=torch.int32, device=self.device
        ).view(len(self.envs), -1)
        controllable_actors = []
        for i in range(self.gym.get_actor_count(self.envs[0])):
            dof = self.gym.get_actor_dof_count(self.envs[0], i)
            if dof > 0:
                controllable_actors.append(i)
        self.actor_ids_having_dofs = n_actors_per_env * torch.arange(
            len(self.envs), dtype=torch.int32, device=self.device
        ).unsqueeze(-1) + torch.tensor(
            controllable_actors, dtype=torch.int32, device=self.device
        ).unsqueeze(
            -2
        )
        self.setup_action_normalizer()
        self.create_tensors()

        self.gym.prepare_sim(self.sim)

        self.root_tensor.fill_(0)
        self.gym.set_actor_root_state_tensor(
            self.sim, gymtorch.unwrap_tensor(self.root_tensor)
        )
        self.joint_tensor.fill_(0)
        self.gym.set_dof_state_tensor(
            self.sim, gymtorch.unwrap_tensor(self.joint_tensor)
        )
        self.root_updated_actors, self.dof_updated_actors = [], []
        self.refresh_tensors()
        self.train()
        self.viewer_pause = False
        self.viewer_advance = False
        tar_env = len(self.envs) // 4 + int(len(self.envs) ** 0.5) // 2
        base_pos = self.root_tensor[tar_env, 0, :3].cpu().detach()
        self.cam_target = gymapi.Vec3(
            *self.vector_up(1.0, [base_pos[0], base_pos[1], base_pos[2]])
        )
        self.last_action = None
        self.delta_action = None
        self.prev_action = torch.zeros(
            (len(self.envs), 5, self.n_dof), dtype=torch.float32, device=self.device
        ) # 5 step should be enough for the delayed action
        # flat which indicate which environment uses delayed obs
        self.delayed_envs = (torch.rand(len(self.envs))>0.4).to(self.device)
        self.simulation_step = 0
        self.lifetime = torch.zeros(
            len(self.envs), dtype=torch.int64, device=self.device
        )
        self.done = torch.ones(len(self.envs), dtype=torch.bool, device=self.device)
        self.info = dict(lifetime=self.lifetime)

        self.act_dim = self.action_scale.size(-1)
        self.ob_dim = self.observe().size(-1)
        self.rew_dim = self.reward().size(-1)

        for i in range(self.gym.get_actor_count(self.envs[0])):
            rigid_body = self.gym.get_actor_rigid_body_dict(self.envs[0], i)
            print(
                "Links", sorted(rigid_body.items(), key=lambda x: x[1]), len(rigid_body)
            )
            dof = self.gym.get_actor_dof_dict(self.envs[0], i)
            print("Joints", sorted(dof.items(), key=lambda x: x[1]), len(dof))

    def __del__(self):
        if hasattr(self, "viewer") and self.viewer is not None:
            self.gym.destroy_viewer(self.viewer)
        if hasattr(self, "sim"):
            self.gym.destroy_sim(self.sim)

    def eval(self):
        self.training = False

    def train(self):
        self.training = True

    def vector_up(self, val: float, base_vector=None):
        if base_vector is None:
            base_vector = [0.0, 0.0, 0.0]
        base_vector[self.UP_AXIS] = val
        return base_vector

    def setup_sim_params(self, physx_params=dict()):
        """
        Default simulation parameters can be found in the [IsaacGym documentation](https://docs.robotsfan.com/isaacgym/programming/tuning.html#physx)
        """
        p = gymapi.SimParams()
        p.dt = self.step_time / self.frameskip
        p.substeps = self.substeps
        p.up_axis = gymapi.UP_AXIS_Z if self.UP_AXIS == 2 else gymapi.UP_AXIS_Y
        p.gravity = gymapi.Vec3(*self.vector_up(-9.81))
        p.num_client_threads = 0
        p.physx.num_threads = 4 # default value of 4
        p.physx.solver_type = 1
        p.physx.num_subscenes = 4  # works only for CPU
        p.physx.num_position_iterations = 4 # default value of 4
        p.physx.num_velocity_iterations = 0 # default value of 1
        p.physx.contact_offset = 0.01   # default value of 0.02
        p.physx.rest_offset = 0.0   # default value of 0.1
        p.physx.bounce_threshold_velocity = 0.2
        p.physx.max_depenetration_velocity = 1.0
        p.physx.default_buffer_size_multiplier = 5.0
        p.physx.max_gpu_contact_pairs = 8 * 1024 * 1024
        # FIXME IsaacGym Pr4 will provide unreliable results when collecting from all substeps
        p.physx.contact_collection = gymapi.ContactCollection(
            gymapi.ContactCollection.CC_LAST_SUBSTEP
        )
        # gymapi.ContactCollection(gymapi.ContactCollection.CC_ALL_SUBSTEPS)
        for k, v in physx_params.items():
            setattr(p.physx, k, v)
        p.use_gpu_pipeline = True  # force to enable GPU
        p.physx.use_gpu = True
        return p

    def add_ground(self):
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(*self.vector_up(1.0))
        plane_params.static_friction = 1.0
        plane_params.dynamic_friction = 1.0
        plane_params.restitution = 0.0
        self.gym.add_ground(self.sim, plane_params)

    def _create_envs(
        self,
        n: int,
        start_height: float = 0.89,
        actuate_all_dofs: bool = True,
        asset_options: Dict[str, Any] = dict(),
    ):
        if self.control_mode == "position":
            control_mode = gymapi.DOF_MODE_POS
        elif self.control_mode == "torque" or self.control_mode == "pd":
            control_mode = gymapi.DOF_MODE_EFFORT
        else:
            control_mode = gymapi.DOF_MODE_NONE

        envs, actors = [], []
        env_spacing = 3

        actor_assets = []
        controllable_dofs = []
        for character_model in self.character_model:
            asset_opt = gymapi.AssetOptions()
            asset_opt.angular_damping = 0.01
            asset_opt.max_angular_velocity = 100.0
            asset_opt.default_dof_drive_mode = int(gymapi.DOF_MODE_NONE)
            for k, v in asset_options.items():
                setattr(asset_opt, k, v)

            # when loading mesh in mjcf, the convex hull settings does not work
            # asset_opt.vhacd_enabled = True
            # asset_opt.vhacd_params.max_convex_hulls = 32
            # asset_opt.vhacd_params.max_num_vertices_per_ch = 64
            # asset_opt.vhacd_params.resolution = 300000

            asset = self.gym.load_asset(
                self.sim,
                os.path.abspath(os.path.dirname(character_model)),
                os.path.basename(character_model),
                asset_opt,
            )
            actor_assets.append(asset)
            if actuate_all_dofs:
                controllable_dofs.append(
                    [i for i in range(self.gym.get_asset_dof_count(asset))]
                )
            else:
                actuators = []
                for i in range(self.gym.get_asset_actuator_count(asset)):
                    name = self.gym.get_asset_actuator_joint_name(asset, i)
                    actuators.append(self.gym.find_asset_dof_index(asset, name))
                    if actuators[-1] == -1:
                        raise ValueError(
                            "Failed to find joint with name {}".format(name)
                        )
                controllable_dofs.append(sorted(actuators) if len(actuators) else [])

        spacing_lower = gymapi.Vec3(-env_spacing, -env_spacing, 0)
        spacing_upper = gymapi.Vec3(env_spacing, env_spacing, env_spacing)
        n_envs_per_row = int(n**0.5)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(*self.vector_up(start_height))
        # Isaac Gym use quat [x, y, z, w]
        start_pose.r = gymapi.Quat(0, 0, 0, 1)

        total_rigids = sum(
            [self.gym.get_asset_rigid_body_count(asset) for asset in actor_assets]
        )
        total_shapes = sum(
            [self.gym.get_asset_rigid_shape_count(asset) for asset in actor_assets]
        )

        if self.use_domain_rand:
            rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(asset)
            friction_buckets = torch_rand_float(
                self.friction_range[0], self.friction_range[1], (64, 1), device="cpu"
            )

        actuated_dofs = []
        self.joint_stiffness = []
        self.joint_damping = []
        for env_id in range(n):
            env = self.gym.create_env(
                self.sim, spacing_lower, spacing_upper, n_envs_per_row
            )
            self.gym.begin_aggregate(env, total_rigids, total_shapes, True)
            joint_stiffness = []
            joint_damping = []
            for aid, (asset, dofs) in enumerate(zip(actor_assets, controllable_dofs)):
                actor = self.gym.create_actor(
                    env, asset, start_pose, "humanoid", env_id, -1, 0
                )
                dof_prop = self.gym.get_asset_dof_properties(asset)
                for k in range(len(dof_prop)):
                    if k in dofs:
                        dof_prop[k]["driveMode"] = control_mode
                        dof_prop[k]["effort"] = (
                            self.torque_limit[k]
                            if self.torque_limit is not None
                            else dof_prop[k]["effort"]
                        )
                        joint_stiffness.append(dof_prop[k]["stiffness"])
                        joint_damping.append(dof_prop[k]["damping"])
                        if self.use_domain_rand:
                            dof_prop[k]["stiffness"] *= np.random.uniform(
                                self.stiffness_range[0], self.stiffness_range[1]
                            )
                            dof_prop[k]["damping"] *= np.random.uniform(
                                self.damping_range[0], self.damping_range[1]
                            )
                        if (
                            control_mode == gymapi.DOF_MODE_EFFORT
                        ):  # BUG: Seems that position control co-exist with effort control, should disable positino control first
                            dof_prop[k]["stiffness"] = 0
                            dof_prop[k]["damping"] = 0
                    else:
                        dof_prop[k]["driveMode"] = gymapi.DOF_MODE_NONE
                        dof_prop[k]["stiffness"] = 0
                        dof_prop[k]["damping"] = 0
                self.gym.set_actor_dof_properties(env, actor, dof_prop)
                if env_id == n - 1:
                    actors.append(actor)
                    actuated_dofs.append(dofs)
            self.gym.end_aggregate(env)
            envs.append(env)
            self.joint_stiffness.append(joint_stiffness)
            self.joint_damping.append(joint_damping)
            # Domain randomization
            if self.use_domain_rand:
                frictions = friction_buckets[torch.randint(0, 64, (1,)).squeeze()]
                for s in range(len(rigid_shape_props_asset)):
                    rigid_shape_props_asset[s].friction = frictions
                rigid_body_props_asset = self.gym.get_actor_rigid_body_properties(
                    env, actor
                )
                rigid_body_props_asset[0].mass += np.random.uniform(
                    self.mass_range[0], self.mass_range[1]
                )
                for eid in self.eef_idx:
                    rigid_body_props_asset[eid].mass += np.random.uniform(
                        self.eef_mass_range[0], self.eef_mass_range[1]
                    )
                self.gym.set_actor_rigid_body_properties(
                    env, actor, rigid_body_props_asset
                )
                self.gym.set_actor_rigid_shape_properties(
                    env, actor, rigid_shape_props_asset
                )

        self.joint_stiffness = torch.tensor(
            self.joint_stiffness, dtype=torch.float32, device=self.device
        )
        self.joint_damping = torch.tensor(
            self.joint_damping, dtype=torch.float32, device=self.device
        )
        self.torque_limit = torch.tensor(
            self.torque_limit, dtype=torch.float32, device=self.device
        )
        return envs, actors, actuated_dofs

    def render(self):
        tar_env = len(self.envs) // 4 + int(len(self.envs) ** 0.5) // 2
        self.viewer = self.gym.create_viewer(self.sim, gymapi.CameraProperties())
        base_pos = self.root_tensor[tar_env, 0, :3].cpu().detach()
        cam_pos = gymapi.Vec3(
            *self.vector_up(
                self.camera_pos[2],
                [
                    base_pos[0] + self.camera_pos[0],
                    base_pos[1] + self.camera_pos[1],
                    base_pos[2] + self.camera_pos[1],
                ],
            )
        )
        self.gym.viewer_camera_look_at(
            self.viewer, self.envs[tar_env], cam_pos, self.cam_target
        )
        self.gym.subscribe_viewer_keyboard_event(self.viewer, gymapi.KEY_ESCAPE, "QUIT")
        self.gym.subscribe_viewer_keyboard_event(
            self.viewer, gymapi.KEY_F, "TOGGLE_CAMERA_FOLLOWING"
        )
        self.gym.subscribe_viewer_keyboard_event(
            self.viewer, gymapi.KEY_P, "TOGGLE_PAUSE"
        )
        self.gym.subscribe_viewer_keyboard_event(
            self.viewer, gymapi.KEY_D, "SINGLE_STEP_ADVANCE"
        )

    def update_viewer(self):
        self.gym.poll_viewer_events(self.viewer)
        for event in self.gym.query_viewer_action_events(self.viewer):
            if event.action == "QUIT" and event.value > 0:
                exit()
            if event.action == "TOGGLE_CAMERA_FOLLOWING" and event.value > 0:
                self.camera_following = not self.camera_following
            if event.action == "TOGGLE_PAUSE" and event.value > 0:
                self.viewer_pause = not self.viewer_pause
            if event.action == "SINGLE_STEP_ADVANCE" and event.value > 0:
                self.viewer_advance = not self.viewer_advance
        if self.camera_following:
            self.update_camera()
        self.gym.step_graphics(self.sim)
        self.gym.clear_lines(self.viewer)

    def update_camera(self):
        tar_env = len(self.envs) // 4 + int(len(self.envs) ** 0.5) // 2
        cam_trans = self.gym.get_viewer_camera_transform(
            self.viewer, self.envs[tar_env]
        )
        dx, dy = cam_trans.p.x - self.cam_target.x, cam_trans.p.y - self.cam_target.y
        base_pos = self.root_tensor[tar_env, 0, :3].cpu().detach()
        cam_pos = gymapi.Vec3(base_pos[0] + dx, base_pos[1] + dy, cam_trans.p.z)
        self.cam_target = gymapi.Vec3(base_pos[0], base_pos[1], 1.0)
        self.gym.viewer_camera_look_at(
            self.viewer, self.envs[tar_env], cam_pos, self.cam_target
        )

    def refresh_tensors(self):
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)

    def create_tensors(self):
        root_tensor = self.gym.acquire_actor_root_state_tensor(self.sim)
        root_tensor = gymtorch.wrap_tensor(root_tensor)
        self.root_tensor = root_tensor.view(len(self.envs), -1, 13)

        num_links = self.gym.get_env_rigid_body_count(self.envs[0])
        link_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)
        link_tensor = gymtorch.wrap_tensor(link_tensor)
        self.link_tensor = link_tensor.view(len(self.envs), num_links, -1)
        self.forces_on_links = torch.zeros((len(self.envs), num_links, 3),device=self.device,dtype=torch.float)

        num_dof = self.gym.get_env_dof_count(self.envs[0])
        joint_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        joint_tensor = gymtorch.wrap_tensor(joint_tensor)
        self.joint_tensor = joint_tensor.view(
            len(self.envs), num_dof, -1
        )  # n_envs x n_dof x 2

        contact_force_tensor = self.gym.acquire_net_contact_force_tensor(self.sim)
        contact_force_tensor = gymtorch.wrap_tensor(contact_force_tensor)
        self.contact_force_tensor = contact_force_tensor.view(len(self.envs), -1, 3)

        if self.actuated_dofs.size(-1) == self.joint_tensor.size(1):
            self.action_tensor = None
        else:
            self.action_tensor = torch.zeros_like(self.joint_tensor[..., 0])

    def setup_action_normalizer(self):
        actuated_dof = []
        dof_cnts = 0
        action_lower, action_upper = [], []
        action_scale = []
        for i, dofs in zip(
            range(self.gym.get_actor_count(self.envs[0])), self.actuated_dofs
        ):
            actor = self.gym.get_actor_handle(self.envs[0], i)
            dof_prop = self.gym.get_actor_dof_properties(self.envs[0], actor)
            if len(dof_prop) < 1:
                continue
            if self.control_mode == "torque":
                action_lower.extend([-dof_prop["effort"][j] for j in dofs])
                action_upper.extend([dof_prop["effort"][j] for j in dofs])
                action_scale.extend([1] * len(dofs))
            else:  # self.control_mode == "position":
                action_lower.extend(
                    [min(dof_prop["lower"][j], dof_prop["upper"][j]) for j in dofs]
                )
                action_upper.extend(
                    [max(dof_prop["lower"][j], dof_prop["upper"][j]) for j in dofs]
                )
                action_scale.extend([2] * len(dofs))
            for j in dofs:
                actuated_dof.append(dof_cnts + j)
            dof_cnts += len(dof_prop)
        action_offset = 0.5 * np.add(action_upper, action_lower)
        action_scale *= 0.8 * np.subtract(action_upper, action_lower)
        self.action_offset = torch.tensor(
            action_offset, dtype=torch.float32, device=self.device
        )
        self.action_scale = torch.tensor(
            action_scale, dtype=torch.float32, device=self.device
        )
        self.actuated_dofs = torch.tensor(
            actuated_dof, dtype=torch.int64, device=self.device
        )

    def process_actions(self, actions):
        a = actions * self.action_scale + self.action_offset
        self.last_action = a
        if self.action_tensor is None:
            return a
        self.action_tensor[:, self.actuated_dofs] = a
        return self.action_tensor

    def reset(self):
        self.lifetime.zero_()
        self.done.fill_(True)
        self.info = dict(lifetime=self.lifetime)
        self.request_quit = False
        self.obs = None

        self.i = 0

    def reset_done(self):
        if not self.viewer_pause:
            env_ids = torch.nonzero(self.done).view(-1)
            if len(env_ids):
                self.reset_envs(env_ids)
                if len(env_ids) == len(self.envs) or self.obs is None:
                    self.obs = self.observe()
                else:
                    self.obs[env_ids] = self.observe(env_ids)
        return self.obs, self.info

    def reset_envs(self, env_ids):
        """
        reset root pos and orientation as well as joint angles
        """
        ref_root_tensor, ref_link_tensor, ref_joint_tensor = self.init_state(env_ids)
        self.root_tensor[env_ids] = ref_root_tensor
        self.link_tensor[env_ids] = ref_link_tensor
        if self.action_tensor is None:
            self.joint_tensor[env_ids] = ref_joint_tensor
        else:
            self.joint_tensor[env_ids.unsqueeze(-1), self.actuated_dofs] = (
                ref_joint_tensor
            )
        self.root_updated_actors.append(self.actor_ids[env_ids].flatten())
        self.dof_updated_actors.append(self.actor_ids_having_dofs[env_ids].flatten())
        self.lifetime[env_ids] = 0

    def do_simulation(self):
        # root tensor inside isaacgym would be overwritten
        # when set_actor_root_state_tensor is called multiple times before doing simulation
        if self.root_updated_actors:
            actor_ids = torch.unique(torch.cat(self.root_updated_actors))
            if actor_ids.numel() == self.actor_ids.numel():
                self.gym.set_actor_root_state_tensor(
                    self.sim, gymtorch.unwrap_tensor(self.root_tensor)
                )
            else:
                self.gym.set_actor_root_state_tensor_indexed(
                    self.sim,
                    gymtorch.unwrap_tensor(self.root_tensor),
                    gymtorch.unwrap_tensor(actor_ids),
                    actor_ids.numel(),
                )
            self.root_updated_actors.clear()
        if self.dof_updated_actors:
            actor_ids = torch.unique(torch.cat(self.dof_updated_actors))
            if actor_ids.numel() == self.actor_ids_having_dofs.numel():
                self.gym.set_dof_state_tensor(
                    self.sim, gymtorch.unwrap_tensor(self.joint_tensor)
                )
            else:
                self.gym.set_dof_state_tensor_indexed(
                    self.sim,
                    gymtorch.unwrap_tensor(self.joint_tensor),
                    gymtorch.unwrap_tensor(actor_ids),
                    actor_ids.numel(),
                )
            self.dof_updated_actors.clear()
        for _ in range(self.frameskip):
            ##### [START] TRAINING SIDE SPECIFIC CODE #####
            self.gym.refresh_dof_state_tensor(self.sim)
            if self.control_mode == "pd":
                actions = (
                    self.joint_stiffness
                    * (self.pd_target - self.joint_tensor[:, self.actuated_dofs, 0])
                    - self.joint_damping * self.joint_tensor[:, self.actuated_dofs, 1]
                )
                actions = gymtorch.unwrap_tensor(actions)
                self.gym.set_dof_actuation_force_tensor(self.sim, actions)
            ##### [END] TRAINING SIDE SPECIFIC CODE #####
            self.gym.simulate(self.sim)
        self.simulation_step += 1

    def apply_perturbation(self):
        """
        Apply perturbation to robot, by default, no perturbation
        """
        pass

    def clean_up_env_memory(self):
        cleanup_memory()

    def step(self, actions):
        # For visualization
        first_mask = self.lifetime == 0
        if self.training:
            self.prev_action[first_mask] = actions[first_mask].view(-1,1, self.n_dof).repeat(1,5,1)
        if not self.viewer_pause or self.viewer_advance:
            actions_ = actions.clone()
            if np.random.rand() <= self.delay_prob and self.training:
                actions_[self.delayed_envs] = self.prev_action[self.delayed_envs,self.delay_steps-1]
            self._apply_actions(actions_)
            self.delta_action = actions - self.prev_action[:,0]
            self.prev_action[:,1:] = self.prev_action[:,:-1].clone()
            self.prev_action[:,0] = actions.clone()
            # print("BEFORE", self.root_tensor[0])
            self.do_simulation()
            self.refresh_tensors()
            self.apply_perturbation()
            # print("AFTER", self.root_tensor[0])
            self.lifetime += 1
            if self.viewer is not None:
                self.gym.fetch_results(self.sim, True)
                self.viewer_advance = False

            if self.render_to:
                self.gym.write_viewer_image_to_file(
                    self.viewer, "{}/frame{:04d}.png".format(self.render_to, self.i)
                )
                self.i += 1
                # if self.i == 1800:
                #     exit()

        if self.viewer is not None:
            self.update_viewer()
            self.gym.draw_viewer(self.viewer, self.sim, True)
            self.gym.sync_frame_time(self.sim)  # sync to simulation dt

        rewards = self.reward()
        terminate = self.termination_check()  # N
        if self.viewer_pause:
            overtime = None
        else:
            overtime = self.overtime_check()  # NOTE: Will reset goal if overtime.
        # if self.render_to and overtime.item():
        #     exit()
        if torch.is_tensor(overtime):
            self.done = torch.logical_or(overtime, terminate)
        else:
            self.done = terminate
        self.info["terminate"] = terminate
        self.obs = self.observe()
        self.request_quit = (
            False
            if self.viewer is None
            else self.gym.query_viewer_has_closed(self.viewer)
        )
        return self.obs, rewards, self.done, self.info

    def _apply_actions(self, actions):
        actions = self.process_actions(actions)
        if self.control_mode == "position":
            # breakpoint()
            actions = gymtorch.unwrap_tensor(actions)
            self.gym.set_dof_position_target_tensor(self.sim, actions)
        elif self.control_mode == "torque":
            actions = gymtorch.unwrap_tensor(actions)
            self.gym.set_dof_actuation_force_tensor(self.sim, actions)
        elif self.control_mode == "pd":
            actions = self.joint_stiffness * (
                actions - self.joint_tensor[:, self.actuated_dofs, 0]
            )  # - self.joint_damping * self.joint_tensor[:,self.actuated_dofs, 1]
            # actions.clamp_(max=self.torque_limit, min=-self.torque_limit)
            actions = gymtorch.unwrap_tensor(actions)
            self.gym.set_dof_actuation_force_tensor(self.sim, actions)

            ##### [START] TRAINING SIDE SPECIFIC CODE #####
            self.pd_target = actions    # For PD control
            ##### [END] TRAINING SIDE SPECIFIC CODE #####
        else:
            actions = torch.stack((actions, torch.zeros_like(actions)), -1)
            actions = gymtorch.unwrap_tensor(actions)
            self.gym.set_dof_state_tensor(self.sim, actions)

    def init_state(self, env_ids):
        pass

    def observe(self, env_ids=None):
        pass

    def overtime_check(self):
        if self.episode_length is not None:
            if callable(self.episode_length):
                return self.lifetime >= self.episode_length(self.simulation_step)
            return self.lifetime >= self.episode_length
        return None

    def termination_check(self):
        return torch.zeros(len(self.envs), dtype=torch.bool, device=self.device)

    def reward(self):
        """
        Dummy Reward as this is an base class
        """
        return torch.ones((len(self.envs), 0), dtype=torch.float32, device=self.device)
